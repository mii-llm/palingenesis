"""Producing scored rollouts: the pipeline, and the background thread that runs it.

Pipeline      prompts in, scored samples out: render -> sync weights -> generate
              -> clean -> align -> teacher scoring. Thread-safe (one lock), used
              by the orchestrator for training batches and by evaluation.
Orchestrator  a background thread that draws prompts and runs the pipeline one
              batch ahead of the trainer, through a bounded queue.

Staleness. The trainer consumes batch k at policy version k (k optimizer steps
done). The orchestrator starts generating batch k only once the trainer has
published version k - max_staleness, and syncs the newest weights first, so a
batch is at most max_staleness versions old when it is trained on:

  max_staleness 0  batch k is generated with the weights of step k: on-policy.
                   The thread still prepares the next prompts (sampling,
                   chat-template rendering) while the trainer trains.
  max_staleness 1  batch k+1 is generated (and teacher-scored) while the trainer
                   trains on batch k. Divergence losses need no correction (the
                   staleness only shifts which states are visited); the
                   policy-gradient losses correct with the importance ratio to
                   the rollout policy's log-probs.

A batch older than max_staleness when it reaches the trainer is dropped and
counted; with the gating above that only happens if the trainer skips versions.
The producer then generates a replacement for the same training step (the gate
counts batches the trainer keeps, not batches produced), so a drop never leaves
the trainer waiting for a version it has yet to publish.

End of the run. start(end) tells the producer the last training step: it stops
after the batch of step end - 1 (plus one per dropped batch) instead of
generating one more that nobody trains on, which would hold the pipeline lock
while the final evaluation waits for it.
"""

import contextlib
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from palingenesis.accelerator import on_current_device
from palingenesis.opd.align import TeacherView
from palingenesis.opd.formatting import encode_prompt
from palingenesis.opd.rollout import RolloutEngine, Sampling, checkpoint_named_parameters
from palingenesis.opd.teachers import TeacherScores

logger = logging.getLogger(__name__)

WAIT_NOTE_S = 60.0  # seconds without a batch between two calls of Orchestrator.on_wait


@dataclass
class Request:
    """One rollout to produce: the conversation rendered for the student and its teacher."""

    messages: list[dict[str, str]]
    max_new_tokens: int
    meta: dict[str, Any]
    source: str
    teacher: str
    prompt_ids: list[int]
    teacher_prompt_ids: list[int]
    sampling: Sampling | None = None  # None = rollout.temperature, untruncated


@dataclass
class Sample:
    """A scored rollout: the student's completion and the teacher's view and scores of it."""

    request: Request
    completion: list[int]  # cleaned student ids (ending with the stop token if it stopped)
    behaviour_lp: list[float]  # rollout policy's log-prob of each completion token
    version: int  # policy version that generated it
    view: TeacherView
    scores: TeacherScores | None = None
    finish: str = ""  # the rollout's finish reason: stop | length

    @property
    def teacher(self) -> str:
        return self.request.teacher


@dataclass
class Batch:
    samples: list[Sample]
    version: int
    stats: dict[str, float] = field(default_factory=dict)


@dataclass
class TeacherRoute:
    """How samples reach one teacher: its tokenizer, aligner, scorer, and what the loss needs."""

    tokenizer: Any
    aligner: Any  # SharedVocabAligner | ByteChunkAligner
    teacher: Any  # HFTeacher | VLLMTeacher
    top_k: int  # 0: token log-probs only
    keep_hidden: bool  # full_rkl: keep hidden states for the loss
    sample_rounds: int = 0  # rs_kd: tokens drawn from the teacher per position
    sample_temperature: float = 1.0  # rs_kd: the proposal's temperature


class PublishedWeights:
    """The student's weights as the trainer publishes them after each optimizer step.

    `lock` is held by the trainer while it changes the weights and by a rollout
    engine while it copies them, so an engine never loads a half-updated model.

    `named`: a callable returning the (checkpoint name, tensor) pairs an engine loads, when
    they are not the model's own parameters (LoRA adapters folded into their base weights);
    called, and consumed by the engine, under `lock`.
    """

    def __init__(
        self,
        model: nn.Module,
        named: Callable[[], Any] | None = None,
        sync_fn: Callable[[RolloutEngine, int], None] | None = None,
    ):
        self.model = model
        self.named = named
        self.sync_fn = sync_fn
        self.version = 0
        self.lock = threading.Lock()
        self._changed = threading.Condition()

    def publish(self) -> None:
        with self._changed:
            self.version += 1
            self._changed.notify_all()

    def wait_for(self, version: int, stop: threading.Event) -> bool:
        """Block until `version` is published; False if `stop` was set first."""
        return self.wait_until(lambda: self.version >= version, stop)

    def wait_until(self, ready: Callable[[], bool], stop: threading.Event) -> bool:
        """Block until `ready()` holds, checked at every publish and notify(); False if `stop` was set first."""
        with self._changed:
            while not ready() and not stop.is_set():
                self._changed.wait(timeout=1.0)
        return not stop.is_set()

    def notify(self) -> None:
        """Wake the waiters to check their condition again (something other than the version changed)."""
        with self._changed:
            self._changed.notify_all()

    def sync(self, engine: RolloutEngine, force: bool = False) -> float:
        """Load the newest weights into `engine` if it is behind (or `force` is set); seconds spent."""
        if not force and engine.version >= self.version:
            return 0.0
        start = time.perf_counter()
        cuda = next(self.model.parameters()).is_cuda
        with self.lock:
            if cuda:  # the optimizer's kernels (another stream) are done
                torch.cuda.synchronize()
            if self.sync_fn is not None:
                self.sync_fn(engine, self.version)
            else:
                named = self.named() if self.named is not None else checkpoint_named_parameters(self.model)
                engine.update_weights(named, self.version)
            if cuda:  # the copy is done before the optimizer may run again
                torch.cuda.synchronize()
        return time.perf_counter() - start


class Pipeline:
    """render -> sync -> generate -> clean -> align -> teacher scoring, under one lock.

    With `stream`, all of its GPU work runs on that CUDA stream, whichever thread
    calls, so the trainer's kernels on the default stream overlap it (the trainer
    passes one when a vLLM server generates during training; see OPDTrainer). Each
    call finishes its GPU work before releasing the lock, so what it returns is
    ready on any stream.
    """

    def __init__(
        self,
        student_tok,
        engine: RolloutEngine,
        routes: dict[str, TeacherRoute],
        weights: PublishedWeights,
        chat_template_kwargs: dict,
        score_micro_seqs: int,
        stream: torch.cuda.Stream | None = None,
    ):
        self.student_tok = student_tok
        self.engine = engine
        self.routes = routes
        self.weights = weights
        self.chat_template_kwargs = chat_template_kwargs
        self.score_micro_seqs = score_micro_seqs
        self.stream = stream
        self.lock = threading.RLock()

    @contextlib.contextmanager
    def _exclusive(self):
        with self.lock, torch.cuda.stream(self.stream) if self.stream is not None else contextlib.nullcontext():
            yield
            if torch.cuda.is_available():
                torch.cuda.current_stream().synchronize()

    def request(self, messages, max_new_tokens: int, meta: dict, source: str, teacher: str) -> Request:
        return Request(
            messages,
            max_new_tokens,
            meta,
            source,
            teacher,
            # meta["tools"]: tool schemas of a function-calling prompt, rendered for student and teacher alike;
            # meta["chat_template_kwargs"]: the row's own template kwargs (e.g. its thinking mode) over the model's
            encode_prompt(
                self.student_tok,
                messages,
                {**self.chat_template_kwargs, **meta.get("chat_template_kwargs", {})},
                meta.get("tools"),
            ),
            # meta["teacher_messages"]: the teacher's copy of the conversation, with context the student does not see;
            # meta["teacher_tools"]: the tool schemas the teacher's prompt lists instead of meta["tools"] (None: none),
            # when a privileged view changes them
            encode_prompt(
                self.routes[teacher].tokenizer,
                meta.get("teacher_messages", messages),
                {**self.chat_template_kwargs, **meta.get("chat_template_kwargs", {})},
                meta["teacher_tools"] if "teacher_tools" in meta else meta.get("tools"),
            ),
        )

    def generate(self, prompts: list[list[int]], max_new_tokens: list[int], temperature):
        """Rollouts with the newest weights; returns (rollouts, stats)."""
        with self._exclusive():
            sync = self.weights.sync(self.engine)
            t0 = time.perf_counter()
            self.engine.wake()
            t1 = time.perf_counter()
            rollouts = self.engine.generate(prompts, max_new_tokens, temperature)
            t2 = time.perf_counter()
            self.engine.sleep()
            t3 = time.perf_counter()
        tokens = sum(len(r.completion_ids) for r in rollouts)
        return rollouts, {
            "time/sync": sync,
            "time/rollout": t2 - t1,
            "time/wake_sleep": (t1 - t0) + (t3 - t2),
            "rollout_tokens": tokens,
            "rollout_tok_s": tokens / max(t2 - t1, 1e-9),
        }

    def run(self, requests: list[Request], temperature: float) -> Batch:
        """Scored samples for `requests` (empty completions are dropped)."""
        with self._exclusive():
            rollouts, stats = self.generate(
                [r.prompt_ids for r in requests],
                [r.max_new_tokens for r in requests],
                [r.sampling or Sampling(temperature) for r in requests],
            )
            start = time.perf_counter()
            samples = []
            for request, rollout in zip(requests, rollouts):
                route = self.routes[request.teacher]
                completion = route.aligner.clean(rollout.completion_ids)
                if completion:
                    samples.append(
                        Sample(
                            request,
                            completion,
                            rollout.logprobs[: len(completion)],
                            rollout.policy_version,
                            route.aligner.view(request.teacher_prompt_ids, completion),
                            finish=rollout.finish_reason,
                        )
                    )
            stats["time/align"] = time.perf_counter() - start
            start = time.perf_counter()
            active_groups = [
                (name, route, [s for s in samples if s.teacher == name]) for name, route in self.routes.items()
            ]
            active_groups = [(n, r, g) for n, r, g in active_groups if g]
            # Keep offloaded bases shared by >=2 active teachers resident across their scoring passes (1 PCIe trip, not N).
            resident: list[tuple[nn.Module, str]] = []
            offload_counts: dict[int, int] = {}
            for _, route, _ in active_groups:
                t = route.teacher
                if getattr(t, "offload", False) and hasattr(t, "model"):
                    offload_counts[id(t.model)] = offload_counts.get(id(t.model), 0) + 1
            seen_resident: set[int] = set()
            try:
                for _, route, _ in active_groups:
                    t = route.teacher
                    if getattr(t, "offload", False) and hasattr(t, "model") and offload_counts.get(id(t.model), 0) > 1:
                        mid = id(t.model)
                        if mid not in seen_resident:
                            seen_resident.add(mid)
                            t.model.to(t.device)
                            resident.append((t.model, t.device))
                for _, route, group in active_groups:
                    scores = route.teacher.score(
                        [s.view for s in group],
                        top_k=route.top_k,
                        keep_hidden=route.keep_hidden,
                        micro_seqs=self.score_micro_seqs,
                        sample_rounds=route.sample_rounds,
                        sample_temperature=route.sample_temperature,
                    )
                    for s, sc in zip(group, scores):
                        s.scores = sc
            finally:
                for mod, _ in resident:
                    mod.to("cpu")
            stats["time/teacher"] = time.perf_counter() - start
        stats["stop_rate"] = sum(r.finish_reason == "stop" for r in rollouts) / max(1, len(rollouts))
        version = min((r.policy_version for r in rollouts), default=self.engine.version)
        return Batch(samples, version, stats)


class Orchestrator:
    """Background producer of training batches, at most `max_staleness` versions old.

    `draw()` returns the next batch's requests (called on the producer thread
    only, so sources need no locking).
    """

    def __init__(self, pipeline: Pipeline, draw: Callable[[], list[Request]], temperature: float, max_staleness: int):
        self.pipeline = pipeline
        self.draw = draw
        self.temperature = temperature
        self.max_staleness = max_staleness
        self.queue: queue.Queue = queue.Queue(maxsize=max_staleness + 1)
        self.stop_event = threading.Event()
        self.on_wait: Callable[[float], None] | None = None  # told the seconds next() has waited, now and then
        self.dropped = 0
        self.end: int | None = None  # the producer serves training steps below this (None = until stopped)
        self.replaced = 0  # batches dropped as stale: each one is produced again for the same step
        self.thread = threading.Thread(target=on_current_device(self._produce), name="opd-orchestrator", daemon=True)

    def start(self, end: int | None = None) -> None:
        """`end`: the trainer takes batches for the steps below it and no more (None = until stop())."""
        self.end = end
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=600)

    def _produce(self) -> None:
        weights = self.pipeline.weights
        k = weights.version  # > 0 when the trainer resumed from a checkpoint

        def step() -> int:  # the training step batch k serves: a replacement serves the step of the batch dropped
            return k - self.replaced

        try:
            while not self.stop_event.is_set():
                # every batch the trainer will take exists: wait for a drop (one more) or the stop
                if not weights.wait_until(lambda: self.end is None or step() < self.end, self.stop_event):
                    return
                requests = self.draw()
                waited = time.perf_counter()
                if not weights.wait_until(lambda: weights.version >= step() - self.max_staleness, self.stop_event):
                    return
                waited = time.perf_counter() - waited
                batch = self.pipeline.run(requests, self.temperature)
                batch.stats["time/producer_wait"] = waited
                while not self.stop_event.is_set():
                    try:
                        self.queue.put(batch, timeout=1.0)
                        break
                    except queue.Full:
                        continue
                k += 1
        except BaseException as e:  # noqa: BLE001 — re-raised on the trainer's thread
            self.queue.put(e)

    def _take(self) -> Any:
        """queue.get(), with a word to on_wait every WAIT_NOTE_S seconds."""
        start = time.monotonic()
        while self.on_wait is not None:
            try:
                return self.queue.get(timeout=WAIT_NOTE_S)
            except queue.Empty:
                self.on_wait(time.monotonic() - start)
        return self.queue.get()

    def next(self, version: int) -> Batch:
        """The next batch that is at most max_staleness versions behind `version`."""
        while True:
            item = self._take()
            if isinstance(item, BaseException):
                raise RuntimeError("rollout producer failed") from item
            if version - item.version > self.max_staleness:
                self.dropped += len(item.samples)
                self.replaced += 1
                self.pipeline.weights.notify()  # the producer generates a replacement for this step
                logger.warning(
                    "dropped a batch %d versions old (max_staleness %d)", version - item.version, self.max_staleness
                )
                continue
            return item
