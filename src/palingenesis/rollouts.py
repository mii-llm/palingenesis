"""Rollout dumps: sampled trajectories of RL and on-policy distillation, written off the training threads.

  RolloutSink         a background writer with a bounded queue. submit() never blocks: when the disk is
                      slower than training the batch is dropped and counted (logging/dump_dropped), so a
                      dump can never stall a rollout or a training step. Nothing runs when dumps are off.
  rl_record           one RL trajectory as a record (run on the writer thread)
  completion_record   one single-turn completion (on-policy distillation)
  read_records        the records of a dump directory, for `pgs rollouts` and scripts

Files. `<output_dir>/rollouts/steps_<a>-<b>.jsonl.gz` holds the dumped steps a..b (SHARD_STEPS of them;
`.rank<r>` before `.jsonl.gz` with several ranks). Each dumped batch is appended as its own gzip member,
so a crash can only cut the last batch short, and the reader keeps what precedes it; a resumed run that
redoes a step appends it again and the reader keeps the newest copy. JSONL because a trajectory is
nested and irregular (tool arguments, environment extras) and stays readable with `zcat | jq` and by an
agent; gzip because it is in the standard library and compresses with the GIL released. (Parquet would
need a schema for those irregular fields and buys nothing for a reader that scans whole steps.)

Record (schema_version 1). Where OpenTelemetry's GenAI semantic conventions name the same thing the
field carries that name (gen_ai.*), so an exporter is a mapping; everything else is the trainer's own.

  schema_version, kind ("trajectory" | "timeline"), trainer ("rl" | "opd"), step, rank, trajectory_id
  finish                         stop | length | turns | env_done | error
  gen_ai.usage.input_tokens      prompt tokens
  gen_ai.usage.output_tokens     sampled tokens
  logprob_mean                   the sampler's mean log-prob of the sampled tokens
  loop, repeated_tool_calls      a repetition loop in the text, or one call (same arguments) made 3+ times
  prompt                         the input messages
  turns                          one record per assistant turn:
      gen_ai.operation.name ("chat"), role, content, reasoning_content,
      gen_ai.usage.input_tokens / output_tokens, gen_ai.response.finish_reasons, duration_s, logprob_mean,
      tools_s, observations (results that answer no call: a malformed call's error, a text-protocol reply),
      tool_calls: gen_ai.operation.name ("execute_tool"), gen_ai.tool.name, gen_ai.tool.call.id,
                  gen_ai.tool.call.arguments, gen_ai.tool.call.result, error, duration_s
  scenarios (multi-role RL): role, model, adapter, episode, session, comparison (the sessions its baseline
           was computed over); info.tools (the session's tool schemas) and, on the first record of an episode,
           info.episode_record (its partners' sessions and the channel messages)
  RL only: task (the dataset row: its "id" column, else a hash of the row; the same at every step it is
           drawn), family (data.metrics_key, when set), group, kept (False: a zero-variance group), scored, trained,
           reward, rewards (components),
           advantage, turn_count, tool_calls, tool_errors, context_tokens, version, start_s, duration_s, info;
           with loss.observation_weight: observation_tokens (the tool results' tokens) and observation_targets
           (those that are the environment's output, the loss's targets)
  OPD only: group, source, teacher, version, teacher_logprob_mean, k1_mean (sampled reverse KL per token),
            meta (agent traces: turn, onset, error, weight)
  kind "timeline" (RL): events, the engine's (time, sequences in flight, finished) per engine step

`logging.dump_content: false` leaves the text out (content, arguments, results, prompt) and keeps the rest.
"""

import atexit
import contextlib
import gzip
import hashlib
import itertools
import json
import logging
import math
import os
import queue
import re
import signal
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
SHARD_STEPS = 100  # dumped steps per file
DROPPED_METRIC = "logging/dump_dropped"  # records dropped because the writer was behind (cumulative)


class RolloutSink:
    """Appends each submitted batch to its step range's file, on one background thread.

    `encode` turns a submitted item into a record on the writer thread (None: the items are records
    already). The queue holds batches, not records: `queue_size` batches wait at most, each one a list
    of references, so what a slow disk can hold back is bounded."""

    def __init__(
        self,
        directory: str | Path,
        trainer: str,
        encode: Callable[[Any], dict] | None = None,
        rank: int = 0,
        world: int = 1,
        queue_size: int = 4,
        shard_steps: int = SHARD_STEPS,
    ):
        self.directory = Path(directory)
        self.trainer, self.encode, self.rank, self.shard_steps = trainer, encode, rank, shard_steps
        self.suffix = f".rank{rank}" if world > 1 else ""
        self.dropped = 0  # records dropped: the queue was full, or their batch could not be written
        self.written = 0
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()  # re-entrant: close() may run in a signal handler during submit()
        self._closed = False
        self._warned = 0

    def submit(self, step: int, items: list, timeline: list | None = None) -> bool:
        """Queue a batch for `step` (and the engine's concurrency timeline); False when it was
        dropped. Never blocks."""
        if not items and timeline is None:
            return True
        with self._lock:
            if self._closed:
                return False
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="pgs-rollout-dump", daemon=True)
                self._thread.start()
                atexit.register(self.close)
            try:
                self._queue.put_nowait((step, items, timeline))
            except queue.Full:
                self.dropped += len(items)
                return False
            return True

    def close(self, timeout: float = 30.0) -> None:
        """Write what is queued and stop the writer (idempotent). Gives up after `timeout` seconds."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
        if thread is None:
            return
        atexit.unregister(self.close)
        try:
            self._queue.put(None, timeout=timeout)
        except queue.Full:
            logger.warning("rollout dump: the writer is stuck; %d batch(es) left unwritten", self._queue.qsize())
            return
        thread.join(timeout)
        if thread.is_alive():
            logger.warning("rollout dump: the writer did not finish within %g s", timeout)

    def path(self, step: int) -> Path:
        start = step - step % self.shard_steps
        return self.directory / f"steps_{start:08d}-{start + self.shard_steps - 1:08d}{self.suffix}.jsonl.gz"

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            step, items, timeline = job
            try:
                self._write(step, items, timeline)
                with self._lock:
                    self.written += len(items)
            except Exception as e:  # noqa: BLE001 — a dump must never stop training
                with self._lock:
                    self.dropped += len(items)
                    self._warned += 1
                if self._warned <= 3:
                    logger.warning("rollout dump of step %d failed (continuing training): %s", step, e)

    def _write(self, step: int, items: list, timeline: list | None) -> None:
        head = {"schema_version": SCHEMA_VERSION, "trainer": self.trainer, "step": step, "rank": self.rank}
        lines = []  # encoded first: a batch that fails to encode leaves the file untouched
        for i, item in enumerate(items):
            record = {**head, "kind": "trajectory", "trajectory_id": f"{step}-{self.rank}-{i}"}
            record.update(self.encode(item) if self.encode is not None else item)
            lines.append(json.dumps(record, ensure_ascii=False, default=str))
        if timeline is not None:
            lines.append(json.dumps({**head, "kind": "timeline", "events": timeline}))
        self.directory.mkdir(parents=True, exist_ok=True)
        with gzip.open(self.path(step), "at", compresslevel=3, encoding="utf-8") as f:  # one gzip member per batch
            f.write("\n".join(lines) + "\n")


@contextlib.contextmanager
def flush_on_signal(sink: RolloutSink | None, signals: tuple[int, ...] = (signal.SIGTERM,)):
    """While active, a signal that would end the process writes the queued dumps first, then takes its
    previous course (the handler that was installed, or the default: termination). For trainers that do
    not handle the signal themselves; a no-op without a sink or off the main thread."""
    if sink is None or threading.current_thread() is not threading.main_thread():
        yield
        return
    previous: dict[int, Any] = {}

    def handler(signum, frame):
        sink.close(timeout=10.0)
        signal.signal(signum, previous[signum])
        os.kill(os.getpid(), signum)

    for signum in signals:
        previous[signum] = signal.signal(signum, handler) or signal.SIG_DFL
    try:
        yield
    finally:
        for signum, old in previous.items():
            signal.signal(signum, old)


def pick(items: list, count: int, step: int) -> list:
    """`count` of `items` (all of them when count is 0 or covers them), drawn with the step as the seed:
    the first ones to finish are the fast ones, so a prefix would be a biased sample."""
    if count <= 0 or count >= len(items):
        return items
    import random

    return random.Random(step).sample(items, count)


# ----------------------------------------------------------------- records


def loop_flags(texts: list[str], calls: list[str]) -> dict[str, Any]:
    """Legacy helper: `texts` (assistant turns' text) and `calls` (canonical call strings)."""
    from palingenesis.loops import extract_answer, extract_reasoning, text_loop
    from palingenesis.opd.formatting import looped

    repeated = max(Counter(calls).values(), default=0)
    text_hit = any((text_loop(extract_answer(text)) is not None) or looped(text, "") for text in texts if text)
    think_hit = any(text_loop(extract_reasoning(text)) is not None for text in texts if text)
    return {"loop": repeated >= 3 or text_hit, "thinking_loop": think_hit, "repeated_tool_calls": repeated}


def turn_messages(turn: dict, tools: list[dict] | None = None) -> list[dict]:
    """A dump's turn as chat messages: the assistant message, then its tool results and observations.

    When a tool call is missing its recorded name or arguments (e.g. a text-protocol turn whose raw model
    output holds `<tool_call>...</tool_call>` markup), reconstructs them from the turn's text using
    `palingenesis.loops.parse_text_tool_calls` and the `tools` schemas."""
    message: dict[str, Any] = {"role": "assistant", "content": turn.get("content") or ""}
    if turn.get("reasoning_content"):
        message["reasoning_content"] = turn["reasoning_content"]
    raw_calls = turn.get("tool_calls") or []
    reconstructed: list[dict[str, Any]] = []
    if any(
        not c.get("gen_ai.tool.name") or c.get("gen_ai.tool.call.arguments") is None
        for c in raw_calls
        if isinstance(c, dict)
    ):
        from palingenesis.loops import parse_text_tool_calls

        source_text = turn.get("raw_content") or turn.get("content") or ""
        if isinstance(source_text, str):
            reconstructed = parse_text_tool_calls(source_text, tools)
    results: list[dict[str, Any]] = []
    for k, call in enumerate(raw_calls):
        ident = call.get("gen_ai.tool.call.id") or f"call_{k}"
        fallback = reconstructed[k] if k < len(reconstructed) else {}
        name = call.get("gen_ai.tool.name") or fallback.get("name") or ""
        arguments = call.get("gen_ai.tool.call.arguments")
        if arguments is None and "arguments" in fallback:
            arguments = fallback["arguments"]
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                pass
        function = {"name": name, "arguments": arguments if arguments is not None else {}}
        message.setdefault("tool_calls", []).append({"id": ident, "type": "function", "function": function})
        results.append({"role": "tool", "tool_call_id": ident, "content": call.get("gen_ai.tool.call.result") or ""})
    return [message, *results, *(turn.get("observations") or [])]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _masked_mean(values: list[float], mask: list[bool]) -> float | None:
    """The mean of the values where the mask is set (C-level loops: trajectories run to 10^5 tokens)."""
    count = sum(mask)
    return math.fsum(itertools.compress(values, mask)) / count if count else None


def chat_turns(messages: list[dict], timings: list[dict], logprobs: list[float | None], content: bool) -> list[dict]:
    """Per-turn records of the messages after the prompt: an assistant message opens a turn, and the
    messages up to the next one are its tool results (matched to their calls by id) and observations.
    A turn's timing lists its tool calls in order (name, seconds, failed); text-protocol calls are
    there only, since the environment parsed them from the text."""
    turns: list[dict] = []
    for message in messages:
        if message.get("role") == "assistant":
            i = len(turns)
            timing = timings[i] if i < len(timings) else {}
            turn: dict[str, Any] = {
                "gen_ai.operation.name": "chat",
                "role": "assistant",
                "gen_ai.usage.input_tokens": timing.get("context"),
                "gen_ai.usage.output_tokens": timing.get("tokens"),
                "gen_ai.response.finish_reasons": [timing["finish"]] if timing.get("finish") else [],
                "duration_s": timing.get("generate_s"),
                "logprob_mean": logprobs[i] if i < len(logprobs) else None,
            }
            if content:
                turn["content"] = message.get("content")
                if message.get("reasoning_content"):
                    turn["reasoning_content"] = message["reasoning_content"]
            tools = timing.get("tools") or []
            listed = message.get("tool_calls") or []
            calls = []
            for k in range(max(len(listed), len(tools))):
                function = (listed[k].get("function") or {}) if k < len(listed) else {}
                tool = tools[k] if k < len(tools) else {}
                record: dict[str, Any] = {
                    "gen_ai.operation.name": "execute_tool",
                    "gen_ai.tool.name": function.get("name") or tool.get("name"),
                    "gen_ai.tool.call.id": listed[k].get("id") if k < len(listed) else None,
                }
                if content and function:
                    record["gen_ai.tool.call.arguments"] = function.get("arguments")
                if tool:
                    record["error"], record["duration_s"] = bool(tool.get("failed")), tool.get("s")
                calls.append(record)
            if calls:
                turn["tool_calls"] = calls
            if "tools_s" in timing:
                turn["tools_s"] = timing["tools_s"]
            turns.append(turn)
        elif turns:
            turn = turns[-1]
            call_id = message.get("tool_call_id")
            call = next(
                (c for c in turn.get("tool_calls", ()) if call_id and c["gen_ai.tool.call.id"] == call_id), None
            )
            if call is None:
                observation = {"role": message.get("role")}
                if content:
                    observation["content"] = message.get("content")
                turn.setdefault("observations", []).append(observation)
            elif content:
                call["gen_ai.tool.call.result"] = message.get("content")
    return turns


def _turn_logprobs(trajectory) -> list[float | None]:
    """The sampler's mean log-prob of each assistant turn's tokens (None for an empty turn)."""
    out: list[float | None] = []
    for part in (*trajectory.segments, trajectory):  # context rewrites close segments; turns keep their order
        ends = part.turn_starts[1:] + [len(part.tokens)]
        for start, end in zip(part.turn_starts, ends):
            out.append(_masked_mean(part.logprobs[start:end], part.mask[start:end]))
    return out


def row_task(row: dict) -> str:
    """A dataset row's stable key: its "id" column when it has a plain one; a Harbor task's directory with its parent
    (task:<task set>/<task>: readable, and two task sets that share a task name stay apart); else a hash of its
    JSON-like fields (an image or another object counts by its type only, so the key does not depend on memory
    addresses)."""
    ident = row.get("id")
    if isinstance(ident, str | int) and not isinstance(ident, bool):
        return f"id:{ident}"
    task_dir = row.get("task_dir")
    if isinstance(task_dir, str) and task_dir.strip("/"):
        return "task:" + "/".join(task_dir.rstrip("/").split("/")[-2:])

    def blob(sort_keys: bool) -> str:
        return json.dumps(row, sort_keys=sort_keys, ensure_ascii=False, default=lambda o: type(o).__name__)

    try:
        text = blob(True)
    except TypeError:  # keys of mixed types cannot be sorted: their order as given (stable for one dataset)
        text = blob(False)
    return "row:" + hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:12]


def rl_record(item: tuple[bool, Any], content: bool = True, family_keys: list[str] | tuple = ()) -> dict:
    """An RL trajectory (palingenesis.rl.trajectory.Trajectory) and whether its group was kept. `family_keys`:
    data.metrics_key, whose value is recorded as the trajectory's family."""
    kept, t = item
    info = t.info
    timing = info.get("timing") or {}
    prompt = info.get("prompt")
    if prompt is None:  # the rollout failed before its prompt was rendered
        first = next((i for i, m in enumerate(t.messages) if m.get("role") == "assistant"), len(t.messages))
        prompt = t.messages[:first]
    turns = chat_turns(t.messages[len(prompt) :], timing.get("turns") or [], _turn_logprobs(t), content)
    if content:
        for turn, raw in zip(turns, info.get("raw_contents") or []):
            if raw != turn.get("content"):  # as sampled, before the parser's strip
                turn["raw_content"] = raw
    from palingenesis.loops import message_loop_flags

    parts = (*t.segments, t)
    extras = {k: v for k, v in info.items() if k not in ("timing", "prompt", "raw_contents") and not k.startswith("_")}
    if not content:
        extras = {k: v for k, v in extras.items() if isinstance(v, bool | int | float)}
    flags = message_loop_flags(t.messages[len(prompt) :])
    record = {
        "task": row_task(t.row) if isinstance(t.row, dict) else None,
        "group": t.group,
        "kept": kept,
        "scored": t.scored,
        "trained": t.trained,
        "finish": t.finish,
        "reward": t.reward,
        "rewards": t.rewards,
        "advantage": t.advantage,
        "turn_count": t.turns,
        "tool_calls": t.tool_calls,
        "tool_errors": t.tool_errors,
        "gen_ai.usage.input_tokens": len(t.prompt_ids),
        "gen_ai.usage.output_tokens": t.sampled_tokens,
        "context_tokens": len(t.tokens) - sum(t.mask),
        "version": t.version,
        "start_s": timing.get("start"),
        "duration_s": timing["end"] - timing["start"] if "end" in timing and "start" in timing else None,
        "logprob_mean": _masked_mean(
            list(itertools.chain.from_iterable(p.logprobs for p in parts)),
            list(itertools.chain.from_iterable(p.mask for p in parts)),
        ),
        **flags,
        "turns": turns,
        "info": extras,
    }
    if getattr(t, "role", ""):  # a scenario's session (palingenesis.rl.scenarios): who played it, compared with whom
        record.update(
            role=t.role,
            model=t.model,
            adapter=t.adapter,
            episode=t.episode,
            session=t.session,
            comparison=[str(part) for part in t.comparison],
        )
    if getattr(t, "observation_tokens", 0):  # loss.observation_weight: the loss's length |O|, its targets
        record["observation_tokens"] = t.observation_tokens
        record["observation_targets"] = t.observation_target_count
    if family_keys and isinstance(t.row, dict):
        from palingenesis.rl.pipeline import row_family

        record["family"] = row_family(t.row, list(family_keys))
    if content:
        record["prompt"] = prompt
    return record


def completion_record(
    text: str,
    finish: str,
    prompt_tokens: int,
    logprobs: list[float],
    prompt: list[dict] | None = None,
    content: bool = True,
    **fields: Any,
) -> dict:
    """A single-turn completion (on-policy distillation): `fields` are the trainer's own columns."""
    from palingenesis.loops import message_loop_flags

    turn: dict[str, Any] = {
        "gen_ai.operation.name": "chat",
        "role": "assistant",
        "gen_ai.usage.input_tokens": prompt_tokens,
        "gen_ai.usage.output_tokens": len(logprobs),
        "gen_ai.response.finish_reasons": [finish] if finish else [],
        "logprob_mean": _mean(logprobs),
    }
    record = {
        **fields,
        "finish": finish,
        "gen_ai.usage.input_tokens": prompt_tokens,
        "gen_ai.usage.output_tokens": len(logprobs),
        "logprob_mean": turn["logprob_mean"],
        **message_loop_flags([{"role": "assistant", "content": text}]),
        "turns": [turn],
    }
    if content:
        turn["content"] = text
        if prompt is not None:
            record["prompt"] = prompt
    return record


# ------------------------------------------------------------------ reading

_SHARD = re.compile(r"steps_(\d+)-(\d+)(?:\.rank\d+)?\.jsonl\.gz$")
_LEGACY = re.compile(r"step_(\d+)\.jsonl$")  # one plain file per step, written before the schema was versioned


def dump_files(
    directory: str | Path, steps: Iterable[int] | None = None, since: int | None = None
) -> list[tuple[int, int, Path]]:
    """(first step, last step, file) of every dump file in `directory`, in step order; with `steps` or `since`, only
    the files that can hold one of these steps, or a step from `since` on."""
    found = []
    for path in Path(directory).glob("step*.jsonl*"):
        if m := _SHARD.match(path.name):
            found.append((int(m.group(1)), int(m.group(2)), path))
        elif m := _LEGACY.match(path.name):
            found.append((int(m.group(1)), int(m.group(1)), path))
    if steps is not None:
        wanted = set(steps)
        found = [f for f in found if any(f[0] <= s <= f[1] for s in wanted)]
    return sorted(f for f in found if since is None or f[1] >= since)


def _lines(path: Path) -> Iterator[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8") as f:
            yield from f
    except (OSError, EOFError) as e:  # a batch cut short by a crash: what precedes it counts
        logger.warning("%s: %s", path, e)


def read_records(
    directory: str | Path,
    steps: Iterable[int] | None = None,
    kind: str | None = "trajectory",
    since: int | None = None,
    on_file: Callable[[int], None] | None = None,
) -> Iterator[dict]:
    """The records of a dump directory, in file order (`steps`: only those; `since`: only steps from this one on;
    `kind`: only records of that kind, None for all; `on_file`: called with the number of files read). Lines that do
    not parse are skipped. A step written twice to a file (a resumed run redid it) keeps its newest copy; records of
    the unversioned format get "step" from their file's name and kind "trajectory"."""
    wanted = None if steps is None else set(steps)
    for n, (first, _, path) in enumerate(dump_files(directory, wanted, since), 1):
        batches: dict[tuple, list[dict]] = {}  # (step, rank) -> its newest batch
        current = None
        for line in _lines(path):
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            record.setdefault("step", first)
            record.setdefault("kind", "trajectory")
            key = (record["step"], record.get("rank", 0))
            if key != current:  # a new batch starts: a key seen before is a redone step
                batches[key] = []
                current = key
            batches[key].append(record)
        for (step, _), records in batches.items():
            if (wanted is not None and step not in wanted) or (since is not None and step < since):
                continue
            for record in records:
                if kind is None or record["kind"] == kind:
                    yield record
        if on_file is not None:
            on_file(n)
