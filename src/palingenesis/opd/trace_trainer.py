"""On-policy distillation on agent traces: the pipeline and trainer (see opd.traces).

Per step, `rollout.batch_prompts` traces are drawn (by source weight), each routed
to its teacher (by source, or by topic), and planned on the producer thread while
the GPU trains: the turns to regenerate (`branches_per_trace`, each
`rollout.group_size` times) and the trunk they share. Then, on the GPU:

  1. the rollout engine prefills every trunk once (prefix caching) and samples
     all regenerated turns of all traces in one batch;
  2. each teacher reads each of its traces once (seco_tree.tree_hidden_states),
     returning hidden states at the regenerated turns and, with
     loss.trace_kd_weight, at the recorded turns;
  3. the student trains on each trace with seco_tree.tree_forward_backward: exact
     full-vocabulary reverse KL on every regenerated token (fused_rkl), and on the
     recorded turns, gradients through the whole shared context.

train.packing tree replaces the chunk-wise passes of steps 2 and 3 with packed rows
(opd.packing): each trace a prefix trie, its trunk forwarded once under every
regenerated turn, several traces to a row, one forward and one backward per row
(the row's activations are held whole: for traces within train.packing_tokens).

A teacher on a vLLM server (teachers.<name>.backend vllm) scores each regenerated
turn and the trunk prefill-only instead (prompt_logprobs: its top-k and the
student token's log-prob at every position), and the student trains on topk_kl
against those sparse targets. It runs quantized next to the student (e.g. a 27B
in fp8), at a price: vLLM recomputes the whole prefill of a request that asks
for prompt log-probs (no prefix cache), so every regenerated turn costs a full
prefill of its context, and the response carries top-k entries for every
position of it.
"""

import hashlib
import json
import logging
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch

from palingenesis import runstats
from palingenesis.accelerator import device_scope
from palingenesis.opd import losses
from palingenesis.opd.fused_rkl import fused_full_rkl
from palingenesis.opd.orchestrator import Pipeline
from palingenesis.opd.packing import Packing, packed_hidden, packed_states
from palingenesis.opd.teachers import HFTeacher, TeacherScores, VLLMTeacher
from palingenesis.opd.traces import (
    FailedTurns,
    OnsetScan,
    TeacherCutoff,
    TracePlan,
    TracePlanner,
    TraceSample,
    apply_cutoff,
    branch_inputs,
    completion_rows,
    load_prompt_rows_as_traces,
    load_trace_rows,
    select,
    topic_teacher,
)
from palingenesis.opd.trainer import OPDTrainer
from palingenesis.rollouts import pick
from palingenesis.seco_tree import Branch, tree_forward_backward, tree_hidden_states

logger = logging.getLogger(__name__)

PLAN_ATTEMPTS = 20  # traces drawn before giving up on one that has a usable turn


@dataclass
class TraceRequest:
    source: str
    teacher: str
    plan: TracePlan
    max_new_tokens: int
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class TraceBatch:
    samples: list[TraceSample]
    version: int
    stats: dict[str, float]


class TraceSources:
    """The agent-trace sources, mixed by weight, each with a held-out split."""

    def __init__(self, config, rng: random.Random, think_tags: dict[str, tuple[str, str]] | None = None):
        self.config, self.rng = config, rng
        self.names, self.weights, self.train, self.dev = [], [], {}, {}
        for name, source in config.sources.items():
            tags = tuple(source.think_tags) if source.think_tags else (think_tags or {}).get(name)
            if source.format == "messages":  # plain prompts: one-turn traces

                def load(path, source=source):
                    return load_prompt_rows_as_traces(
                        path, source.messages_field, source.tools_field, source.chat_template_kwargs
                    )

            else:

                def load(path, source=source, tags=tags):
                    return load_trace_rows(path, source.messages_field, source.tools_field, tags)

            rows = load(source.path)
            if source.dev_path:
                train, dev = rows, load(source.dev_path)
            else:

                def key(row):
                    return hashlib.sha1(
                        json.dumps(row["messages"], sort_keys=True, ensure_ascii=False, default=str).encode()
                    ).hexdigest()

                ranked = sorted(rows, key=key)
                dev, train = ranked[: source.dev_size], ranked[source.dev_size :]
            if not train:
                raise ValueError(
                    f"sources.{name}: no training traces left after holding out dev_size={source.dev_size}"
                )
            self.names.append(name)
            self.weights.append(source.weight)
            self.train[name], self.dev[name] = train, dev
            logger.info("Agent traces %s: %d train / %d dev", name, len(train), len(dev))

    def sample(self) -> tuple[str, dict]:
        name = self.rng.choices(self.names, weights=self.weights, k=1)[0]
        return name, self.rng.choice(self.train[name])


class TracePipeline(Pipeline):
    """Rollouts of every regenerated turn, then each trace scored by its teacher (see module doc)."""

    def __init__(
        self,
        *args,
        chunk_size: int,
        branch_tokens: int,
        min_gap: int,
        prefix_caching: bool,
        regenerate: bool = True,
        cutoffs: dict[str, TeacherCutoff] | None = None,
        packing: Packing | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.packing = packing  # train.packing tree: hf teachers read their traces as packed prefix tries
        self.regenerate = regenerate  # False: recorded turns only (no rollouts)
        self.cutoffs = {k: v for k, v in (cutoffs or {}).items() if v is not None and v.active}  # per source
        self.chunk_size = chunk_size
        self.branch_tokens = branch_tokens
        self.min_gap = min_gap
        self.prefix_caching = prefix_caching

    def run(self, requests: list[TraceRequest], temperature: float, regenerate: bool | None = None) -> TraceBatch:
        """`regenerate` overrides the pipeline's setting for this call (evaluation always
        regenerates; the background producer uses the setting)."""
        if not (self.regenerate if regenerate is None else regenerate):
            return self._recorded_only(requests)
        with self._exclusive():
            sync = self.weights.sync(self.engine)
            t0 = time.perf_counter()
            self.engine.wake()
            t1 = time.perf_counter()
            if self.prefix_caching:  # prefill each trunk once: every turn of the trace then reuses it
                self.engine.generate([r.plan.trunk for r in requests], [1] * len(requests), 0.0)
            t2 = time.perf_counter()
            prompts = [b.context for r in requests for b in r.plan.branches]
            budgets = [r.max_new_tokens for r in requests for _ in r.plan.branches]
            rollouts = self.engine.generate(prompts, budgets, temperature)
            t3 = time.perf_counter()
            self.engine.sleep()
            samples, pos, finish = [], 0, []
            for r in requests:
                route = self.routes[r.teacher]
                keep, completions, behaviour, ends = [], [], [], []
                for i in range(len(r.plan.branches)):
                    rollout = rollouts[pos + i]
                    completion = route.aligner.clean(rollout.completion_ids)
                    finish.append(rollout.finish_reason)
                    if completion:
                        keep.append(i)
                        completions.append(completion)
                        behaviour.append(rollout.logprobs[: len(completion)])
                        ends.append(rollout.finish_reason)
                pos += len(r.plan.branches)
                if keep:
                    samples.append(
                        TraceSample(
                            select(r.plan, keep), completions, behaviour, ends, r.teacher, {**r.meta, "_src": r.source}
                        )
                    )
            t4 = time.perf_counter()
            packed = self._packed_hidden(samples)
            for sample in samples:
                self._score(sample, packed.get(id(sample)))
            t5 = time.perf_counter()
        cut = self._cut_stats(samples)
        samples = [s for s in samples if s.completions or s.plan.kd_spans]
        tokens = sum(len(c) for s in samples for c in s.completions)
        error_tokens = sum(len(c) for s in samples for b, c in zip(s.plan.branches, s.completions) if b.error)
        stats = {
            "time/sync": sync,
            "time/wake_sleep": (t1 - t0) + (t4 - t3),
            "time/prefill": t2 - t1,
            "time/rollout": t3 - t2,
            "time/teacher": t5 - t4,
            "rollout_tokens": tokens,
            "rollout_tok_s": tokens / max(t3 - t2, 1e-9),
            "stop_rate": sum(f == "stop" for f in finish) / max(1, len(finish)),
            "trunk_tokens": sum(len(s.plan.trunk) for s in samples) / max(1, len(samples)),
            "branches": sum(len(s.completions) for s in samples),
            "onset_branches": sum(b.onset for s in samples for b in s.plan.branches),
            **cut,
        }
        if any(b.error for s in samples for b in s.plan.branches):  # failed turns detected (FailedTurns)
            stats["error_branches"] = sum(b.error for s in samples for b in s.plan.branches)
            stats["error_token_share"] = error_tokens / max(tokens, 1)
        version = min((rollouts[i].policy_version for i in range(len(rollouts))), default=self.engine.version)
        return TraceBatch(samples, version, stats)

    def _recorded_only(self, requests: list[TraceRequest]) -> TraceBatch:
        """No rollouts: each trace is scored by its teacher on its recorded turns alone."""
        with self._exclusive():
            start = time.perf_counter()
            samples = [
                TraceSample(replace(r.plan, branches=[]), [], [], [], r.teacher, {**r.meta, "_src": r.source})
                for r in requests
                if r.plan.kd_spans
            ]
            packed = self._packed_hidden(samples)
            for sample in samples:
                self._score(sample, packed.get(id(sample)))
            cut = self._cut_stats(samples)
            samples = [s for s in samples if s.plan.kd_spans]
            stats = {
                "time/teacher": time.perf_counter() - start,
                "branches": 0,
                "trunk_tokens": sum(len(s.plan.trunk) for s in samples) / max(1, len(samples)),
                **cut,
            }
        return TraceBatch(samples, self.weights.version, stats)

    @staticmethod
    def _cut_stats(samples: list[TraceSample]) -> dict[str, float]:
        """TeacherCutoff's effect on a batch: the share of recorded-turn tokens and of regenerated turns past the
        cutoff, and the teacher's mean log-prob of the recorded turns it scored (per turn, then averaged)."""
        scored = [s.cutoff for s in samples if s.cutoff]
        if not scored:
            return {}
        recorded = sum(c["recorded_tokens"] for c in scored)
        branches = sum(c["branches"] for c in scored)
        turns = sum(c["turns"] for c in scored)
        return {
            "cut_trace_share": sum(c["cut"] for c in scored) / len(scored),
            "cut_token_share": sum(c["cut_tokens"] for c in scored) / max(recorded, 1),
            "cut_branch_share": sum(c["cut_branches"] for c in scored) / max(branches, 1),
            "teacher_turn_logp": sum(c["logp_sum"] for c in scored) / max(turns, 1),
        }

    def _wanted(self, sample: TraceSample):
        """What the teacher's pass over a trace must yield besides the regenerated turns: (the source's cutoff or
        None, the trunk positions of each recorded turn it reads, the positions distilled, those whose log-prob the
        cutoff reads, and all of them, sorted)."""
        plan = sample.plan
        cutoff = self.cutoffs.get(sample.meta.get("_src")) if sample.meta.get("_cutoff") else None
        groups = cutoff.positions(plan.turns) if cutoff and plan.turns else []
        kd_positions = plan.kd_positions()
        scored = sorted(set().union(*groups))  # the positions whose log-prob the cutoff reads
        return cutoff, groups, kd_positions, scored, sorted(set(kd_positions).union(scored))

    @torch.no_grad()
    def _packed_hidden(self, samples: list[TraceSample]) -> dict[int, tuple]:
        """train.packing tree: per sample (by id) of an hf teacher, (its hidden states per regenerated turn, those
        at the trunk positions `_wanted` names), from packed rows: the turns' contexts and the trunk as one prefix
        trie in the teacher's tokens, several traces to a row within the token budget. Empty without packing."""
        out: dict[int, tuple] = {}
        if self.packing is None:
            return out
        for name, route in self.routes.items():
            teacher = route.teacher
            group = [s for s in samples if s.teacher == name]
            if not group or not isinstance(teacher, HFTeacher):
                continue
            bridge = route.aligner.bridge
            sequences, wanted, layout = [], [], []
            for sample in group:
                seqs, rows = trace_sequences(sample.plan, sample.completions, self._wanted(sample)[4])
                layout.append((len(sequences), len(sample.completions), len(seqs) > len(sample.completions)))
                sequences += [bridge.to_teacher(ids) for ids in seqs]
                wanted += rows
            if teacher.offload:
                teacher.model.to(teacher.device)
            try:
                with device_scope(teacher.device):
                    hidden = packed_hidden(
                        teacher.model,
                        teacher.packing_support,
                        self.packing,
                        sequences,
                        wanted,
                        self.score_micro_seqs,
                        teacher.device,
                    )
            finally:
                if teacher.offload:
                    teacher.model.to("cpu")
            for sample, (start, branches, trunk) in zip(group, layout):
                out[id(sample)] = (hidden[start : start + branches], hidden[start + branches] if trunk else None)
        return out

    @torch.no_grad()
    def _score(self, sample: TraceSample, packed: tuple | None = None) -> None:
        """The teacher's view of one trace: at the regenerated turns and (with KD) the recorded turns, hidden
        states (hf) or sparse top-k log-probs (vLLM); with a TeacherCutoff, the turns past it dropped or
        down-weighted first. `packed`: the hf teacher's hidden states when a packed row computed them
        (_packed_hidden)."""
        teacher = self.routes[sample.teacher].teacher
        plan = sample.plan
        cutoff, groups, kd_positions, scored, positions = self._wanted(sample)
        if isinstance(teacher, VLLMTeacher):
            branch_scores, trunk_scores, trunk_lp = self._score_vllm(sample, positions, scored)
        else:
            branch_scores, trunk_scores, trunk_lp = self._score_hf(sample, positions, scored, packed)
        sample.teacher_hidden = branch_scores
        sample.teacher_kd_hidden = trunk_scores if kd_positions else None
        if not groups:
            return
        plan, keep = self._apply_cutoff(sample, cutoff, groups, dict(zip(scored, trunk_lp.tolist())))
        sample.plan = plan
        sample.completions = [sample.completions[i] for i in keep]
        sample.behaviour_lp = [sample.behaviour_lp[i] for i in keep]
        sample.finish = [sample.finish[i] for i in keep]
        sample.teacher_hidden = [branch_scores[i] for i in keep]
        index = {p: i for i, p in enumerate(positions)}
        rows = [index[p] for p in plan.kd_positions()]
        sample.teacher_kd_hidden = _rows(trunk_scores, rows) if rows else None

    @staticmethod
    def _apply_cutoff(sample: TraceSample, cutoff: TeacherCutoff, groups, at: dict[int, float]):
        """Per-turn means of the teacher's log-probs, the cutoff turn, and the plan without what follows it."""
        plan = sample.plan
        means = [sum(at[p] for p in g) / len(g) if g else 0.0 for g in groups]
        i = cutoff.cut_index(means)
        recorded = sum(b - a for _, a, b in plan.turns)
        stats = {
            "cut": 0,
            "cut_tokens": 0,
            "cut_branches": 0,
            "recorded_tokens": recorded,
            "branches": len(plan.branches),
            "turns": len(means),
            "logp_sum": sum(means),
        }
        keep = list(range(len(plan.branches)))
        if i is not None:
            turn = plan.turns[i][0]
            stats["cut"] = 1
            stats["cut_tokens"] = sum(b - a for k, a, b in plan.turns if k > turn)
            stats["cut_branches"] = sum(b.turn > turn for b in plan.branches)
            plan, keep = apply_cutoff(plan, turn, cutoff.weight)
        sample.cutoff = stats
        return plan, keep

    def _score_hf(self, sample: TraceSample, positions: list[int], scored: list[int], packed: tuple | None = None):
        teacher = self.routes[sample.teacher].teacher
        bridge = self.routes[sample.teacher].aligner.bridge
        trunk_ids = bridge.to_teacher(sample.plan.trunk)
        if packed is not None:
            branch_hidden, kd = packed
        else:
            branch_hidden, kd = self._tree_hidden(sample, trunk_ids, positions)
        lp = None
        if scored:  # the teacher's log-prob of the next trunk token at `scored`, a slice of rows at a time
            size = bridge.shared_vocab_size
            index = {p: i for i, p in enumerate(positions)}
            rows_at = torch.tensor([index[p] for p in scored], device=kd.device)
            targets = torch.tensor([trunk_ids[p + 1] for p in scored], device=kd.device)
            step = max(1, 2**27 // teacher.head.weight.shape[0])
            lp = torch.cat(
                [
                    teacher.log_probs(kd[rows_at[a : a + step]], size).gather(1, targets[a : a + step, None]).squeeze(1)
                    for a in range(0, len(scored), step)
                ]
            ).cpu()
        return branch_hidden, kd, lp

    def _tree_hidden(self, sample: TraceSample, trunk_ids: list[int], positions: list[int]):
        """The hf teacher's hidden states of one trace, chunk-wise (seco_tree): per regenerated turn
        [len(completion), H], and at the trunk `positions` [P, H]."""
        teacher = self.routes[sample.teacher].teacher
        device = teacher.device
        if teacher.offload:
            teacher.model.to(device)
        try:
            bridge = self.routes[sample.teacher].aligner.bridge
            trunk = torch.tensor([trunk_ids], device=device)
            inputs = [bridge.to_teacher(ids) for ids in branch_inputs(sample.plan, sample.completions)]
            branches = [
                Branch(b.attach, torch.tensor([ids], device=device)) for b, ids in zip(sample.plan.branches, inputs)
            ]
            with torch.autocast(
                torch.device(device).type, dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"
            ):
                hidden, kd = tree_hidden_states(
                    teacher.model,
                    trunk,
                    branches,
                    trunk_positions=positions,
                    chunk_size=self.chunk_size,
                    branch_tokens=self.branch_tokens,
                    min_gap=self.min_gap,
                )
            rows = completion_rows(sample.plan, sample.completions)
            return [h[0, r] for h, r in zip(hidden, rows)], kd
        finally:
            if teacher.offload:
                teacher.model.to("cpu")

    def _score_vllm(self, sample: TraceSample, positions: list[int], scored: list[int]):
        """Prefill-only scoring: one request per regenerated turn (its context and completion) and, when trunk
        positions are needed, one for the trunk."""
        route = self.routes[sample.teacher]
        bridge = route.aligner.bridge
        sequences, targets = [], []
        for b, c in zip(sample.plan.branches, sample.completions):
            sequences.append(bridge.to_teacher(b.context + c))
            targets.append(list(range(len(b.context), len(b.context) + len(c))))
        if positions:
            sequences.append(bridge.to_teacher(sample.plan.trunk))
            targets.append([p + 1 for p in positions])
        scores = route.teacher.score_targets(sequences, targets, route.top_k) if sequences else []
        trunk = scores[-1] if positions else None
        lp = None
        if scored:
            index = {p: i for i, p in enumerate(positions)}
            lp = trunk.token_lp[torch.tensor([index[p] for p in scored], dtype=torch.long)]
        return scores[: len(sample.plan.branches)], trunk, lp


def trace_sequences(plan: TracePlan, completions: list[list[int]], trunk_positions: list[int]):
    """A trace as the sequences a packed row shares (student ids): each regenerated turn's whole input (the trunk up
    to where it attaches, its prefix, its completion but the last token) and, when `trunk_positions` are read, the
    trunk up to the last of them (the last sequence then). Returns (sequences, per sequence the positions whose
    hidden states are read: a turn's completion rows, the trunk positions)."""
    sequences, rows = [], []
    for b, c in zip(plan.branches, completions):
        sequences.append(plan.trunk[: b.attach] + b.prefix + c[:-1])
        first = b.attach + len(b.prefix) - 1
        rows.append(np.arange(first, first + len(c), dtype=np.int64))
    if trunk_positions:
        sequences.append(plan.trunk[: max(trunk_positions) + 1])
        rows.append(np.asarray(trunk_positions, dtype=np.int64))
    return sequences, rows


def _rows(scores, rows: list[int]):
    """Rows of a teacher's per-position output: hidden states [N, H] or sparse TeacherScores."""
    if isinstance(scores, TeacherScores):
        index = torch.tensor(rows, dtype=torch.long)
        return TeacherScores(scores.token_lp[index], scores.topk_ids[index], scores.topk_lp[index])
    return scores[torch.tensor(rows, dtype=torch.long, device=scores.device)]


def _onset_scan(source, kd: bool) -> OnsetScan | None:
    scan = OnsetScan(
        source.onset_branches,
        source.onset_kd_tokens if kd else -1,
        source.onset_ngram,
        source.onset_window,
        source.onset_threshold,
        source.onset_common,
    )
    return scan if scan.active else None


def _failed_turns(source) -> FailedTurns | None:
    rules = FailedTurns(
        tuple(source.error_patterns),
        tuple(source.error_roles),
        source.error_field,
        source.error_invalid_calls,
        source.error_weight,
        source.first_error_weight,
        source.success_field,
        source.error_branches,
    )
    return rules if rules.active else None


def _cutoff(source) -> TeacherCutoff | None:
    cutoff = TeacherCutoff(source.cutoff_logp, source.cutoff_window, source.cutoff_tokens, source.cutoff_weight)
    return cutoff if cutoff.active else None


class TraceTrainer(OPDTrainer):
    """OPDTrainer on agent traces: same models, rollout engines, schedule, checkpoints."""

    def _make_pipeline(self, engine, overlap: bool):
        return TracePipeline(
            self.tok,
            engine,
            self.routes,
            self.weights,
            self.config.model.chat_template_kwargs,
            self.config.train.score_micro_seqs,
            torch.cuda.Stream() if overlap else None,
            chunk_size=self.config.train.tree_chunk_size,
            branch_tokens=self.config.train.tree_branch_tokens,
            min_gap=self.config.train.tree_min_gap,
            regenerate=self.config.loss.trace_branch_weight > 0,
            prefix_caching=self.config.rollout.prefix_caching and self.config.rollout.backend != "hf",
            cutoffs={name: _cutoff(source) for name, source in self.config.sources.items()},
            packing=self._packing(),
        )

    def _packing(self) -> Packing | None:
        """train.packing tree on traces: rows of train.packing_tokens packed tokens (0: one trunk chunk and one
        forward of regenerated turns, tree_chunk_size + tree_branch_tokens)."""
        train = self.config.train
        if train.packing == "padded":
            return None
        tokens = train.packing_tokens or train.tree_chunk_size + train.tree_branch_tokens
        return Packing(train.packing, tokens, train.packing_gather_tokens)

    def _dump_items(self, batch: TraceBatch, step: int) -> list[dict]:
        """The regenerated turns of logging.dump_groups traces (one group per trace), as plain values.
        The context (the trace up to the turn) is counted, not written."""
        items = []
        for group, sample in enumerate(pick(batch.samples, self.config.logging.dump_groups, step)):
            for i, (branch, completion) in enumerate(zip(sample.plan.branches, sample.completions)):
                fields = {"group": group, "source": sample.meta.get("_src"), "teacher": sample.teacher}
                scores = sample.teacher_hidden[i] if sample.teacher_hidden else None
                logprobs = sample.behaviour_lp[i]
                if (
                    isinstance(scores, TeacherScores)
                    and scores.token_lp is not None
                    and len(scores.token_lp) == len(logprobs)
                ):
                    teacher = float(scores.token_lp.mean())
                    fields["teacher_logprob_mean"] = teacher
                    fields["k1_mean"] = sum(logprobs) / max(len(logprobs), 1) - teacher
                meta = {"turn": branch.turn, "onset": branch.onset, "error": branch.error, "weight": branch.weight}
                items.append(
                    {
                        "ids": list(completion),
                        "logprobs": list(logprobs),
                        "finish": sample.finish[i],
                        "prompt_tokens": len(branch.context),
                        "fields": fields,
                        "meta": meta,
                    }
                )
        return items

    def _make_source(self):
        config = self.config
        self.planners = {
            name: TracePlanner(
                self.tok,
                {**config.model.chat_template_kwargs, **source.chat_template_kwargs},
                self.stop_ids,
                source.max_context,
                # recorded turns only: every turn that fits, so the trunk holds as many as can be
                source.branches_per_trace if config.loss.trace_branch_weight > 0 else 0,
                recorded_kd=config.loss.trace_kd_weight > 0,
                onsets=_onset_scan(source, kd=config.loss.trace_kd_weight > 0),
                failures=_failed_turns(source),
                cutoff=_cutoff(source),
            )
            for name, source in config.sources.items()
        }
        # Evaluation regenerates turns in every configuration (the one metric all compare on)
        self.eval_planners = {
            name: TracePlanner(
                self.tok,
                {**config.model.chat_template_kwargs, **source.chat_template_kwargs},
                self.stop_ids,
                source.max_context,
                source.branches_per_trace,
                recorded_kd=False,
                onsets=_onset_scan(source, kd=False),  # dev reports the KL at the onsets apart (dev_kl_onset)
                failures=_failed_turns(source),  # and at failed turns (dev_kl_error); dev has no cutoff
            )
            for name, source in config.sources.items()
        }
        return TraceSources(config, self.rng, {name: p.think_tags for name, p in self.planners.items()})

    def _request(self, name: str, row: dict, rng: random.Random, planners=None) -> TraceRequest | None:
        source = self.config.sources[name]
        plan = (planners or self.planners)[name].plan(row["messages"], row.get("tools"), rng, row)
        if plan is None or (planners is None and self.config.loss.trace_branch_weight == 0 and not plan.kd_spans):
            return None  # recorded turns only, and this trace has none the trunk could hold
        group = self.config.rollout.group_size
        if group > 1:
            plan = replace(plan, branches=[b for b in plan.branches for _ in range(group)])
        teacher = topic_teacher(
            row, source.topic_field, source.topic_teachers, source.teacher or next(iter(self.routes))
        )
        topic = row.get(source.topic_field) if source.topic_field else None
        # training only: evaluation scores every held-out turn the same way in every configuration
        meta = {"_topic": topic, "_cutoff": planners is None}
        return TraceRequest(name, teacher, plan, source.max_new_tokens, meta)

    def _draw(self) -> list[TraceRequest]:
        requests = []
        for _ in range(self.config.rollout.batch_prompts):
            for _ in range(PLAN_ATTEMPTS):
                name, row = self.source.sample()
                request = self._request(name, row, self.rng)
                if request is not None:
                    requests.append(request)
                    break
            else:
                raise RuntimeError(f"{PLAN_ATTEMPTS} traces in a row had no turn whose context fits max_context")
        return requests

    # -------------------------------------------------------------------- loss

    def _scores(self, batch: TraceBatch, train: bool) -> dict[str, float]:
        loss_cfg = self.config.loss
        # token counts weighted by FailedTurns / TeacherCutoff (all 1 by default): the loss is a weighted mean
        if loss_cfg.length_norm:
            branch_denom = sum(
                b.weight for s in batch.samples for b, c in zip(s.plan.branches, s.completions) if len(c) > 0
            )
        else:
            branch_denom = sum(len(c) * b.weight for s in batch.samples for b, c in zip(s.plan.branches, s.completions))
        kd_on = loss_cfg.trace_kd_weight > 0
        kd_tokens = sum(sum(s.plan.kd_weights()) for s in batch.samples) if kd_on else 0
        stats: dict[str, float] = defaultdict(float)
        branch_weight = loss_cfg.trace_branch_weight
        if self._packing() is not None:
            return self._scores_packed(
                batch.samples,
                train,
                branch_weight / branch_denom if branch_denom > 0 else 0.0,
                loss_cfg.trace_kd_weight / kd_tokens if kd_tokens > 0 else 0.0,
            )
        num_samples = max(1, len(batch.samples))
        for sample in batch.samples:
            for k, v in self._score_trace(
                sample,
                train,
                branch_weight / branch_denom if branch_denom > 0 else 0.0,
                loss_cfg.trace_kd_weight / kd_tokens if kd_tokens > 0 else 0.0,
                num_samples=num_samples,
            ).items():
                stats[k] += v
        return stats

    def _kl(self, name: str, hidden, teacher_hidden, targets, weights) -> tuple[torch.Tensor, dict]:
        route = self.routes[name]
        size = route.aligner.bridge.shared_vocab_size
        if isinstance(teacher_hidden, TeacherScores):  # a vLLM teacher's top-k: topk_kl on its support
            device = hidden.device
            topk_ids, topk_lp = teacher_hidden.topk_ids.to(device), teacher_hidden.topk_lp.to(device)
            token_lp = teacher_hidden.token_lp.to(device)
            realized_in_topk = (topk_ids == targets[:, None]).any(1, keepdim=True)
            support = torch.cat([topk_ids, targets[:, None]], 1)
            valid = torch.cat([topk_lp.isfinite(), ~realized_in_topk], 1) & (support < size)
            return losses.topk_kl(
                hidden,
                self.head,
                targets,
                weights,
                losses.SharedVocab(size, route.aligner.bridge.swap),
                support.clamp(max=size - 1),
                torch.cat([topk_lp, token_lp[:, None]], 1),
                valid,
                token_lp,
                beta=self.config.loss.beta,
            )
        if name in self.fused:
            return fused_full_rkl(hidden, self.head, teacher_hidden, route.teacher.head, targets, weights, size)
        vocab = losses.SharedVocab(size, route.aligner.bridge.swap)
        return losses.full_rkl(
            hidden, self.head, targets, weights, vocab, lambda a, b: route.teacher.log_probs(teacher_hidden[a:b], size)
        )

    def _trace_terms(self, sample: TraceSample, branch_weight: float, kd_weight: float):
        """One trace's loss terms: (stats they add to, turn_loss(i, h): regenerated turn i from the hidden states
        [len(completion), H] predicting its tokens, recorded_loss(positions, h): the recorded turns at trunk
        `positions` from their hidden states, the trunk positions distilled)."""
        name, device = sample.teacher, self.device
        bridge = self.routes[name].aligner.bridge
        plan = sample.plan
        targets = [torch.tensor(bridge.to_teacher(c), device=device) for c in sample.completions]
        teacher_hidden = [h if isinstance(h, TeacherScores) else h.to(device) for h in sample.teacher_hidden]
        kd_positions = plan.kd_positions() if kd_weight > 0 else []
        kd_hidden = sample.teacher_kd_hidden if kd_positions else None
        if kd_hidden is not None and not isinstance(kd_hidden, TeacherScores):
            kd_hidden = kd_hidden.to(device)
        kd_index = {p: i for i, p in enumerate(kd_positions)}
        kd_scale = dict(zip(kd_positions, plan.kd_weights())) if kd_positions and plan.turn_weights else None
        trunk_targets = torch.tensor(bridge.to_teacher(plan.trunk), device=device)
        stats: dict[str, float] = defaultdict(float)

        def turn_loss(i: int, h):
            per_tok = branch_weight * plan.branches[i].weight
            if self.config.loss.length_norm and h.shape[0] > 0:
                per_tok = per_tok / h.shape[0]
            weights = torch.full((h.shape[0],), per_tok, device=device)
            if self.config.loss.token_weighting != "none":
                beh = (
                    torch.tensor(sample.behaviour_lp[i], device=device, dtype=torch.float32)
                    if sample.behaviour_lp and i < len(sample.behaviour_lp) and len(sample.behaviour_lp[i]) == h.shape[0]
                    else None
                )
                weights = self._token_weights(weights, h, beh)
            value, s = self._kl(name, h, teacher_hidden[i], targets[i], weights)
            stats[f"kl/{name}"] += s["kl"]
            stats[f"k1/{name}"] += s["k1"]
            stats[f"residual/{name}"] += s.get("residual", 0.0)
            stats[f"tokens/{name}"] += h.shape[0]
            stats[f"loss/{name}"] += float(value.detach())
            if plan.branches[i].onset:
                stats[f"onset_kl/{name}"] += s["kl"]
                stats[f"onset_tokens/{name}"] += h.shape[0]
            if plan.branches[i].error:
                stats[f"error_kl/{name}"] += s["kl"]
                stats[f"error_tokens/{name}"] += h.shape[0]
            return value

        def recorded_loss(positions: list[int], h):
            """KL at trunk `positions` (each predicting the next trunk token) from their hidden states h."""
            index = torch.tensor(positions, device=device)
            if kd_scale is None:
                weights = torch.full((len(positions),), kd_weight, device=device)
            else:
                weights = torch.tensor([kd_weight * kd_scale[p] for p in positions], device=device)
            if self.config.loss.token_weighting == "entropy":
                weights = self._token_weights(weights, h, None)
            value, s = self._kl(
                name, h, _rows(kd_hidden, [kd_index[p] for p in positions]), trunk_targets[index + 1], weights
            )
            stats[f"kd_kl/{name}"] += s["kl"]
            stats[f"kd_tokens/{name}"] += len(positions)
            stats[f"loss/{name}"] += float(value.detach())
            return value

        return stats, turn_loss, recorded_loss, kd_positions

    def _scores_packed(self, samples: list[TraceSample], train: bool, branch_weight: float, kd_weight: float):
        """train.packing tree: the batch's traces as packed rows (each trace a prefix trie: its trunk once under
        every regenerated turn and onset branch; several traces to a row within the token budget), one forward and
        one backward per row. The same terms as _score_trace, from the same hidden states."""
        device = self.device
        packing = self._packing()
        stats: dict[str, float] = defaultdict(float)
        sequences, wanted, terms = [], [], []  # per sequence: its loss from the hidden states at `wanted`
        for sample in samples:
            trace_stats, turn_loss, recorded_loss, kd_positions = self._trace_terms(sample, branch_weight, kd_weight)
            seqs, rows = trace_sequences(sample.plan, sample.completions, kd_positions)
            for i in range(len(sample.completions)):
                terms.append((trace_stats, lambda h, i=i, fn=turn_loss: fn(i, h)))
            if kd_positions:
                terms.append((trace_stats, lambda h, fn=recorded_loss, at=kd_positions: fn(at, h)))
            sequences += seqs
            wanted += rows
        parts = packing.micro_batches(sequences, [len(w) for w in wanted], self.config.train.score_micro_seqs)
        balancer = getattr(self, "router_balancer", None) if train else None
        for part in parts:
            row = packing.row([sequences[i] for i in part])
            if balancer is not None:
                shared = None if row.flat else torch.from_numpy(row.multiplicity())[None]
                balancer.begin(torch.ones(1, row.num_tokens, dtype=torch.long), len(parts), token_weight=shared)
            with (
                torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")),
                torch.set_grad_enabled(train),
            ):
                states = packed_states(self.student, self.packing_support, row, device)
                value = None
                for j, i in enumerate(part):
                    index = torch.from_numpy(row.positions(j)[wanted[i]]).to(states.device)
                    term = terms[i][1](states[index])
                    value = term if value is None else value + term
            if train:
                if balancer is not None:
                    balancer.sync()
                value.backward()
            if balancer is not None:
                balancer.end()
        for trace_stats in {id(t[0]): t[0] for t in terms}.values():
            for k, v in trace_stats.items():
                stats[k] += v
        return stats

    def _score_trace(
        self, sample: TraceSample, train: bool, branch_weight: float, kd_weight: float, *, num_samples: int = 1
    ):
        device, plan = self.device, sample.plan
        stats, turn_loss, recorded_loss, kd_positions = self._trace_terms(sample, branch_weight, kd_weight)
        trunk = torch.tensor([plan.trunk], device=device)
        branches = [
            Branch(b.attach, torch.tensor([ids], device=device))
            for b, ids in zip(plan.branches, branch_inputs(plan, sample.completions))
        ]
        rows = completion_rows(plan, sample.completions)

        def branch_loss(i: int, hidden):
            return turn_loss(i, hidden[0, rows[i]])

        def trunk_loss(lo: int, hi: int, hidden):
            here = [p for p in kd_positions if lo <= p < hi]
            if not here:
                return None
            return recorded_loss(here, hidden[0, torch.tensor(here, device=device) - lo])

        chunk = self.config.train.tree_chunk_size
        balancer = getattr(self, "router_balancer", None) if train else None
        with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            if train:
                if balancer is not None:
                    # Collect router logits over trunk + branches so MoE balancing runs in padded mode too.
                    total_toks = trunk.shape[1] + sum(b.input_ids.shape[1] for b in branches)
                    balancer.begin(None, num_samples, tokens=total_toks)
                try:
                    tree_forward_backward(
                        self.student,
                        trunk,
                        branches,
                        branch_loss,
                        trunk_loss_fn=trunk_loss if kd_positions else None,
                        chunk_size=chunk,
                        branch_tokens=self.config.train.tree_branch_tokens,
                        min_gap=self.config.train.tree_min_gap,
                    )
                finally:
                    if balancer is not None:
                        balancer.end()
            else:
                with torch.no_grad():
                    hidden, kd = tree_hidden_states(
                        self.student,
                        trunk,
                        branches,
                        trunk_positions=kd_positions,
                        chunk_size=chunk,
                        branch_tokens=self.config.train.tree_branch_tokens,
                        min_gap=self.config.train.tree_min_gap,
                    )
                    for i, h in enumerate(hidden):
                        branch_loss(i, h)
                    if kd_positions:
                        recorded_loss(kd_positions, kd)
        return stats

    def _summarize(self, stats: dict[str, float], batch: TraceBatch) -> dict[str, float]:
        metrics = dict(batch.stats)
        total = sum(v for k, v in stats.items() if k.startswith("tokens/"))
        metrics["loss"] = sum(v for k, v in stats.items() if k.startswith("loss/"))
        metrics["k1"] = sum(v for k, v in stats.items() if k.startswith("k1/")) / max(total, 1)
        metrics["completion_len"] = total / max(1, batch.stats.get("branches", 1))
        for name in self.routes:
            tokens = stats.get(f"tokens/{name}", 0)
            if tokens:
                metrics[f"kl/{name}"] = stats[f"kl/{name}"] / tokens
                metrics[f"k1/{name}"] = stats[f"k1/{name}"] / tokens
                metrics[f"tokens/{name}"] = tokens
                metrics[f"residual_mass/{name}"] = stats[f"residual/{name}"] / tokens
            if stats.get(f"onset_tokens/{name}"):  # the regenerated turns that start where a recorded one repeated
                metrics[f"kl_onset/{name}"] = stats[f"onset_kl/{name}"] / stats[f"onset_tokens/{name}"]
            if stats.get(f"error_tokens/{name}"):  # the regenerated turns whose recorded tool call failed
                metrics[f"kl_error/{name}"] = stats[f"error_kl/{name}"] / stats[f"error_tokens/{name}"]
            if stats.get(f"kd_tokens/{name}"):
                metrics[f"kd_kl/{name}"] = stats[f"kd_kl/{name}"] / stats[f"kd_tokens/{name}"]
                metrics[f"kd_tokens/{name}"] = stats[f"kd_tokens/{name}"]
        return metrics

    # -------------------------------------------------------------------- eval

    def evaluate(self) -> dict[str, float]:
        """Held-out traces of every source: the student regenerates their turns (the rollout
        temperature, fixed plans), each scored against its teacher. dev_kl is the sampled
        estimate, dev_kl_full the exact per-token KL; per topic too when routed by topic."""
        self.student.eval()
        metrics: dict[str, float] = {}
        try:
            for name in self.config.sources:
                rows = self.source.dev[name][: self.config.train.eval_samples]
                rng = random.Random(self.config.train.seed)
                requests = [
                    r for r in (self._request(name, row, rng, self.eval_planners) for row in rows) if r is not None
                ]
                if not requests:
                    continue
                with self.pipeline.lock:
                    batch = self.pipeline.run(requests, self.config.rollout.temperature, regenerate=True)
                    by_topic: dict[Any, list[TraceSample]] = defaultdict(list)
                    for s in batch.samples:
                        by_topic[s.meta.get("_topic")].append(s)
                    totals = defaultdict(float)
                    units: list[tuple[float, float]] = []  # logging.dev_kl_per_prompt: (k1, tokens) of each episode
                    for topic, samples in by_topic.items():
                        if self.config.logging.dev_kl_per_prompt:
                            stats = defaultdict(float)
                            for s in samples:
                                found = self._scores(TraceBatch([s], batch.version, {}), train=False)
                                for k, v in found.items():
                                    stats[k] += v
                                units.append(
                                    tuple(sum(v for k, v in found.items() if k.startswith(p)) for p in ("k1/", "tokens/"))
                                )
                        else:
                            stats = self._scores(TraceBatch(samples, batch.version, {}), train=False)
                        tokens = sum(v for k, v in stats.items() if k.startswith("tokens/"))
                        kl = sum(v for k, v in stats.items() if k.startswith("kl/"))
                        k1 = sum(v for k, v in stats.items() if k.startswith("k1/"))
                        totals["tokens"] += tokens
                        totals["kl"] += kl
                        totals["k1"] += k1
                        for key in ("onset_kl", "onset_tokens", "error_kl", "error_tokens"):
                            totals[key] += sum(v for k, v in stats.items() if k.startswith(f"{key}/"))
                        if topic is not None and tokens:
                            metrics[f"dev_kl_full/{name}/{topic}"] = kl / tokens
                metrics[f"dev_kl/{name}"] = totals["k1"] / max(totals["tokens"], 1)
                if (error := runstats.mean_error(units)[1]) is not None:
                    metrics[f"dev_kl_se/{name}"] = error
                metrics[f"dev_kl_full/{name}"] = totals["kl"] / max(totals["tokens"], 1)
                metrics[f"dev_len/{name}"] = totals["tokens"] / max(1, batch.stats["branches"])
                metrics[f"dev_stop_rate/{name}"] = batch.stats["stop_rate"]
                if totals["onset_tokens"]:
                    metrics[f"dev_kl_onset/{name}"] = totals["onset_kl"] / totals["onset_tokens"]
                if totals["error_tokens"]:
                    metrics[f"dev_kl_error/{name}"] = totals["error_kl"] / totals["error_tokens"]
        finally:
            self.student.train()
        return metrics
