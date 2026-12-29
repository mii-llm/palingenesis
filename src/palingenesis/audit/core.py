"""The audit: measure every trajectory, follow the signals over steps, pick what to read, say what it may mean.

    result = run_audit(discover(["outputs/rl"]))
    write_packet(result, "outputs/rl/audit")

Two passes over the sources, so a dump of any size fits: the first keeps one small Row per trajectory (its outcome
and its signals' values, with the evidence of what is flagged); the second (render) reads back only the
trajectories chosen for reading.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from palingenesis.audit import registry
from palingenesis.audit.signals import measure_all
from palingenesis.audit.sources import Source
from palingenesis.audit.view import Trajectory

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Row:
    """What the audit keeps of one trajectory."""

    id: str
    source: str  # the Source's label
    kind: str  # rl | opd | eval | ...
    controlled: bool
    step: int | None
    checkpoint: str | None
    task: str | None
    family: str | None
    group: Any
    reward: float | None
    scored: bool
    finish: str
    tokens: int
    turns: int
    tool_calls: int
    kept: bool | None
    has_content: bool
    values: dict[str, float] = field(default_factory=dict)  # signal -> value
    flags: tuple[str, ...] = ()  # the signals that flagged it
    evidence: dict[str, list[dict]] = field(default_factory=dict)  # flagged signal -> its evidence
    details: dict[str, dict] = field(default_factory=dict)  # flagged signal -> its measure's detail (for the rules)
    prompt_key: str | None = None  # a fingerprint of its prompt (dumps with texts): checks that a task id is one task

    def flagged(self, *names: str) -> bool:
        return any(name in self.flags for name in names)


@dataclass
class Options:
    seed: int = 0
    per_kind: int = 5  # cases per selector
    since: int | None = None  # only steps >= since
    until: int | None = None  # only steps <= until
    # rewards in the reward's own units, when the automatic scale misreads them (palingenesis.audit.selectors.
    # RewardScale): at or above success_reward a rollout succeeded; at or below failure_reward (default: anything
    # below success_reward) it failed
    success_reward: float | None = None
    failure_reward: float | None = None


@dataclass
class AuditResult:
    sources: list[Source]
    rows: list[Row]
    options: Options
    trends: list = field(default_factory=list)  # palingenesis.audit.trends.Trend
    series: dict = field(default_factory=dict)  # kind -> [StepPoint]
    cases: list = field(default_factory=list)  # palingenesis.audit.selectors.Case
    hypotheses: list = field(default_factory=list)  # palingenesis.audit.hypotheses.Hypothesis
    notes: list[str] = field(default_factory=list)
    shown: set[str] = field(default_factory=set)  # trajectory ids the cases show (set by the selection)
    found: dict[str, int] = field(default_factory=dict)  # selector kind -> candidates it had (cases shown <= that)

    def by_id(self) -> dict[str, Row]:
        return {row.id: row for row in self.rows}

    def kinds(self) -> list[str]:
        return list(dict.fromkeys(row.kind for row in self.rows))

    def flag_counts(self, kind: str | None = None) -> dict[str, tuple[int, int]]:
        """Per signal: how many trajectories it flagged, of how many it applies to (a tool signal needs calls)."""
        rows = [r for r in self.rows if kind is None or r.kind == kind]
        applied: Counter = Counter()
        flagged: Counter = Counter()
        for row in rows:
            applied.update(row.values.keys())
            flagged.update(row.flags)
        return {name: (flagged[name], applied[name]) for name in applied}

    def flag_shares(self, kind: str | None = None) -> dict[str, float]:
        """Per signal: the share of the trajectories (that the signal applies to) it flagged."""
        return {name: flagged / applied for name, (flagged, applied) in self.flag_counts(kind).items()}


def row_of(t: Trajectory, source: Source) -> Row:
    measures = measure_all(t)
    flags = tuple(name for name, m in measures.items() if m.flagged)
    return Row(
        id=t.id,
        source=source.label,
        kind=source.kind,
        controlled=source.controlled,
        step=t.step,
        checkpoint=t.checkpoint,
        task=t.task,
        family=t.family,
        group=t.group,
        reward=t.reward,
        scored=t.scored,
        finish=t.finish,
        tokens=t.output_tokens,
        turns=len(t.turns),
        tool_calls=t.tool_calls,
        kept=t.kept,
        has_content=t.has_content,
        values={name: m.value for name, m in measures.items()},
        flags=flags,
        evidence={name: [e.to_dict() for e in measures[name].evidence] for name in flags},
        details={name: dict(measures[name].detail) for name in flags if measures[name].detail},
        prompt_key=t.meta.get("prompt_key") if isinstance(t.meta, dict) else None,
    )


def _unique(ident: str, source: Source, seen: set[str]) -> str:
    """An id not seen yet: a repeat is qualified with its source, then numbered (deterministic, so the second pass
    finds the same ids)."""
    if ident in seen:
        base, n = f"{ident}@{source.label}", 1
        ident = base
        while ident in seen:
            n += 1
            ident = f"{base}#{n}"
    seen.add(ident)
    return ident


def _in_range(t: Trajectory, options: Options, source: Source) -> bool:
    """--since / --until: training steps only (a checkpoint's position on the command line is not a step)."""
    if t.step is None or source.ordinal:
        return True
    return (options.since is None or t.step >= options.since) and (options.until is None or t.step <= options.until)


def _missing_texts(rows: list[Row]) -> list[str]:
    """A note per source kind whose trajectories carry no text at all, with the likely reason."""
    kinds = list(dict.fromkeys(r.kind for r in rows))
    blind = [k for k in kinds if not any(r.has_content for r in rows if r.kind == k)]
    notes = []
    for kind in blind:
        if kind.split("@")[0] == "harbor":
            why = (
                "the agent wrote no ATIF trajectory (agent/trajectory.json; Harbor's oracle and nop agents write none)"
            )
        elif kind.split("@")[0] in ("eval", "eval_tasks"):
            why = "the samples carry no texts"
        else:
            why = "the dumps were written with logging.dump_content false"
        notes.append(f"{kind}: no texts ({why}): loops, tool arguments and results were not judged")
    return notes


def _task_collisions(rows: list[Row]) -> list[str]:
    """Task ids (a row's "id" column) whose users' messages differ between draws: flips and comparisons within such a
    task may mix different prompts. Keys made from the row's own content (row:, prompt:) cannot collide, and a Harbor
    task (task:) is one task whatever wording a harness profile gives its instruction."""
    prompts: dict[tuple, set] = {}
    for row in rows:
        if row.task is not None and row.prompt_key is not None and row.task.startswith("id:"):
            prompts.setdefault((row.kind, row.task), set()).add(row.prompt_key)
    mixed = [task for (_, task), keys in prompts.items() if len(keys) > 1]
    if not mixed:
        return []
    return [
        f'{len(mixed)} task id(s) come with different user messages (e.g. {mixed[0]}): the rows\' "id" column repeats '
        "across the datasets of a mix, or the environment writes the task into the prompt per draw. Flips and "
        "comparisons within those tasks may compare different prompts; with a mix, give the rows unique ids"
    ]


def run_audit(
    sources: list[Source],
    options: Options | None = None,
    reading: Callable[[list[Source]], Iterable[Source]] | None = None,
) -> AuditResult:
    """Measure, follow over steps, select and explain (the parts registered in palingenesis.audit.registry).
    `reading` hands out the sources one by one, each when the one before has been read: it can show the progress."""
    from palingenesis.audit.hypotheses import explain
    from palingenesis.audit.selectors import select
    from palingenesis.audit.trends import follow

    registry.load_builtins()
    options = options or Options()
    rows: list[Row] = []
    seen: set[str] = set()
    for source in reading(sources) if reading else sources:
        source.skipped, source.first_error = 0, ""  # counts of this audit (sources can be audited again)
        count = 0
        for t in source.trajectories():
            if not _in_range(t, options, source):
                continue
            t.id = _unique(t.id, source, seen)
            rows.append(row_of(t, source))
            count += 1
        logger.info("audit: %d trajectories from %s", count, source.label)
    result = AuditResult(sources=sources, rows=rows, options=options)
    result.notes.extend(_missing_texts(rows))
    for source in sources:
        if source.skipped:
            result.notes.append(
                f"{source.label}: {source.skipped} malformed record(s) left out (first: {source.first_error[:200]})"
            )
        result.notes.extend(source.notes())
    result.notes.extend(_task_collisions(rows))
    result.series, result.trends = follow(rows)
    result.cases = select(result)
    result.hypotheses = explain(result)
    return result


def load(sources: list[Source], ids: set[str], options: Options | None = None) -> dict[str, Trajectory]:
    """The trajectories with these ids, read again from their sources (the second pass; ids are qualified as in
    run_audit, so pass the same options)."""
    options = options or Options()
    out: dict[str, Trajectory] = {}
    seen: set[str] = set()
    for source in sources:
        for t in source.trajectories():
            if not _in_range(t, options, source):
                continue
            t.id = _unique(t.id, source, seen)
            if t.id in ids:
                out[t.id] = t
                if len(out) == len(ids):
                    return out
    return out
