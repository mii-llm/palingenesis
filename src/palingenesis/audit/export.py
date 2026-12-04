"""What every tracker export of an audit sends, worked out once: the cases with their trajectories read back and
bounded, their table rows and metadata, the per-step series, the hypotheses and trends tables.

`palingenesis.audit.wandb_export` and `palingenesis.audit.trackio_export` only translate this into their service's
objects (an HTML cell, a Trace), so the two show the same cases, the same columns and the same numbers. Nothing here
imports a tracker.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from palingenesis.audit.core import Row, load
from palingenesis.audit.render import abridge
from palingenesis.audit.selectors import Case
from palingenesis.audit.view import Trajectory

# Characters of turns kept per trajectory (after each text is clipped to render.LIMITS): a tracker stores what it is
# sent, and a session of hundreds of turns would otherwise put megabytes in one table cell or one trace. The packet
# (`--out`) is not bounded this way.
TRAJECTORY_BUDGET = 200_000

CASE_COLUMNS = [
    "kind", "title", "why", "also", "trajectories", "step", "checkpoint", "task", "reward", "finish", "tokens",
    "flags", "evidence", "reward_after", "finish_after",
]  # fmt: skip
HYPOTHESIS_COLUMNS = ["rule", "area", "symptom", "statement", "checks", "evidence"]
TREND_COLUMNS = ["kind", "metric", "early", "late", "direction", "p", "flagged"]


@dataclass
class Side:
    """One trajectory of a case: the only one, or the `before` / `after` of a pair."""

    label: str  # "" | "before" | "after"
    id: str
    trajectory: Trajectory | None  # None: not in the sources any more (they changed since the audit)
    row: Row | None


@dataclass
class ExportedCase:
    index: int  # its position in the audit's cases: the packet numbers its files the same way
    case: Case
    sides: list[Side]


def selected_trajectories(result) -> dict[str, Trajectory]:
    """The trajectories the cases show, read again from the sources (the audit itself keeps only a Row of each)."""
    wanted = {ident for case in result.cases for ident in case.ids}
    return load(result.sources, wanted, result.options) if wanted else {}


def exported_cases(
    result, trajectories: dict[str, Trajectory] | None = None, budget: int = TRAJECTORY_BUDGET
) -> list[ExportedCase]:
    """The cases with their trajectories, each within `budget` characters of turns (the turns a flag's evidence
    points to are kept first). `trajectories` saves the second pass when the caller has already made it."""
    if trajectories is None:
        trajectories = selected_trajectories(result)
    rows = result.by_id()
    out = []
    for index, case in enumerate(result.cases):
        pair = len(case.ids) == 2
        sides = []
        for position, ident in enumerate(case.ids):
            row, t = rows.get(ident), trajectories.get(ident)
            if t is not None:
                t = abridge(t, budget, keep=_evidence_turns(row))
            sides.append(Side(("before", "after")[position] if pair else "", ident, t, row))
        out.append(ExportedCase(index, case, sides))
    return out


def _evidence_turns(row: Row | None) -> set[int]:
    if row is None:
        return set()
    return {item["turn"] for items in row.evidence.values() for item in items if isinstance(item.get("turn"), int)}


def evidence_text(row: Row | None) -> str:
    """A row's flags with where and why, one per line: `no_new_info (0.8): turn 3 call 0, the same result again`."""
    if row is None:
        return ""
    lines = []
    for name in row.flags:
        value = row.values.get(name)
        line = name + (f" ({value:.4g})" if isinstance(value, int | float) else "")
        details = []
        for item in row.evidence.get(name) or []:
            where = "" if item.get("turn") is None else f"turn {item['turn']}"
            if where and item.get("call") is not None:
                where += f" call {item['call']}"
            detail = ", ".join(part for part in (where, item.get("note") or "") if part)
            if detail:
                details.append(detail)
        lines.append(line + (": " + "; ".join(details) if details else ""))
    return "\n".join(lines)


def _labelled(sides: list[Side], text) -> str:
    """One text per side, the sides of a pair named."""
    parts = [(side.label, text(side)) for side in sides]
    if len(parts) == 1:
        return parts[0][1]
    return "\n".join(f"{label}: {value}" for label, value in parts if value)


def case_row(exported: ExportedCase) -> list[Any]:
    """The case as a table row (CASE_COLUMNS). step, task, reward, finish and tokens are the first trajectory's (a
    pair's `before`); a pair's later outcome is in reward_after and finish_after, and its flags name their side."""
    case, first = exported.case, exported.sides[0].row
    after = exported.sides[1].row if len(exported.sides) == 2 else None
    return [
        case.kind,
        case.title,
        case.why,
        ", ".join(case.also),
        " -> ".join(case.ids),
        None if first is None else first.step,
        " -> ".join(str(side.row.checkpoint) for side in exported.sides if side.row and side.row.checkpoint),
        None if first is None else first.task,
        None if first is None else first.reward,
        None if first is None else first.finish,
        None if first is None else first.tokens,
        _labelled(exported.sides, lambda side: ", ".join(side.row.flags) if side.row else ""),
        _labelled(exported.sides, lambda side: evidence_text(side.row).replace("\n", " | ")),
        None if after is None else after.reward,
        None if after is None else after.finish,
    ]


def hypothesis_rows(result) -> list[list[Any]]:
    return [
        [h.rule, h.area, h.symptom, h.statement, " | ".join(h.checks), ", ".join(h.evidence)] for h in result.hypotheses
    ]


def trend_rows(result) -> list[list[Any]]:
    return [[t.kind, t.metric, t.early, t.late, t.direction, t.p, t.flagged] for t in result.trends]


def series_points(result) -> Iterator[tuple[int, dict[str, float]]]:
    """The per-step series as (training step, {audit/<source kind>/<metric>: number}), one item per kind and step."""
    for kind, points in result.series.items():
        for point in points:
            values = {
                f"audit/{kind}/{key}": value
                for key, value in point.to_dict().items()
                if key != "step" and isinstance(value, int | float)
            }
            yield point.step, values


def json_safe(value: Any) -> Any:
    """The value as plain JSON types (a group is a tuple, a recorded field may be anything)."""
    return json.loads(json.dumps(value, default=str, ensure_ascii=False))


def trace_metadata(exported: ExportedCase, side: Side) -> dict[str, Any]:
    """What a trace viewer shows next to one trajectory's messages: why the audit picked it, what it was for, how it
    ended, and its flags with their evidence. Keys without a value are left out."""
    case, t, row = exported.case, side.trajectory, side.row
    meta = t.meta if t is not None and isinstance(t.meta, dict) else {}
    info = meta.get("info") if isinstance(meta.get("info"), dict) else {}
    whole = meta.get("whole") if isinstance(meta.get("whole"), dict) else {}
    other = next((s.id for s in exported.sides if s is not side), None)
    fields: dict[str, Any] = {
        "case": exported.index,
        "reason": case.kind,
        "title": case.title,
        "why": case.why,
        "also": list(case.also),
        "side": side.label,
        "pair": other,
        "trajectory": side.id,
        "source": None if row is None else row.source,
        "source_kind": None if row is None else row.kind,
        "trial_dir": meta.get("trial_dir"),
    }
    if t is not None:
        fields.update(
            step=t.step,
            checkpoint=t.checkpoint,
            task=t.task,
            family=t.family,
            group=t.group,
            reward=t.reward,
            scored=t.scored,
            reward_components=meta.get("rewards") if isinstance(meta.get("rewards"), dict) else None,
            advantage=t.advantage,
            kept=t.kept,
            finish=t.finish,
            output_tokens=t.output_tokens,
            turns=whole.get("turns", len(t.turns)),
            tool_calls=whole.get("tool_calls", t.tool_calls),
            abridged=True if whole else None,
            has_content=t.has_content,
            failure=meta.get("failure") or info.get("error"),
            agent=info.get("agent"),
            harness_profile=info.get("harness_profile"),
            cost_usd=info.get("cost_usd"),
            # a trace viewer's own status: only an episode the environment or the agent broke is an error
            status="error" if t.finish == "error" else None,
        )
    if row is not None:
        fields.update(
            flags=list(row.flags),
            evidence={name: row.evidence.get(name) or [] for name in row.flags},
            flag_values={name: row.values.get(name) for name in row.flags},
        )
    # 0 and False are values (a reward of 0, step 0, scored false): only what is missing or empty goes
    present = {k: v for k, v in fields.items() if v is not None and not (isinstance(v, str | list | dict) and not v)}
    return json_safe(present)
