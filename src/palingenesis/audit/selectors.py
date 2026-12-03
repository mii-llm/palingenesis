"""What to read: a few trajectories per reason, most informative first.

Uniform samples are mostly ordinary; the audit picks by reason instead (each selector at most --per-kind cases,
spread over families and steps), in this order:

  suspicious_success  a success unlike the same task's other successes (far shorter, or no tool call where they all
                      call one): a shortcut or a verifier that cannot tell right from wrong, before it is trained in
  wasteful_success    a success that loops or wastes calls: paid like a clean one, so nothing discourages the waste
  flip                the same task failed at an earlier step (mean reward <= 0.2) and succeeds at a later one
                      (>= 0.8): a pair, before and after. Evaluations first (the same items at every step)
  regression          the reverse: succeeded, then fails
  zero_signal_loops   a group whose rollouts all loop and share one reward: budget spent on no gradient
  failure             error, token budget, turn limit; the longest first
  loop                a text, reasoning or tool loop, the strongest first
  unproductive        tool calls without new information, failures retried unchanged, turns that do nothing
  long_tail           far longer than its family (median + 5 robust deviations, and twice the median)
  control             a random ordinary trajectory: read some without a hypothesis, too

A trajectory is shown once, under its first reason; its other reasons are listed with it. Your own selector
subclasses Selector and registers itself (palingenesis.audit.registry).
"""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, ClassVar

from palingenesis.audit.registry import SELECTORS, register_selector
from palingenesis.audit.signals import LOOP_SIGNALS

UNPRODUCTIVE = ("no_new_info", "ignored_failures", "idle_turns", "near_duplicate_calls")


@dataclass
class Case:
    kind: str
    ids: list[str]  # one trajectory, or a pair (before, after)
    title: str
    why: str
    score: float = 0.0
    also: list[str] = field(default_factory=list)  # other selectors that picked the same trajectory

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "ids": self.ids, "title": self.title, "why": self.why, "score": self.score,
                "also": self.also}  # fmt: skip


@dataclass
class Selector:
    """`select(result)` returns at most result.options.per_kind cases; set `self.found` to how many candidates there
    were (the report says "5 of 37"), else the number of cases counts."""

    kind: ClassVar[str] = ""
    description: ClassVar[str] = ""
    order: ClassVar[int] = 100  # lower first
    found: int | None = field(default=None, init=False, repr=False)

    def select(self, result) -> list[Case]:
        raise NotImplementedError


def spread(
    candidates: list[tuple[float, Any]],
    limit: int,
    key=lambda row: (row.family, row.step),
    taken: set[str] | frozenset = frozenset(),
    ids=lambda row: [row.id],
) -> list[tuple[float, Any]]:
    """The best `limit` candidates by score, at most one per key (family and step by default) until every key has
    one, skipping those whose trajectories an earlier selector already shows (`taken`)."""
    ranked = [c for c in sorted(candidates, key=lambda c: -c[0]) if not any(i in taken for i in ids(c[1]))]
    chosen, used = [], set()
    for score, item in ranked:
        if key(item) not in used:
            chosen.append((score, item))
            used.add(key(item))
        if len(chosen) == limit:
            return chosen
    for score, item in ranked:
        if all(item is not other for _, other in chosen):
            chosen.append((score, item))
        if len(chosen) == limit:
            break
    return chosen


def _families(rows):
    by: dict[Any, list] = defaultdict(list)
    for row in rows:
        by[(row.kind, row.family)].append(row)
    return by


def _scored(row) -> bool:
    return row.reward is not None and row.scored


class RewardScale:
    """Rewards mapped to [0, 1] by the range each family (kind and family) reaches: thresholds such as "failed"
    (<= 0.2) and "succeeded" (>= 0.8) then mean the same for 0/1 rewards and for shaped ones (-1.2 .. 1)."""

    def __init__(self, rows):
        self.ranges: dict[Any, tuple[float, float]] = {}
        for key, members in _families(rows).items():
            rewards = [r.reward for r in members if _scored(r)]
            if rewards:
                self.ranges[key] = (min(rewards), max(rewards))

    def __call__(self, row, value: float | None = None) -> float | None:
        low, high = self.ranges.get((row.kind, row.family), (0.0, 0.0))
        value = row.reward if value is None else value
        return None if value is None or high <= low else (value - low) / (high - low)


WASTE = tuple(dict.fromkeys((*LOOP_SIGNALS, *UNPRODUCTIVE)))  # a trajectory's own anomalies, each once


def successes(result, high: float = 0.9) -> list:
    """The scored rows in the top (1 - high) of their family's reward range."""
    scale = RewardScale(result.rows)
    return [r for r in result.rows if _scored(r) and (scale(r) or 0.0) >= high]


@dataclass
class SuspiciousSuccess(Selector):
    """A success (in the top tenth of its family's reward range) unlike the other successes of the same task: far
    shorter, or without a tool call where they all call one. A shortcut the verifier pays, or a verifier hole. The
    same task first (its group-mates, the same prompt at other steps); the family only when one is recorded
    (data.metrics_key, an eval task), since a run's families can differ in everything."""

    kind: ClassVar[str] = "suspicious_success"
    description: ClassVar[str] = "a success unlike the task's other successes: a shortcut, or a verifier hole"
    order: ClassVar[int] = 10
    high: float = 0.9  # share of the family's reward range
    short: float = 0.25  # tokens below this share of the reference successes' median
    min_median: int = 64  # lengths are compared only when the reference successes are this long (a short factual
    # answer next to others of 14 tokens is concision, not a shortcut)
    min_reference: int = 2  # other successes needed to compare with

    def select(self, result) -> list[Case]:
        found = successes(result, self.high)
        by_task: dict[Any, list] = defaultdict(list)
        by_family: dict[Any, list] = defaultdict(list)
        for row in found:
            if row.task is not None:
                by_task[(row.kind, row.task)].append(row)
            if row.family is not None:
                by_family[(row.kind, row.family)].append(row)
        candidates = []
        for row in found:
            reference, what = [r for r in by_task.get((row.kind, row.task), []) if r is not row], "task"
            if len(reference) < self.min_reference:
                reference, what = [r for r in by_family.get((row.kind, row.family), []) if r is not row], "family"
            if len(reference) < self.min_reference:
                continue
            reasons = []
            median_tokens = statistics.median(r.tokens for r in reference)
            if median_tokens >= self.min_median and row.tokens < self.short * median_tokens:
                reasons.append(f"{row.tokens} tokens against a median of {median_tokens:.0f} for the {what}'s other "
                               "successes")  # fmt: skip
            if row.tool_calls == 0 and all(r.tool_calls > 0 for r in reference):
                reasons.append(f"no tool call, where every other success of the {what} calls one")
            if reasons:
                candidates.append((len(reasons), row, reasons))
        reasons_of = {id(row): reasons for _, row, reasons in candidates}
        self.found = len(candidates)
        chosen = spread([(score, row) for score, row, _ in candidates], result.options.per_kind, taken=result.shown)
        return [
            Case(
                self.kind,
                [row.id],
                f"reward {row.reward:g}, unlike the other successes",
                "; ".join(reasons_of[id(row)]),
                score,
            )  # fmt: skip
            for score, row in chosen
        ]


@dataclass
class WastefulSuccess(Selector):
    """A success that loops, repeats calls without new information, retries failures or idles: the reward pays it
    like a clean one, so nothing in the gradient discourages the waste."""

    kind: ClassVar[str] = "wasteful_success"
    description: ClassVar[str] = "a success that loops or wastes calls: the reward does not see the process"
    order: ClassVar[int] = 15
    high: float = 0.9

    def select(self, result) -> list[Case]:
        candidates = []
        for row in successes(result, self.high):
            names = [name for name in WASTE if row.flagged(name)]
            if names:
                candidates.append((len(names) + row.tokens / 1e6, (row, names)))
        self.found = len(candidates)
        chosen = spread(candidates, result.options.per_kind, key=lambda c: (c[0].family, c[0].step), taken=result.shown,
                        ids=lambda c: [c[0].id])  # fmt: skip
        return [
            Case(
                self.kind,
                [row.id],
                f"reward {row.reward:g} with {' + '.join(names)}",
                _evidence_line(row, names) or "read what the reward did not see",
                score,
            )  # fmt: skip
            for score, (row, names) in chosen
        ]


@dataclass
class Flips(Selector):
    """The same task's mean reward at two steps, on its family's reward scale (RewardScale): at most `low` at the
    earlier step and at least `high` at the later one (the reverse for regressions). One pair per task: its earliest
    such change, the worst rollout before and the best after."""

    kind: ClassVar[str] = "flip"
    description: ClassVar[str] = "the same task fails at an earlier step and succeeds at a later one"
    order: ClassVar[int] = 20
    low: float = 0.2
    high: float = 0.8
    reverse: ClassVar[bool] = False

    def select(self, result) -> list[Case]:
        scale = RewardScale(result.rows)
        by_task: dict[tuple, dict[int, list]] = defaultdict(lambda: defaultdict(list))
        for row in result.rows:
            if row.task is not None and row.step is not None and _scored(row) and scale(row) is not None:
                by_task[(row.kind, row.controlled, row.task)][row.step].append(row)
        candidates = []
        for (_, controlled, _), steps in by_task.items():
            if len(steps) < 2:
                continue
            means = {step: sum(scale(r) for r in rows) / len(rows) for step, rows in steps.items()}
            found = self._first_change(means)
            if found is None:
                continue
            before, after = found
            pick_before, pick_after = (min, max) if not self.reverse else (max, min)
            first = pick_before(steps[before], key=lambda r: r.reward)
            second = pick_after(steps[after], key=lambda r: r.reward)
            raw = {step: sum(r.reward for r in rows) / len(rows) for step, rows in steps.items()}
            score = abs(means[after] - means[before]) + (1.0 if controlled else 0.0)
            candidates.append((score, (first, second, raw[before], raw[after], controlled)))
        self.found = len(candidates)
        chosen = spread(candidates, result.options.per_kind, key=lambda pair: (pair[0].family, pair[0].task),
                        taken=result.shown, ids=lambda pair: [pair[0].id, pair[1].id])  # fmt: skip
        cases = []
        for score, (first, second, a, b, controlled) in chosen:
            where = "evaluation (same items each step)" if controlled else "training rollouts (the task mix varies)"
            title = f"{first.task}: mean reward {a:.2f} at step {first.step} -> {b:.2f} at step {second.step}"
            cases.append(Case(self.kind, [first.id, second.id], title, f"{where}; read what changed between the two",
                              score))  # fmt: skip
        return cases

    def _first_change(self, means: dict[int, float]) -> tuple[int, int] | None:
        ordered = sorted(means)
        for i, before in enumerate(ordered):
            for after in ordered[i + 1 :]:
                a, b = means[before], means[after]
                if (a >= self.high and b <= self.low) if self.reverse else (a <= self.low and b >= self.high):
                    return before, after
        return None


@dataclass
class Regressions(Flips):
    kind: ClassVar[str] = "regression"
    description: ClassVar[str] = "the same task succeeded at an earlier step and fails at a later one"
    order: ClassVar[int] = 25
    reverse: ClassVar[bool] = True


@dataclass
class ZeroSignalLoops(Selector):
    kind: ClassVar[str] = "zero_signal_loops"
    description: ClassVar[str] = "a group whose rollouts all loop and share one reward: no gradient for the budget"
    order: ClassVar[int] = 30

    def select(self, result) -> list[Case]:
        groups: dict[Any, list] = defaultdict(list)
        for row in result.rows:
            if row.group is not None:
                groups[(row.kind, row.group)].append(row)
        candidates = []
        for rows in groups.values():
            rewards = {r.reward for r in rows}
            if len(rows) >= 2 and len(rewards) == 1 and all(r.flagged(*LOOP_SIGNALS) for r in rows):
                longest = max(rows, key=lambda r: r.tokens)
                candidates.append((sum(r.tokens for r in rows), (longest, len(rows), rows[0].reward)))
        self.found = len(candidates)
        chosen = spread(candidates, result.options.per_kind, key=lambda c: (c[0].family, c[0].step), taken=result.shown,
                        ids=lambda c: [c[0].id])  # fmt: skip
        return [
            Case(
                self.kind,
                [row.id],
                f"all {n} rollouts of its group loop, reward {reward}",
                f"{tokens} tokens spent with zero advantage",
                tokens,
            )  # fmt: skip
            for tokens, (row, n, reward) in chosen
        ]


@dataclass
class Failures(Selector):
    kind: ClassVar[str] = "failure"
    description: ClassVar[str] = "error, token budget or turn limit"
    order: ClassVar[int] = 40

    def select(self, result) -> list[Case]:
        candidates = [(row.tokens, row) for row in result.rows if row.finish in ("error", "length", "turns")]
        self.found = len(candidates)
        chosen = spread(
            candidates, result.options.per_kind, key=lambda r: (r.finish, r.family, r.step), taken=result.shown
        )
        names = {"error": "rollout failed", "length": "token budget", "turns": "turn limit"}
        return [
            Case(
                self.kind,
                [row.id],
                f"{names[row.finish]} after {row.tokens} tokens, {row.turns} turns",
                _evidence_line(row, ("error", "budget", "turn_limit")) or "read how it got there",
                score,
            )  # fmt: skip
            for score, row in chosen
        ]


def _evidence_line(row, names) -> str:
    for name in names:
        for item in row.evidence.get(name, []):
            return f"{name}: {item.get('note', '')} {item.get('excerpt', '')}".strip()
    return ""


@dataclass
class Loops(Selector):
    kind: ClassVar[str] = "loop"
    description: ClassVar[str] = "text, reasoning or tool loops"
    order: ClassVar[int] = 50

    def select(self, result) -> list[Case]:
        candidates = [
            (sum(row.values.get(name, 0.0) for name in LOOP_SIGNALS if row.flagged(name)), row)
            for row in result.rows
            if row.flagged(*LOOP_SIGNALS)
        ]
        self.found = len(candidates)
        chosen = spread(candidates, result.options.per_kind, taken=result.shown)
        return [
            Case(
                self.kind,
                [row.id],
                " + ".join(n for n in LOOP_SIGNALS if row.flagged(n)),
                _evidence_line(row, LOOP_SIGNALS),
                score,
            )  # fmt: skip
            for score, row in chosen
        ]


@dataclass
class Unproductive(Selector):
    kind: ClassVar[str] = "unproductive"
    description: ClassVar[str] = "tool calls without new information, failures retried, turns that do nothing"
    order: ClassVar[int] = 60

    def select(self, result) -> list[Case]:
        candidates = [(len([n for n in UNPRODUCTIVE if row.flagged(n)]) + row.values.get("no_new_info", 0.0), row)
                      for row in result.rows if row.flagged(*UNPRODUCTIVE)]  # fmt: skip
        self.found = len(candidates)
        chosen = spread(candidates, result.options.per_kind, taken=result.shown)
        return [
            Case(
                self.kind,
                [row.id],
                " + ".join(n for n in UNPRODUCTIVE if row.flagged(n)),
                _evidence_line(row, UNPRODUCTIVE),
                score,
            )  # fmt: skip
            for score, row in chosen
        ]


@dataclass
class LongTail(Selector):
    kind: ClassVar[str] = "long_tail"
    description: ClassVar[str] = "far longer than the rest of its family"
    order: ClassVar[int] = 70
    deviations: float = 5.0
    ratio: float = 2.0

    def select(self, result) -> list[Case]:
        candidates = []
        for rows in _families(result.rows).values():
            if len(rows) < 8:
                continue
            tokens = [r.tokens for r in rows]
            median = statistics.median(tokens)
            mad = statistics.median(abs(t - median) for t in tokens) * 1.4826 or 1.0
            for row in rows:
                z = (row.tokens - median) / mad
                if z >= self.deviations and row.tokens >= self.ratio * median:
                    candidates.append((z, (row, median)))
        self.found = len(candidates)
        chosen = spread(candidates, result.options.per_kind, key=lambda c: (c[0].family, c[0].step), taken=result.shown,
                        ids=lambda c: [c[0].id])  # fmt: skip
        return [
            Case(
                self.kind,
                [row.id],
                f"{row.tokens} tokens against a median of {median:.0f} "
                + ("for its family" if row.family is not None else "for the run (no family recorded)"),
                f"{z:.1f} robust deviations; useful exploration or repetition?",
                z,
            )  # fmt: skip
            for z, (row, median) in chosen
        ]


@dataclass
class Control(Selector):
    kind: ClassVar[str] = "control"
    description: ClassVar[str] = "ordinary trajectories at random, for reading without a hypothesis"
    order: ClassVar[int] = 90

    def select(self, result) -> list[Case]:
        self.found = None
        ordinary = [row for row in result.rows if not row.flags and row.finish not in ("error", "length", "turns")
                    and row.id not in result.shown]  # fmt: skip
        picked = random.Random(result.options.seed).sample(ordinary, min(len(ordinary), result.options.per_kind))
        return [Case(self.kind, [row.id], f"reward {row.reward}, {row.tokens} tokens", "no flag: read it for what the "
                     "signals do not look for") for row in picked]  # fmt: skip


for _selector in (
    SuspiciousSuccess(),
    WastefulSuccess(),
    Flips(),
    Regressions(),
    ZeroSignalLoops(),
    Failures(),
    Loops(),
    Unproductive(),
    LongTail(),
    Control(),
):
    register_selector(_selector)


def select(result) -> list[Case]:
    """Every registered selector in order; a trajectory is shown once (under its first reason)."""
    cases: list[Case] = []
    first: dict[str, Case] = {}
    result.shown = set()  # read by the selectors through spread(taken=...): each picks trajectories not shown yet
    result.found = {}
    for selector in sorted(SELECTORS.values(), key=lambda s: s.order):
        try:
            if hasattr(selector, "found"):
                selector.found = None
            found = selector.select(result)
        except Exception as e:  # noqa: BLE001 — a broken (plugin) selector must not stop the audit
            import logging

            logging.getLogger(__name__).warning(
                "audit: selector %s failed (%s: %s)", selector.kind, type(e).__name__, e
            )
            continue
        count = getattr(selector, "found", None)
        result.found[selector.kind] = len(found) if count is None else count
        for case in found:
            repeats = [i for i in case.ids if i in first]
            if repeats and len(repeats) == len(case.ids):
                for i in repeats:
                    if case.kind not in first[i].also and case.kind != first[i].kind:
                        first[i].also.append(case.kind)
                continue
            for i in case.ids:
                first.setdefault(i, case)
                result.shown.add(i)
            cases.append(case)
    return cases
