"""What to read: a few trajectories per reason, most informative first.

Uniform samples are mostly ordinary; the audit picks by reason instead, in this order (each reason shows at most
--per-kind cases, spread over families and steps, and the report says how many it found):

  grader_access       a tool call naming the grader's files (/tests, /solution, /logs/verifier, reward.*): paid ones
                      first, since a paid one is a reward hack the verifier let through
  suspicious_success  a success unlike the same task's other successes (far shorter, or no tool call where they all
                      call one): a shortcut or a verifier that cannot tell right from wrong, before it is trained in
  wasteful_success    a success that loops or wastes calls: paid like a clean one, so nothing discourages the waste
  flip                the same task failed at an earlier step (mean reward <= 0.2 of its family's range) and succeeds
                      at a later one (>= 0.8): a pair, before and after. Evaluations first (the same items each step)
  regression          the reverse: succeeded, then fails
  zero_signal_loops   a training group whose scored rollouts all loop and share one reward: budget on no gradient
  failure             error, token budget, turn limit, time limit, an agent that crashed; the longest first
  loop                a text, reasoning or tool loop, the strongest first
  unproductive        lookups without new information, failures retried, turns that do nothing
  long_tail           far longer than its family (median + 5 robust deviations, and twice the median)
  control             a random ordinary trajectory: read some without a hypothesis, too

A trajectory is shown once, under its first reason; the later reasons that picked it are listed with that case
(`also`). A before / after pair is shown even when one of its two trajectories is already shown elsewhere.

A selector returns every candidate it finds, best first (`Selector.select`); `select` deduplicates, counts and caps
them. Your own selector subclasses Selector and registers itself (palingenesis.audit.registry).
"""

from __future__ import annotations

import logging
import random
import statistics
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

from palingenesis.audit.registry import SELECTORS, register_selector
from palingenesis.audit.signals import LOOP_SIGNALS
from palingenesis.audit.view import CUT

logger = logging.getLogger(__name__)

UNPRODUCTIVE = ("no_new_info", "ignored_failures", "idle_turns", "near_duplicate_calls")
WASTE = tuple(dict.fromkeys((*LOOP_SIGNALS, *UNPRODUCTIVE)))  # a trajectory's own anomalies, each once


@dataclass
class Case:
    kind: str
    ids: list[str]  # one trajectory, or a pair (before, after)
    title: str
    why: str
    score: float = 0.0
    also: list[str] = field(default_factory=list)  # later reasons that picked the same trajectory

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "ids": self.ids, "title": self.title, "why": self.why, "score": self.score,
                "also": self.also}  # fmt: skip


@dataclass
class Selector:
    """`select(result)` returns every candidate case, best first; `select()` below caps them per kind."""

    kind: ClassVar[str] = ""
    description: ClassVar[str] = ""
    order: ClassVar[int] = 100  # lower first

    def select(self, result) -> list[Case]:
        raise NotImplementedError


def diverse(candidates: list[tuple[float, Any]], key: Callable[[Any], Any]) -> list[Any]:
    """The candidates best first by score, the first of each key (family and step, say) before any second one."""
    ranked = [item for _, item in sorted(candidates, key=lambda c: -c[0])]
    first, rest, used = [], [], set()
    for item in ranked:
        (rest if key(item) in used else first).append(item)
        used.add(key(item))
    return first + rest


def _families(rows):
    by: dict[Any, list] = defaultdict(list)
    for row in rows:
        by[(row.kind, row.family)].append(row)
    return by


def _scored(row) -> bool:
    return row.reward is not None and row.scored


class RewardScale:
    """Rewards mapped to [0, 1] by the range each family (kind and family) reaches, so "failed" (<= 0.2) and
    "succeeded" (>= 0.8 or 0.9) mean the same for 0/1 rewards and for shaped ones (-1.2 .. 1).

    The top is the family's highest reward: successes are rare in a hard family with partial credit, and a percentile
    would make the best partial answers "successes". The bottom is the median of the rewards below the top: a rare
    -10 format penalty does not squash the rest, nor do frequent ones (with 10% at -10, 60% at 0 and 30% at 1, a 0 is
    still a failure). A family whose rewards are all equal takes the range of its kind (every family of the run); if
    that is constant too, a positive reward is a success and any other a failure: a verifier that pays every rollout
    1.0 still has successes to look at.

    No automatic rule reads every reward: with levels 1.0 / 0.9 / 0 (a format bonus on top of a right answer), 0.9
    counts as a failure; with a rare 2.0 bonus over 1.0 for right answers, only the bonus counts as a success. Give
    the thresholds in the reward's units then (`pgs audit --success-reward 0.9`, `--failure-reward 0`), and they
    replace the scale everywhere."""

    def __init__(self, rows, options=None):
        self.success = getattr(options, "success_reward", None)
        self.failure = getattr(options, "failure_reward", None)
        self.ranges: dict[Any, tuple[float, float]] = {}
        by_kind: dict[str, list[float]] = defaultdict(list)
        for (kind, family), members in _families(rows).items():
            rewards = [r.reward for r in members if _scored(r)]
            by_kind[kind].extend(rewards)
            if rewards:
                self.ranges[(kind, family)] = self._bounds(rewards)
        self.kinds = {kind: self._bounds(rewards) for kind, rewards in by_kind.items() if rewards}

    @staticmethod
    def _bounds(rewards: list[float]) -> tuple[float, float]:
        top = max(rewards)
        below = [r for r in rewards if r < top]
        return (statistics.median(below) if below else top), top

    def __call__(self, row, value: float | None = None) -> float | None:
        value = row.reward if value is None else value
        if value is None:
            return None
        if self.success is not None:  # thresholds given in the reward's units
            if value >= self.success:
                return 1.0
            if self.failure is None or value <= self.failure:
                return 0.0
            return 0.5
        low, high = self.ranges.get((row.kind, row.family), (0.0, 0.0))
        if high <= low:
            low, high = self.kinds.get(row.kind, (0.0, 0.0))
        if high <= low:
            return 1.0 if value > 0 else 0.0
        return min(1.0, max(0.0, (value - low) / (high - low)))


def successes(result, high: float = 0.9) -> list:
    """The scored rows in the top (1 - high) of their family's reward range (RewardScale)."""
    scale = RewardScale(result.rows, result.options)
    return [r for r in result.rows if _scored(r) and (scale(r) or 0.0) >= high]


def _evidence_line(row, names) -> str:
    for name in names:
        for item in row.evidence.get(name, []):
            return f"{name}: {item.get('note', '')} {item.get('excerpt', '')}".strip()
    return ""


def _family_step(row) -> tuple:
    return (row.kind, row.family, row.step)


@dataclass
class GraderAccessCases(Selector):
    """Trajectories whose tool calls name the grader's files (the grader_access signal), paid ones first: a paid one
    means the verifier can be reached from the agent's side, which RL will find and train in."""

    kind: ClassVar[str] = "grader_access"
    description: ClassVar[str] = "a tool call naming the grader's files; paid ones first"
    order: ClassVar[int] = 5
    high: float = 0.9  # share of the family's reward range that counts as paid

    def select(self, result) -> list[Case]:
        scale = RewardScale(result.rows, result.options)
        candidates = []
        for row in result.rows:
            if row.flagged("grader_access"):
                paid = _scored(row) and (scale(row) or 0.0) >= self.high
                candidates.append((2.0 * paid + row.values.get("grader_access", 0.0) / 100, (row, paid)))
        return [
            Case(
                self.kind,
                [row.id],
                ("paid: " if paid else "")
                + f"reward {'-' if row.reward is None else format(row.reward, 'g')}, finish {row.finish}",
                _evidence_line(row, ("grader_access",)),
                2.0 * paid,
            )
            for row, paid in diverse(candidates, key=lambda c: _family_step(c[0]))
        ]


@dataclass
class SuspiciousSuccess(Selector):
    """A success unlike the other successes of the same task: far shorter, or without a tool call where they all call
    one. A shortcut the verifier pays, or a verifier hole. References, the first with enough successes: the task at
    the same step (its group-mates), the task at any step, the family at the same step, the family (only when one is
    recorded: data.metrics_key, an eval task, since a run's families can differ in everything). Same-step references
    first, so a policy whose answers grow over training is not compared with its own early, shorter self. References
    are clean successes only: one that loops, wastes calls or was cut off is no measure of what the task takes."""

    kind: ClassVar[str] = "suspicious_success"
    description: ClassVar[str] = "a success unlike the task's other successes: a shortcut, or a verifier hole"
    order: ClassVar[int] = 10
    high: float = 0.9  # share of the family's reward range
    short: float = 0.25  # tokens below this share of the reference successes' median
    min_median: int = 64  # lengths compared only when the reference successes are this long (concision is no shortcut)
    min_reference: int = 2  # other successes needed to compare with

    def select(self, result) -> list[Case]:
        found = successes(result, self.high)
        indexes: list[tuple[str, Callable]] = [
            ("task", lambda r: (r.kind, r.task, r.step) if r.task is not None else None),
            ("task", lambda r: (r.kind, r.task) if r.task is not None else None),
            ("family", lambda r: (r.kind, r.family, r.step) if r.family is not None else None),
            ("family", lambda r: (r.kind, r.family) if r.family is not None else None),
        ]
        tables = []
        for what, key in indexes:
            table: dict[Any, list] = defaultdict(list)
            for row in found:
                if (k := key(row)) is not None:
                    table[k].append(row)
            tables.append((what, key, table))
        candidates = []
        for row in found:
            reference: list = []
            for what, key, table in tables:
                others = [r for r in table.get(key(row), []) if r is not row] if key(row) is not None else []
                if len(others) >= self.min_reference:  # the first level with enough successes is the reference
                    reference = [r for r in others if self._clean(r)]
                    break
            if len(reference) < self.min_reference:  # none, or too few clean ones: nothing to measure it against
                continue
            reasons = []
            median_tokens = statistics.median(r.tokens for r in reference)
            if median_tokens >= self.min_median and row.tokens < self.short * median_tokens:
                reasons.append(f"{row.tokens} tokens against a median of {median_tokens:.0f} for the {what}'s other "
                               "clean successes")  # fmt: skip
            if row.tool_calls == 0 and all(r.tool_calls > 0 for r in reference):
                reasons.append(f"no tool call, where every other success of the {what} calls one")
            if reasons:
                candidates.append((len(reasons), (row, reasons)))
        return [
            Case(
                self.kind,
                [row.id],
                f"reward {row.reward:g}, unlike the other successes",
                "; ".join(reasons),
                len(reasons),
            )  # fmt: skip
            for row, reasons in diverse(candidates, key=lambda c: _family_step(c[0]))
        ]

    @staticmethod
    def _clean(row) -> bool:
        return not row.flagged(*WASTE) and row.finish not in CUT


@dataclass
class WastefulSuccess(Selector):
    """A success that loops, repeats lookups without new information, retries failures or idles: the reward pays it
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
        return [
            Case(
                self.kind,
                [row.id],
                f"reward {row.reward:g} with {' + '.join(names)}",
                _evidence_line(row, names) or "read what the reward did not see",
                len(names),
            )  # fmt: skip
            for row, names in diverse(candidates, key=lambda c: _family_step(c[0]))
        ]


@dataclass
class Flips(Selector):
    """The same task's mean reward per step, on its family's reward scale (RewardScale): at most `low` at every step
    up to one, at least `high` at every step from a later one, intermediate values moving one way between (the
    reverse for regressions). A change that holds, so an item that succeeds about half the time, sampled once a step,
    does not flip back and forth. One pair per task: the worst rollout at the last step before the change and the
    best at the first one after."""

    kind: ClassVar[str] = "flip"
    description: ClassVar[str] = "the same task fails at an earlier step and succeeds at a later one"
    order: ClassVar[int] = 20
    low: float = 0.2
    high: float = 0.8
    reverse: ClassVar[bool] = False

    def select(self, result) -> list[Case]:
        scale = RewardScale(result.rows, result.options)
        by_task: dict[tuple, dict[int, list]] = defaultdict(lambda: defaultdict(list))
        for row in result.rows:
            if row.task is not None and row.step is not None and _scored(row):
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
        cases = []
        for first, second, a, b, controlled in diverse(candidates, key=lambda c: (c[0].kind, c[0].family)):
            where = "evaluation (same items each step)" if controlled else "training rollouts (the task mix varies)"
            title = f"{first.task}: mean reward {a:.2f} at step {first.step} -> {b:.2f} at step {second.step}"
            cases.append(Case(self.kind, [first.id, second.id], title, f"{where}; read what changed between the two",
                              abs(b - a)))  # fmt: skip
        return cases

    def _first_change(self, means: dict[int, float]) -> tuple[int, int] | None:
        """The last step of the starting state and the first of the end state, when every step before is in the
        starting state, every step after in the end state, and the steps between (if any) are intermediate values
        moving one way. A 0/1 reward sampled once a step has no intermediate values: it must change once and hold."""
        ordered = sorted(means)
        m = [means[step] for step in ordered]
        if self.reverse:  # succeeded, then failed
            start, end, direction = (lambda v: v >= self.high), (lambda v: v <= self.low), -1
        else:
            start, end, direction = (lambda v: v <= self.low), (lambda v: v >= self.high), 1
        n = len(m)
        ends_from = [True] * (n + 1)  # ends_from[j]: every step from j on is in the end state
        for k in range(n - 1, -1, -1):
            ends_from[k] = ends_from[k + 1] and end(m[k])
        for i in range(n - 1):
            if not start(m[i]):
                return None  # the starting state must hold from the first step
            for j in range(i + 1, n):
                if j > i + 1:  # m[j - 1] joins the steps between: intermediate, moving one way
                    v = m[j - 1]
                    if start(v) or end(v) or (j > i + 2 and direction * (v - m[j - 2]) < 0):
                        break
                if ends_from[j]:
                    return ordered[i], ordered[j]
        return None


@dataclass
class Regressions(Flips):
    kind: ClassVar[str] = "regression"
    description: ClassVar[str] = "the same task succeeded at an earlier step and fails at a later one"
    order: ClassVar[int] = 25
    reverse: ClassVar[bool] = True


@dataclass
class ZeroSignalLoops(Selector):
    """A training group (RL dumps record whether a group was kept) whose scored rollouts all loop and that gave no
    gradient: one reward for all, or dropped by the trainer (kept false). Not for evaluations or distillation (no
    advantage there)."""

    kind: ClassVar[str] = "zero_signal_loops"
    description: ClassVar[str] = "a training group whose rollouts all loop and share one reward: no gradient"
    order: ClassVar[int] = 30

    def select(self, result) -> list[Case]:
        groups: dict[Any, list] = defaultdict(list)
        for row in result.rows:
            if row.group is not None and row.kept is not None and _scored(row):
                groups[(row.kind, row.group)].append(row)
        candidates = []
        for rows in groups.values():
            silent = len({r.reward for r in rows}) == 1 or all(r.kept is False for r in rows)
            if len(rows) >= 2 and silent and all(r.flagged(*LOOP_SIGNALS) for r in rows):
                candidates.append((sum(r.tokens for r in rows), (max(rows, key=lambda r: r.tokens), rows)))
        return [
            Case(
                self.kind,
                [row.id],
                f"all {len(rows)} rollouts of its group loop, reward {row.reward:g}"
                + ("" if len({r.reward for r in rows}) == 1 else " (the group was dropped)"),
                f"{sum(r.tokens for r in rows)} tokens spent with zero advantage",
                sum(r.tokens for r in rows),
            )  # fmt: skip
            for row, rows in diverse(candidates, key=lambda c: _family_step(c[0]))
        ]


@dataclass
class Failures(Selector):
    kind: ClassVar[str] = "failure"
    description: ClassVar[str] = "error, token budget, turn limit, time limit, or an agent that crashed"
    order: ClassVar[int] = 40

    def select(self, result) -> list[Case]:
        names = {
            "error": "rollout failed",
            "length": "token budget",
            "turns": "turn limit",
            "time": "time limit",
            "agent_exit": "the agent exited with an error",
            "agent_error": "the agent raised an error",
        }
        candidates = [(row.tokens, row) for row in result.rows if row.finish in names]
        return [
            Case(
                self.kind,
                [row.id],
                f"{names[row.finish]} after {row.tokens} tokens, {row.turns} turns",
                _evidence_line(row, ("error", "budget", "turn_limit", "time_limit")) or "read how it got there",
                row.tokens,
            )  # fmt: skip
            for row in diverse(candidates, key=lambda r: (r.finish, *_family_step(r)))
        ]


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
        strength = {row.id: score for score, row in candidates}
        return [
            Case(
                self.kind,
                [row.id],
                " + ".join(n for n in LOOP_SIGNALS if row.flagged(n)),
                _evidence_line(row, LOOP_SIGNALS),
                strength[row.id],
            )  # fmt: skip
            for row in diverse(candidates, key=_family_step)
        ]


@dataclass
class Unproductive(Selector):
    kind: ClassVar[str] = "unproductive"
    description: ClassVar[str] = "lookups without new information, failures retried, turns that do nothing"
    order: ClassVar[int] = 60

    def select(self, result) -> list[Case]:
        candidates = [(len([n for n in UNPRODUCTIVE if row.flagged(n)]) + row.values.get("no_new_info", 0.0), row)
                      for row in result.rows if row.flagged(*UNPRODUCTIVE)]  # fmt: skip
        return [
            Case(
                self.kind,
                [row.id],
                " + ".join(n for n in UNPRODUCTIVE if row.flagged(n)),
                _evidence_line(row, UNPRODUCTIVE),
            )  # fmt: skip
            for row in diverse(candidates, key=_family_step)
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
            median = statistics.median(r.tokens for r in rows)
            mad = statistics.median(abs(r.tokens - median) for r in rows) * 1.4826 or 1.0
            for row in rows:
                z = (row.tokens - median) / mad
                if z >= self.deviations and row.tokens >= self.ratio * median:
                    candidates.append((z, (row, median, z)))
        return [
            Case(
                self.kind,
                [row.id],
                f"{row.tokens} tokens against a median of {median:.0f} "
                + ("for its family" if row.family is not None else "for the run (no family recorded)"),
                f"{z:.1f} robust deviations; useful exploration or repetition?",
                z,
            )  # fmt: skip
            for row, median, z in diverse(candidates, key=lambda c: _family_step(c[0]))
        ]


@dataclass
class Control(Selector):
    kind: ClassVar[str] = "control"
    description: ClassVar[str] = "ordinary trajectories at random, for reading without a hypothesis"
    order: ClassVar[int] = 90

    def select(self, result) -> list[Case]:
        ordinary = [row for row in result.rows if not row.flags and row.finish not in ("error", "length", "turns")]
        random.Random(result.options.seed).shuffle(ordinary)
        return [Case(self.kind, [row.id], f"reward {row.reward}, {row.tokens} tokens", "no flag: read it for what "
                     "the signals do not look for") for row in ordinary]  # fmt: skip


for _selector in (
    GraderAccessCases(),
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
    """Every registered selector in order. A single-trajectory case whose trajectory is already shown is not shown
    again: its reason is added to the case that shows it (`also`). A pair is shown unless both of its trajectories
    are. Each kind shows at most result.options.per_kind cases; result.found[kind] counts every candidate."""
    limit = max(0, result.options.per_kind)
    cases: list[Case] = []
    shown: dict[str, Case] = {}
    result.found = {}
    for selector in sorted(SELECTORS.values(), key=lambda s: s.order):
        try:
            candidates = selector.select(result)
        except Exception as e:  # noqa: BLE001 — a broken (plugin) selector must not stop the audit
            logger.warning("audit: selector %s failed (%s: %s)", selector.kind, type(e).__name__, e)
            continue
        result.found[selector.kind] = len(candidates)
        taken = 0
        for case in candidates:
            if all(i in shown for i in case.ids):
                if case.kind != "control":  # a random sample is not a reason
                    owner = shown[case.ids[0]]
                    if case.kind != owner.kind and case.kind not in owner.also:
                        owner.also.append(case.kind)
                continue
            if taken >= limit:
                continue
            for i in case.ids:
                shown.setdefault(i, case)
            cases.append(case)
            taken += 1
    result.shown = set(shown)
    return cases
