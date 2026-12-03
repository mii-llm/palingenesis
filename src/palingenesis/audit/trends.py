"""Signals over steps: is it getting worse?

A loop in one trajectory is a reason to read it; a loop share that rises over training is a finding. For each source
kind (RL dumps, OPD dumps, evaluations) the rows are grouped by step into a series (the reward, the length, the
finish shares and every signal's flagged share and mean value), and the earliest third of the steps with data is
compared with the latest third:

  flagged/<signal>    a signal's flagged share: rising / falling (a change of 0.05 or more at p < 0.01)
  value/<signal>      a signal's mean value (think_share): reported, never flagged
  tokens_mean         mean sampled tokens: flagged when up 25% or more (p < 0.01); tokens_p95: the 95th percentile up
                      50% (10+ groups a window)
  reward_mean         the mean reward's change
  budget_without_gain length grows while the reward does not move: more budget, no more success

The unit of every test is a group (one prompt's rollouts at one step; a row when there are no groups): rollouts of
one prompt share its difficulty, its length and often its loops, so counting them as independent finds trends in
runs where nothing changes. Each test is Welch's t on the groups' values (their shares, their means), with
Satterthwaite's degrees of freedom; it needs 5 groups a window. Fewer than 4 steps with data: no test (one batch is
not a trend). `n` says how many groups each window held.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

MIN_STEPS = 4
ALPHA = 0.01
MIN_SHARE_DELTA = 0.05
LENGTH_GROWTH = 1.25
TAIL_GROWTH = 1.5
PLATEAU = 0.02  # |reward change| at most this, and not significant: flat


@dataclass
class StepPoint:
    step: int
    n: int
    reward_mean: float | None
    tokens_mean: float
    tokens_p95: float
    finish: dict[str, float]
    flagged: dict[str, float]  # signal -> share of the rows it applies to
    values: dict[str, float]  # signal -> mean value

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "n": self.n,
            "reward_mean": self.reward_mean,
            "tokens_mean": self.tokens_mean,
            "tokens_p95": self.tokens_p95,
            **{f"finish/{k}": v for k, v in self.finish.items()},
            **{f"flagged/{k}": v for k, v in self.flagged.items()},
            **{f"value/{k}": v for k, v in self.values.items()},
        }


@dataclass
class Trend:
    kind: str  # the source kind
    metric: str  # flagged/<signal>, tokens_mean, tokens_p95, reward_mean, budget_without_gain
    early: float
    late: float
    p: float | None
    flagged: bool
    direction: str  # rising | falling | flat
    steps: tuple[int, int, int, int]  # early window first..last, late window first..last
    n: tuple[int, int]
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))] if ordered else 0.0


def _normal_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def two_proportion_p(a: int, n: int, b: int, m: int) -> float:  # kept for plugins; the tests use clusters
    """Two-sided p of a difference between a/n and b/m (pooled normal approximation)."""
    if not n or not m:
        return 1.0
    pooled = (a + b) / (n + m)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n + 1 / m))
    return 1.0 if se == 0 else _normal_p((b / m - a / n) / se)


def _betacf(a: float, b: float, x: float) -> float:
    """The continued fraction of the regularized incomplete beta function (Lentz's method)."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for numerator in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + numerator / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-12:
            break
    return h


def _incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: float) -> float:
    """Two-sided p of Student's t with `df` degrees of freedom."""
    if df <= 0 or math.isnan(t):
        return 1.0
    return _incomplete_beta(df / 2.0, 0.5, df / (df + t * t))


def welch_p(x: list[float], y: list[float]) -> float:
    """Two-sided p of a difference of means: Welch's t with Satterthwaite's degrees of freedom."""
    if len(x) < 2 or len(y) < 2:
        return 1.0
    mx, my = sum(x) / len(x), sum(y) / len(y)
    vx = sum((v - mx) ** 2 for v in x) / (len(x) - 1) / len(x)
    vy = sum((v - my) ** 2 for v in y) / (len(y) - 1) / len(y)
    if vx + vy == 0:
        return 1.0 if mx == my else 0.0
    df = (vx + vy) ** 2 / ((vx * vx / (len(x) - 1) if vx else 0.0) + (vy * vy / (len(y) - 1) if vy else 0.0))
    return t_two_sided_p((my - mx) / math.sqrt(vx + vy), df)


def clusters(rows: list) -> dict[Any, list]:
    """Rows by group (one prompt's rollouts at one step); a row without a group is its own cluster."""
    out: dict[Any, list] = defaultdict(list)
    for n, row in enumerate(rows):
        out[("group", row.group) if row.group is not None else ("row", n)].append(row)
    return out


def cluster_values(rows: list, value) -> list[float]:
    """Per cluster: the mean of value(row) over the rows where it is not None (clusters with none are left out)."""
    out = []
    for members in clusters(rows).values():
        values = [v for v in (value(r) for r in members) if v is not None]
        if values:
            out.append(sum(values) / len(values))
    return out


def sign_test_p(a: int, b: int) -> float:
    """Two-sided exact sign test of a against b (items that changed one way or the other)."""
    n = a + b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(a, b) + 1))
    return min(1.0, 2 * tail / 2**n)


def _series(rows: list) -> list[StepPoint]:
    by_step: dict[int, list] = defaultdict(list)
    for row in rows:
        if row.step is not None:
            by_step[row.step].append(row)
    points = []
    for step in sorted(by_step):
        group = by_step[step]
        rewards = [r.reward for r in group if r.reward is not None and r.scored]
        tokens = [float(r.tokens) for r in group]
        finish: dict[str, int] = defaultdict(int)
        applied: dict[str, int] = defaultdict(int)
        flagged: dict[str, int] = defaultdict(int)
        sums: dict[str, float] = defaultdict(float)
        for r in group:
            finish[r.finish] += 1
            for name, value in r.values.items():
                applied[name] += 1
                sums[name] += value
            for name in r.flags:
                flagged[name] += 1
        points.append(
            StepPoint(
                step=step,
                n=len(group),
                reward_mean=sum(rewards) / len(rewards) if rewards else None,
                tokens_mean=sum(tokens) / len(tokens),
                tokens_p95=_percentile(tokens, 0.95),
                finish={k: v / len(group) for k, v in finish.items()},
                flagged={k: flagged[k] / applied[k] for k in applied},
                values={k: sums[k] / applied[k] for k in applied},
            )
        )
    return points


def _windows(rows: list) -> tuple[list, list, tuple[int, int, int, int]] | None:
    steps = sorted({r.step for r in rows if r.step is not None})
    if len(steps) < MIN_STEPS:
        return None
    width = math.ceil(len(steps) / 3)
    early_steps, late_steps = set(steps[:width]), set(steps[-width:])
    early = [r for r in rows if r.step in early_steps]
    late = [r for r in rows if r.step in late_steps]
    return early, late, (steps[0], steps[width - 1], steps[-width], steps[-1])


MIN_CLUSTERS = 5


def _compare(kind, metric, early, late, value, span, flag=None, note="") -> Trend | None:
    """A Trend of value(row) between two windows, tested on cluster values; `flag(early_mean, late_mean, p)` decides
    whether it is flagged (default: never)."""
    x, y = cluster_values(early, value), cluster_values(late, value)
    if len(x) < MIN_CLUSTERS or len(y) < MIN_CLUSTERS:
        return None
    mean_x, mean_y = sum(x) / len(x), sum(y) / len(y)
    p = welch_p(x, y)
    flagged = bool(flag(mean_x, mean_y, p)) if flag is not None else False
    return Trend(kind, metric, mean_x, mean_y, p, flagged, _direction(mean_x, mean_y, p), span, (len(x), len(y)), note)


def _tests(kind: str, rows: list) -> list[Trend]:
    windows = _windows(rows)
    if windows is None:
        return []
    early, late, span = windows
    trends: list[Trend] = []

    def rising_share(a: float, b: float, p: float) -> bool:
        return p < ALPHA and b - a >= MIN_SHARE_DELTA

    for name in sorted({name for r in rows for name in r.values}):
        if not any(name in r.flags for r in rows):
            trend = _compare(kind, f"value/{name}", early, late, lambda r, n=name: r.values.get(n), span)
            if trend is not None and trend.direction != "flat":
                trends.append(trend)
            continue

        def flagged(row, n=name) -> float | None:
            return float(n in row.flags) if n in row.values else None

        trend = _compare(kind, f"flagged/{name}", early, late, flagged, span, rising_share)
        if trend is not None:
            if trend.direction != "flat" and abs(trend.late - trend.early) < MIN_SHARE_DELTA:
                trend.direction = "flat"  # significant but negligible
            trends.append(trend)
    length = _compare(kind, "tokens_mean", early, late, lambda r: float(r.tokens), span,
                      lambda a, b, p: a > 0 and b >= LENGTH_GROWTH * a and p < ALPHA)  # fmt: skip
    if length is not None:
        trends.append(length)
    x = [float(r.tokens) for r in early]
    y = [float(r.tokens) for r in late]
    enough = min(len(clusters(early)), len(clusters(late))) >= 2 * MIN_CLUSTERS
    tail_x, tail_y = _percentile(x, 0.95), _percentile(y, 0.95)
    # the late window's rollouts above the early 95th percentile must come from several groups: one prompt's long
    # rollouts move a percentile of rows, not the policy
    spread = len({key for key, members in clusters(late).items() if any(r.tokens > tail_x for r in members)})
    tail = enough and tail_x > 0 and tail_y >= TAIL_GROWTH * tail_x and spread >= MIN_CLUSTERS
    tail_trend = Trend(
        kind,
        "tokens_p95",
        tail_x,
        tail_y,
        None,
        tail,
        "rising" if tail else "flat",
        span,
        (len(clusters(early)), len(clusters(late))),
        "" if enough else "fewer than 10 groups a window: not judged",
    )
    trends.append(tail_trend)
    reward = _compare(
        kind, "reward_mean", early, late, lambda r: r.reward if r.reward is not None and r.scored else None, span
    )
    gain = reward is not None and reward.direction == "rising" and reward.late - reward.early > PLATEAU
    if gain:  # longer answers that solve more: ordinary RL, not a finding (budget_without_gain's complement)
        for grown in (length, tail_trend):
            if grown is not None and grown.flagged:
                grown.flagged = False
                grown.note = (grown.note + "; " if grown.note else "") + "the reward rises with it"
    if reward is not None:
        trends.append(reward)
        flat = abs(reward.late - reward.early) <= PLATEAU or reward.p >= ALPHA
        if length is not None and length.flagged and flat and not _at_ceiling(rows, reward.late):
            trends.append(
                Trend(
                    kind,
                    "budget_without_gain",
                    reward.early,
                    reward.late,
                    reward.p,
                    True,
                    "flat",
                    span,
                    reward.n,
                    f"tokens {length.early:.0f} -> {length.late:.0f}, reward {reward.early:.3f} -> {reward.late:.3f}",
                )
            )
    return trends


def _at_ceiling(rows: list, mean: float) -> bool:
    """A mean reward within 2% of the range below the highest reward the kind reaches: nothing left to gain, so longer
    answers are not "budget without gain" (rewards in any units: 0/1, shaped, bonuses)."""
    rewards = [r.reward for r in rows if r.reward is not None and r.scored]
    top, bottom = max(rewards), min(rewards)
    if top == bottom:  # one reward for everything: a ceiling when it pays (as palingenesis.audit.selectors.RewardScale)
        return top > 0
    return mean >= top - 0.02 * (top - bottom)


def _direction(a: float, b: float, p: float) -> str:
    if p >= ALPHA:
        return "flat"
    return "rising" if b > a else "falling"


def follow(rows: list) -> tuple[dict[str, list[StepPoint]], list[Trend]]:
    """The per-step series and the trend tests of each source kind."""
    by_kind: dict[str, list] = defaultdict(list)
    for row in rows:
        by_kind[row.kind].append(row)
    series = {kind: _series(group) for kind, group in by_kind.items()}
    trends = [trend for kind, group in by_kind.items() for trend in _tests(kind, group)]
    return series, trends
