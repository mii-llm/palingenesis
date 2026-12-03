"""Signals over steps: is it getting worse?

A loop in one trajectory is a reason to read it; a loop share that rises over training is a finding. For each source
kind (RL dumps, OPD dumps, evaluations) the rows are grouped by step into a series (the reward, the length, the
finish shares and every signal's flagged share), and the earliest third of the dumped steps is compared with the
latest third:

  rising / falling    a signal's flagged share (two-proportion z-test; a change of 0.05 or more at p < 0.01)
  length_growth       mean sampled tokens up 25% or more (Welch's t, p < 0.01); length_tail_growth: the p95 up 50%
  reward              the mean reward's change, with its test
  budget_without_gain length grows while the reward does not move: more budget, no more success

Fewer than 4 dumped steps: no test (one batch is not a trend). Dumps sample a few groups per step, so `n` says how
much each window holds; a share of 3 trajectories is not evidence.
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


def two_proportion_p(a: int, n: int, b: int, m: int) -> float:
    """Two-sided p of a difference between a/n and b/m (pooled normal approximation)."""
    if not n or not m:
        return 1.0
    pooled = (a + b) / (n + m)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n + 1 / m))
    return 1.0 if se == 0 else _normal_p((b / m - a / n) / se)


def welch_p(x: list[float], y: list[float]) -> float:
    """Two-sided p of a difference of means (Welch's t with a normal tail: the windows hold dozens of rows)."""
    if len(x) < 2 or len(y) < 2:
        return 1.0
    mx, my = sum(x) / len(x), sum(y) / len(y)
    vx = sum((v - mx) ** 2 for v in x) / (len(x) - 1)
    vy = sum((v - my) ** 2 for v in y) / (len(y) - 1)
    se = math.sqrt(vx / len(x) + vy / len(y))
    if se == 0:
        return 1.0 if mx == my else 0.0
    return _normal_p((my - mx) / se)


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


def _tests(kind: str, rows: list) -> list[Trend]:
    windows = _windows(rows)
    if windows is None:
        return []
    early, late, span = windows
    trends: list[Trend] = []
    signals = sorted({name for r in rows for name in r.values})
    for name in signals:
        a_rows = [r for r in early if name in r.values]
        b_rows = [r for r in late if name in r.values]
        a = sum(name in r.flags for r in a_rows)
        b = sum(name in r.flags for r in b_rows)
        if not a_rows or not b_rows or (a == 0 and b == 0):
            continue
        p = two_proportion_p(a, len(a_rows), b, len(b_rows))
        early_share, late_share = a / len(a_rows), b / len(b_rows)
        delta = late_share - early_share
        significant = p < ALPHA and abs(delta) >= MIN_SHARE_DELTA
        direction = "flat" if not significant else ("rising" if delta > 0 else "falling")
        trends.append(
            Trend(
                kind,
                f"flagged/{name}",
                early_share,
                late_share,
                p,
                significant and delta > 0,
                direction,
                span,
                (len(a_rows), len(b_rows)),
            )  # fmt: skip
        )
    x = [float(r.tokens) for r in early]
    y = [float(r.tokens) for r in late]
    mean_x, mean_y = sum(x) / len(x), sum(y) / len(y)
    p_len = welch_p(x, y)
    grows = mean_x > 0 and mean_y >= LENGTH_GROWTH * mean_x and p_len < ALPHA
    trends.append(
        Trend(
            kind,
            "tokens_mean",
            mean_x,
            mean_y,
            p_len,
            grows,
            "rising" if grows else _direction(mean_x, mean_y, p_len),
            span,
            (len(x), len(y)),
        )  # fmt: skip
    )
    tail_x, tail_y = _percentile(x, 0.95), _percentile(y, 0.95)
    tail = tail_x > 0 and tail_y >= TAIL_GROWTH * tail_x and min(len(x), len(y)) >= 20
    trends.append(
        Trend(
            kind,
            "tokens_p95",
            tail_x,
            tail_y,
            None,
            tail,
            "rising" if tail else "flat",
            span,
            (len(x), len(y)),
            "" if min(len(x), len(y)) >= 20 else "fewer than 20 rows a window: not judged",
        )  # fmt: skip
    )
    rx = [r.reward for r in early if r.reward is not None and r.scored]
    ry = [r.reward for r in late if r.reward is not None and r.scored]
    if rx and ry:
        reward_x, reward_y = sum(rx) / len(rx), sum(ry) / len(ry)
        p_reward = welch_p(rx, ry)
        trends.append(
            Trend(
                kind,
                "reward_mean",
                reward_x,
                reward_y,
                p_reward,
                False,
                _direction(reward_x, reward_y, p_reward),
                span,
                (len(rx), len(ry)),
            )  # fmt: skip
        )
        flat = abs(reward_y - reward_x) <= PLATEAU or p_reward >= ALPHA
        if grows and flat and reward_y < 0.98:
            trends.append(
                Trend(
                    kind,
                    "budget_without_gain",
                    reward_x,
                    reward_y,
                    p_reward,
                    True,
                    "flat",
                    span,
                    (len(rx), len(ry)),
                    f"tokens {mean_x:.0f} -> {mean_y:.0f}, reward {reward_x:.3f} -> {reward_y:.3f}",
                )  # fmt: skip
            )
    return trends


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
