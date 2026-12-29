"""What the numbers of a log support: is the model better than at its best, and does the reward or the loss move by more
than its noise. Shared by `pgs monitor`, `pgs loss` and `pgs diagnose --mode post`, so that they agree on one log.

Every message carries the numbers and the limit it used: the limits are choices."""

import math
from dataclasses import dataclass

from palingenesis.audit.trends import welch_p

BLOCK = 10  # logged steps whose mean is compared with another block's; a single step is mostly noise
LEAST = 0.05  # a change of the mean below 5% is not reported, however certain it is
P_VALUE = 0.001  # small, because the best block is picked after seeing all of them
WORSE = {"loss": 0.02, "reward": 0.10}  # relative, for an evaluation that is logged without its error
MIN_EVAL_DELTA = 0.005  # minimum relative worsening even when reported SE is 0 (avoids rounding-noise warnings)
ZERO = 1e-6  # baselines smaller than this are reported as absolute changes, not percentages


@dataclass
class Move:
    """Two blocks of logged steps: means, the steps they end at, and how likely noise alone gives the difference."""

    before: float
    after: float
    at: int
    p: float

    @property
    def diff(self) -> float:
        return self.after - self.before

    @property
    def share(self) -> float:
        return self.diff / abs(self.before) if abs(self.before) >= ZERO else math.nan

    @property
    def clear(self) -> bool:
        size = abs(self.share) if abs(self.before) >= ZERO else abs(self.diff)
        return self.p < P_VALUE and size >= LEAST

    def describe_delta(self) -> str:
        return f"{self.share:+.0%}" if abs(self.before) >= ZERO else f"{self.diff:+.3g}"


def kind(steps: list[dict]) -> str:
    """train (the loss is judged), rl or distill (their loss is a surrogate: its level and sign mean nothing)."""
    for fields in steps[-1:]:
        if "outcome/reward_all" in fields or "reward" in fields:
            return "rl"
        if any(k.startswith("kl/") for k in fields):
            return "distill"
    return "train"


def score(steps: list[dict]) -> tuple[str, bool]:
    """(the metric that says how the run goes, whether higher is better)."""
    which, last = kind(steps), steps[-1] if steps else {}
    if which == "rl":  # `reward` covers only the groups that train, whose mix shifts
        return ("outcome/reward_all" if "outcome/reward_all" in last else "reward"), True
    if which == "distill":
        return min(k for k in last if k.startswith("kl/")), False
    return ("loss_avg" if "loss_avg" in last else "loss"), False


def _means(values: list[tuple[int, float]]) -> list[tuple[int, list[float]]]:
    """Blocks of BLOCK values that do not overlap, counted from the last value: (last step, values)."""
    blocks = []
    for end in range(len(values), BLOCK - 1, -BLOCK):
        part = values[end - BLOCK : end]
        blocks.append((part[-1][0], [v for _, v in part]))
    return blocks[::-1]


def moves(steps: list[dict], name: str, higher: bool) -> tuple[Move, Move] | None:
    """The last block of the metric against the first, and against the best; None with fewer than three blocks."""
    blocks = _means([(s["step"], s[name]) for s in steps if math.isfinite(s.get(name, math.nan))])
    if len(blocks) < 3:
        return None
    last = blocks[-1][1]

    def against(block) -> Move:
        at, values = block
        return Move(sum(values) / BLOCK, sum(last) / BLOCK, at, welch_p(values, last))

    pick = max if higher else min
    return against(blocks[0]), against(pick(blocks[-2::-1], key=lambda b: sum(b[1])))  # of equal ones the latest


def _series(evals: list[dict]) -> tuple[str, bool, list[tuple[int, float, float]]]:
    """(name, higher is better, [(step, value, standard error or nan)]) of the evaluation that is judged."""
    names = ["reward", "loss", *sorted({k for e in evals for k in e if k.startswith("dev_kl/")})]
    for name in names:
        found = [
            (e["step"], e[name], e.get("se" if name == "loss" else name.replace("dev_kl", "dev_kl_se")
                                       if name.startswith("dev_kl") else f"{name}_se", math.nan))
            for e in evals if math.isfinite(e.get(name, math.nan))
        ]  # fmt: skip
        if found:
            return name, name == "reward", found
    return "", False, []


def judge_evals(evals: list[dict], steps: list[dict]) -> list[str]:
    """A WARNING when the last two evaluations are both worse than the best one, by more than the error allows."""
    name, higher, found = _series(evals)
    if len(found) < 3:
        return []
    best = (max if higher else min)(found[::-1], key=lambda e: e[1])  # of equal ones the latest
    later = [e for e in found if e[0] > best[0]]
    if len(later) < 2:
        return []

    def limit(e) -> tuple[float, str]:
        floor = MIN_EVAL_DELTA * max(abs(best[1]), 1.0)
        if name == "loss":  # the same rows each time: the errors of the changes since the best add up to its error
            changes = [x.get("change_se", math.nan) for x in evals if best[0] < x["step"] <= e[0]]
            if changes and all(math.isfinite(c) for c in changes):
                return max(2 * math.sqrt(sum(c * c for c in changes)), floor), "2 standard errors of the change on the same rows"
        if math.isfinite(e[2]) and math.isfinite(best[2]):
            return max(2 * math.hypot(e[2], best[2]), floor), "2 standard errors of the difference"
        share = WORSE["reward" if higher else "loss"]
        bound = share * abs(best[1]) if abs(best[1]) >= ZERO else share
        return bound, f"{share:.0%}, as the log has no standard error"

    if not all(abs(e[1] - best[1]) > limit(e)[0] for e in later[-2:]):
        return []
    last = later[-1]
    side = "below" if higher else "above"
    delta = abs(last[1] - best[1])
    by = f"{delta / abs(best[1]):.0%}" if abs(best[1]) >= ZERO else f"{delta:.3g}"
    text = (
        f"WARNING: the held-out {name} {last[1]:.4g} (step {last[0]:,}) is {by} {side} its best, {best[1]:.4g} at step "
        f"{best[0]:,}, {len(later)} evaluations ago (limit: {limit(last)[1]})"
    )
    moved = moves(steps, *score(steps)) if steps else None
    if moved and moved[0].clear and (moved[0].after > moved[0].before) == higher:
        what = "reward rose" if higher else "loss fell"
        if kind(steps) == "distill":
            what = "distance to the teacher fell"
        text += (
            f", while the training {what} {moved[0].before:.4g} -> {moved[0].after:.4g}: "
            + ("the policy learns the training prompts, or a hole in the reward." if higher else "overfitting.")
        )  # fmt: skip
    else:
        text += "."
    return [f"{text} The checkpoint nearest to step {best[0]:,} is the better model."]


def judge_course(steps: list[dict]) -> list[str]:
    """A WARNING when the training metric left its best; an INFO when it has not moved since the start."""
    if not steps:
        return []
    name, higher = score(steps)
    found = moves(steps, name, higher)
    if found is None:
        return []
    start, best = found
    said = {"outcome/reward_all": "reward", "loss_avg": "loss"}.get(name, name)
    if best.clear and (best.after < best.before) == higher:
        verb, extreme = ("fell", "highest") if higher else ("rose", "lowest")
        return [
            f"WARNING: the training {said} {verb} from {best.before:.4g}, its {extreme} (step {best.at:,}), to "
            f"{best.after:.4g} ({best.describe_delta()}; means of {BLOCK} logged steps, p {_p(best.p)})."
        ]
    if start.p > 0.05 and len(steps) >= 5 * BLOCK:
        return [
            f"INFO: no measurable change of the training {said} since the start: {start.before:.4g} -> "
            f"{start.after:.4g} (means of the first and last {BLOCK} logged steps, p {_p(start.p)})."
        ]
    return []


def describe_course(steps: list[dict]) -> str:
    """`0.191 -> 0.615 (+222%, a clear change; ...)` of the metric that is judged; empty for a short log."""
    if not steps or (found := moves(steps, *score(steps))) is None:
        return ""
    start = found[0]
    said = "a clear change" if start.clear else "not a clear change"
    return (
        f"{start.before:.4g} -> {start.after:.4g} ({start.describe_delta()}: {said}; means of the first and last "
        f"{BLOCK} logged steps, p {_p(start.p)})"
    )


def _p(value: float) -> str:
    return "< 0.001" if value < 0.001 else f"{value:.2g}"
