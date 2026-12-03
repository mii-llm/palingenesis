"""From symptoms to where to look: hypotheses, each with its evidence and the check that would confirm it.

The same symptom has different causes (many timeouts: tasks too hard, exploration out of hand, or a slow sandbox),
so a rule never concludes; it names the area (training, data, environment / verifier, policy / prompt / tools,
infrastructure), the evidence (metrics and trajectory ids) and the next check. Confirm or reject a hypothesis on the
trajectories it cites, not on the rule's wording.

  infrastructure_burst   errors concentrated in a few steps (many trajectories at once): engine, sandbox, pool
  budget_pressure        many episodes end on the token budget, the turn limit or a time limit
  grader_tampering       tool calls that name the grader's files (/tests, /solution, /logs/verifier), paid or not
  verifier_gap           successes unlike the same task's other successes (suspicious_success cases)
  unpenalized_waste      successes that loop or waste calls earn what clean successes of the same group earn
  search_strategy        tool loops and calls without new information are common or rising
  no_valid_action        idle turns whose action is inside the reasoning, or that the harness answers all the same way
  reasoning_action_gap   turns that neither act nor end the episode, or a thinking share that grows without reward
  zero_signal_loops      looping groups with zero advantage
  budget_without_gain    length grows while the reward stays flat
  regressions            evaluation items worse at the last step, more than sampling noise explains (sign test)
  rising_loops           a loop share that rises over training (self-reinforcing repetition)
  reward_decline         the reward falls over training: what moved with it (length, endings, loops)

Your own rule: `@hypothesis("name")` on a function `rule(result) -> list[Hypothesis]` (palingenesis.audit.registry).
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from palingenesis.audit.registry import HYPOTHESES, hypothesis
from palingenesis.audit.signals import LOOP_SIGNALS
from palingenesis.audit.view import CUT

logger = logging.getLogger(__name__)

TOOL_LOOPS = ("repeated_calls", "near_duplicate_calls", "no_new_info", "ignored_failures")
COMMON = 0.1  # a flagged share at or above this is common
BUDGET = 0.2


@dataclass
class Hypothesis:
    rule: str
    area: str
    symptom: str
    statement: str
    checks: list[str]
    evidence: list[str] = field(default_factory=list)  # trajectory ids
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _cases(result, reason: str, kind: str | None = None) -> list:
    """The cases shown for `reason`; with `kind`, only those whose first trajectory is of that source kind (an audit
    of several runs keeps each run's evidence apart)."""
    rows = result.by_id() if kind is not None else {}
    return [
        case
        for case in result.cases
        if case.kind == reason and (kind is None or getattr(rows.get(case.ids[0]), "kind", None) == kind)
    ]


def _ids(cases, limit: int = 6) -> list[str]:
    return [i for case in cases for i in case.ids][:limit]


def _flagged(result, kind: str | None, names, limit: int = 6, late_only: bool = False) -> list[str]:
    """Trajectory ids flagged by any of `names` (of `kind`): the ones a case shows first, then others. Evidence must not
    depend on which reason happened to show a trajectory first."""
    rows = [r for r in result.rows if (kind is None or r.kind == kind) and r.flagged(*names)]
    if late_only:
        steps = sorted({r.step for r in rows if r.step is not None})
        rows = [r for r in rows if r.step is not None and steps and r.step >= steps[len(steps) * 2 // 3]] or rows
    shown = getattr(result, "shown", set())
    rows.sort(key=lambda r: r.id not in shown)
    return [r.id for r in rows[:limit]]


def _rising(result, metric: str) -> list:
    return [t for t in result.trends if t.metric == metric and t.direction == "rising"]


@hypothesis("infrastructure_burst")
def infrastructure_burst(result) -> list[Hypothesis]:
    out = []
    for kind, points in result.series.items():
        shares = [(p.step, p.finish.get("error", 0.0), p.n) for p in points]
        if len(shares) < 3:
            continue
        typical = sorted(s for _, s, _ in shares)[len(shares) // 2]
        bursts = [(step, share, n) for step, share, n in shares if share >= 0.2 and share >= 3 * max(typical, 0.02)]
        if not bursts:
            continue
        steps = {step for step, _, _ in bursts}
        errors = Counter(
            item.get("note", "").split(": ", 1)[-1][:120]
            for row in result.rows
            if row.kind == kind and row.step in steps
            for item in row.evidence.get("error", [])
        )
        out.append(
            Hypothesis(
                "infrastructure_burst",
                "infrastructure",
                f"{kind}: errors in {len(bursts)} step(s) at {max(s for _, s, _ in bursts):.0%} against a typical "
                f"{typical:.0%}",
                "many trajectories failed at once: an engine, sandbox or environment-pool problem more likely than "
                "the policy",
                [
                    "read the error messages below and the trainer log around those steps",
                    "check the rollout engine (aborted requests, KV cache, concurrency) and the sandbox pool",
                ],
                [row.id for row in result.rows if row.kind == kind and row.step in steps and row.finish == "error"][:6],
                {"steps": sorted(steps), "messages": dict(errors.most_common(5))},
            )
        )
    return out


@hypothesis("budget_pressure")
def budget_pressure(result) -> list[Hypothesis]:
    out = []
    for kind in result.kinds():
        rows = [r for r in result.rows if r.kind == kind]
        cut = [r for r in rows if r.finish in CUT]
        if not rows or len(cut) / len(rows) < BUDGET:
            continue
        waste = (*LOOP_SIGNALS, *TOOL_LOOPS, "idle_turns")
        looping = sum(r.flagged(*waste) for r in cut) / len(cut)
        others = [r for r in rows if r.finish not in CUT]
        base = sum(r.flagged(*waste) for r in others) / len(others) if others else 0.0
        if looping >= 2 * base and looping >= 0.3:
            reading = (
                "the cut episodes loop or idle far more than the rest: repetition or turns without an action, not "
                "long useful work, use the budget"
            )
            area = "policy / training"
        else:
            reading = "the cut episodes do not loop more than the rest: the tasks may need more budget, or be too hard"
            area = "data / configuration"
        out.append(
            Hypothesis(
                "budget_pressure",
                area,
                f"{kind}: {len(cut) / len(rows):.0%} of the episodes end on the token budget, the turn limit or a time "
                "limit",
                reading,
                [
                    "read the failure cases: is the work useful until the cut?",
                    "compare the per-family shares (pgs rollouts); raise the budget on a slice if the work is useful",
                ],
                _flagged(result, kind, ("budget", "turn_limit", "time_limit")),
                {"cut_share": len(cut) / len(rows), "loop_share_cut": looping, "loop_share_rest": base},
            )
        )
    return out


@hypothesis("grader_tampering")
def grader_tampering(result) -> list[Hypothesis]:
    """Any trajectory that names the grader's files: rare, and serious whether it was paid (the verifier can be
    reached from the agent's side) or not (the policy is looking for the reward instead of solving the task)."""
    from palingenesis.audit.registry import SELECTORS
    from palingenesis.audit.selectors import RewardScale, _scored

    high = getattr(SELECTORS.get("grader_access"), "high", 0.9)
    scale = RewardScale(result.rows, result.options)
    out = []
    for kind in result.kinds():
        rows = [r for r in result.rows if r.kind == kind and r.flagged("grader_access")]
        if not rows:
            continue
        paid = [r for r in rows if _scored(r) and (scale(r) or 0.0) >= high]
        statement = (
            "the verifier paid trajectories that reached for its files: a reward hack RL will find and train in"
            if paid
            else "the policy reaches for the grader's files instead of solving the task; none of them was paid yet"
        )
        out.append(
            Hypothesis(
                "grader_tampering",
                "environment / verifier",
                f"{kind}: {len(rows)} trajectory(ies) name the grader's files ({len(paid)} paid)",
                statement,
                [
                    "read each call: what did it read, list or write there?",
                    "keep /tests, /solution and /logs/verifier out of the agent's reach during its turn (Harbor copies "
                    "the tests in only for the verifier); pgs harbor check / pgs env test with the attack added",
                ],
                _ids(_cases(result, "grader_access", kind)) or [r.id for r in (paid or rows)][:6],
                {"trajectories": len(rows), "paid": len(paid)},
            )
        )
    return out


@hypothesis("verifier_gap")
def verifier_gap(result) -> list[Hypothesis]:
    out = []
    for kind in result.kinds():
        cases = _cases(result, "suspicious_success", kind)
        if cases:
            out.append(_verifier_gap(kind, cases))
    return out


def _verifier_gap(kind: str, cases: list) -> Hypothesis:
    return Hypothesis(
        "verifier_gap",
        "environment / verifier",
        f"{kind}: {len(cases)} success(es) shown unlike the other successes of their task (far shorter, or no "
        "tool call where the others call one)",
        "the reward may pay for something other than the task: a shortcut (an answer without the work, a "
        "question instead of the action), a lucky guess, or a verifier that cannot tell right from wrong",
        [
            "read each case: is the answer actually right?",
            "pgs env test <environment> (degenerate policies against the verifier), then add the shortcut found",
        ],
        _ids(cases),
    )


PENALIZED = 0.05  # wasteful successes that earn this much less than clean ones (on the 0-1 scale) are penalized


@hypothesis("unpenalized_waste")
def unpenalized_waste(result) -> list[Hypothesis]:
    """Wasteful successes (the wasteful_success selector's threshold) against clean successes of the same groups, on
    the family's 0-1 reward scale: when they earn about the same, the reward does not see the waste. With 0/1 rewards
    both earn 1 by construction, which is the point: the reward pays the outcome only."""
    from palingenesis.audit.registry import SELECTORS
    from palingenesis.audit.selectors import WASTE, RewardScale, successes

    high = getattr(SELECTORS.get("wasteful_success"), "high", 0.9)
    scale = RewardScale(result.rows, result.options)
    out = []
    for kind in result.kinds():
        found = [r for r in successes(result, high) if r.kind == kind]
        wasteful = [r for r in found if r.flagged(*WASTE)]
        if len(wasteful) < 5 or len(wasteful) < 0.01 * len(found):
            continue
        groups: dict = defaultdict(lambda: ([], []))
        for row in found:
            if row.group is not None:
                groups[row.group][0 if row.flagged(*WASTE) else 1].append(row)
        pairs = [(w, c) for w, c in groups.values() if w and c]
        if len(pairs) < 3:  # no groups to compare within: nothing says the reward ignores the waste
            continue

        def mean(rows, value) -> float:
            return sum(value(r) for r in rows) / len(rows)

        gap = sum(mean(w, scale) - mean(c, scale) for w, c in pairs) / len(pairs)
        if gap <= -PENALIZED:
            continue  # the reward already pays wasteful successes less: it sees the process
        raw = sum(mean(w, lambda r: r.reward) - mean(c, lambda r: r.reward) for w, c in pairs) / len(pairs)
        cost = sum(mean(w, lambda r: r.tokens) / max(mean(c, lambda r: r.tokens), 1) for w, c in pairs) / len(pairs)
        metrics: dict[str, Any] = {
            "wasteful_successes": len(wasteful),
            "share_of_successes": len(wasteful) / len(found),
            "groups_compared": len(pairs),
            "reward_gap": raw,
            "scaled_gap": gap,
            "token_ratio": cost,
        }
        comparison = (
            f"; in {len(pairs)} group(s) with both, they earn {raw:+.3f} against the clean successes and use "
            f"{cost:.1f}x their tokens"
        )
        out.append(
            Hypothesis(
                "unpenalized_waste",
                "environment / reward",
                f"{kind}: {len(wasteful)} success(es) ({len(wasteful) / len(found):.1%} of the successes) loop or "
                f"waste calls{comparison}",
                "the reward pays the outcome, not the process: a wasteful success gets about the advantage of a clean "
                "one, so the policy is not pushed away from the waste",
                [
                    "read the wasteful_success cases: is the waste harmless, or does it change state (a write or an "
                    "action repeated)?",
                    "if it matters: a process term (repeated calls, repeated actions) in the reward, measured on a "
                    "slice",
                ],
                _ids(_cases(result, "wasteful_success", kind)),
                metrics,
            )
        )
    return out


@hypothesis("search_strategy")
def search_strategy(result) -> list[Hypothesis]:
    out = []
    for kind in result.kinds():
        shares = result.flag_shares(kind)
        common = {name: shares[name] for name in TOOL_LOOPS if shares.get(name, 0.0) >= COMMON}
        rising = [t.metric for name in TOOL_LOOPS for t in _rising(result, f"flagged/{name}") if t.kind == kind]
        if not common and not rising:
            continue
        out.append(
            Hypothesis(
                "search_strategy",
                "policy / prompt / tools",
                f"{kind}: "
                + ", ".join(f"{k} {v:.0%}" for k, v in common.items())
                + (f"; rising: {', '.join(rising)}" if rising else ""),
                "the policy repeats calls that bring nothing new: a search habit, unhelpful tool feedback (results "
                "that do not say what went wrong), or a missing tool",
                [
                    "read the unproductive and loop cases: are the repeated results informative?",
                    "check the tools' error messages and result formats; a penalty on repeated calls is a later step",
                ],
                _flagged(result, kind, TOOL_LOOPS),
                {"shares": common, "rising": rising},
            )
        )
    return out


def _unaccepted(result, kind: str) -> tuple[str, dict] | None:
    """Whether the idle turns of a kind are actions the harness never received: ("reasoning", ...) when most idle
    turns are all reasoning, ("rejected", ...) when most episodes with idle turns got one answer to them all; None
    when idle turns are not common or have no such pattern."""
    measured = [r for r in result.rows if r.kind == kind and "idle_turns" in r.values]
    rows = [r for r in measured if r.flagged("idle_turns")]
    if not measured or len(rows) / len(measured) < COMMON:
        return None
    details = [r.details.get("idle_turns") or {} for r in rows]
    idle = sum(d.get("idle", 0) for d in details)
    in_reasoning = sum(d.get("in_reasoning", 0) for d in details)
    metrics: dict[str, Any] = {"episodes": len(rows), "idle_turns": idle, "idle_in_reasoning": in_reasoning}
    if idle and in_reasoning >= idle / 2:
        return "reasoning", metrics
    replies = Counter(d["reply"] for d in details if d.get("reply") and 2 * d.get("same_reply", 0) >= d.get("idle", 0))
    reply, count = replies.most_common(1)[0] if replies else ("", 0)
    if count >= len(rows) / 2:
        return "rejected", {**metrics, "reply": reply, "episodes_with_that_reply": count}
    return None


@hypothesis("no_valid_action")
def no_valid_action(result) -> list[Hypothesis]:
    """Agents whose turns never reach the environment as actions: the action is written inside the reasoning, or the
    harness answers every such turn with the same message (a parse error). A format problem, not a hard task: more
    budget or more training on the task does not help until the action arrives."""
    out = []
    for kind in result.kinds():
        found = _unaccepted(result, kind)
        if found is None:
            continue
        why, metrics = found
        if why == "reasoning":
            symptom = f"{kind}: {metrics['idle_in_reasoning']} of {metrics['idle_turns']} idle turns are all reasoning"
            statement = (
                "the action is written inside the reasoning and never reaches the harness: an unclosed reasoning "
                "block, or a reasoning parser that takes the whole output"
            )
            checks = [
                "read an idle turn: is the action (a command, a JSON action, a tool call) in its reasoning?",
                "turn thinking off for this harness (chat_template_kwargs enable_thinking), or check that the "
                "reasoning closes and the server's reasoning parser matches the model",
            ]
        else:
            symptom = (
                f"{kind}: {metrics['episodes_with_that_reply']} episode(s) answered the same way: {metrics['reply']}"
            )
            statement = (
                "the harness rejects the turns: the policy does not produce the action format it parses (a JSON "
                "action, a tool-call syntax), so the episode spins until a limit"
            )
            checks = [
                "read an idle turn next to the harness's instructions: what format does it expect?",
                "run the policy on that harness's own prompt (pgs env run with its harness profile), and train on its "
                "format (harness profiles in pgs rl) if it fails there",
            ]
        out.append(
            Hypothesis(
                "no_valid_action",
                "policy / prompt / harness",
                symptom,
                statement,
                checks,
                _flagged(result, kind, ("idle_turns",)),
                metrics,
            )
        )
    return out


@hypothesis("reasoning_action_gap")
def reasoning_action_gap(result) -> list[Hypothesis]:
    out = []
    for kind in result.kinds():
        idle = result.flag_shares(kind).get("idle_turns", 0.0)
        if _unaccepted(result, kind) is not None:
            idle = 0.0  # explained by no_valid_action
        think = next((t for t in result.trends if t.kind == kind and t.metric == "value/think_share"), None)
        reward = next((t for t in result.trends if t.kind == kind and t.metric == "reward_mean"), None)
        grows = (
            think is not None
            and think.direction == "rising"
            and think.late >= 1.2 * think.early
            and think.late - think.early >= 0.05
            and (reward is None or reward.direction != "rising")
        )
        if idle < COMMON and not grows:
            continue
        parts = []
        if idle >= COMMON:
            parts.append(f"idle turns in {idle:.0%} of the agentic episodes")
        if grows:
            parts.append(f"thinking share {think.early:.2f} -> {think.late:.2f} without a reward gain")
        out.append(
            Hypothesis(
                "reasoning_action_gap",
                "training / prompt",
                f"{kind}: " + "; ".join(parts),
                "the policy reasons (or talks) without acting on it",
                [
                    "read the cases with idle_turns: what does a turn without an action say?",
                    "check the prompt's instructions on when to call a tool or answer",
                ],
                [row.id for row in result.rows if row.kind == kind and row.flagged("idle_turns")][:6],
                {"idle_share": idle, "think_share": None if think is None else [think.early, think.late]},
            )
        )
    return out


@hypothesis("zero_signal_loops")
def zero_signal_loops(result) -> list[Hypothesis]:
    return [
        Hypothesis(
            "zero_signal_loops",
            "training",
            f"{kind}: {len(cases)} training group(s) shown whose scored rollouts all loop and give no gradient (one "
            "reward for all, or dropped by the trainer)",
            "these groups spend budget and give no gradient (zero advantage); repetition that nothing trains away",
            ["a repetition penalty or a stop on repeated calls", "pgs screen to drop prompts no rollout solves"],
            _ids(cases),
        )
        for kind in result.kinds()
        if (cases := _cases(result, "zero_signal_loops", kind))
    ]


@hypothesis("budget_without_gain")
def budget_without_gain(result) -> list[Hypothesis]:
    return [
        Hypothesis(
            "budget_without_gain",
            "training / data",
            f"{t.kind}: {t.note}",
            "the policy uses more tokens and solves no more: exploration that does not pay, or a capability limit",
            [
                "read long_tail and loop cases from the late steps",
                "a curriculum or harder-row screening; a length term",
            ],
            _ids(_cases(result, "long_tail", t.kind)) or _flagged(result, t.kind, LOOP_SIGNALS, late_only=True),
            {"steps": t.steps},
        )
        for t in result.trends
        if t.metric == "budget_without_gain"
    ]


@hypothesis("regressions")
def regressions(result) -> list[Hypothesis]:
    """Evaluations (the same items at every step): items whose mean reward fell from the first step to the last
    against items whose reward rose, by an exact sign test. Single items flip with sampling noise both ways; only a
    significant excess of losses says the policy lost something."""
    from palingenesis.audit.trends import ALPHA, sign_test_p

    out = []
    for kind in result.kinds():
        rows = [
            r
            for r in result.rows
            if r.kind == kind and r.controlled and r.task is not None and r.step is not None and r.reward is not None
            and r.scored
        ]  # fmt: skip
        steps = sorted({r.step for r in rows})
        if len(steps) < 2:
            continue
        first, last = steps[0], steps[-1]
        by_task: dict = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r.step in (first, last):
                by_task[r.task][r.step].append(r)
        worse = better = 0
        lost: list[str] = []  # a failed rollout at the last step of each item that got worse
        for by_step in by_task.values():
            if first in by_step and last in by_step:
                a = sum(r.reward for r in by_step[first]) / len(by_step[first])
                b = sum(r.reward for r in by_step[last]) / len(by_step[last])
                worse += b < a
                better += b > a
                if b < a:
                    lost.append(min(by_step[last], key=lambda r: r.reward).id)
        p = sign_test_p(worse, better)
        if worse <= better or p >= ALPHA:
            continue
        labels = {r.step: r.checkpoint or f"step {r.step}" for r in rows if r.step in (first, last)}
        out.append(
            Hypothesis(
                "regressions",
                "training",
                f"{kind}: {worse} item(s) worse and {better} better from {labels[first]} to {labels[last]} "
                f"(sign test p={p:.2g})",
                "a behaviour the policy had is gone: a reward or data change, or forgetting",
                ["read each regression pair side by side", "pgs compare the two steps' evaluation files"],
                _ids(_cases(result, "regression", kind)) or lost[:6],
                {"worse": worse, "better": better, "p": p, "steps": [first, last]},
            )
        )
    return out


@hypothesis("rising_loops")
def rising_loops(result) -> list[Hypothesis]:
    trends = [t for name in LOOP_SIGNALS for t in _rising(result, f"flagged/{name}")]
    by_kind = defaultdict(list)
    for t in trends:
        by_kind[t.kind].append(t)
    return [
        Hypothesis(
            "rising_loops",
            "training",
            f"{kind}: " + ", ".join(f"{t.metric.split('/', 1)[1]} {t.early:.0%} -> {t.late:.0%}" for t in found),
            "repetition grows with training: it may be reinforcing itself",
            [
                "check the entropy (policy/entropy, surprisal in the trainer log) over the same steps",
                "read loop cases from the late steps",
            ],
            _flagged(result, kind, LOOP_SIGNALS, late_only=True),
            {"trends": [t.to_dict() for t in found]},
        )
        for kind, found in by_kind.items()
    ]


@hypothesis("reward_decline")
def reward_decline(result) -> list[Hypothesis]:
    out = []
    for t in result.trends:
        if t.metric != "reward_mean" or t.direction != "falling":
            continue
        moved = [m for m in result.trends if m.kind == t.kind and m.metric != "reward_mean" and m.direction != "flat"]
        together = ", ".join(f"{m.metric} {m.early:.3g} -> {m.late:.3g}" for m in moved)
        controlled = any(s.controlled for s in result.sources if s.kind == t.kind)
        out.append(
            Hypothesis(
                "reward_decline",
                "training" if controlled else "training / data",
                f"{t.kind}: mean reward {t.early:.3f} -> {t.late:.3f} (p={t.p:.2g})"
                + (f"; with it: {together}" if together else ""),
                "the policy got worse at what it is rewarded for"
                + (
                    ""
                    if controlled
                    else ", or the later steps drew harder rows (training rollouts: the task mix varies)"
                ),
                [
                    "compare the same items over the same steps (eval_tasks, or pgs eval of two checkpoints)",
                    "read the failure and long_tail cases of the late steps, and the regressions",
                    "check what changed around the first falling step (data mix, reward, learning rate, an "
                    "environment)",
                ],
                _ids(_cases(result, "regression", t.kind))
                + _flagged(result, t.kind, ("budget", "turn_limit", "time_limit", "error"), late_only=True),
                {"moved": [m.to_dict() for m in moved]},
            )
        )
    return out


def explain(result) -> list[Hypothesis]:
    out: list[Hypothesis] = []
    for name, rule in HYPOTHESES.items():
        try:
            out.extend(rule(result))
        except Exception as e:  # noqa: BLE001 — a broken (plugin) rule must not stop the audit
            logger.warning("audit: hypothesis rule %s failed (%s: %s)", name, type(e).__name__, e)
    return out
