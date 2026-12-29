#!/usr/bin/env python3
"""Read the rollout dumps of an RL or on-policy distillation run (logging.dump_trajectories).

Reports what the policy does, not what the loss says:
    - how episodes end: stop / length (token budget) / turns (turn limit) / env_done / error
    - rewards and their components, zero-variance groups (RL); the sampled KL to the teacher (OPD)
    - tool calls: error rate and latency per tool
    - repetition loops (the text repeats itself, or one call is made 3+ times)
    - the slowest turns and tool calls, the worst trajectories (lowest reward, longest, highest KL)
    - the course of these over the dumped steps, and why rollouts failed
    - alarms when a share crosses its threshold (exit code 1)

Usage:
    pgs rollouts --dir outputs/rl                     # the run's output_dir or its rollouts/ directory
    pgs rollouts --dir outputs/rl --since 200 --json  # dumped steps >= 200, as JSON
    pgs rollouts --dir outputs/rl --threshold loop_share=0.05
    pgs rollouts --dir outputs/rl --show 20-0-3       # one trajectory: prompt, turns, calls and their results
"""

import heapq
import math
import re
import shlex
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from rich.console import Console
from rich.text import Text

from palingenesis import terminal
from palingenesis._help import Parser

# Alarm thresholds: a share above its value is an issue (--threshold name=value overrides one).
THRESHOLDS = {
    "length_share": 0.2,  # episodes cut by the token budget (rollout.max_completion_tokens, max_model_len)
    "turns_share": 0.2,  # episodes cut by the turn limit (env.max_turns)
    "error_share": 0.02,  # rollouts that failed (left out of training)
    "loop_share": 0.1,  # trajectories with a repetition loop
    "tool_error_rate": 0.3,  # failed tool calls (bad names or arguments, timeouts, exceptions) per call
    "zero_variance_share": 0.5,  # RL: dumped groups whose rollouts all got the same reward (no signal)
}
EXPLAIN = {
    "length_share": "episodes hit the token budget: raise the budget, or penalise length (loss.overlong_*)",
    "turns_share": "episodes hit the turn limit: the policy does not finish; read the worst trajectories",
    "error_share": "rollouts failed (environment, sandbox or parser errors): see info.error in the dump",
    "loop_share": "repetition loops: see the loop rows of the AGENTS.md decision tree",
    "tool_error_rate": "tool calls fail: check the per-tool table (schemas, arguments, timeouts)",
    "zero_variance_share": "most groups carry no signal: tasks too easy or too hard for the policy",
}

# Printed under an alarm whose text points to a file that an installed package does not have
LOOP_SETTINGS = (
    "settings against loops: data.loop_recovery, data.reasoning_loop_recovery (SFT); onset_branches, error_patterns "
    "of an agent_traces source (distillation)"
)
STEP_ROWS = 8  # rows of the by-step table: more dumped steps are merged into ranges


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def _summary(values: list[float]) -> dict:
    if not values:
        return {}
    return {
        "n": len(values),
        "mean": sum(values) / len(values),
        "p50": _percentile(values, 0.5),
        "p95": _percentile(values, 0.95),
        "max": max(values),
    }


def _ends(text: str) -> str:
    text = text.strip()
    return text if len(text) <= 300 else text[:150] + " ... " + text[-150:]


def _last_text(record: dict) -> str | None:
    for turn in reversed(record.get("turns") or []):
        if isinstance(turn.get("content"), str) and turn["content"]:
            return _ends(turn["content"])
    return None


def _last_reasoning(record: dict) -> str | None:
    """The reasoning of a last turn that has no answer: _last_text is then an earlier turn's, or nothing."""
    last = (record.get("turns") or [{}])[-1]
    reasoning = last.get("reasoning_content")
    return _ends(reasoning) if isinstance(reasoning, str) and not last.get("content") else None


class _Top:
    """The k records with the largest key, kept as small summaries."""

    def __init__(self, k: int):
        self.k, self.heap, self.count = k, [], 0

    def add(self, key: float, item: dict) -> None:
        self.count += 1
        entry = (key, self.count, item)
        if len(self.heap) < self.k:
            heapq.heappush(self.heap, entry)
        elif key > self.heap[0][0]:
            heapq.heapreplace(self.heap, entry)

    def items(self) -> list[dict]:
        return [item for _, _, item in sorted(self.heap, key=lambda e: (-e[0], e[1]))]


def _is_reward(record: dict, finish: str) -> bool:
    return isinstance(record.get("reward"), int | float) and record.get("scored", True) and finish != "error"


class Details:
    """What only the printed report shows, collected by `analyze`: the JSON report keeps its keys."""

    def __init__(self):
        self.limits: dict[str, float] = {}
        self.steps: dict[int, dict] = {}
        self.errors: dict[str, list] = {}  # why rollouts failed -> [count, the last one's trajectory_id]
        self.reasoning: dict[str, str] = {}  # trajectory_id -> its last turn's reasoning, when that turn has no answer
        self.examples: dict[tuple[str, str], str] = {}  # (role or "", alarm) -> the last trajectory that counts for it

    def add(self, r: dict, finish: str, tokens: int) -> None:
        ident, info = r.get("trajectory_id"), r.get("info")
        if finish == "error":
            why = str((info.get("error") if isinstance(info, dict) else None) or "(no reason in the dump)")
            error = self.errors.setdefault(terminal.shorten(why, 300), [0, None])
            error[0], error[1] = error[0] + 1, ident
        if ident and (reasoning := _last_reasoning(r)):
            self.reasoning[ident] = reasoning
        counts_for = {
            "length_share": finish == "length",
            "turns_share": finish == "turns",
            "error_share": finish == "error",
            "loop_share": r.get("loop"),
            "tool_error_rate": r.get("tool_errors"),
            "zero_variance_share": r.get("kept") is False,
        }
        for name, counts in counts_for.items():
            if counts and ident:
                self.examples["", name] = self.examples[r.get("role") or "", name] = ident
        if r.get("step") is None:
            return
        step = self.steps.setdefault(
            r["step"], {"n": 0, "finish": Counter(), "sums": Counter(), "rewards": [], "k1": [], "prompts": set()}
        )
        if "group" in r:
            step["prompts"].add((r.get("rank", 0), r["group"]))
        step["n"] += 1
        step["finish"][finish] += 1
        for key, value in (("loops", bool(r.get("loop"))), ("calls", r.get("tool_calls") or 0),
                           ("errors", r.get("tool_errors") or 0), ("tokens", tokens)):  # fmt: skip
            step["sums"][key] += value
        if _is_reward(r, finish):
            step["rewards"].append(r["reward"])
        if isinstance(r.get("k1_mean"), int | float):
            step["k1"].append(r["k1_mean"])

    def example(self, alarms: list[str]) -> tuple[str, str] | None:
        """(alarm, trajectory_id) of the first alarm that has a trajectory to read."""
        for alarm in alarms:
            for (role, name), ident in self.examples.items():
                label = f"role {role}: {name}" if role else name
                if alarm.startswith(f"{label} "):
                    return label, ident
        return None


def analyze(records, top: int = 5, thresholds: dict | None = None, details: Details | None = None) -> dict:
    """The report of an iterable of trajectory records (palingenesis.rollouts.read_records)."""
    limits = {**THRESHOLDS, **(thresholds or {})}
    if details is not None:
        details.limits = limits
    n = 0
    steps, trainers = set(), Counter()
    finishes: Counter = Counter()
    rewards: list[float] = []
    components: dict[str, list[float]] = defaultdict(list)
    groups: dict[tuple, bool] = {}  # (step, rank, group) -> kept (RL)
    loops = 0
    # scenarios (multi-role RL): the same counts per role
    roles: dict[str, dict] = defaultdict(lambda: {"n": 0, "finish": Counter(), "loops": 0, "rewards": [], "tokens": 0})
    calls = errors = 0
    tools: dict[str, dict] = defaultdict(lambda: {"calls": 0, "errors": 0, "seconds": []})
    output_tokens: list[float] = []
    turn_seconds: list[float] = []
    k1: list[float] = []
    by_step: dict[int, Counter] = defaultdict(Counter)  # for the last third of the steps
    slow_turns, slow_calls = _Top(top), _Top(top)
    lowest, longest, highest_k1 = _Top(top), _Top(top), _Top(top)
    for r in records:
        n += 1
        step = r.get("step")
        steps.add(step)
        trainers[r.get("trainer", "rl")] += 1
        finish = r.get("finish") or "unknown"
        finishes[finish] += 1
        ident = {"step": step, "trajectory_id": r.get("trajectory_id"), "finish": finish}
        tokens = r.get("gen_ai.usage.output_tokens") or 0
        output_tokens.append(tokens)
        if details is not None:
            details.add(r, finish, tokens)
        if "group" in r and "kept" in r:
            groups[(step, r.get("rank", 0), r["group"])] = bool(r["kept"])
        if r.get("loop"):
            loops += 1
        if step is not None:
            by_step[step].update(n=1, loop_share=bool(r.get("loop")), calls=r.get("tool_calls") or 0,
                                 tool_errors=r.get("tool_errors") or 0, **{f"{finish}_share": 1})  # fmt: skip
        role = roles[r["role"]] if r.get("role") else None
        if role is not None:
            role["n"] += 1
            role["finish"][finish] += 1
            role["loops"] += bool(r.get("loop"))
            role["tokens"] += tokens
            if _is_reward(r, finish):
                role["rewards"].append(r["reward"])
        reward = r.get("reward")
        if _is_reward(r, finish):
            rewards.append(reward)
            lowest.add(-reward, {**ident, "reward": reward, "tokens": tokens, "text": _last_text(r)})
        for name, value in (r.get("rewards") or {}).items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                components[name].append(float(value))
        if isinstance(r.get("k1_mean"), int | float):
            k1.append(r["k1_mean"])
            highest_k1.add(r["k1_mean"], {**ident, "k1_mean": r["k1_mean"], "tokens": tokens, "text": _last_text(r)})
        longest.add(tokens, {**ident, "tokens": tokens, "reward": reward, "text": _last_text(r)})
        calls += r.get("tool_calls") or 0
        errors += r.get("tool_errors") or 0
        for i, turn in enumerate(r.get("turns") or []):
            seconds = turn.get("duration_s")
            if isinstance(seconds, int | float):
                turn_seconds.append(seconds)
                slow_turns.add(
                    seconds, {**ident, "turn": i, "seconds": seconds, "tokens": turn.get("gen_ai.usage.output_tokens")}
                )
            for call in turn.get("tool_calls") or []:
                name = call.get("gen_ai.tool.name") or "(unnamed)"
                tool = tools[name]
                tool["calls"] += 1
                tool["errors"] += bool(call.get("error"))
                if isinstance(call.get("duration_s"), int | float):
                    tool["seconds"].append(call["duration_s"])
                    slow_calls.add(
                        call["duration_s"], {**ident, "turn": i, "tool": name, "seconds": call["duration_s"]}
                    )
    if not n:
        return {"status": "NO_DATA", "trajectories": 0, "alarms": ["no trajectory records found"]}

    shares = {f"{k}_share": v / n for k, v in finishes.items()}
    report: dict = {
        "trajectories": n,
        "steps": [min(s for s in steps if s is not None), max(s for s in steps if s is not None)]
        if any(s is not None for s in steps)
        else None,
        "dumped_steps": len(steps),
        "trainer": dict(trainers),
        "finish": {k: round(v / n, 4) for k, v in finishes.most_common()},
        "loop_share": round(loops / n, 4),
        "output_tokens": _summary(output_tokens),
    }
    values = {**shares, "loop_share": loops / n}
    if rewards:
        report["reward"] = _summary(rewards)
        report["reward_components"] = {k: _summary(v)["mean"] for k, v in sorted(components.items())}
    if groups:
        zero = sum(not kept for kept in groups.values()) / len(groups)
        report["groups"] = len(groups)
        report["zero_variance_share"] = round(zero, 4)
        values["zero_variance_share"] = zero
    if k1:
        report["k1_mean"] = _summary(k1)
    if calls or tools:
        report["tool_calls"] = calls or sum(t["calls"] for t in tools.values())
        rate = errors / max(report["tool_calls"], 1)
        report["tool_error_rate"] = round(rate, 4)
        values["tool_error_rate"] = rate
        report["tools"] = {
            name: {
                "calls": t["calls"],
                "error_rate": round(t["errors"] / t["calls"], 4),
                **({"seconds": _summary(t["seconds"])} if t["seconds"] else {}),
            }
            for name, t in sorted(tools.items(), key=lambda kv: -kv[1]["calls"])
        }
    if turn_seconds:
        report["turn_seconds"] = _summary(turn_seconds)
    if roles:
        report["roles"] = {
            name: {
                "trajectories": role["n"],
                "finish": {k: round(v / role["n"], 4) for k, v in role["finish"].most_common()},
                "loop_share": round(role["loops"] / role["n"], 4),
                "output_tokens_mean": round(role["tokens"] / role["n"], 1),
                **({"reward_mean": round(sum(role["rewards"]) / len(role["rewards"]), 4)} if role["rewards"] else {}),
            }
            for name, role in sorted(roles.items())
        }
        for name, role in roles.items():  # the same limits per role: one role's failure hides in the pooled shares
            values[f"{name}.length_share"] = role["finish"]["length"] / role["n"]
            values[f"{name}.loop_share"] = role["loops"] / role["n"]
    report["slowest_turns"] = slow_turns.items()
    report["slowest_tool_calls"] = slow_calls.items()
    report["worst"] = {
        "lowest_reward": lowest.items(),
        "longest": longest.items(),
        **({"highest_k1": highest_k1.items()} if k1 else {}),
    }
    alarms = [
        f"{name} {values[name]:.3f} > {limit:g}: {EXPLAIN[name]}"
        for name, limit in limits.items()
        if name in values and values[name] > limit
    ]
    for role in sorted(roles):
        for key in ("length_share", "loop_share"):
            value = values.get(f"{role}.{key}", 0.0)
            if key in limits and value > limits[key]:
                alarms.append(f"role {role}: {key} {value:.3f} > {limits[key]:g}: {EXPLAIN[key]}")
    late = _last_third(by_step, groups)
    if late:
        report["last_third"] = late
        for name in ("length_share", "turns_share", "error_share", "loop_share", "zero_variance_share"):
            found = late["shares"].get(name)
            if found and found["low"] > limits[name] and not values.get(name, 0.0) > limits[name]:
                a, b = late["steps"]
                alarms.append(
                    f"last third: {name} {found['share']:.3f} > {limits[name]:g} (steps {a} to {b}, {found['of']}, at "
                    f"least {found['low']:.3f} at 95%; {values.get(name, 0.0):.3f} over the whole run): {EXPLAIN[name]}"
                )
    report["alarms"] = alarms
    report["status"] = "ISSUES" if alarms else "HEALTHY"
    return report


def _last_third(by_step: dict[int, Counter], groups: dict[tuple, bool]) -> dict:
    """The shares of the latest third of the dumped steps, which the steps before it would hide in the pooled ones.
    `low`: the lower end of the 95% interval, counting prompts where they are known: the rollouts of one prompt are
    not independent. Empty with fewer than 3 steps."""
    from palingenesis.evalstats import wilson_interval

    steps = sorted(by_step)
    if len(steps) < 3:
        return {}
    late = steps[-(len(steps) // 3) :]
    sums = sum((by_step[s] for s in late), Counter())
    kept = [k for (step, *_), k in groups.items() if step in set(late)]
    units = len(kept) or sums["n"]
    of = terminal.count(units, "prompt") if kept else terminal.count(units, "rollout")

    def share(value: float) -> dict:
        return {"share": round(value, 4), "low": round(wilson_interval(round(value * units), units)[0], 4), "of": of}

    names = ("length_share", "turns_share", "error_share", "loop_share")
    shares = {name: share(sums[name] / sums["n"]) for name in names}
    if kept:
        shares["zero_variance_share"] = share(sum(not k for k in kept) / len(kept))
    return {"steps": [late[0], late[-1]], "trajectories": sums["n"], "prompts": len(kept) or None, "shares": shares}


DISTRIBUTION = [("", "left"), ("mean", "right"), ("p50", "right"), ("p95", "right"), ("max", "right"), ("n", "right")]


def _spread(name: str, summary: dict, spec: str) -> list[str]:
    """One row of the distributions table."""
    return [name, *(format(summary[k], spec) for k in ("mean", "p50", "p95", "max")), f"{summary['n']:,}"]


def _shares(finish: dict, limits: dict | None = None) -> str:
    return ", ".join(f"{k} {v:.1%}{_limit(limits or {}, f'{k}_share')}" for k, v in finish.items())


def _limit(limits: dict, name: str) -> str:
    return f" (limit {limits[name] * 100:g}%)" if name in limits else ""


def _alarm_name(alarm: str) -> str:
    """loop_share, or role solver: loop_share."""
    return alarm.partition(" > ")[0].rpartition(" ")[0]


def _verdict(alarms: list[str]) -> Text:
    if not alarms:
        return Text.assemble(("HEALTHY", terminal.GOOD), ", no alarms")
    count = f"{len(alarms)} alarm{'s' if len(alarms) > 1 else ''}"
    names = ", ".join(map(_alarm_name, alarms))
    return Text.assemble(("ISSUES", terminal.WARN), f", {count}: {names} (explained at the end)")


def _print_steps(console: Console, steps: dict[int, dict]) -> None:
    """One row per dumped step, or per range of steps when there are many."""
    numbers = sorted(steps)
    if len(numbers) < 2:
        return
    rows = min(len(numbers), STEP_ROWS)
    ranges = [numbers[i * len(numbers) // rows : (i + 1) * len(numbers) // rows] for i in range(rows)]
    finishes = [k for k, _ in sum((s["finish"] for s in steps.values()), Counter()).most_common()]
    has = {key: any(s[key] for s in steps.values()) for key in ("rewards", "k1", "prompts")}
    has["calls"] = any(s["sums"]["calls"] for s in steps.values())
    table = []
    for part in ranges:
        parts = [steps[number] for number in part]
        n = sum(s["n"] for s in parts)
        finish = sum((s["finish"] for s in parts), Counter())
        sums = sum((s["sums"] for s in parts), Counter())
        row = [str(part[0]) if len(part) == 1 else f"{part[0]}-{part[-1]}", f"{n:,}"]
        if has["prompts"]:
            row.append(f"{sum(len(s['prompts']) for s in parts):,}")
        for key in ("rewards", "k1"):
            values = [v for s in parts for v in s[key]]
            if has[key]:
                row.append(f"{sum(values) / len(values):.3f}" if values else "-")
        row += [f"{finish[k] / n:.1%}" for k in finishes]
        row.append(f"{sums['loops'] / n:.1%}")
        if has["calls"]:
            row.append(f"{sums['errors'] / sums['calls']:.1%}" if sums["calls"] else "-")
        table.append([*row, f"{sums['tokens'] / n:,.0f}"])
    names = ["steps", "n", *(["prompts"] if has["prompts"] else []), *(["reward"] if has["rewards"] else []), *(["KL"] if has["k1"] else []), *finishes, "loops"]
    names += [*(["tool errors"] if has["calls"] else []), "tokens"]
    terminal.heading(console, "By step (shares of episodes, means)")
    terminal.table(console, [(name, "right") for name in names], table)
    course = [sum(s["rewards"]) / len(s["rewards"]) for _, s in sorted(steps.items()) if s["rewards"]]
    if len(course) > 1:
        console.print()
        terminal.facts(
            console, [("Reward by step", f"{course[0]:.3f} {terminal.sparkline(course)} {course[-1]:.3f}")]
        )


def _print_errors(console: Console, errors: dict[str, list]) -> None:
    if not errors:
        return
    terminal.heading(console, f"Failed rollouts: {sum(count for count, _ in errors.values()):,}")
    ranked = sorted(errors.items(), key=lambda e: -e[1][0])
    rows = [(f"{count:,}", str(ident), terminal.visible(why)) for why, (count, ident) in ranked[:5]]
    terminal.table(console, [("count", "right"), ("last one", "left"), ("error", "left")], rows)
    if len(ranked) > 5:
        terminal.paragraph(
            console, f"... {len(ranked) - 5:,} more errors (info.error in the dump)", style=terminal.QUIET
        )


def _print_worst(console: Console, report: dict, details: Details) -> None:
    printed: dict[str, str] = {}  # text -> the trajectory it stands under

    def text_line(ident: str, text: str, label: str = "") -> None:
        shown = label + terminal.visible(text)
        again = f"{label}same text as {printed.get(text)} above"
        if text in printed and len(again) < len(shown):
            shown = again
        printed.setdefault(text, ident)
        terminal.paragraph(console, shown, indent=4, style=terminal.QUIET)

    rewards = [reward for s in details.steps.values() for reward in s["rewards"]]
    below = ""
    if rewards:
        highest = max(rewards)
        under = sum(r < highest for r in rewards)
        below = f" ({under:,} of {len(rewards):,} below the maximum, {highest:.4g})"
        if not under:  # a list of the best ones would say the opposite of its heading
            below = f": none below the maximum, {highest:.4g}; some of them"
    for name, key, field in (
        (f"Lowest reward{below}", "lowest_reward", "reward"),
        ("Longest", "longest", "tokens"),
        ("Highest sampled KL to the teacher, per token", "highest_k1", "k1_mean"),
    ):
        worst = report["worst"].get(key)
        if not worst:
            continue
        terminal.heading(console, name)
        label = {"tokens": "tokens", "k1_mean": "KL"}.get(field, field)
        for (text, reasoning), group in _same_text(worst, details):  # what they say is under the last of them
            for t in group:
                value = t[field]
                shown = f"{value:.4g}" if isinstance(value, float) else f"{value:,}"
                tokens = "" if field == "tokens" else f", {t['tokens']:,} tokens"
                terminal.paragraph(console, f"{label} {shown}  {t['trajectory_id']} ({t['finish']}{tokens})")
            ident = group[-1]["trajectory_id"]
            every = f"all {len(group)}: " if len(group) > 1 else ""
            if text:
                text_line(ident, text, every)
            if reasoning:
                text_line(ident, reasoning, f"{every}last turn, reasoning without an answer: ")


def _same_text(worst: list[dict], details: Details) -> list[tuple[tuple[str, str], list[dict]]]:
    """The trajectories in their order, those next to each other that say the same thing together."""
    return [
        (said, list(group))
        for said, group in groupby(
            worst, lambda t: (t.get("text") or "", details.reasoning.get(t["trajectory_id"]) or "")
        )
    ]


def print_report(report: dict, console: Console | None = None, details: Details | None = None) -> None:
    console = console or terminal.make_console()
    details = details or Details()
    if report["status"] == "NO_DATA":
        terminal.result(console, [f"WARNING: {report['alarms'][0]}"])
        return
    limits, steps = details.limits, report.get("steps")
    span = f"steps {steps[0]:,} to {steps[1]:,}" if steps else "no step numbers"
    facts: list[tuple[str, str | Text]] = [
        ("Verdict", _verdict(report["alarms"])),
        ("Episodes", f"{report['trajectories']:,} trajectories, {span}, {report['dumped_steps']:,} dumped"),
        ("Finish", _shares(report["finish"], limits)),
        ("Loops", f"{report['loop_share']:.1%}{_limit(limits, 'loop_share')}"),
    ]
    if "zero_variance_share" in report:
        share = f"{report['zero_variance_share']:.1%} of {report['groups']:,}{_limit(limits, 'zero_variance_share')}"
        facts.append(("Zero-variance groups", f"{share}: no training signal"))
    if late := report.get("last_third"):
        a, b = late["steps"]
        names = [n for n, v in late["shares"].items() if v["share"] > 0 or n in ("length_share", "loop_share")]
        shown = ", ".join(f"{n.removesuffix('_share').replace('_', ' ')} {late['shares'][n]['share']:.1%}" for n in names)
        facts.append(("Last third", f"steps {a:,} to {b:,}, {late['shares']['length_share']['of']}: {shown}"))
    terminal.facts(console, facts)
    if report.get("roles"):
        terminal.heading(console, "Roles")
        rows = [
            [name, f"{r['trajectories']:,}", f"{r['loop_share']:.1%}",
             f"{r['reward_mean']:.3f}" if "reward_mean" in r else "-", _shares(r["finish"])]
            for name, r in report["roles"].items()
        ]  # fmt: skip
        columns = [("role", "left"), ("sessions", "right"), ("loops", "right"), ("reward", "right"), ("finish", "left")]
        terminal.table(console, columns, rows)
    _print_steps(console, details.steps)
    _print_errors(console, details.errors)
    terminal.heading(console, "Distributions")
    spreads = [
        ("output tokens", report["output_tokens"], ",.0f"),
        ("reward", report.get("reward"), ".3f"),
        ("sampled KL to the teacher, per token", report.get("k1_mean"), ".4g"),
        ("generation per turn, seconds", report.get("turn_seconds"), ".2f"),
    ]
    terminal.table(console, DISTRIBUTION, [_spread(name, s, spec) for name, s, spec in spreads if s])
    if report.get("reward_components"):
        terminal.heading(console, "Reward components (mean)")
        terminal.facts(console, [(name, f"{mean:.3f}") for name, mean in report["reward_components"].items()])
    if "tools" in report:
        errors = f"{report['tool_error_rate']:.1%} errors{_limit(limits, 'tool_error_rate')}"
        terminal.heading(console, f"Tools: {report['tool_calls']:,} calls, {errors}")
        rows = []
        for name, t in list(report["tools"].items())[:15]:
            seconds = t.get("seconds")
            timing = [f"{seconds[k]:.3g}s" for k in ("p50", "p95", "max")] if seconds else ["-"] * 3
            rows.append([name, f"{t['calls']:,}", f"{t['error_rate']:.1%}", *timing])
        columns = [("tool", "left"), *((h, "right") for h in ("calls", "errors", "p50", "p95", "max"))]
        terminal.table(console, columns, rows)
        if len(report["tools"]) > 15:
            terminal.paragraph(console, f"... {len(report['tools']) - 15} more tools (--json has all)", style=terminal.QUIET)
    if report["slowest_turns"]:
        terminal.heading(console, "Slowest turns (generation, without the tools' time)")
        rows = [
            (f"{t['seconds']:.2f}s", "-" if t["tokens"] is None else f"{t['tokens']:,}", str(t["turn"]),
             str(t["trajectory_id"]))
            for t in report["slowest_turns"]
        ]  # fmt: skip
        columns = [("generation", "right"), ("tokens", "right"), ("turn", "right"), ("trajectory", "left")]
        terminal.table(console, columns, rows)
    if report["slowest_tool_calls"]:
        terminal.heading(console, "Slowest tool calls")
        rows = [
            (f"{t['seconds']:.2f}s", str(t["tool"]), str(t["turn"]), str(t["trajectory_id"]))
            for t in report["slowest_tool_calls"]
        ]
        columns = [("time", "right"), ("tool", "left"), ("turn", "right"), ("trajectory", "left")]
        terminal.table(console, columns, rows)
    _print_worst(console, report, details)
    rows = f"{report['trajectories']:,} trajectories"
    terminal.result(console, [f"WARNING: {alarm}" for alarm in report["alarms"]] or [f"OK: No alarms in {rows}."])
    if any(_alarm_name(alarm).endswith("loop_share") for alarm in report["alarms"]):
        terminal.paragraph(console, LOOP_SETTINGS, indent=4)


def _print_next(console: Console, report: dict, details: Details, directory: Path) -> None:
    """The commands to go on with: one trajectory to read, and the audit of the run."""
    worst = [t for rows in report["worst"].values() for t in rows if t["trajectory_id"]]
    found = details.example(report["alarms"]) or (("", worst[0]["trajectory_id"]) if worst else None)
    steps = []
    if found:
        why = "one trajectory" + (f" ({found[0]}):" if found[0] else ":")
        steps.append((why, f"pgs rollouts --dir {shlex.quote(str(directory))} --show {found[1]}"))
    run = directory.parent if directory.name == "rollouts" else directory
    out = shlex.quote(str(run / "audit"))
    why = "what changed over the steps, and which trajectories to read:"
    steps.append((why, f"pgs audit {shlex.quote(str(directory))} --out {out}"))
    terminal.next_steps(console, steps)


def _why_empty(directory: Path, filters: str) -> str:
    from palingenesis.rollouts import dump_files

    if not directory.is_dir():
        return f"no such directory: {directory}"
    files = dump_files(directory)
    if not files:
        return (
            "no dump files (steps_*.jsonl.gz) here: a run writes them with logging.dump_trajectories: N, every N steps"
        )
    count = f"{len(files):,} dump file{'s' if len(files) > 1 else ''}"
    held = f"{count} for steps {files[0][0]:,} to {max(last for _, last, _ in files):,}"
    return f"{held}, no trajectory with {filters}" if filters else f"{held}, without a trajectory in them"


def _show(directory: Path, ident: str, as_json: bool) -> int:
    """Print one trajectory: Markdown with long texts cut, or its whole record as JSON."""
    from palingenesis.audit.render import render_trajectory
    from palingenesis.audit.view import from_dump
    from palingenesis.rollouts import read_records

    step, rank, _ = map(int, ident.split("-"))
    records = [r for r in read_records(directory, [step]) if r.get("rank", 0) == rank]
    # records of the unversioned format have no id: their place in the step, as pgs audit names them
    named = {r.get("trajectory_id") or f"{step}-{rank}-{n}": r for n, r in enumerate(records)}
    if ident not in named:
        there = f"it has {len(named):,}, {next(iter(named))} to {list(named)[-1]}" if named else "nothing dumped there"
        print(
            f"pgs rollouts: error: no trajectory {ident} in {directory} (step {step}, rank {rank}: {there})", file=sys.stderr
        )
        return 1
    if as_json:
        print(terminal.strict_json_dumps(named[ident], indent=2, ensure_ascii=False, default=str))
        return 0
    console = terminal.make_console()
    terminal.markdown(console, render_trajectory(from_dump(named[ident])))
    command = f"pgs rollouts --dir {shlex.quote(str(directory))} --show {ident} --json"
    terminal.next_steps(console, [("the whole record, no text cut:", command)])
    return 0


def main(argv: list[str] | None = None):

    from palingenesis.rollouts import dump_files, read_records

    parser = Parser(prog="pgs rollouts", description="Read RL / on-policy distillation rollout dumps")
    parser.add_argument("--dir", required=True, help="The run's output_dir, or its rollouts/ directory (`pgs rollouts DIR` is the same)")
    parser.add_argument("--since", type=int, default=0, help="Only dumped steps >= this one")
    parser.add_argument("--step", type=int, action="append", help="Only this dumped step (repeatable)")
    parser.add_argument("--top", type=int, default=5, help="Rows in each slowest / worst list")
    parser.add_argument(
        "--threshold", action="append", default=[], help=f"name=value, overrides an alarm ({', '.join(THRESHOLDS)})"
    )
    parser.add_argument("--show", metavar="ID", help="Print one trajectory, by the id the report gives (20-0-3)")
    parser.add_argument("--json", action="store_true", help="Output as JSON (for agent consumption)")
    args = parser.parse_args(argv)

    thresholds = {}
    for item in args.threshold:
        name, _, value = item.partition("=")
        if name not in THRESHOLDS:
            parser.error(f"unknown threshold {name!r} (one of {', '.join(THRESHOLDS)})")
        thresholds[name] = float(value)
    directory = Path(args.dir)
    if (directory / "rollouts").is_dir():
        directory = directory / "rollouts"
    if args.show:
        ident = args.show.rpartition(":")[2]  # pgs audit writes rl:20-0-3
        if not re.fullmatch(r"\d+-\d+-\d+", ident):
            parser.error(f"--show takes a trajectory id, <step>-<rank>-<number> (20-0-3), got {args.show!r}")
        sys.exit(_show(directory, ident, args.json))
    console = terminal.make_console(sys.stderr if args.json else None)
    if not args.json:
        terminal.title(console, "pgs rollouts", str(directory))
        if started := terminal.log_facts(console):
            terminal.facts(console, started)
        console.print()
    details = Details()
    files = dump_files(directory, args.step, args.since)
    megabytes = sum(path.stat().st_size for _, _, path in files) / 1e6
    what = "reading the dumps" + (f" ({megabytes:,.0f} MB)" if megabytes >= 1 else "")
    with terminal.progress(console, what, len(files), "files" if len(files) != 1 else "file") as on_file:
        on_file(0)
        report = analyze(
            read_records(directory, args.step, since=args.since, on_file=on_file), args.top, thresholds, details
        )
    report["directory"] = str(directory)
    if args.json:
        print(terminal.strict_json_dumps(report, indent=2, default=str))
    else:
        if not terminal.is_live(console):
            console.print()
        print_report(report, console, details)
        if report["status"] == "NO_DATA":
            filters = [f"--step {step}" for step in args.step or []] + [f"--since {args.since}"] * bool(args.since)
            terminal.paragraph(console, _why_empty(directory, " ".join(filters)))
        else:
            _print_next(console, report, details, directory)
    sys.exit(0 if report["status"] == "HEALTHY" else 1)


if __name__ == "__main__":
    main()
