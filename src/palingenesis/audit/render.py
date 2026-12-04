"""Trajectories as Markdown a person or an agent can read: the outcome, the flags with their evidence, then every
turn (reasoning, answer, tool calls with arguments and results), with each flag marked at the turn or call its
evidence points to. Long texts keep their head and tail; the cut says how much is left out."""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Collection
from typing import Any

from palingenesis.audit.view import Trajectory, Turn

LIMITS = {"prompt": 2000, "reasoning": 2500, "content": 3000, "arguments": 1200, "result": 1500, "observation": 800}


def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    return f"{text[:head]}\n[... {len(text) - head - tail} characters left out ...]\n{text[-tail:]}"


def _turn_size(turn: Turn) -> int:
    """The characters a turn takes once its texts are clipped to LIMITS."""
    size = min(len(turn.reasoning), LIMITS["reasoning"]) + min(len(turn.content), LIMITS["content"])
    for call in turn.calls:
        size += min(len(call.arguments), LIMITS["arguments"]) + min(len(call.result or ""), LIMITS["result"])
    return size + sum(min(len(o), LIMITS["observation"]) for o in turn.observations)


def abridge(t: Trajectory, budget: int, keep: Collection[int] = ()) -> Trajectory:
    """The trajectory with at most about `budget` characters of turns, for places that store what they are sent
    (a wandb table, a trace store): clipping bounds each text, not a session of hundreds of turns.

    A trajectory within the budget is returned as it is. Otherwise a copy keeps the turns listed in `keep` (the
    ones a flag's evidence points to), then turns from the start (two thirds of what is left) and from the end; each
    run of turns left out becomes one placeholder turn that says so, with the first index of the run, so the turns
    kept still carry their own indices and evidence still points at them. The first and the last turn always stay.
    The copy's meta["whole"] holds the real counts of turns and tool calls for the header.
    """
    sizes = [_turn_size(turn) for turn in t.turns]
    if sum(sizes) <= budget or len(t.turns) <= 2:
        return t
    last = len(t.turns) - 1
    chosen = {0, last}
    spent = sizes[0] + sizes[last]
    for position, turn in enumerate(t.turns):
        if turn.index in keep and position not in chosen and spent + sizes[position] <= budget:
            chosen.add(position)
            spent += sizes[position]
    head_budget = spent + max(0, budget - spent) * 2 // 3
    for position in range(1, last):  # from the start, up to its share
        if position not in chosen:
            if spent + sizes[position] > head_budget:
                break
            chosen.add(position)
            spent += sizes[position]
    for position in range(last - 1, 0, -1):  # from the end, with the rest
        if position not in chosen:
            if spent + sizes[position] > budget:
                break
            chosen.add(position)
            spent += sizes[position]
    turns: list[Turn] = []
    gap: list[int] = []  # positions of the run being left out

    def close_gap() -> None:
        if gap:
            first, final = t.turns[gap[0]].index, t.turns[gap[-1]].index
            which = f"turn {first}" if first == final else f"turns {first} to {final}"
            left_out = sum(sizes[p] for p in gap)
            turns.append(Turn(index=first, content=f"[... {which} left out here: {left_out} characters ...]"))
            gap.clear()

    for position, turn in enumerate(t.turns):
        if position in chosen:
            close_gap()
            turns.append(turn)
        else:
            gap.append(position)
    whole = {"turns": len(t.turns), "tool_calls": t.tool_calls}
    return dataclasses.replace(t, turns=turns, meta={**t.meta, "whole": whole})


def fence(text: str, info: str = "") -> str:
    """A fenced block that its own backticks cannot close."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    ticks = "`" * max(3, longest + 1)
    return f"{ticks}{info}\n{text}\n{ticks}"


def _pretty_arguments(arguments: str) -> str:
    try:
        return json.dumps(json.loads(arguments), indent=2, ensure_ascii=False)
    except ValueError:
        return arguments


def _marks(row) -> dict[tuple, list[str]]:
    """(turn, call or None) -> the flags whose evidence points there."""
    marks: dict[tuple, list[str]] = {}
    if row is None:
        return marks
    for name, items in row.evidence.items():
        for item in items:
            key = (item.get("turn"), item.get("call"))
            note = item.get("note") or ""
            marks.setdefault(key, []).append(f"**{name}**" + (f": {note}" if note else ""))
    return marks


def _value(value: Any) -> str:
    """A table cell: numbers short, pipes escaped and line breaks flattened (they would break the Markdown table)."""
    if isinstance(value, float):
        return f"{value:.4g}"
    text = "-" if value is None else str(value)
    return " ".join(text.split()).replace("|", "\\|")


def header(t: Trajectory, row=None) -> list[str]:
    lines = [f"# {t.id}", ""]
    whole = t.meta.get("whole") if isinstance(t.meta.get("whole"), dict) else {}  # set by abridge
    facts = [
        ("source", t.source),
        ("step", t.checkpoint or _value(t.step)),
        ("task", t.task),
        ("family", t.family),
        ("reward", _value(t.reward) + ("" if t.scored else " (not scored)")),
        ("finish", t.finish),
        ("sampled tokens", t.output_tokens),
        ("turns", whole.get("turns", len(t.turns))),
        ("tool calls", whole.get("tool_calls", t.tool_calls)),
    ]
    if whole:
        facts.append(("abridged", "some turns are left out to fit; each gap is marked where it is"))
    if t.advantage is not None:
        facts.append(("advantage", _value(t.advantage)))
    rewards = t.meta.get("rewards")
    if isinstance(rewards, dict) and rewards:
        facts.append(("reward components", ", ".join(f"{k}={_value(v)}" for k, v in rewards.items())))
    info = t.meta.get("info") if isinstance(t.meta.get("info"), dict) else {}
    for label, key in (("agent", "agent"), ("harness profile", "harness_profile"), ("cost (USD)", "cost_usd")):
        if info.get(key) not in (None, ""):
            facts.append((label, info[key]))
    if t.meta.get("failure"):
        facts.append(("failure", t.meta["failure"]))
    elif info.get("error"):
        facts.append(("error", info["error"]))
    if t.meta.get("trial_dir"):
        facts.append(("trial folder", f"`{t.meta['trial_dir']}`"))
    lines += ["| | |", "|---|---|", *(f"| {k} | {_value(v)} |" for k, v in facts if v not in (None, "")), ""]
    if row is not None and row.flags:
        lines.append("**Flags** (reasons to read, not verdicts):")
        for name in row.flags:
            items = row.evidence.get(name) or [{}]
            where = ", ".join(
                f"turn {i['turn']}" + (f" call {i['call']}" if i.get("call") is not None else "")
                for i in items
                if i.get("turn") is not None
            )
            note = items[0].get("note", "")
            lines.append(
                f"- `{name}` ({_value(row.values.get(name))})"
                + (f" at {where}" if where else "")
                + (f": {note}" if note else "")
            )
        lines.append("")
    if not t.has_content:
        lines += ["_The dump has no texts (logging.dump_content false): counts and timings only._", ""]
    return lines


def render_trajectory(t: Trajectory, row=None, level: int = 2) -> str:
    h = "#" * level
    lines = header(t, row)
    marks = _marks(row)
    if isinstance(t.prompt, list) and t.prompt:
        lines += [f"{h} Prompt", ""]
        for message in t.prompt:
            if not isinstance(message, dict):  # a malformed prompt still renders
                message = {"role": "?", "content": str(message)}
            content = message.get("content")
            text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            lines += [f"**{message.get('role', '?')}**", "", fence(clip(text or "", LIMITS["prompt"])), ""]
    for turn in t.turns:
        tokens = f" ({turn.output_tokens} tokens)" if turn.output_tokens else ""
        lines += [f"{h} Turn {turn.index}{tokens}", ""]
        for mark in marks.get((turn.index, None), []):
            lines.append(f"> ⚑ {mark}")
        if marks.get((turn.index, None)):
            lines.append("")
        if turn.reasoning:
            lines += ["**Reasoning**", "", fence(clip(turn.reasoning, LIMITS["reasoning"])), ""]
        if turn.content:
            lines += ["**Answer**", "", fence(clip(turn.content, LIMITS["content"])), ""]
        for k, call in enumerate(turn.calls):
            status = " **failed**" if call.error else ""
            timing = f" ({call.duration_s:.2f}s)" if call.duration_s is not None else ""
            lines.append(f"**Call {k}** `{call.name}`{status}{timing}")
            for mark in marks.get((turn.index, k), []):
                lines.append(f"> ⚑ {mark}")
            lines.append("")
            if call.arguments:
                lines += [fence(clip(_pretty_arguments(call.arguments), LIMITS["arguments"]), "json"), ""]
            if call.result is not None:
                lines += ["Result:", "", fence(clip(call.result, LIMITS["result"])), ""]
        for observation in turn.observations:
            lines += ["**Observation**", "", fence(clip(observation, LIMITS["observation"])), ""]
    output = t.meta.get("verifier_output")
    if isinstance(output, str) and output.strip():
        lines += [f"{h} Verifier output (its end)", "", fence(clip(output, LIMITS["observation"])), ""]
    return "\n".join(lines)


def render_case(case, trajectories: dict[str, Trajectory], rows: dict) -> str:
    """One case: a trajectory, or a pair (before, after) with a side-by-side summary first."""
    lines = [f"# {case.kind}: {case.title}", "", case.why, ""]
    if case.also:
        lines += [f"Also picked as: {', '.join(case.also)}", ""]
    present = [trajectories.get(i) for i in case.ids]
    if len(case.ids) == 2 and all(present):
        before, after = present
        lines += ["| | before | after |", "|---|---|---|"]
        for label, get in (
            ("trajectory", lambda t: t.id),
            ("step", lambda t: t.checkpoint or t.step),
            ("reward", lambda t: t.reward),
            ("finish", lambda t: t.finish),
            ("sampled tokens", lambda t: t.output_tokens),
            ("turns", lambda t: t.meta.get("whole", {}).get("turns", len(t.turns))),
            ("tool calls", lambda t: t.meta.get("whole", {}).get("tool_calls", t.tool_calls)),
            ("flags", lambda t: ", ".join(rows[t.id].flags) if t.id in rows else ""),
        ):
            lines.append(f"| {label} | {_value(get(before))} | {_value(get(after))} |")
        lines += ["", "What changed between the two: the strategy, or only the luck of the draw?", ""]
        for title, t in (("Before", before), ("After", after)):
            body = render_trajectory(t, rows.get(t.id), level=3).split("\n", 2)[-1]  # its own title is in the table
            lines += [f"## {title}: {t.id}", "", body, ""]
        return "\n".join(lines)
    for ident, t in zip(case.ids, present):
        if t is None:
            lines += [f"_{ident}: not found in the sources any more._", ""]
            continue
        lines += [f"Trajectory `{ident}`", "", render_trajectory(t, rows.get(ident), level=2).split("\n", 2)[-1], ""]
    return "\n".join(lines)
