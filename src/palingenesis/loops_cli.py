"""`pgs loops`: find tool-call and thinking loops, build DeLoop DPO action pairs, and check before/after evals.

    pgs loops find  runs/rl/rollouts                      # how often, where they start, how many pairs
    pgs loops pairs runs/rl/rollouts -o loops/actions.jsonl
    pgs loops check eval/base eval/fixed                  # exit 1 if loops did not fall, or the model got worse

Imports without `torch`.
"""

from __future__ import annotations

import json
import random
import shlex
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.text import Text

from palingenesis import terminal
from palingenesis._entry import describe
from palingenesis._help import Parser
from palingenesis.audit.signals import ReasoningLoop, RepeatedCalls
from palingenesis.audit.sources import CheckpointSource, DumpSource, EvalSource, Source, discover
from palingenesis.audit.view import Trajectory, _dicts, _has_media, from_dump, from_eval_sample
from palingenesis.evalstats import paired_bootstrap
from palingenesis.loops import (
    ActionLoop,
    action_loops,
    extract_reasoning,
    parse_text_tool_calls,
    rechecks,
)
from palingenesis.rollouts import read_records, turn_messages

DROP_KEYS = (
    "never_escaped",
    "missing_result",
    "text_protocol",
    "images",
    "context_rewrites",
    "same_call_at_escape",
)

_DROP_DESCRIPTIONS = {
    "never_escaped": ("loop", "never escaped (no later non-repeating tool call)"),
    "missing_result": ("turn", "tool result missing"),
    "text_protocol": ("turn", "text-protocol call without parseable arguments"),
    "images": ("episode", "contains images or non-text media"),
    "context_rewrites": ("episode", "info.context_rewrites present (history rewritten)"),
    "same_call_at_escape": ("turn", "escape turn calls the same tool and arguments"),
}

_LOW_PAIRS_WARNING = 2000


@dataclass
class _Episode:
    trajectory: Trajectory
    source_label: str
    source_dir: Path | None
    is_dump: bool
    mode: str | None
    raw_turns: list[dict[str, Any]] | None
    raw_messages: list[dict[str, Any]] | None
    prompt: list[dict[str, Any]] | None
    tools: list[dict[str, Any]] | None
    chat_template_kwargs: dict[str, Any] | None
    has_context_rewrites: bool
    has_images: bool
    task_key: str
    show_id: str


# ------------------------------------------------------------------ loading


def _episode_has_images(
    t: Trajectory,
    prompt: list[dict[str, Any]] | None,
    raw_turns: list[dict[str, Any]] | None,
    raw_messages: list[dict[str, Any]] | None,
) -> bool:
    if any(c.media for _, _, c in t.calls):
        return True
    for m in _dicts(prompt):
        if _has_media(m.get("content")):
            return True
    for m in _dicts(raw_messages):
        if _has_media(m.get("content")):
            return True
    for turn in _dicts(raw_turns):
        if _has_media(turn.get("content")):
            return True
        for c in _dicts(turn.get("tool_calls")):
            if _has_media(c.get("gen_ai.tool.call.result")):
                return True
        for o in _dicts(turn.get("observations")):
            if _has_media(o.get("content")):
                return True
    return False


def _source_label(source: Source) -> str:
    if isinstance(source, CheckpointSource) and source.checkpoint:
        return source.checkpoint
    if "@" in source.kind:
        return source.kind.split("@", 1)[1]
    if isinstance(source, DumpSource):
        d = source.directory
        return d.parent.name if d.name == "rollouts" else d.name
    return source.label


def _load_dump_episodes(source: DumpSource, label: str) -> list[_Episode]:
    out: list[_Episode] = []
    index: dict[tuple, int] = {}
    rollout_dir = source.directory.parent if source.directory.name == "rollouts" else source.directory
    for record in read_records(source.directory, kind="trajectory"):
        if not record.get("trajectory_id"):
            key = (record.get("step"), record.get("rank", 0))
            n = index[key] = index.get(key, -1) + 1
            record["trajectory_id"] = f"{key[0]}-{key[1]}-{n}"
        try:
            t = from_dump(record)
        except Exception as e:  # noqa: BLE001
            source.skipped += 1
            if not source.first_error:
                source.first_error = f"{type(e).__name__}: {e}"
            continue
        info = record.get("info") if isinstance(record.get("info"), dict) else {}
        raw_turns = record.get("turns") if isinstance(record.get("turns"), list) else None
        raw_messages: list[dict[str, Any]] | None = None
        if raw_turns is None and isinstance(record.get("messages"), list):
            prompt_len = len(t.prompt) if isinstance(t.prompt, list) else 0
            raw_messages = [m for m in record["messages"][prompt_len:] if isinstance(m, dict)]
        tools = info.get("tools") if isinstance(info.get("tools"), list) else None
        ctk = info.get("chat_template_kwargs") if isinstance(info.get("chat_template_kwargs"), dict) else None
        prompt = t.prompt if isinstance(t.prompt, list) else None
        out.append(
            _Episode(
                trajectory=t,
                source_label=label,
                source_dir=rollout_dir,
                is_dump=True,
                mode=None,
                raw_turns=raw_turns,
                raw_messages=raw_messages,
                prompt=prompt,
                tools=tools,
                chat_template_kwargs=ctk,
                has_context_rewrites=bool(info.get("context_rewrites")),
                has_images=_episode_has_images(t, prompt, raw_turns, raw_messages),
                task_key=t.task or t.meta.get("prompt_key") or t.id,
                show_id=str(record.get("trajectory_id") or t.id),
            )
        )
    return out


def _read_eval_summary(directory: Path, task: str, mode: str) -> dict[str, Any] | None:
    path = directory / f"{task}.{mode}.summary.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _load_eval_episodes(source: EvalSource, label: str) -> list[_Episode]:
    out: list[_Episode] = []
    for task, mode, path in source.files():
        summary = _read_eval_summary(source.directory, task, mode)
        summary_ctk = (
            summary.get("chat_template_kwargs")
            if summary and isinstance(summary.get("chat_template_kwargs"), dict)
            else None
        )
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    sample = json.loads(line)
                    if not isinstance(sample, dict):
                        raise ValueError(f"a sample is a JSON object, got {type(sample).__name__}")
                    t = from_eval_sample(sample, task=task, mode=mode, step=source.step, checkpoint=source.checkpoint)
                except Exception as e:  # noqa: BLE001
                    source.skipped += 1
                    if not source.first_error:
                        source.first_error = f"{type(e).__name__}: {e}"
                    continue
                raw_messages = (
                    sample.get("messages") if isinstance(sample.get("messages"), list) and sample["messages"] else None
                )
                prompt = (
                    sample.get("prompt")
                    if isinstance(sample.get("prompt"), list)
                    else (t.prompt if isinstance(t.prompt, list) else None)
                )
                tools = sample.get("tools") if isinstance(sample.get("tools"), list) else None
                ctk = (
                    sample.get("chat_template_kwargs")
                    if isinstance(sample.get("chat_template_kwargs"), dict)
                    else summary_ctk
                )
                out.append(
                    _Episode(
                        trajectory=t,
                        source_label=label,
                        source_dir=source.directory,
                        is_dump=False,
                        mode=mode,
                        raw_turns=None,
                        raw_messages=raw_messages,
                        prompt=prompt,
                        tools=tools,
                        chat_template_kwargs=ctk,
                        has_context_rewrites=False,
                        has_images=_episode_has_images(t, prompt, None, raw_messages),
                        task_key=t.task or t.meta.get("prompt_key") or t.id,
                        show_id=t.id,
                    )
                )
    return out


def _load_generic_episodes(source: Source, label: str) -> list[_Episode]:
    out: list[_Episode] = []
    for t in source.trajectories():
        info = t.meta.get("info") if isinstance(t.meta.get("info"), dict) else {}
        tools = (
            t.meta.get("tools")
            if isinstance(t.meta.get("tools"), list)
            else (info.get("tools") if isinstance(info.get("tools"), list) else None)
        )
        ctk = (
            t.meta.get("chat_template_kwargs")
            if isinstance(t.meta.get("chat_template_kwargs"), dict)
            else (info.get("chat_template_kwargs") if isinstance(info.get("chat_template_kwargs"), dict) else None)
        )
        prompt = t.prompt if isinstance(t.prompt, list) else None
        out.append(
            _Episode(
                trajectory=t,
                source_label=label,
                source_dir=getattr(source, "directory", None),
                is_dump=False,
                mode=None,
                raw_turns=None,
                raw_messages=None,
                prompt=prompt,
                tools=tools,
                chat_template_kwargs=ctk,
                has_context_rewrites=bool(info.get("context_rewrites")),
                has_images=_episode_has_images(t, prompt, None, None),
                task_key=t.task or t.meta.get("prompt_key") or t.id,
                show_id=t.id,
            )
        )
    return out


def _load_episodes(paths: list[str | Path]) -> tuple[list[_Episode], list[Source]]:
    sources = discover(paths)
    episodes: list[_Episode] = []
    for source in sources:
        label = _source_label(source)
        if isinstance(source, DumpSource):
            episodes.extend(_load_dump_episodes(source, label))
        elif isinstance(source, EvalSource):
            episodes.extend(_load_eval_episodes(source, label))
        else:
            episodes.extend(_load_generic_episodes(source, label))
    if not episodes:
        raise ValueError("no trajectories found in the given paths")
    if all(not ep.trajectory.has_content for ep in episodes):
        raise ValueError(
            "no content in dump (logging.dump_content: false): arguments and results are required to detect loops"
        )
    return episodes, sources


# ------------------------------------------------------------------ shared pair extraction


def _has_unparseable_text_protocol(raw_turn: dict[str, Any], tools: list[dict[str, Any]] | None) -> bool:
    """True when a dump turn has a tool call with missing arguments that cannot be reconstructed
    from `<tool_call>...</tool_call>` markup via `parse_text_tool_calls`."""
    raw_calls = _dicts(raw_turn.get("tool_calls"))
    if not raw_calls:
        return False
    missing_indices = [k for k, c in enumerate(raw_calls) if c.get("gen_ai.tool.call.arguments") is None]
    if not missing_indices:
        return False
    source_text = raw_turn.get("raw_content") or raw_turn.get("content") or ""
    reconstructed = parse_text_tool_calls(source_text, tools) if isinstance(source_text, str) else []
    for k in missing_indices:
        if k >= len(reconstructed) or "arguments" not in reconstructed[k]:
            return True
    return False


def _group_messages_by_turn(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    turns: list[list[dict[str, Any]]] = []
    for m in _dicts(messages):
        if m.get("role") == "assistant":
            turns.append([m])
        elif turns:
            turns[-1].append(m)
    return turns


def _messages_from_trajectory(t: Trajectory) -> list[list[dict[str, Any]]]:
    out: list[list[dict[str, Any]]] = []
    for turn in t.turns:
        msg: dict[str, Any] = {"role": "assistant", "content": turn.content or ""}
        if turn.reasoning:
            msg["reasoning_content"] = turn.reasoning
        results: list[dict[str, Any]] = []
        for k, call in enumerate(turn.calls):
            ident = f"call_{turn.index}_{k}"
            try:
                args: Any = json.loads(call.arguments) if call.arguments else {}
            except ValueError:
                args = call.arguments
            msg.setdefault("tool_calls", []).append(
                {"id": ident, "type": "function", "function": {"name": call.name, "arguments": args}}
            )
            results.append({"role": "tool", "tool_call_id": ident, "content": call.result or ""})
        obs = [{"role": "user", "content": text} for text in turn.observations]
        out.append([msg, *results, *obs])
    return out


def _episode_turn_messages(ep: _Episode) -> list[list[dict[str, Any]]]:
    if ep.raw_turns is not None:
        return [turn_messages(turn, tools=ep.tools) for turn in ep.raw_turns if isinstance(turn, dict)]
    if ep.raw_messages is not None:
        return _group_messages_by_turn(ep.raw_messages)
    return _messages_from_trajectory(ep.trajectory)


def _extract_pairs_from_episodes(
    episodes: list[_Episode],
    *,
    max_per_loop: int = 2,
    chat_template_kwargs: dict[str, Any] | None = None,
    require_template_kwargs: bool = False,
) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, Any]]:
    """Shared DeLoop pair extractor used by both `pgs loops find` and `pgs loops pairs` so their
    pair counts and drop counts always match identically."""
    tagged_pairs: list[tuple[str, dict[str, Any]]] = []
    dropped: dict[str, int] = {k: 0 for k in DROP_KEYS}
    from_loops = 0

    for ep in episodes:
        t = ep.trajectory
        if not t.has_content:
            continue
        loops = action_loops(t)
        if not loops:
            continue
        if ep.has_context_rewrites:
            dropped["context_rewrites"] += 1
            continue
        if ep.has_images:
            dropped["images"] += 1
            continue

        turn_msgs = _episode_turn_messages(ep)
        for loop in loops:
            # Check unparseable text-protocol calls on the repeating turns before counting never_escaped
            if ep.raw_turns is not None and any(
                _has_unparseable_text_protocol(ep.raw_turns[idx], ep.tools)
                for idx in loop.repeats
                if idx < len(ep.raw_turns)
            ):
                dropped["text_protocol"] += 1
                continue
            if loop.escape is None:
                dropped["never_escaped"] += 1
                continue
            loop_contributed = False
            for turn in loop.repeats[:max_per_loop]:
                if ep.raw_turns is not None and (
                    any(
                        _has_unparseable_text_protocol(ep.raw_turns[idx], ep.tools)
                        for idx in range(min(turn + 1, len(ep.raw_turns)))
                    )
                    or (
                        loop.escape < len(ep.raw_turns)
                        and _has_unparseable_text_protocol(ep.raw_turns[loop.escape], ep.tools)
                    )
                ):
                    dropped["text_protocol"] += 1
                    continue
                if any(c.result is None for c in t.turns[turn].calls):
                    dropped["missing_result"] += 1
                    continue
                if {c.key for c in t.turns[turn].calls} == {c.key for c in t.turns[loop.escape].calls}:
                    dropped["same_call_at_escape"] += 1
                    continue
                if (
                    turn >= len(turn_msgs)
                    or loop.escape >= len(turn_msgs)
                    or not turn_msgs[turn]
                    or not turn_msgs[loop.escape]
                ):
                    continue
                ctk = chat_template_kwargs if chat_template_kwargs is not None else ep.chat_template_kwargs
                if require_template_kwargs and ctk is None:
                    raise ValueError(
                        "no chat_template_kwargs recorded in dump or eval samples: pass "
                        "--chat_template_kwargs '{\"enable_thinking\": true}' (or '{\"enable_thinking\": false}') "
                        "so pairs are rendered exactly as the model saw them"
                    )
                history = [m for msg_list in turn_msgs[:turn] for m in msg_list]
                row: dict[str, Any] = {
                    "prompt": [*(ep.prompt or []), *history],
                    "chosen": turn_msgs[loop.escape][:1],
                    "rejected": turn_msgs[turn][:1],
                    "tools": ep.tools,
                    "loop": {"id": t.id, "turn": turn, "escape": loop.escape},
                }
                if ctk is not None:
                    row["chat_template_kwargs"] = ctk
                tagged_pairs.append((ep.task_key, row))
                loop_contributed = True
            if loop_contributed:
                from_loops += 1

    meta = {
        "pairs": len(tagged_pairs),
        "from_loops": from_loops,
        "never_escaped": dropped["never_escaped"],
        "dropped": dropped,
    }
    return tagged_pairs, meta


def extract_pairs_from_sources(
    paths: list[str | Path],
    *,
    max_per_loop: int = 2,
    min_count: int = 3,
    chat_template_kwargs: dict[str, Any] | None = None,
    require_template_kwargs: bool = False,
) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, Any]]:
    """Load trajectories from `paths` via `audit.sources.discover` and extract DeLoop DPO pairs."""
    del min_count  # kept for caller symmetry; pair extraction follows DeLoop's action_loops rule
    episodes, _ = _load_episodes(paths)
    return _extract_pairs_from_episodes(
        episodes,
        max_per_loop=max_per_loop,
        chat_template_kwargs=chat_template_kwargs,
        require_template_kwargs=require_template_kwargs,
    )


# ------------------------------------------------------------------ pgs loops find


def _short_call(call) -> str:
    try:
        args = json.loads(call.arguments) if call.arguments else {}
    except ValueError:
        args = {}
    if isinstance(args, dict):
        for key in ("command", "cmd", "script"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                text = " ".join(val.split())
                return text if len(text) <= 44 else text[:41] + "..."
        for key in ("path", "file_path", "filepath", "file"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                text = f"{call.name} {val.strip()}"
                return text if len(text) <= 44 else text[:41] + "..."
    raw = f"{call.name}({call.arguments})" if call.arguments else call.name
    raw = " ".join(raw.split())
    return raw if len(raw) <= 44 else raw[:41] + "..."


def _has_text(t: Trajectory) -> bool:
    return any(
        bool(turn.content.strip() or turn.reasoning.strip() or extract_reasoning(turn.content, turn.reasoning).strip())
        for turn in t.turns
    )


def _worst_loop_entry(ep: _Episode, loops: list[ActionLoop], repeat_count: int) -> dict[str, Any]:
    t = ep.trajectory
    if loops:
        worst = max(loops, key=lambda lp: (len(lp.repeats), -lp.turn))
        first_turn = worst.turn
        escape = worst.escape
        call_desc = _short_call(t.turns[first_turn].calls[0]) if t.turns[first_turn].calls else "(call)"
        count = max(repeat_count, len(worst.repeats) + 1)
    else:
        first_turn = 0
        escape = None
        call_desc = _short_call(t.calls[0][2]) if t.calls else "(call)"
        count = repeat_count
    status = f"escaped at turn {escape}" if escape is not None else "never escaped"
    return {
        "id": ep.show_id,
        "trajectory_id": t.id,
        "turn": first_turn,
        "call": call_desc,
        "count": count,
        "escape": escape,
        "status": status,
        "source_dir": str(ep.source_dir) if ep.is_dump and ep.source_dir else None,
    }


def _summarize_group(episodes: list[_Episode], *, min_count: int, top: int) -> dict[str, Any]:
    rep_signal = RepeatedCalls(min_count=min_count)
    think_signal = ReasoningLoop()

    episodes_with_tools = 0
    episodes_with_text = 0
    tool_loops = 0
    solved_total = solved_loops = 0
    failed_total = failed_loops = 0
    thinking_loops = 0
    start_turns: list[int] = []
    turns_in_looping = 0
    turns_after_loop = 0
    ends = {"escaped": 0, "turn_limit": 0, "token_limit": 0, "gave_up": 0}
    candidates: list[dict[str, Any]] = []

    for ep in episodes:
        t = ep.trajectory
        if not t.has_content:
            continue
        has_tools = t.tool_calls > 0
        if has_tools:
            episodes_with_tools += 1
        has_txt = _has_text(t)
        if has_txt:
            episodes_with_text += 1

        think_m = think_signal(t)
        if think_m and think_m.flagged:
            thinking_loops += 1

        if not has_tools:
            continue
        rep_m = rep_signal(t)
        is_loop = bool(rep_m and rep_m.flagged)
        if t.scored and t.reward is not None:
            if t.reward >= 0.5:
                solved_total += 1
                solved_loops += int(is_loop)
            else:
                failed_total += 1
                failed_loops += int(is_loop)
        if not is_loop:
            continue

        tool_loops += 1
        loops = action_loops(t)
        if loops:
            first_turn = loops[0].turn
        elif rep_m and rep_m.evidence and rep_m.evidence[0].turn is not None:
            first_turn = rep_m.evidence[0].turn
        else:
            first_turn = 0
        start_turns.append(first_turn)
        turns_in_looping += len(t.turns)
        turns_after_loop += max(0, len(t.turns) - first_turn)

        if loops and loops[-1].escape is not None:
            ends["escaped"] += 1
        elif t.finish == "turns":
            ends["turn_limit"] += 1
        elif t.finish == "length":
            ends["token_limit"] += 1
        else:
            ends["gave_up"] += 1

        candidates.append(_worst_loop_entry(ep, loops, int(rep_m.value) if rep_m else min_count))

    _, pair_meta = _extract_pairs_from_episodes(episodes, max_per_loop=2, require_template_kwargs=False)
    candidates.sort(key=lambda item: (-item["count"], item["turn"], item["id"]))
    tool_loop_share = tool_loops / episodes_with_tools if episodes_with_tools else 0.0
    thinking_loop_share = thinking_loops / episodes_with_text if episodes_with_text else 0.0
    loop_share = tool_loop_share if episodes_with_tools else thinking_loop_share
    return {
        "episodes_with_tools": episodes_with_tools,
        "episodes_with_text": episodes_with_text,
        "loops": tool_loops,
        "tool_loop_share": tool_loop_share,
        "loop_share": loop_share,
        "solved_loop_share": (solved_loops / solved_total) if solved_total else None,
        "failed_loop_share": (failed_loops / failed_total) if failed_total else None,
        "median_start_turn": statistics.median(start_turns) if start_turns else None,
        "turns_after_loop_share": (turns_after_loop / turns_in_looping) if turns_in_looping else 0.0,
        "ends": ends,
        "thinking_loops": thinking_loops,
        "thinking_loop_share": thinking_loop_share,
        "pairs": pair_meta["pairs"],
        "from_loops": pair_meta["from_loops"],
        "never_escaped": pair_meta["never_escaped"],
        "dropped": pair_meta["dropped"],
        "top": candidates[:top],
    }


def _find_groups(episodes: list[_Episode]) -> list[tuple[str, list[_Episode]]]:
    labels = list(dict.fromkeys(ep.source_label for ep in episodes))
    modes = list(dict.fromkeys(ep.mode for ep in episodes if ep.mode is not None))
    by_group: dict[str, list[_Episode]] = defaultdict(list)
    if len(labels) > 1 and modes:
        for ep in episodes:
            key = f"{ep.source_label} [{ep.mode}]" if ep.mode else ep.source_label
            by_group[key].append(ep)
    elif len(labels) > 1:
        for ep in episodes:
            by_group[ep.source_label].append(ep)
    elif len(modes) > 1:
        for ep in episodes:
            by_group[ep.mode or "default"].append(ep)
    else:
        key = modes[0] if modes else (labels[0] if labels else "all")
        by_group[key] = episodes
    return list(by_group.items())


def find_loops(paths: list[str | Path], *, min_count: int = 3, top: int = 5) -> dict[str, Any]:
    episodes, _ = _load_episodes(paths)
    overall = _summarize_group(episodes, min_count=min_count, top=top)
    grouped = _find_groups(episodes)
    groups = {name: _summarize_group(eps, min_count=min_count, top=top) for name, eps in grouped}
    return {**overall, "min_count": min_count, "groups": groups}


def _fmt_pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def _print_find_single(console: terminal.Console, report: dict[str, Any]) -> None:
    ep_tools = report["episodes_with_tools"]
    ep_text = report["episodes_with_text"]
    loops = report["loops"]
    loop_line = f"{loops:,} ({_fmt_pct(report['tool_loop_share'])})" if ep_tools else "0 (no tool calls)"
    if report["solved_loop_share"] is not None:
        loop_line += f"   solved {_fmt_pct(report['solved_loop_share'])}"
    if report["failed_loop_share"] is not None:
        loop_line += f"   failed {_fmt_pct(report['failed_loop_share'])}"

    facts: list[tuple[str, str]] = [
        ("episodes", f"{ep_tools:,} with tool calls, {ep_text:,} with text"),
        ("loops", loop_line),
    ]
    if report["median_start_turn"] is not None:
        med = report["median_start_turn"]
        med_str = f"{med:.0f}" if med == int(med) else f"{med:.1f}"
        facts.append(
            ("starts", f"turn {med_str} (median), {report['turns_after_loop_share']:.0%} of the turns come after it")
        )
    ends = report["ends"]
    if loops:
        facts.append(
            (
                "ends",
                f"escaped {ends['escaped']:,} · turn limit {ends['turn_limit']:,} · "
                f"token limit {ends['token_limit']:,} · gave up {ends['gave_up']:,}",
            )
        )
    facts.append(
        (
            "thinking",
            f"{report['thinking_loops']:,} ({_fmt_pct(report['thinking_loop_share'])})" if ep_text else "0 (no text)",
        )
    )
    facts.append(
        (
            "pairs",
            f"{report['pairs']:,} from {report['from_loops']:,} loops · "
            f"{report['never_escaped']:,} loops never escaped, so they give none",
        )
    )
    terminal.facts(console, facts)


def _print_find_comparison(console: terminal.Console, groups: dict[str, dict[str, Any]]) -> None:
    names = list(groups.keys())
    cols = [("metric", "left"), *[(name, "right") for name in names]]

    def row(label: str, fn) -> list[str]:
        return [label, *[fn(groups[name]) for name in names]]

    rows = [
        row("episodes (tools)", lambda g: f"{g['episodes_with_tools']:,}"),
        row("episodes (text)", lambda g: f"{g['episodes_with_text']:,}"),
        row(
            "loops", lambda g: f"{g['loops']:,} ({_fmt_pct(g['tool_loop_share'])})" if g["episodes_with_tools"] else "-"
        ),
        row("solved loops", lambda g: _fmt_pct(g["solved_loop_share"])),
        row("failed loops", lambda g: _fmt_pct(g["failed_loop_share"])),
        row("median start turn", lambda g: "-" if g["median_start_turn"] is None else f"{g['median_start_turn']:.4g}"),
        row("turns after loop", lambda g: f"{g['turns_after_loop_share']:.0%}" if g["loops"] else "-"),
        row("escaped", lambda g: f"{g['ends']['escaped']:,}"),
        row("turn limit", lambda g: f"{g['ends']['turn_limit']:,}"),
        row("token limit", lambda g: f"{g['ends']['token_limit']:,}"),
        row("gave up", lambda g: f"{g['ends']['gave_up']:,}"),
        row(
            "thinking loops",
            lambda g: (
                f"{g['thinking_loops']:,} ({_fmt_pct(g['thinking_loop_share'])})" if g["episodes_with_text"] else "-"
            ),
        ),
        row("pairs", lambda g: f"{g['pairs']:,} ({g['from_loops']:,} loops)"),
        row("never escaped", lambda g: f"{g['never_escaped']:,}"),
    ]
    terminal.table(console, cols, rows)


def _print_find(console: terminal.Console, report: dict[str, Any], fail_over: float | None) -> None:
    groups = report["groups"]
    if len(groups) > 1:
        _print_find_comparison(console, groups)
    else:
        _print_find_single(console, report)

    top = report["top"]
    if top:
        console.print()
        rows = [
            (item["id"], f"turn {item['turn']}", item["call"], f"x{item['count']}, {item['status']}") for item in top
        ]
        terminal.table(
            console,
            [("id", "left"), ("turn", "left"), ("call", "left"), ("repeat", "left")],
            rows,
        )
        first_dump = next((item for item in top if item.get("source_dir")), None)
        if first_dump is not None:
            console.print(
                f"read one: pgs rollouts --dir {shlex.quote(first_dump['source_dir'])} --show {shlex.quote(first_dump['id'])}"
            )

    if fail_over is not None:
        share = report["loop_share"]
        if share > fail_over:
            terminal.result(console, [f"CRITICAL: loop share {share:.1%} is above --fail_over {fail_over:.1%}."])
        else:
            terminal.result(console, [f"OK: loop share {share:.1%} is at or below --fail_over {fail_over:.1%}."])


# ------------------------------------------------------------------ pgs loops pairs


def _n(count: int, noun: str) -> str:
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


def _print_pairs(console: terminal.Console, report: dict[str, Any]) -> None:
    facts: list[tuple[str, str]] = [
        ("Pairs", f"{report['pairs']:,} from {report['from_loops']:,} escaped loops"),
    ]
    dropped = report["dropped"]
    active = []
    zero = []
    for reason in DROP_KEYS:
        count = dropped.get(reason, 0)
        noun, why = _DROP_DESCRIPTIONS[reason]
        if count:
            active.append(("Dropped", f"{_n(count, noun)}: {why}"))
        else:
            zero.append(f"0 {noun}s: {why}")
    facts.extend(active)
    if zero:
        facts.append(("Not dropped" if active else "Dropped", "; ".join(zero)))
    facts.append(("Output", f"{report['output']} ({_n(report['train_pairs'], 'pair')})"))
    if "eval_output" in report:
        facts.append(("Eval output", f"{report['eval_output']} ({_n(report['eval_pairs'], 'pair')}, task-disjoint)"))
    terminal.facts(console, facts)

    if not report["pairs"]:
        terminal.result(console, ["CRITICAL: No pairs produced."])
        return
    issues: list[str] = []
    if report["pairs"] < _LOW_PAIRS_WARNING:
        issues.append(
            f"WARNING: only {report['pairs']:,} pairs (< {_LOW_PAIRS_WARNING:,}; DeLoop used ~8,000 for 8B and "
            "~2,300 for larger models) — consider collecting more rollouts."
        )
    if not report["train_pairs"]:
        issues.append("WARNING: every pair went to the eval split; the train output file is empty.")
    if not issues:
        issues.append(f"OK: {_n(report['pairs'], 'pair')} written.")
    terminal.result(console, issues)
    terminal.next_steps(
        console,
        [
            (
                "train on them (plain DPO, sft_weight: 0.0):",
                f"pgs train --config configs/loops_actions.yaml --data.dataset {shlex.quote(report['output'])}",
            )
        ],
    )


# ------------------------------------------------------------------ pgs loops check


_SAMPLING_TOP_KEYS = ("k", "template")
_SAMPLING_SUB_KEYS = ("temperature", "top_p", "top_k", "max_tokens")


def _load_eval_folder(directory: Path, label: str) -> dict[tuple[str, str], dict[str, Any]]:
    if not directory.is_dir():
        raise ValueError(f"{label} folder does not exist: {directory}")
    src = EvalSource(label=label, kind="eval", controlled=True, directory=directory)
    files = src.files()
    if not files:
        raise ValueError(f"{label} folder has no *.samples.jsonl files: {directory}")
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for task, mode, path in files:
        by_item: dict[str, list[Trajectory]] = defaultdict(list)
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    sample = json.loads(line)
                except ValueError as e:
                    raise ValueError(f"{path}:{line_no}: invalid JSON ({e})") from None
                if not isinstance(sample, dict) or sample.get("id") is None:
                    raise ValueError(f"{path}:{line_no}: sample missing 'id'")
                item_id = str(sample["id"])
                t = from_eval_sample(sample, task=task, mode=mode, step=None, checkpoint=label)
                by_item[item_id].append(t)
        if not by_item:
            raise ValueError(f"{path}: no samples")
        out[(task, mode)] = {
            "items": by_item,
            "summary": _read_eval_summary(directory, task, mode),
            "path": path,
        }
    return out


def _check_sampling_match(
    task: str, mode: str, base_sum: dict[str, Any] | None, cand_sum: dict[str, Any] | None
) -> None:
    if base_sum is None or cand_sum is None:
        return
    mismatches: list[str] = []
    for key in _SAMPLING_TOP_KEYS:
        if key in base_sum or key in cand_sum:
            bv, cv = base_sum.get(key), cand_sum.get(key)
            if bv != cv:
                mismatches.append(f"{key}: base={bv!r} vs candidate={cv!r}")
    bs = base_sum.get("sampling") if isinstance(base_sum.get("sampling"), dict) else {}
    cs = cand_sum.get("sampling") if isinstance(cand_sum.get("sampling"), dict) else {}
    for key in _SAMPLING_SUB_KEYS:
        if key in bs or key in cs:
            bv, cv = bs.get(key), cs.get(key)
            if bv != cv:
                mismatches.append(f"{key}: base={bv!r} vs candidate={cv!r}")
    if mismatches:
        raise ValueError(f"{task}.{mode}: sampling settings differ ({'; '.join(mismatches)})")


def _episode_metrics(t: Trajectory, rep_signal: RepeatedCalls, think_signal: ReasoningLoop) -> dict[str, Any]:
    rep_m = rep_signal(t)
    think_m = think_signal(t)
    return {
        "tool_loop": 1.0 if (rep_m and rep_m.flagged) else 0.0,
        "thinking_loop": 1.0 if (think_m and think_m.flagged) else 0.0,
        "score": float(t.reward) if (t.scored and t.reward is not None) else None,
        "rechecks": float(rechecks(t)),
        "turns": float(len(t.turns)),
        "calls": float(t.tool_calls),
        "tokens": float(t.output_tokens),
        "truncated": 1.0 if t.finish == "length" else 0.0,
    }


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def check_evals(
    base_dir: str | Path,
    cand_dir: str | Path,
    *,
    kind: str = "auto",
    margin: float = 0.01,
    resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    if kind not in ("auto", "tools", "thinking"):
        raise ValueError(f"--kind must be one of auto, tools, thinking; got {kind!r}")
    if margin < 0:
        raise ValueError("--margin must be >= 0")

    base_data = _load_eval_folder(Path(base_dir), "base")
    cand_data = _load_eval_folder(Path(cand_dir), "candidate")

    base_keys = set(base_data)
    cand_keys = set(cand_data)
    if base_keys != cand_keys:
        parts = []
        if only_base := sorted(f"{t}.{m}" for t, m in base_keys - cand_keys):
            parts.append(f"only in base: {', '.join(only_base)}")
        if only_cand := sorted(f"{t}.{m}" for t, m in cand_keys - base_keys):
            parts.append(f"only in candidate: {', '.join(only_cand)}")
        raise ValueError(f"tasks/modes differ between base and candidate ({'; '.join(parts)})")

    rep_signal = RepeatedCalls(min_count=3)
    think_signal = ReasoningLoop()
    results: list[dict[str, Any]] = []
    any_failed = False

    for task, mode in sorted(base_keys):
        b_entry = base_data[(task, mode)]
        c_entry = cand_data[(task, mode)]
        _check_sampling_match(task, mode, b_entry["summary"], c_entry["summary"])

        b_items = b_entry["items"]
        c_items = c_entry["items"]
        b_ids, c_ids = set(b_items), set(c_items)
        if b_ids != c_ids:
            parts = []
            if only_b := sorted(b_ids - c_ids):
                shown = ", ".join(only_b[:5]) + (f" (+{len(only_b) - 5} more)" if len(only_b) > 5 else "")
                parts.append(f"only in base: {shown}")
            if only_c := sorted(c_ids - b_ids):
                shown = ", ".join(only_c[:5]) + (f" (+{len(only_c) - 5} more)" if len(only_c) > 5 else "")
                parts.append(f"only in candidate: {shown}")
            raise ValueError(f"{task}.{mode}: item IDs differ between base and candidate ({'; '.join(parts)})")

        item_ids = sorted(b_ids)
        b_per_item = [[_episode_metrics(t, rep_signal, think_signal) for t in b_items[i]] for i in item_ids]
        c_per_item = [[_episode_metrics(t, rep_signal, think_signal) for t in c_items[i]] for i in item_ids]

        any_tools = any(m["calls"] > 0 for eps in (*b_per_item, *c_per_item) for m in eps)
        effective_kind = ("tools" if any_tools else "thinking") if kind == "auto" else kind
        loop_key = "tool_loop" if effective_kind == "tools" else "thinking_loop"

        b_loop = [_mean([m[loop_key] for m in eps]) for eps in b_per_item]
        c_loop = [_mean([m[loop_key] for m in eps]) for eps in c_per_item]

        # Check 1: Loops fell
        if all(x == 0.0 for x in b_loop) and all(x == 0.0 for x in c_loop):
            loop_check: dict[str, Any] = {
                "status": "no_loops",
                "base": 0.0,
                "candidate": 0.0,
                "diff": 0.0,
                "lo": 0.0,
                "hi": 0.0,
                "p": 1.0,
            }
        else:
            boot = paired_bootstrap(b_loop, c_loop, resamples=resamples, confidence=confidence, seed=seed)
            passed = boot["hi"] < 0.0
            loop_check = {
                "status": "pass" if passed else "fail",
                "base": _mean(b_loop),
                "candidate": _mean(c_loop),
                **boot,
            }

        # Check 2: Score not worse
        paired_scores = [
            (
                _mean([m["score"] for m in be if m["score"] is not None]),
                _mean([m["score"] for m in ce if m["score"] is not None]),
            )
            for be, ce in zip(b_per_item, c_per_item)
            if any(m["score"] is not None for m in be) and any(m["score"] is not None for m in ce)
        ]
        if paired_scores:
            b_sc = [x for x, _ in paired_scores]
            c_sc = [y for _, y in paired_scores]
            boot = paired_bootstrap(b_sc, c_sc, resamples=resamples, confidence=confidence, seed=seed)
            passed = boot["lo"] >= -margin
            score_check: dict[str, Any] = {
                "status": "pass" if passed else "fail",
                "base": _mean(b_sc),
                "candidate": _mean(c_sc),
                **boot,
            }
        else:
            score_check = {"status": "skipped", "reason": "no scored items"}

        # Check 3: Healthy re-tests kept
        if not any_tools:
            recheck_check: dict[str, Any] = {"status": "skipped", "reason": "no tool calls"}
        else:
            b_rc = [_mean([m["rechecks"] for m in eps]) for eps in b_per_item]
            c_rc = [_mean([m["rechecks"] for m in eps]) for eps in c_per_item]
            boot = paired_bootstrap(b_rc, c_rc, resamples=resamples, confidence=confidence, seed=seed)
            passed = boot["hi"] >= 0.0
            recheck_check = {
                "status": "pass" if passed else "fail",
                "base": _mean(b_rc),
                "candidate": _mean(c_rc),
                **boot,
            }

        # Diagnostics (never fail)
        b_all = [m for eps in b_per_item for m in eps]
        c_all = [m for eps in c_per_item for m in eps]
        diagnostics = {}
        for dkey in ("turns", "calls", "tokens", "truncated", "thinking_loop"):
            bv = _mean([m[dkey] for m in b_all])
            cv = _mean([m[dkey] for m in c_all])
            out_key = (
                "truncated_share" if dkey == "truncated" else "thinking_loop_share" if dkey == "thinking_loop" else dkey
            )
            diagnostics[out_key] = {"base": bv, "candidate": cv, "diff": cv - bv}

        checks = {"loops_fell": loop_check, "score_not_worse": score_check, "rechecks_kept": recheck_check}
        group_passed = all(c["status"] != "fail" for c in checks.values())
        if not group_passed:
            any_failed = True
        results.append(
            {
                "task": task,
                "mode": mode,
                "kind": effective_kind,
                "items": len(item_ids),
                "passed": group_passed,
                "checks": checks,
                "diagnostics": diagnostics,
            }
        )

    return {
        "base": str(base_dir),
        "candidate": str(cand_dir),
        "kind": kind,
        "margin": margin,
        "passed": not any_failed,
        "results": results,
    }


def _status_text(status: str) -> Text:
    styles = {"pass": terminal.GOOD, "fail": terminal.BAD, "skipped": terminal.QUIET, "no_loops": terminal.QUIET}
    labels = {"pass": "PASS", "fail": "FAIL", "skipped": "SKIPPED", "no_loops": "NO LOOPS"}
    return Text(labels.get(status, status.upper()), styles.get(status, ""))


def _print_check(console: terminal.Console, report: dict[str, Any]) -> None:
    issues: list[str] = []
    for res in report["results"]:
        terminal.heading(console, f"{res['task']} [{res['mode']}] ({res['items']:,} items, kind: {res['kind']})")
        checks = res["checks"]
        rows: list[list[str | Text]] = []

        lc = checks["loops_fell"]
        if lc["status"] == "no_loops":
            rows.append(["loops fell", "0.0%", "0.0%", "0.0%", "neither side has loops", _status_text("no_loops")])
        else:
            rows.append(
                [
                    f"loops fell ({res['kind']})",
                    f"{lc['base']:.1%}",
                    f"{lc['candidate']:.1%}",
                    f"{lc['diff']:+.1%}",
                    f"[{lc['lo']:+.1%}, {lc['hi']:+.1%}]",
                    _status_text(lc["status"]),
                ]
            )
            if lc["status"] == "fail":
                issues.append(
                    f"CRITICAL: {res['task']}.{res['mode']}: loops did not fall "
                    f"({lc['base']:.1%} -> {lc['candidate']:.1%}, CI [{lc['lo']:+.1%}, {lc['hi']:+.1%}])."
                )

        sc = checks["score_not_worse"]
        if sc["status"] == "skipped":
            rows.append(["score not worse", "-", "-", "-", sc.get("reason", "skipped"), _status_text("skipped")])
        else:
            rows.append(
                [
                    f"score not worse (margin {report['margin']:g})",
                    f"{sc['base']:.4f}",
                    f"{sc['candidate']:.4f}",
                    f"{sc['diff']:+.4f}",
                    f"[{sc['lo']:+.4f}, {sc['hi']:+.4f}]",
                    _status_text(sc["status"]),
                ]
            )
            if sc["status"] == "fail":
                issues.append(
                    f"CRITICAL: {res['task']}.{res['mode']}: score regressed past -{report['margin']:g} "
                    f"({sc['base']:.4f} -> {sc['candidate']:.4f}, CI [{sc['lo']:+.4f}, {sc['hi']:+.4f}])."
                )

        rc = checks["rechecks_kept"]
        if rc["status"] == "skipped":
            rows.append(
                [
                    "re-tests kept",
                    "-",
                    "-",
                    "-",
                    f"skipped ({rc.get('reason', 'no tool calls')})",
                    _status_text("skipped"),
                ]
            )
        else:
            rows.append(
                [
                    "re-tests kept",
                    f"{rc['base']:.2f}",
                    f"{rc['candidate']:.2f}",
                    f"{rc['diff']:+.2f}",
                    f"[{rc['lo']:+.2f}, {rc['hi']:+.2f}]",
                    _status_text(rc["status"]),
                ]
            )
            if rc["status"] == "fail":
                issues.append(
                    f"CRITICAL: {res['task']}.{res['mode']}: healthy re-tests dropped "
                    f"({rc['base']:.2f} -> {rc['candidate']:.2f}, CI [{rc['lo']:+.2f}, {rc['hi']:+.2f}])."
                )

        terminal.table(
            console,
            [
                ("check", "left"),
                ("base", "right"),
                ("candidate", "right"),
                ("diff", "right"),
                ("CI / note", "left"),
                ("result", "left"),
            ],
            rows,
        )

        diag = res["diagnostics"]
        terminal.facts(
            console,
            [
                (
                    "turns / ep",
                    f"{diag['turns']['base']:.2f} -> {diag['turns']['candidate']:.2f} ({diag['turns']['diff']:+.2f})",
                ),
                (
                    "calls / ep",
                    f"{diag['calls']['base']:.2f} -> {diag['calls']['candidate']:.2f} ({diag['calls']['diff']:+.2f})",
                ),
                (
                    "tokens / ep",
                    f"{diag['tokens']['base']:.0f} -> {diag['tokens']['candidate']:.0f} ({diag['tokens']['diff']:+.0f})",
                ),
                (
                    "truncated",
                    f"{diag['truncated_share']['base']:.1%} -> {diag['truncated_share']['candidate']:.1%} "
                    f"({diag['truncated_share']['diff']:+.1%})",
                ),
                (
                    "thinking loops",
                    f"{diag['thinking_loop_share']['base']:.1%} -> {diag['thinking_loop_share']['candidate']:.1%} "
                    f"({diag['thinking_loop_share']['diff']:+.1%})",
                ),
            ],
        )

    console.print()
    if not issues:
        all_no_loops = all(r["checks"]["loops_fell"]["status"] == "no_loops" for r in report["results"])
        if all_no_loops:
            terminal.result(console, ["OK: neither side has loops; all checks passed."])
        else:
            terminal.result(console, ["OK: loops fell without regressing score or healthy re-tests."])
    else:
        terminal.result(console, issues)


# ------------------------------------------------------------------ CLI


def _parse_chat_template_kwargs(raw: str) -> dict[str, Any] | None:
    if not raw or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except ValueError as e:
        raise ValueError(f"--chat_template_kwargs is not valid JSON ({e})") from None
    if not isinstance(parsed, dict):
        raise ValueError("--chat_template_kwargs must be a JSON object, e.g. '{\"enable_thinking\": true}'")
    return parsed


def _build_parser() -> Parser:
    parser = Parser(
        prog="pgs loops",
        description="Find tool-call and thinking loops, build DPO action pairs, and check before/after evaluations.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    f = sub.add_parser("find", help="measure tool-call and thinking loops in rollouts, eval folders, or Harbor jobs")
    f.add_argument("paths", nargs="+", help="rollout dump directories, `pgs eval` folders, or Harbor jobs")
    f.add_argument("--top", type=int, default=5, help="worst loops to list")
    f.add_argument("--min_count", type=int, default=3, help="times a call must be made to count as a loop")
    f.add_argument("--fail_over", type=float, default=None, help="exit 1 when loop share is above this value")
    f.add_argument("--json", action="store_true")

    p = sub.add_parser("pairs", help="build DeLoop DPO action pairs from escaped tool-call loops")
    p.add_argument("paths", nargs="+", help="rollout dump directories, `pgs eval` folders, or Harbor jobs")
    p.add_argument("-o", "--output", required=True, help="output DPO pairs JSONL")
    p.add_argument("--max_per_loop", type=int, default=2, help="pairs per escaped loop, at most")
    p.add_argument("--eval_frac", type=float, default=0.0, help="task-disjoint eval split fraction in [0, 0.5]")
    p.add_argument("--eval_out", default="", help="held-out eval pairs JSONL (required when --eval_frac > 0)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--chat_template_kwargs",
        default="",
        help="JSON object for dumps without recorded template kwargs, e.g. '{\"enable_thinking\": true}'",
    )
    p.add_argument("--json", action="store_true")

    c = sub.add_parser("check", help="compare base and candidate `pgs eval` folders on loops, score, and re-tests")
    c.add_argument("base", help="base `pgs eval` output directory")
    c.add_argument("candidate", help="candidate `pgs eval` output directory")
    c.add_argument("--kind", choices=("auto", "tools", "thinking"), default="auto", help="which loop kind must fall")
    c.add_argument("--margin", type=float, default=0.01, help="maximum allowed score drop (lower CI end >= -margin)")
    c.add_argument("--resamples", type=int, default=10000)
    c.add_argument("--confidence", type=float, default=0.95)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--json", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    console = terminal.make_console(sys.stderr if args.json else sys.stdout)

    try:
        if args.command == "find":
            if args.min_count < 2:
                raise ValueError("--min_count must be >= 2")
            if args.top < 0:
                raise ValueError("--top must be >= 0")
            if not args.json:
                terminal.title(console, "pgs loops find", ", ".join(args.paths))
            with terminal.activity(console, "", "scanning trajectories"):
                report = find_loops(args.paths, min_count=args.min_count, top=args.top)
            code = 1 if (args.fail_over is not None and report["loop_share"] > args.fail_over) else 0
            if args.json:
                print(json.dumps(report, indent=2, ensure_ascii=False))
            else:
                console.print()
                _print_find(console, report, args.fail_over)
            return code

        if args.command == "pairs":
            if args.max_per_loop < 1:
                raise ValueError("--max_per_loop must be >= 1")
            if not 0.0 <= args.eval_frac <= 0.5:
                raise ValueError("--eval_frac must be in [0, 0.5]")
            if args.eval_frac > 0 and not args.eval_out:
                raise ValueError("--eval_frac requires --eval_out so held-out eval pairs are not discarded")
            cli_ctk = _parse_chat_template_kwargs(args.chat_template_kwargs)
            if not args.json:
                terminal.title(console, "pgs loops pairs", ", ".join(args.paths))
            with terminal.activity(console, "", "extracting action pairs"):
                tagged_pairs, meta = extract_pairs_from_sources(
                    args.paths,
                    max_per_loop=args.max_per_loop,
                    chat_template_kwargs=cli_ctk,
                    require_template_kwargs=True,
                )
            train_pairs = [row for _, row in tagged_pairs]
            eval_pairs: list[dict[str, Any]] = []
            if args.eval_frac > 0 and tagged_pairs:
                tasks = sorted({task_key for task_key, _ in tagged_pairs})
                rng = random.Random(args.seed)
                rng.shuffle(tasks)
                n_eval = max(1, int(round(len(tasks) * args.eval_frac)))
                eval_tasks = set(tasks[:n_eval])
                eval_pairs = [row for tk, row in tagged_pairs if tk in eval_tasks]
                train_pairs = [row for tk, row in tagged_pairs if tk not in eval_tasks]

            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as f:
                for row in train_pairs:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            report: dict[str, Any] = {
                **meta,
                "output": args.output,
                "train_pairs": len(train_pairs),
            }
            if args.eval_out and args.eval_frac > 0:
                eval_path = Path(args.eval_out)
                eval_path.parent.mkdir(parents=True, exist_ok=True)
                with eval_path.open("w", encoding="utf-8") as f:
                    for row in eval_pairs:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                report["eval_output"] = args.eval_out
                report["eval_pairs"] = len(eval_pairs)

            code = 0 if tagged_pairs else 1
            if args.json:
                print(json.dumps(report, indent=2, ensure_ascii=False))
            else:
                console.print()
                _print_pairs(console, report)
            return code

        # command == "check"
        if not args.json:
            terminal.title(console, "pgs loops check", f"{args.base} -> {args.candidate}")
        with terminal.activity(console, "", "comparing evaluations"):
            report = check_evals(
                args.base,
                args.candidate,
                kind=args.kind,
                margin=args.margin,
                resamples=args.resamples,
                confidence=args.confidence,
                seed=args.seed,
            )
        code = 0 if report["passed"] else 1
        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            console.print()
            _print_check(console, report)
        return code

    except (OSError, ValueError) as e:
        print(f"pgs loops: error: {describe(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
