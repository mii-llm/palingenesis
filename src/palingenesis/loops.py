"""Loop detection for tool-calling agents and reasoning/answer text.

One rule, used everywhere (`audit`, `eval`, `rollouts`, `pgs loops`, and RL loop branching):

- **Tool-call loops** (DeLoop, arXiv:2610.19376): a call repeats when the same tool, with the same canonical
  arguments, already gave the same result (ignoring timings, temporary paths, and memory addresses) since the last
  real change. A new edit resets read-only history; re-making a prior edit or an edit that changed nothing is itself
  a repeat; an unknown shell command counts as a change the first time only; image results are never compared.
  A turn repeats only if every call in it repeats. A loop starts at its first repeating turn and is escaped at the
  first later turn that makes a different, non-repeating call (a final answer without calls is not an escape).
- **Text / thinking loops** (Antidoom, Liquid AI): the same span repeated `min_repeats` (4) or more times back to
  back, covering at least `min_length` (60) characters in total, with period at most `max_period` (1,024) characters
  and at least one alphanumeric character; code blocks and Markdown tables are masked out.

Must import without `torch` (`pgs rollouts`, `pgs audit`, and `pgs loops` run in lightweight environments).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from palingenesis.audit.view import Trajectory, content_hash, from_dump, from_messages

# ------------------------------------------------------------------ what a call does

# Fallback heuristics used only when a tool schema is absent or carries no explicit mutability metadata,
# and for classifying shell commands inside a generic shell/terminal tool (whose schema is just command: str).
EDIT_TOOLS = re.compile(r"(write|edit|patch|replace|insert|create|undo|delete|remove|move)", re.I)
NOTE_TOOLS = re.compile(r"todo|plan|memory|note|think", re.I)  # write a list for the agent, not the workspace
SHELL_TOOLS = re.compile(
    r"^(bash|shell|sh|terminal|execute_bash|run_command|run_shell_command|exec|exec_command)$", re.I
)
SHELL_DESC = re.compile(r"\b(bash|shell|terminal|command[- ]line|run .*command|execute .*command)\b", re.I)
EDIT_DESC = re.compile(
    r"\b(write|edit|patch|replace|modify|create|delete|remove|insert|update|rename|move|append|save|overwrite)\b",
    re.I,
)
READ_DESC = re.compile(r"\b(read|view|list|search|find|grep|inspect|get|show|fetch|query|describe)\b", re.I)
EDIT_PARAM_KEYS = frozenset(
    {"patch", "diff", "new_str", "new_string", "new_text", "replacement", "file_text", "edits", "old_str", "old_string"}
)
PATH_PARAM_KEYS = frozenset({"path", "file_path", "filepath", "filename", "file", "target"})
VIEW_SUBCOMMANDS = frozenset({"view", "read", "get", "list", "show", "ls", "cat", "stat", "inspect"})

# commands that only read (tests count: running them does not change the code)
READ_COMMANDS = re.compile(
    r"^(cd|ls|cat|head|tail|grep|rg|find|wc|pwd|echo|which|file|stat|du|tree|diff|sort|uniq|sed -n|true"
    r"|git (status|diff|log|show|blame|branch)|(python3? -m )?pytest|npm (run )?test|cargo (test|check)|go (test|vet)"
    r"|make (test|check))\b"
)
WRITE_COMMANDS = re.compile(
    r"(^|\s)(sed -i|tee|patch|mv|cp|rm|mkdir|touch|chmod|ln|truncate|dd)\b|git (apply|checkout|stash|reset|restore|revert)"
    r"|(pip3?|npm|cargo|apt(-get)?) (install|add|i)\b|(?<![0-9&>])>{1,2}(?!&|\s*/dev/null)"
)
NO_CHANGE = re.compile(r"nothing changed|no changes (were )?made|are identical", re.I)
VOLATILE = [
    (re.compile(r"\bin \d+(\.\d+)?\s?m?s\b"), "in <time>"),  # "1 failed in 0.03s"; not "30s elapsed" (polling)
    (re.compile(r"/tmp/[\w.\-]+"), "/tmp/<path>"),
    (re.compile(r"0x[0-9a-f]{6,}"), "<address>"),
]


def _tool_index(tools: list[dict] | None) -> dict[str, dict[str, Any]]:
    """Map tool name -> normalized schema dict from an OpenAI / MCP `tools` list."""
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(tools, list):
        return out
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        if isinstance(name, str) and name:
            schema = dict(fn)
            if "annotations" not in schema and isinstance(item.get("annotations"), dict):
                schema["annotations"] = item["annotations"]
            out[name] = schema
    return out


def parse_text_tool_calls(text: str, tools: list[dict] | None = None, tokenizer: Any = None) -> list[dict[str, Any]]:
    """Reconstruct tool names and structured arguments from raw assistant output.

    Uses Hugging Face `transformers`' native `tokenizer.parse_response(text)` when a tokenizer with
    `response_schema` is provided; otherwise falls back to `palingenesis.rl.chat`'s Hermes JSON /
    Qwen XML `<tool_call>` parsers (coercing XML parameter types via `tools`). Imports without torch."""
    if not text:
        return []
    if tokenizer is not None and getattr(tokenizer, "response_schema", None) is not None:
        try:
            msg = tokenizer.parse_response(text)
        except Exception:  # noqa: BLE001 — fall back to rl.chat parser if schema parse fails
            msg = None
        if isinstance(msg, dict) and isinstance(msg.get("tool_calls"), list):
            out: list[dict[str, Any]] = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") if isinstance(tc, dict) and isinstance(tc.get("function"), dict) else tc
                if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            pass
                    out.append({"name": fn["name"], "arguments": args if isinstance(args, dict) else {}})
            if out:
                return out

    if "<tool_call>" not in text:
        return []
    from palingenesis.rl.chat import _TOOL_CALL as _CHAT_TOOL_CALL
    from palingenesis.rl.chat import _parse_hermes, _parse_xml

    schemas: dict[str, dict] = {}
    if isinstance(tools, list):
        for item in tools:
            if not isinstance(item, dict):
                continue
            fn = item.get("function") if isinstance(item.get("function"), dict) else item
            name = fn.get("name")
            if isinstance(name, str) and name:
                schemas[name] = item if "function" in item else {"type": "function", "function": fn}

    parsed: list[dict[str, Any]] = []
    for block in _CHAT_TOOL_CALL.findall(text):
        block = block.strip()
        try:
            call = _parse_xml(block, schemas) if block.startswith("<function=") else _parse_hermes(block)
        except ValueError:
            continue
        parsed.append({"name": call.name, "arguments": call.arguments})
    return parsed


def _trajectory_tools(t: Trajectory) -> dict[str, dict[str, Any]]:
    """Extract the `tools` schema index attached to a Trajectory (RL dump `info.tools` or eval sample `tools`)."""
    meta = t.meta if isinstance(t.meta, dict) else {}
    tools = meta.get("tools")
    if not isinstance(tools, list):
        info = meta.get("info") if isinstance(meta.get("info"), dict) else {}
        tools = info.get("tools")
    return _tool_index(tools)


def _is_shell_tool(name: str, schema: dict[str, Any] | None) -> bool:
    """Whether a tool executes arbitrary shell commands (determined from its schema first, name as fallback)."""
    if schema is not None:
        props = (schema.get("parameters") or {}).get("properties") or {}
        cmd_prop = next((props[k] for k in ("command", "cmd", "script") if k in props), None)
        if isinstance(cmd_prop, dict) and not cmd_prop.get("enum"):
            desc = str(schema.get("description") or "")
            if SHELL_TOOLS.match(name) or SHELL_DESC.search(desc):
                return True
        if props and not cmd_prop:
            return False
    return bool(SHELL_TOOLS.match(name))


def _shell_effect(args: dict[str, Any], error: bool) -> str:
    """Classify a shell command string: known writes -> 'edit', known read/test commands -> 'read', else 'unknown'."""
    command = next((v for k in ("command", "cmd", "script") if (v := args.get(k))), "")
    command = " ".join(command) if isinstance(command, list) else str(command)
    if WRITE_COMMANDS.search(command):
        return "read" if error else "edit"
    parts = [p.strip() for p in re.split(r"&&|\|\||[;|\n]", command) if p.strip()]
    return "read" if parts and all(READ_COMMANDS.match(p) for p in parts) else "unknown"


def _is_edit_tool(name: str, schema: dict[str, Any] | None) -> bool:
    """Whether a non-shell tool mutates the workspace (schema annotations & parameters first, name fallback)."""
    if NOTE_TOOLS.search(name):
        return False
    if schema is not None:
        annotations = schema.get("annotations") if isinstance(schema.get("annotations"), dict) else {}
        if annotations.get("readOnlyHint") is True or schema.get("read_only") is True:
            return False
        if annotations.get("readOnlyHint") is False or annotations.get("destructiveHint") is True:
            return True
        props = (schema.get("parameters") or {}).get("properties") or {}
        keys = {str(k).lower() for k in props}
        if keys & EDIT_PARAM_KEYS or ("content" in keys and bool(keys & PATH_PARAM_KEYS)):
            return True
        desc = str(schema.get("description") or "")
        if desc:
            if NOTE_TOOLS.search(desc) and not (keys & PATH_PARAM_KEYS):
                return False
            if EDIT_DESC.search(desc):
                return True
            if READ_DESC.search(desc):
                return False
    return bool(EDIT_TOOLS.search(name))


def _parse_call_args(call) -> dict[str, Any]:
    """Decode `call.arguments` JSON into a dict (empty dict on malformed or non-mapping JSON)."""
    try:
        args = json.loads(call.arguments)
    except (TypeError, ValueError):
        return {}
    return args if isinstance(args, dict) else {}


def effect(call, tool_schema: dict[str, Any] | None = None) -> str:
    """ "edit" (changed something), "read" (cannot have), or "unknown" (a command that may have).

    Uses `tool_schema` (from the dataset/dump `tools` column, including MCP `annotations.readOnlyHint`,
    parameter schemas, and descriptions) whenever available, falling back to name heuristics only when no
    schema metadata is present, and inspecting command strings only for generic shell-execution tools."""
    args = _parse_call_args(call)

    if tool_schema is not None:
        explicit = tool_schema.get("effect")
        if explicit in ("read", "edit", "unknown"):
            if explicit == "edit" and (call.error or NO_CHANGE.search(call.result or "")):
                return "read"
            return explicit

    if _is_shell_tool(call.name, tool_schema):
        return _shell_effect(args, call.error)

    if _is_edit_tool(call.name, tool_schema):
        subcmd = args.get("command")
        if isinstance(subcmd, str) and subcmd.lower() in VIEW_SUBCOMMANDS:
            return "read"
        return "read" if call.error or NO_CHANGE.search(call.result or "") else "edit"
    return "read"


def same_result(call) -> str:
    """What two results must share to be the same: the text without timings, temporary paths and addresses."""
    if call.media:
        return f"media:{id(call)}"  # an image's text does not say whether it changed
    text = call.result or ""
    for pattern, blank in VOLATILE:
        text = pattern.sub(blank, text)
    return f"{call.result is None}:{call.error}:{content_hash(text)}"


# ------------------------------------------------------------------ loops of actions


@dataclass(frozen=True)
class ActionLoop:
    turn: int  # the turn of the first repeat (0-based)
    repeats: tuple[int, ...]  # every repeating turn, until the escape
    escape: int | None  # the first later turn that does something else; None: it never did


def repeating_calls(t: Trajectory) -> list[tuple[int, int, tuple]]:
    """(turn, position in the turn, key) of every call already made, with the same result, since the last real change.

    An edit that was already made, or that changed nothing, repeats. A command that may change things ("unknown")
    counts as a change the first time only: a doubt never invents a loop, and A-B-A-B is still found."""
    tools = _trajectory_tools(t)
    seen: set = set()  # since the last real change
    edits: set = set()  # every edit made: making one again is a repeat, not a change
    ever: set = set()
    out: list[tuple[int, int, tuple]] = []
    for turn, position, call in t.calls:
        schema = tools.get(call.name)
        key, kind = (call.key, same_result(call)), effect(call, schema)
        call_args = _parse_call_args(call)
        subcmd = call_args.get("command")
        is_edit_attempt = _is_edit_tool(call.name, schema) and not (
            isinstance(subcmd, str) and subcmd.lower() in VIEW_SUBCOMMANDS
        )
        if key in seen or (is_edit_attempt and NO_CHANGE.search(call.result or "")):
            out.append((turn, position, key))
        elif kind != "read" and key not in ever:
            seen = set(edits)
        seen.add(key)
        ever.add(key)
        if kind == "edit":
            edits.add(key)
    return out


def rechecks(t: Trajectory) -> int:
    """Shell commands run again after a real edit (the tests, mostly): healthy, and what a bad fix would destroy."""
    tools = _trajectory_tools(t)
    last: dict = {}
    edits = count = 0
    for _, _, call in t.calls:
        schema = tools.get(call.name)
        kind = effect(call, schema)
        if _is_shell_tool(call.name, schema) and kind != "edit":
            count += last.get(call.key, edits) < edits
            last[call.key] = edits
        edits += kind == "edit"
    return count


def repeating_turns(t: Trajectory) -> list[int]:
    """The turns whose every call repeats."""
    count = Counter(turn for turn, _, _ in repeating_calls(t))
    return [turn.index for turn in t.turns if turn.calls and count[turn.index] == len(turn.calls)]


def action_loops(t: Trajectory) -> list[ActionLoop]:
    """Action loops of `t`: consecutive repeating turns, ending at the first later non-repeating tool turn."""
    repeating = set(repeating_turns(t))
    loops: list[ActionLoop] = []
    run: list[int] = []
    for turn in t.turns:
        if turn.index in repeating:
            run.append(turn.index)
        elif run and turn.calls:
            loops.append(ActionLoop(run[0], tuple(run), turn.index))
            run = []
    if run:
        loops.append(ActionLoop(run[0], tuple(run), None))
    return loops


# ------------------------------------------------------------------ loops of text & thinking


@dataclass(frozen=True)
class TextLoop:
    start: int  # the first character of the first copy
    onset: int  # the first character of the first repeat
    period: int
    repeats: int


_FENCE = re.compile(r"```.*?(```|\Z)", re.S)
_TABLE = re.compile(r"^\s*\|.*\|\s*$", re.M)
_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.S)
_TOOL_CALL = re.compile(r"<tool_call>.*?</tool_call>", re.S)
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def extract_reasoning(content: str, reasoning: str = "") -> str:
    """Reasoning text of a turn: its explicit reasoning field plus any inline `<think>...</think>` blocks
    (also handling prompts that opened `<think>` before generation, or truncated unclosed `<think>` blocks)."""
    parts: list[str] = []
    if reasoning and reasoning.strip():
        parts.append(reasoning)
    if content:
        # Case 1: prompt opened <think> so content begins with thinking and closes with </think>
        if _THINK_CLOSE in content:
            before_first_close = content.split(_THINK_CLOSE, 1)[0]
            if _THINK_OPEN not in before_first_close and before_first_close.strip():
                parts.append(before_first_close)
        # Case 2: complete inline <think>...</think> blocks
        for match in _THINK_BLOCK.finditer(content):
            if match.group(1).strip():
                parts.append(match.group(1))
        # Case 3: trailing unclosed <think>... (e.g. cut off by token limit inside thinking)
        after_last_close = content.rsplit(_THINK_CLOSE, 1)[-1] if _THINK_CLOSE in content else content
        if _THINK_OPEN in after_last_close:
            tail = after_last_close.split(_THINK_OPEN, 1)[1]
            if tail.strip():
                parts.append(tail)
    return "\n".join(parts)


def extract_answer(content: str) -> str:
    """Answer text of a turn: after any inline `</think>`, without `<think>...</think>` or `<tool_call>` blocks."""
    if not content:
        return ""
    text = content
    if _THINK_CLOSE in text:
        text = text.rsplit(_THINK_CLOSE, 1)[-1]
    if _THINK_OPEN in text:
        text = text.split(_THINK_OPEN, 1)[0]
    return _TOOL_CALL.sub("", text)


def _mask(text: str) -> str:
    """Code blocks and tables repeat legitimately: replaced, at the same length, by characters that never repeat."""
    if "```" not in text and "|" not in text:
        return text
    fresh = iter(range(0xF0000, 0x10FFFE))
    blank = lambda m: "".join(chr(next(fresh, 0x10FFFE)) for _ in m.group())  # noqa: E731
    text = _FENCE.sub(blank, text)
    return _TABLE.sub(blank, text)


def _candidate_periods(masked: str, upper: int, min_repeats: int, min_length: int) -> list[int] | range:
    """Exact candidate-period prefilter using aligned blocks of width B.

    Any run of length `L >= 2*B - 1` is mathematically guaranteed to contain an aligned block `[k*B, (k+1)*B)`,
    so `masked[pos : pos + B]` MUST re-occur at `pos + period <= pos + upper`. Returns the exact set of periods
    that can possibly satisfy `(min_repeats, min_length)` (zero false negatives), or `range(1, upper + 1)` when
    the requested `(min_repeats, min_length)` allows runs too short for block filtering.
    """
    n = len(masked)
    p_cross = min_length // max(1, min_repeats)
    probes = {1, upper, max(1, min(upper, p_cross)), max(1, min(upper, p_cross + 1))}
    min_run = min(max((min_repeats - 1) * p, min_length - p) for p in probes)
    block = min(16, (min_run + 1) // 2)
    if block < 4:
        return range(1, upper + 1)
    cands: set[int] = set()
    limit_delta = upper + block
    for pos in range(0, n - block + 1, block):
        needle = masked[pos : pos + block]
        end = min(n, pos + limit_delta)
        p = masked.find(needle, pos + 1, end)
        while p != -1:
            period = p - pos
            if period <= upper:
                cands.add(period)
                if len(cands) == upper:
                    return range(1, upper + 1)
            p = masked.find(needle, p + 1, end)
    return sorted(cands)


def _check_period(codes: np.ndarray, text: str, period: int, min_repeats: int, min_length: int) -> TextLoop | None:
    same = codes[period:] == codes[:-period]
    need = max((min_repeats - 1) * period, min_length - period)
    edges = np.flatnonzero(np.diff(np.concatenate(([False], same, [False])).astype(np.int8)))
    for start, end in zip(edges[::2].tolist(), edges[1::2].tolist()):
        if end - start < need or not any(c.isalnum() for c in text[start : start + period]):
            continue
        return TextLoop(start, start + period, period, (end - start) // period + 1)
    return None


def text_loop(text: str, min_repeats: int = 4, min_length: int = 60, max_period: int = 1024) -> TextLoop | None:
    """The first span said `min_repeats` times back to back, over at least `min_length` characters."""
    n = len(text)
    upper = min(max_period, n // min_repeats) if min_repeats > 0 else 0
    if upper < 1 or n < min_length or not any(c.isalnum() for c in text):
        return None
    masked = _mask(text)
    # Fast check for period=1 before candidate scanning: immediately handles degenerate runs like "r" * 40000
    # where start=0 cannot be beaten by any larger period.
    codes: np.ndarray | None = None
    best: TextLoop | None = None
    if masked[0] == masked[1]:
        codes = np.frombuffer(masked.encode("utf-32-le"), dtype=np.uint32)
        best = _check_period(codes, text, 1, min_repeats, min_length)
        if best is not None and best.start == 0:
            return best
    periods = _candidate_periods(masked, upper, min_repeats, min_length)
    if not periods:
        return best
    if codes is None:
        codes = np.frombuffer(masked.encode("utf-32-le"), dtype=np.uint32)
    for period in periods:
        if period == 1 and best is not None:
            continue
        found = _check_period(codes, text, period, min_repeats, min_length)
        if found is not None and (best is None or found.start < best.start):
            best = found
            if best.start == 0:
                break
    return best


# ------------------------------------------------------------------ unified signal flags


def trajectory_loop_flags(t: Trajectory) -> dict[str, Any]:
    """Unified loop flags for one Trajectory using the audit signals (`text_loop`, `repeated_calls`,
    `reasoning_loop`):

    - `loop`: answer text loop OR repeated tool calls (same meaning as before)
    - `thinking_loop`: reasoning loop (explicit `reasoning_content` or inline `<think>...</think>`)
    - `repeated_tool_calls`: maximum repeated-call count under the new rule (0 if no tool calls)
    """
    from palingenesis.audit.signals import ReasoningLoop, RepeatedCalls
    from palingenesis.audit.signals import TextLoop as TextLoopSignal

    text_m = TextLoopSignal()(t)
    calls_m = RepeatedCalls()(t)
    think_m = ReasoningLoop()(t)
    return {
        "loop": bool((text_m and text_m.flagged) or (calls_m and calls_m.flagged)),
        "thinking_loop": bool(think_m and think_m.flagged),
        "repeated_tool_calls": int(calls_m.value) if calls_m is not None else 0,
    }


def message_loop_flags(messages: list[dict]) -> dict[str, Any]:
    """Unified loop flags for assistant/tool chat messages (after the prompt)."""
    return trajectory_loop_flags(from_messages(messages))


# ------------------------------------------------------------------ pairs (DeLoop)


def action_pairs(record: dict, max_per_loop: int = 2) -> tuple[list[dict], int]:
    """DPO rows of one RL dump record, and how many of its loops never ended (they give no pair)."""
    from palingenesis.rollouts import turn_messages

    t = from_dump(record)
    rows: list[dict] = []
    never = 0
    info = record.get("info") if isinstance(record.get("info"), dict) else {}
    tools = info.get("tools") if isinstance(info.get("tools"), list) else None
    raw_turns = record.get("turns") or []
    messages = [turn_messages(turn, tools=tools) for turn in raw_turns]
    for loop in action_loops(t):
        if loop.escape is None:
            never += 1
            continue
        # the next turn that does something else than this one: DeLoop's rule
        for turn in loop.repeats[:max_per_loop]:
            if any(c.result is None for c in t.turns[turn].calls):
                continue
            if {c.key for c in t.turns[turn].calls} == {c.key for c in t.turns[loop.escape].calls}:
                continue
            history = [m for turn_ in messages[:turn] for m in turn_]
            row: dict[str, Any] = {
                "prompt": [*(record.get("prompt") or []), *history],
                "chosen": messages[loop.escape][:1],
                "rejected": messages[turn][:1],
                "tools": info.get("tools"),
                "loop": {"id": t.id, "turn": turn, "escape": loop.escape},
            }
            if info.get("chat_template_kwargs") is not None:
                row["chat_template_kwargs"] = info["chat_template_kwargs"]
            rows.append(row)
    return rows, never
