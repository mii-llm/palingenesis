"""One trajectory model for every source the audit reads.

  Trajectory   one rollout: where it comes from (source, step, checkpoint), what it was for (task, family, group),
               how it ended (reward, finish, tokens) and its assistant turns
  Turn         one assistant turn: its text, its reasoning, its tool calls and the observations that answered no call
  Call         one tool call: name, arguments (canonical JSON), result, whether it failed

Adapters build it from an RL / on-policy distillation dump record (palingenesis.rollouts), from a `pgs eval` sample
(<task>.<mode>.samples.jsonl, also written by eval_tasks during training) and from chat messages (the trainer's own
trajectories, for the per-step metrics). Signals and selectors only see this model, so a new source needs only an
adapter.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

_WORD = re.compile(r"[a-z0-9_.]+")


def canonical_arguments(arguments: Any) -> str:
    """A tool call's arguments as compact JSON with sorted keys: two spellings of one call compare equal. A string
    that is not JSON (a text-protocol call) is kept with its whitespace collapsed."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return " ".join(arguments.split())
    if arguments is None:
        return ""
    return json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def loose_words(text: str, min_length: int = 3) -> frozenset[str]:
    """The words of a call's arguments, case-folded, without punctuation, flags and short words: `grep -r "Parse"
    src/` and `grep -rn parse src` share them. Order does not count. Numbers always count, short or not: 2026-09-05
    and 2026-09-06 are two different calls."""
    words = (w.strip(".") for w in _WORD.findall(text.lower()))
    return frozenset(w for w in words if len(w) >= min_length or (w.isdigit() and w))


def content_hash(text: str | None) -> str:
    """A whitespace-insensitive fingerprint of a tool result (or of any text)."""
    return hashlib.sha1(" ".join((text or "").split()).encode("utf-8", "replace")).hexdigest()[:16]


def task_key(prompt: Any) -> str | None:
    """A stable key for a prompt (its messages as canonical JSON), for sources that do not record a task id."""
    if not prompt:
        return None
    blob = json.dumps(prompt, sort_keys=True, ensure_ascii=False, default=str)
    return "prompt:" + hashlib.sha1(blob.encode("utf-8", "replace")).hexdigest()[:12]


@dataclass(slots=True)
class Call:
    name: str
    arguments: str = ""  # canonical JSON (canonical_arguments)
    result: str | None = None
    error: bool = False
    duration_s: float | None = None

    @property
    def key(self) -> str:
        """Identical calls share it: the name and the canonical arguments."""
        return f"{self.name}({self.arguments})"


@dataclass(slots=True)
class Turn:
    index: int
    content: str = ""
    reasoning: str = ""
    calls: list[Call] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)  # results that answer no call (a malformed call's error)
    output_tokens: int | None = None


@dataclass(slots=True)
class Trajectory:
    id: str  # unique within an audit (source-qualified)
    source: str  # "rl", "opd", "eval", ...
    step: int | None = None  # training step (RL / OPD dumps, eval_tasks) or a checkpoint's position (pgs eval dirs)
    checkpoint: str | None = None  # a label for the step (eval: the evaluated directory)
    task: str | None = None  # stable across steps and checkpoints: what flips are tracked by
    family: str | None = None  # a task family (data.metrics_key, an eval task), for per-family statistics
    group: Any = None  # rollouts of one prompt in one step share it
    reward: float | None = None
    scored: bool = True
    finish: str = "unknown"  # stop | length | turns | env_done | error | ...
    output_tokens: int = 0
    turns: list[Turn] = field(default_factory=list)
    has_content: bool = True  # False: the dump left the text out (logging.dump_content false)
    advantage: float | None = None
    kept: bool | None = None  # RL: False for a zero-variance group
    prompt: Any = None
    meta: dict[str, Any] = field(default_factory=dict)  # anything else the source recorded, for renderers

    @property
    def calls(self) -> list[tuple[int, int, Call]]:
        """Every tool call as (turn index, call index within the turn, call), in order."""
        return [(turn.index, k, call) for turn in self.turns for k, call in enumerate(turn.calls)]

    @property
    def tool_calls(self) -> int:
        return sum(len(turn.calls) for turn in self.turns)


# --------------------------------------------------------------------- adapters


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):  # content parts
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in value)
    return "" if value is None else str(value)


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _from_legacy_dump(record: dict) -> Trajectory:
    """A dump record written before the schema was versioned: the whole conversation in `messages`, `turns` a count."""
    info = record.get("info") if isinstance(record.get("info"), dict) else {}
    messages = record.get("messages") or []
    prompt = info.get("prompt")
    if not isinstance(prompt, list):
        first = next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), len(messages))
        prompt = messages[:first]
    step = record.get("step")
    return from_messages(
        messages[len(prompt) :],
        id=f"rl:{record.get('trajectory_id') or step}",
        source="rl",
        step=step,
        checkpoint=None if step is None else f"step {step}",
        task=task_key(prompt),
        group=None if record.get("group") is None else (step, 0, record.get("group")),
        reward=_number(record.get("reward")),
        scored=record.get("finish") != "error",
        finish=record.get("finish") or "unknown",
        output_tokens=int(record.get("sampled_tokens") or 0),
        kept=record.get("kept"),
        prompt=prompt,
        meta={k: record[k] for k in ("rewards", "version") if k in record} | {"info": info},
    )


def from_dump(record: dict) -> Trajectory:
    """A record of an RL or on-policy distillation dump (palingenesis.rollouts, schema version 1, or the unversioned
    format before it)."""
    if not isinstance(record.get("turns"), list) and "messages" in record:
        return _from_legacy_dump(record)
    trainer = record.get("trainer", "rl")
    turns = []
    has_content = "prompt" in record or any("content" in t for t in record.get("turns") or [])
    for i, turn in enumerate(record.get("turns") or []):
        calls = [
            Call(
                name=str(c.get("gen_ai.tool.name") or "(unnamed)"),
                arguments=canonical_arguments(c.get("gen_ai.tool.call.arguments")),
                result=c.get("gen_ai.tool.call.result") if "gen_ai.tool.call.result" in c else None,
                error=bool(c.get("error")),
                duration_s=_number(c.get("duration_s")),
            )
            for c in turn.get("tool_calls") or []
        ]
        turns.append(
            Turn(
                index=i,
                content=_text(turn.get("content")),
                reasoning=_text(turn.get("reasoning_content")),
                calls=calls,
                observations=[_text(o.get("content")) for o in turn.get("observations") or [] if "content" in o],
                output_tokens=turn.get("gen_ai.usage.output_tokens"),
            )
        )
    step = record.get("step")
    prompt = record.get("prompt")
    return Trajectory(
        id=f"{trainer}:{record.get('trajectory_id') or step}",
        source=trainer,
        step=step,
        checkpoint=None if step is None else f"step {step}",
        task=record.get("task") or task_key(prompt),
        family=record.get("family") or record.get("source"),
        group=None if record.get("group") is None else (step, record.get("rank", 0), record.get("group")),
        reward=_number(record.get("reward")),
        scored=bool(record.get("scored", True)) and record.get("finish") != "error",
        finish=record.get("finish") or "unknown",
        output_tokens=int(record.get("gen_ai.usage.output_tokens") or 0),
        turns=turns,
        has_content=has_content,
        advantage=_number(record.get("advantage")),
        kept=record.get("kept"),
        prompt=prompt,
        meta={
            k: record[k]
            for k in ("trajectory_id", "rank", "rewards", "info", "version", "role", "k1_mean", "teacher")
            if k in record
        },
    )


def from_messages(
    messages: list[dict], *, id: str = "", source: str = "messages", content_complete: bool = True, **fields: Any
) -> Trajectory:
    """Chat messages after the prompt: assistant turns, their tool results and other observations. A tool result is
    matched to its call by tool_call_id, else to the turn's first call still without a result."""
    turns: list[Turn] = []
    call_ids: list[list[Any]] = []  # per turn: its calls' ids, in order
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            listed = message.get("tool_calls") or []
            calls = [
                Call(
                    name=str((c.get("function") or {}).get("name") or "(unnamed)"),
                    arguments=canonical_arguments((c.get("function") or {}).get("arguments")),
                )
                for c in listed
            ]
            turns.append(
                Turn(
                    index=len(turns),
                    content=_text(message.get("content")),
                    reasoning=_text(message.get("reasoning_content")),
                    calls=calls,
                )
            )
            call_ids.append([c.get("id") for c in listed])
        elif turns:
            turn, ids = turns[-1], call_ids[-1]
            text = _text(message.get("content"))
            call_id = message.get("tool_call_id")
            if call_id is not None and call_id in ids:
                call: Call | None = turn.calls[ids.index(call_id)]
            elif role == "tool":
                call = next((c for c in turn.calls if c.result is None), None)
            else:
                call = None
            if call is None:
                turn.observations.append(text)
            else:
                call.result = text
                call.error = call.error or _looks_failed(text)
    return Trajectory(id=id, source=source, turns=turns, has_content=content_complete, **fields)


_FAILED = re.compile(r"^\s*(error|exception|traceback|failed)\b", re.I)


def _looks_failed(text: str) -> bool:
    """A tool result that reports a failure in its first words (chat messages carry no error flag)."""
    return bool(_FAILED.match(text or ""))


def from_eval_sample(sample: dict, *, task: str, mode: str, step: int | None, checkpoint: str | None) -> Trajectory:
    """A `pgs eval` sample (<task>.<mode>.samples.jsonl): multi-turn samples carry their messages after the prompt,
    single-turn ones their completion and reasoning."""
    item = sample.get("id")
    index = sample.get("sample", 0)
    label = checkpoint if checkpoint is not None else ("" if step is None else f"step {step}")
    fields = dict(
        source="eval",
        step=step,
        checkpoint=checkpoint if checkpoint is not None else (None if step is None else f"step {step}"),
        task=f"{task}.{mode}:{item}",
        family=f"{task}.{mode}",
        group=(label, task, mode, item),
        reward=_number(sample.get("score")),
        scored=sample.get("score") is not None,
        finish=sample.get("finish") or "unknown",
        output_tokens=int(sample.get("tokens") or 0),
        prompt=sample.get("prompt"),
        meta={k: sample[k] for k in ("rewards", "error", "tool_calls", "tool_errors") if k in sample},
    )
    ident = f"eval:{label}:{task}.{mode}:{item}:{index}"
    messages = sample.get("messages")
    if isinstance(messages, list) and messages:
        return from_messages(messages, id=ident, **fields)
    turn = Turn(index=0, content=_text(sample.get("completion")), reasoning=_text(sample.get("reasoning")))
    return Trajectory(id=ident, turns=[turn], **fields)
