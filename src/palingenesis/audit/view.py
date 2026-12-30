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
import math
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


def _leaves(value: Any) -> list[str]:
    """The string and number values of a parsed JSON value, keys left out."""
    if isinstance(value, dict):
        return [leaf for v in value.values() for leaf in _leaves(v)]
    if isinstance(value, list):
        return [leaf for v in value for leaf in _leaves(v)]
    return [] if value is None or isinstance(value, bool) else [str(value)]


def loose_words(arguments: str, min_length: int = 3) -> frozenset[str]:
    """The words of a call's argument values (keys do not count), case-folded, without punctuation, flags and short
    words: `grep -r "Parse" src/` and `grep -rn parse src` share them. Order does not count. Numbers always count,
    short or not: 2026-09-05 and 2026-09-06 are two different calls. Empty when the values hold no such word."""
    try:
        text = " ".join(_leaves(json.loads(arguments)))
    except (ValueError, TypeError):
        text = arguments  # a text-protocol call: its words
    words = (w.strip(".") for w in _WORD.findall(text.lower()))
    return frozenset(w for w in words if len(w) >= min_length or (w.isdigit() and w))


HASHED = 4096  # characters hashed from each end of a long text (and its length): bounded cost on huge results

# finishes that cut an episode off before it ended by itself: the token budget, the turn limit, a wall-clock limit
CUT = ("length", "turns", "time")
# reward components an environment sets when its own machinery failed (palingenesis.rl.envs.harbor): no reward
INFRASTRUCTURE = {
    "env/metric/verifier_failed": "the verifier gave no reward",
    "env/metric/setup_failed": "a step's setup failed",
}


def content_hash(text: str | None) -> str:
    """A whitespace-insensitive fingerprint of a tool result (or of any text). A text longer than 2 * HASHED
    characters is fingerprinted by its two ends and its length."""
    text = text or ""
    if len(text) > 2 * HASHED:
        text = f"{text[:HASHED]}\x00{len(text)}\x00{text[-HASHED:]}"
    return hashlib.sha1(" ".join(text.split()).encode("utf-8", "replace")).hexdigest()[:16]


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
    # the result holds images or other non-text parts, or its turn's images follow it (env.image_results user): its
    # text alone does not identify it, so it is never "the same result" as another
    media: bool = False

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
    user_reply: bool = False  # a user message answered this turn (a dialogue, a user simulator, another role)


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
#
# Records come from files a trainer, an evaluator or a person wrote: every field may be missing, None or of another
# type. The adapters read what they can and never raise on a field's type (palingenesis.audit.sources still skips and
# counts a record whose adapter fails).


def _text(value: Any) -> str:
    """A message content as text: a string, content parts (their "text" fields; images count as nothing), or the
    string of anything else."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(
            (p.get("text") if isinstance(p.get("text"), str) else "") if isinstance(p, dict) else _text(p)
            for p in value
        )
    return "" if value is None else str(value)


def _has_media(value: Any) -> bool:
    """Content parts other than text (an image, a screenshot, audio)."""
    return isinstance(value, list) and any(isinstance(p, dict) and p.get("type") not in (None, "text") for p in value)


def _number(value: Any) -> float | None:
    """A finite number from an int, a float or a numeric string; None for anything else (NaN and infinity too: a
    reward or a length that is not a number would poison every mean and comparison)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def _count(value: Any) -> int:
    number = _number(value)
    return int(number) if number is not None and 0 <= number < 1e15 else 0


def _step(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None and number == int(number) else None


def _key(value: Any) -> str | None:
    """A hashable key (a task id, a family) from whatever the record holds."""
    if value is None or value == "":
        return None
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)


def _dicts(value: Any) -> list[dict]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _with_role(key: str | None, role: Any) -> str | None:
    """A scenario's sessions share their row: the role makes solver and checker two tasks."""
    return key if key is None or not role else f"{key}#{role}"


def _from_legacy_dump(record: dict) -> Trajectory:
    """A dump record written before the schema was versioned: the whole conversation in `messages`, `turns` a count."""
    info = record.get("info") if isinstance(record.get("info"), dict) else {}
    messages = _dicts(record.get("messages"))
    prompt = info.get("prompt")
    if not isinstance(prompt, list):
        first = next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), len(messages))
        prompt = messages[:first]
    step = _step(record.get("step"))
    return from_messages(
        messages[len(prompt) :],
        id=f"rl:{record.get('trajectory_id') or step}",
        source="rl",
        step=step,
        checkpoint=None if step is None else f"step {step}",
        task=task_key(prompt),
        group=None if record.get("group") is None else (step, 0, _key(record.get("group"))),
        reward=_number(record.get("reward")),
        scored=record.get("finish") != "error",
        finish=str(record.get("finish") or "unknown"),
        output_tokens=_count(record.get("sampled_tokens")),
        kept=record.get("kept") if isinstance(record.get("kept"), bool) else None,
        prompt=prompt,
        meta={k: record[k] for k in ("rewards", "version") if k in record} | {"info": info},
    )


def from_dump(record: dict) -> Trajectory:
    """A record of an RL or on-policy distillation dump (palingenesis.rollouts, schema version 1, or the unversioned
    format before it)."""
    if not isinstance(record.get("turns"), list) and "messages" in record:
        return _from_legacy_dump(record)
    trainer = str(record.get("trainer") or "rl")
    raw_turns = _dicts(record.get("turns"))
    has_content = "prompt" in record or any("content" in t for t in raw_turns)
    info = record.get("info") if isinstance(record.get("info"), dict) else {}
    record_tools = info.get("tools") if isinstance(info.get("tools"), list) else None
    turns = []
    for i, turn in enumerate(raw_turns):
        raw_calls = _dicts(turn.get("tool_calls"))
        reconstructed: list[dict[str, Any]] = []
        if any(not c.get("gen_ai.tool.name") or c.get("gen_ai.tool.call.arguments") is None for c in raw_calls):
            from palingenesis.loops import parse_text_tool_calls

            source_text = _text(turn.get("raw_content")) or _text(turn.get("content"))
            reconstructed = parse_text_tool_calls(source_text, record_tools)
        calls = []
        for k, c in enumerate(raw_calls):
            fallback = reconstructed[k] if k < len(reconstructed) else {}
            raw_args = c.get("gen_ai.tool.call.arguments")
            if raw_args is None and "arguments" in fallback:
                raw_args = fallback["arguments"]
            calls.append(
                Call(
                    name=str(c.get("gen_ai.tool.name") or fallback.get("name") or "(unnamed)"),
                    arguments=canonical_arguments(raw_args),
                    result=_text(c["gen_ai.tool.call.result"])
                    if c.get("gen_ai.tool.call.result") is not None
                    else None,
                    error=bool(c.get("error")),
                    duration_s=_number(c.get("duration_s")),
                    media=_has_media(c.get("gen_ai.tool.call.result")),
                )
            )
        observations = _dicts(turn.get("observations"))
        if any(_has_media(o.get("content")) for o in observations):  # env.image_results user: the image follows
            for c in calls:
                c.media = True
        turns.append(
            Turn(
                index=i,
                content=_text(turn.get("content")),
                reasoning=_text(turn.get("reasoning_content")),
                calls=calls,
                observations=[_text(o.get("content")) for o in observations if "content" in o],
                output_tokens=_count(turn.get("gen_ai.usage.output_tokens")) or None,
            )
        )
    step = _step(record.get("step"))
    prompt = record.get("prompt") if isinstance(record.get("prompt"), list) else None
    role = record.get("role")
    finish = str(record.get("finish") or "unknown")
    rewards = record.get("rewards") if isinstance(record.get("rewards"), dict) else {}
    broken = [why for key, why in INFRASTRUCTURE.items() if rewards.get(key)]
    failure = None
    if broken:  # the environment failed, not the policy: an infrastructure error, not scored
        failure = f"{'; '.join(broken)} (finish was {finish})"
        finish = "error"
    return Trajectory(
        id=f"{trainer}:{record.get('trajectory_id') or step}",
        source=trainer,
        step=step,
        checkpoint=None if step is None else f"step {step}",
        task=_with_role(_key(record.get("task")) or task_key(prompt), role),
        family=_with_role(_key(record.get("family")) or _key(record.get("source")), role),
        group=None
        if record.get("group") is None
        else (step, _key(record.get("rank")) or 0, _key(record.get("group")), role or ""),
        reward=_number(record.get("reward")),
        scored=bool(record.get("scored", True)) and finish != "error",
        finish=finish,
        output_tokens=_count(record.get("gen_ai.usage.output_tokens")),
        turns=turns,
        has_content=has_content,
        advantage=_number(record.get("advantage")),
        kept=record.get("kept") if isinstance(record.get("kept"), bool) else None,
        prompt=prompt,
        meta={
            **{
                k: record[k]
                for k in ("trajectory_id", "rank", "rewards", "info", "version", "role", "k1_mean", "teacher")
                if k in record
            },
            # the users' messages only: environments vary the system prompt and the tools per draw (harness profiles)
            "prompt_key": task_key([m.get("content") for m in _dicts(prompt) if m.get("role") == "user"]),
            **({"failure": failure} if failure else {}),
        },
    )


def from_messages(
    messages: list[dict], *, id: str = "", source: str = "messages", content_complete: bool = True, **fields: Any
) -> Trajectory:
    """Chat messages after the prompt: assistant turns, their tool results and other observations. A tool result is
    matched to its call by tool_call_id, else to the turn's first call still without a result. A user message after a
    turn with a single call still without a result is that call's result (text-protocol environments send results
    as one user message); after a turn without calls it is a reply (Turn.user_reply)."""
    turns: list[Turn] = []
    call_ids: list[list[Any]] = []  # per turn: its calls' ids, in order
    for message in _dicts(messages):
        role = message.get("role")
        if role == "assistant":
            listed = _dicts(message.get("tool_calls"))
            calls = []
            for c in listed:
                function = c.get("function") if isinstance(c.get("function"), dict) else {}
                calls.append(
                    Call(
                        name=str(function.get("name") or "(unnamed)"),
                        arguments=canonical_arguments(function.get("arguments")),
                    )
                )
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
            elif role == "user" and len(turn.calls) == 1 and turn.calls[0].result is None:
                call = turn.calls[0]
            else:
                call = None
            if role == "user" and not turn.calls:
                turn.user_reply = True
            if call is None:
                turn.observations.append(text)
                if _has_media(message.get("content")):  # an image sent after the results (env.image_results user)
                    for c in turn.calls:
                        c.media = True
            else:
                call.result = text
                call.media = call.media or _has_media(message.get("content"))
                call.error = call.error or _looks_failed(text)
    return Trajectory(id=id, source=source, turns=turns, has_content=content_complete, **fields)


_FAILED = re.compile(r"^\s*(error|exception|traceback|failed)\b", re.I)


def _looks_failed(text: str) -> bool:
    """A tool result that reports a failure (chat messages carry no error flag): its first word (Error, Exception,
    Traceback, Failed), or a JSON object with an "error" member or a "status" of "error"."""
    if _FAILED.match(text or ""):
        return True
    stripped = (text or "").lstrip()
    if stripped.startswith("{"):
        try:
            value = json.loads(stripped)
        except ValueError:
            return False
        return isinstance(value, dict) and (bool(value.get("error")) or value.get("status") in ("error", "failed"))
    return False


def from_eval_sample(sample: dict, *, task: str, mode: str, step: int | None, checkpoint: str | None) -> Trajectory:
    """A `pgs eval` sample (<task>.<mode>.samples.jsonl): multi-turn samples carry their messages after the prompt,
    single-turn ones their completion and reasoning. `checkpoint` names the evaluated directory (unique within an
    audit, palingenesis.audit.sources), so samples of two checkpoints never share a group."""
    item = _key(sample.get("id"))  # None: the sample cannot be followed across checkpoints (no task)
    index = sample.get("sample", 0)
    label = checkpoint if checkpoint is not None else ("" if step is None else f"step {step}")
    meta = {
        k: sample[k] for k in ("rewards", "tool_calls", "tool_errors", "tools", "chat_template_kwargs") if k in sample
    }
    if sample.get("error"):
        meta["info"] = {"error": str(sample["error"])}
    fields = dict(
        source="eval",
        step=step,
        checkpoint=checkpoint if checkpoint is not None else (None if step is None else f"step {step}"),
        task=None if item is None else f"{task}.{mode}:{item}",
        family=f"{task}.{mode}",
        group=(label, task, mode, item),
        reward=_number(sample.get("score")),
        scored=_number(sample.get("score")) is not None,
        finish=str(sample.get("finish") or "unknown"),
        output_tokens=_count(sample.get("tokens")),
        prompt=sample.get("prompt") if isinstance(sample.get("prompt"), list) else None,
        meta=meta,
    )
    ident = f"eval:{label}:{task}.{mode}:{item}:{index}"
    messages = sample.get("messages")
    if isinstance(messages, list) and messages:
        return from_messages(messages, id=ident, **fields)
    turn = Turn(index=0, content=_text(sample.get("completion")), reasoning=_text(sample.get("reasoning")))
    return Trajectory(id=ident, turns=[turn], **fields)
