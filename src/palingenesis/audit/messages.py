"""A trajectory as OpenAI-style chat messages: the form trace viewers read (trackio's Traces, the Hub's agent trace
viewer, any tool that takes a chat transcript).

`to_messages` is the reverse of `palingenesis.audit.view.from_messages`: the prompt as it was recorded, then per turn
one assistant message (its text, its reasoning, its tool calls) followed by one tool message per result and one user
message per observation that answered no call. Exporters share it, so a trajectory reads the same wherever it is sent.
"""

from __future__ import annotations

import json
from typing import Any

from palingenesis.audit.render import clip
from palingenesis.audit.view import Trajectory


def _clipped(text: str, limits: dict[str, int] | None, part: str) -> str:
    return clip(text, limits[part]) if limits and part in limits else text


def _prompt_message(message: Any, limits: dict[str, int] | None) -> dict[str, Any]:
    """A recorded prompt message, kept as it is (roles, names, content parts); only a text content is clipped. A
    prompt entry that is not a message still shows up, as a user message."""
    if not isinstance(message, dict):
        return {"role": "user", "content": _clipped(str(message), limits, "prompt")}
    out = dict(message)
    out.setdefault("role", "user")
    if isinstance(out.get("content"), str):
        out["content"] = _clipped(out["content"], limits, "prompt")
    elif limits and "prompt" in limits and out.get("content") is not None:
        # content parts (images as data URLs, mostly): bounded as JSON text, since a viewer cannot show them cut
        text = json.dumps(out["content"], ensure_ascii=False, default=str)
        if len(text) > limits["prompt"]:
            out["content"] = clip(text, limits["prompt"])
    return out


def to_messages(trajectory: Trajectory, limits: dict[str, int] | None = None) -> list[dict[str, Any]]:
    """The trajectory as OpenAI-style messages, the prompt first.

    - An assistant turn becomes `{"role": "assistant", "content", "reasoning_content"?, "tool_calls"?}`; each call is
      `{"id", "type": "function", "function": {"name", "arguments"}}` with the arguments as the JSON string the audit
      compares calls by.
    - A call's result becomes `{"role": "tool", "tool_call_id", "name", "content"}` right after its turn. A failed
      call's result also carries `"is_error": true`: chat messages have no failure flag of their own, and trace
      viewers (trackio) read this one.
    - An observation that answered no call (a malformed call's error, a user's reply) becomes a user message: the
      trajectory model does not keep which role sent it, and a tool message without a call id is not valid.

    Call ids are made here (`call_<turn>_<n>`), since most sources record none. `limits` clips long texts the way the
    Markdown cases do (`palingenesis.audit.render.LIMITS`: prompt, reasoning, content, arguments, result,
    observation); without it every text is whole. Clipped arguments are no longer valid JSON: clip for reading, not
    for replaying.
    """
    messages: list[dict[str, Any]] = []
    if isinstance(trajectory.prompt, list):
        messages.extend(_prompt_message(message, limits) for message in trajectory.prompt)
    for turn in trajectory.turns:
        assistant: dict[str, Any] = {"role": "assistant", "content": _clipped(turn.content, limits, "content")}
        if turn.reasoning:
            assistant["reasoning_content"] = _clipped(turn.reasoning, limits, "reasoning")
        ids = [f"call_{turn.index}_{n}" for n in range(len(turn.calls))]
        if turn.calls:
            assistant["tool_calls"] = [
                {
                    "id": ident,
                    "type": "function",
                    "function": {"name": call.name, "arguments": _clipped(call.arguments or "{}", limits, "arguments")},
                }
                for ident, call in zip(ids, turn.calls)
            ]
        messages.append(assistant)
        for ident, call in zip(ids, turn.calls):
            if call.result is None:
                continue
            result: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": ident,
                "name": call.name,
                "content": _clipped(call.result, limits, "result"),
            }
            if call.error:
                result["is_error"] = True
            messages.append(result)
        messages.extend(
            {"role": "user", "content": _clipped(observation, limits, "observation")}
            for observation in turn.observations
        )
    return messages
