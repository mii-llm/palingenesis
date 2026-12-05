"""A model behind an OpenAI-compatible chat endpoint as a catalogue policy, and its episodes as SFT rows.

The endpoint is any server with `POST <base_url>/chat/completions` and tool calling: llama.cpp's llama-server, vLLM,
SGLang, Ollama, LM Studio, or a hosted API such as OpenRouter (https://openrouter.ai/api/v1, any of its models as the
teacher) or a provider's own. EndpointPolicy plays an environment's episodes through runner.play (the
same tools, tool execution, turn limit and verifier as RL); sft_row writes a verified episode in the format
`pgs train` reads for multi-turn tool use (messages with tool calls and tool results, the reasoning in
reasoning_content, the episode's tool schemas). `pgs env run NAME --base_url URL --model NAME --sft_out rows.jsonl`
runs both.

Only the HTTP API is used: no token ids, log-probabilities or weight updates, so the endpoint can serve any model
(another family, another tokenizer, a quantised GGUF); `pgs train` renders the rows with the student's own template.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

# finish reasons of a turn the endpoint cut off (OpenAI: "length"; some servers report the context limit apart)
_CUT = ("length", "max_tokens", "context_length")


class EndpointError(RuntimeError):
    """The endpoint refused a request or kept failing after the retries."""


class EndpointPolicy:
    """`policy(row, messages, tools)` for runner.play: one chat completion per turn.

    base_url: the API root, e.g. http://localhost:8080/v1 (llama-server), http://localhost:8000/v1 (vLLM),
        https://openrouter.ai/api/v1.
    model: the model's name at the endpoint (OpenRouter: <provider>/<model>; llama-server answers with the model it
        loaded whatever is sent).
    api_key: sent as a Bearer token. Default: the environment variable `api_key_env` names (default
        OPENROUTER_API_KEY for an openrouter.ai URL, else OPENAI_API_KEY); none when unset (a local server).
    thinking: None leaves the model's default. True / False ask for it on or off, in the endpoint's own terms (see
        request_dialect): OpenRouter reasoning.enabled; DeepSeek thinking.type; OpenAI and Kimi reasoning_effort
        "none" (off only); a self-hosted server (llama-server, vLLM, SGLang, Ollama, anything else)
        chat_template_kwargs.enable_thinking.
    reasoning_effort: how hard a reasoning model thinks, in the model's own levels ("none", "minimal", "low",
        "medium", "high", "xhigh", "max": each model takes some of them): OpenRouter reasoning.effort, elsewhere the
        request's reasoning_effort. None: the model's default. Not with thinking=False (except "none").
    send_reasoning: how earlier turns' reasoning goes back to the model. "auto" (default) mirrors the endpoint: the
        field its answers carry it in (vLLM, Ollama, OpenRouter: reasoning; llama-server, SGLang, DeepSeek, Kimi:
        reasoning_content, which DeepSeek and Kimi require on every turn once tools are used), OpenRouter's
        reasoning_details returned unchanged when it sent them, nothing when it shows no reasoning (OpenAI).
        "reasoning" / "reasoning_content" force a field, "none" sends none.
    extra_body: more request fields, over the ones above (e.g. {"top_k": 20, "min_p": 0.0}, SGLang's
        {"chat_template_kwargs": {"thinking": true}} for DeepSeek / Kimi templates, OpenRouter's
        {"provider": {"require_parameters": true}} for providers that take tools).
    The reply's reasoning (reasoning, else reasoning_content) is kept apart from the content. Connection errors,
    timeouts, 429 (after its Retry-After) and 5xx answers, and errors an API reports inside a 200 answer with such a
    code, are retried `retries` times with backoff; other errors raise EndpointError, which ends that episode as
    "error".
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        temperature: float | None = 0.7,
        top_p: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        send_reasoning: str = "auto",
        extra_body: dict | None = None,
        timeout: float = 600.0,
        retries: int = 3,
        api_key_env: str = "",
    ):
        if reasoning_effort and reasoning_effort != "none" and thinking is False:
            raise ValueError("reasoning_effort asks for thinking, which thinking=False turns off")
        if send_reasoning not in SEND_REASONING:
            raise ValueError(f"send_reasoning: one of {', '.join(SEND_REASONING)}, not {send_reasoning!r}")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.dialect = request_dialect(base_url)
        if api_key is None:
            default_env = "OPENROUTER_API_KEY" if self.dialect == "openrouter" else "OPENAI_API_KEY"
            api_key = os.environ.get(api_key_env or default_env, "")
        self.api_key = api_key
        self.send_reasoning = send_reasoning
        self.seen_field: str | None = None  # the field the endpoint's answers carry reasoning in, once seen
        self.body: dict[str, Any] = {"model": model}
        if temperature is not None:
            self.body["temperature"] = temperature
        if top_p is not None:
            self.body["top_p"] = top_p
        if max_tokens:
            self.body["max_tokens"] = max_tokens
        self.body.update(thinking_fields(self.dialect, thinking, reasoning_effort))
        self.body.update(extra_body or {})
        self.timeout = timeout
        self.retries = retries

    async def __call__(self, row: dict, messages: list[dict], tools: list[dict] | None = None) -> dict:
        field = self.send_reasoning if self.send_reasoning != "auto" else self.seen_field or "none"
        body = {**self.body, "messages": wire_messages(messages, field)}
        if tools:
            body["tools"] = tools
        answer = await asyncio.to_thread(self._post, body)
        choice = answer["choices"][0]
        message = choice.get("message") or {}
        calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            calls.append((str(function.get("name") or ""), parse_arguments(function.get("arguments"))))
        usage = answer.get("usage") or {}
        finish = str(choice.get("finish_reason") or "")
        reasoning = ""
        for name in ("reasoning", "reasoning_content"):  # vLLM >= 0.16, Ollama, OpenRouter; llama-server, SGLang, ...
            if isinstance(message.get(name), str) and message[name]:
                reasoning = message[name]
                self.seen_field = self.seen_field or name
                break
        reply = {
            "content": message.get("content") or "",
            "reasoning": reasoning,
            "calls": calls,
            "tokens": int(usage.get("completion_tokens") or 0),
            "finish": "length" if finish in _CUT else finish,
        }
        if message.get("reasoning_details"):  # OpenRouter: returned unchanged on the next turns (its docs require it)
            reply["keep"] = {"reasoning_details": message["reasoning_details"]}
        return reply

    def _post(self, body: dict) -> dict:
        data = json.dumps(body, ensure_ascii=False).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for attempt in range(self.retries + 1):
            wait = min(30.0, 2.0**attempt)
            try:
                request = urllib.request.Request(self.url, data, headers)
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    answer = json.loads(response.read())
                problem = _reported_error(answer)
                if problem is None:
                    return answer
                code, detail = problem
                if not _transient(code) or attempt == self.retries:
                    raise EndpointError(f"{self.url}: {code or 'error'}: {detail}")
            except urllib.error.HTTPError as error:
                detail = error.read()[:500].decode("utf-8", "replace")
                if not _transient(error.code) or attempt == self.retries:
                    raise EndpointError(f"{self.url}: HTTP {error.code}: {detail}") from None
                after = error.headers.get("Retry-After") if error.headers else None
                if after and after.strip().isdigit():
                    wait = min(120.0, float(after))
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if attempt == self.retries:
                    raise EndpointError(f"{self.url}: {error}") from None
            time.sleep(wait)
        raise EndpointError(f"{self.url}: no answer")  # not reached


SEND_REASONING = ("auto", "reasoning", "reasoning_content", "none")
_OPENAI_LIKE = ("api.openai.com", "api.moonshot.ai", "api.moonshot.cn", "api.kimi.ai", "api.kimi.com")


def request_dialect(base_url: str) -> str:
    """How an endpoint takes the thinking switch and the effort: "openrouter", "deepseek", "openai" (OpenAI and
    Kimi: reasoning_effort only) or "server" (a self-hosted server: llama-server, vLLM, SGLang, Ollama, ...)."""
    host = base_url.split("://", 1)[-1].split("/", 1)[0].lower()
    if host.endswith("openrouter.ai"):
        return "openrouter"
    if host.endswith("deepseek.com"):
        return "deepseek"
    if host in _OPENAI_LIKE:
        return "openai"
    return "server"


def thinking_fields(dialect: str, thinking: bool | None, effort: str | None) -> dict:
    """The request fields for a thinking switch and an effort, in an endpoint dialect's terms (request_dialect)."""
    if dialect == "openrouter":
        reasoning: dict[str, Any] = {}
        if thinking is not None:
            reasoning["enabled"] = bool(thinking)
        if effort:
            reasoning["effort"] = effort
        return {"reasoning": reasoning} if reasoning else {}
    fields: dict[str, Any] = {}
    if dialect == "deepseek" and thinking is not None:
        fields["thinking"] = {"type": "enabled" if thinking else "disabled"}
    elif dialect == "openai" and thinking is False:
        effort = effort or "none"
    elif dialect == "server" and thinking is not None:
        fields["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
    if effort:
        fields["reasoning_effort"] = effort
    return fields


def _transient(code: int | None) -> bool:
    return code is None or code == 429 or code >= 500


def _reported_error(answer: dict) -> tuple[int | None, str] | None:
    """(code, message) of an error an API put in a 200 answer (OpenRouter does, at the top or in the choice), or of an
    answer without choices; None for a usable answer."""
    error = answer.get("error")
    choices = answer.get("choices") or []
    if not error and choices:
        error = choices[0].get("error")
    if error:
        error = error if isinstance(error, dict) else {"message": str(error)}
        code = error.get("code")
        return (int(code) if str(code).isdigit() else None), str(error.get("message") or error)[:500]
    if not choices:
        return 0, f"an answer without choices: {json.dumps(answer)[:300]}"
    return None


def parse_arguments(raw: Any) -> dict:
    """A tool call's arguments as a dict. A JSON string that does not parse to an object is kept under
    "_unparsed_arguments": the environment refuses the call, as it would a model's malformed call in RL."""
    if isinstance(raw, dict):
        return raw
    if raw in (None, ""):
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {"_unparsed_arguments": str(raw)}
    return value if isinstance(value, dict) else {"_unparsed_arguments": str(raw)}


def wire_messages(messages: list[dict], send_reasoning: str = "reasoning") -> list[dict]:
    """The conversation as the chat API takes it: tool-call arguments as JSON strings; earlier turns' reasoning in
    the field `send_reasoning` names ("reasoning" or "reasoning_content"), or left out ("none"). A turn that carries
    OpenRouter's reasoning_details sends them unchanged instead of the text."""
    wire = []
    for m in messages:
        m = dict(m)
        reasoning = m.pop("reasoning_content", None)
        details = m.pop("reasoning_details", None)
        if send_reasoning != "none" and details:
            m["reasoning_details"] = details
        elif send_reasoning != "none" and reasoning:
            m[send_reasoning] = reasoning
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {
                    **call,
                    "function": {
                        **call["function"],
                        "arguments": json.dumps(call["function"].get("arguments") or {}, ensure_ascii=False),
                    },
                }
                for call in m["tool_calls"]
            ]
        wire.append(m)
    return wire


def keep_for_sft(episode, threshold: float, max_tool_errors: int = 0) -> bool:
    """Whether an episode is a training example: scored at or above the environment's success threshold, ended by
    the policy (an answer) or the environment (done), not cut off, with at most `max_tool_errors` failed calls."""
    return (
        episode.reward is not None
        and episode.reward >= threshold
        and episode.finish in ("stop", "env_done")
        and episode.tool_errors <= max_tool_errors
    )


def sft_row(episode, thinking: bool | None = None, source: dict | None = None) -> dict:
    """An episode as a `pgs train` row: messages (tool-call arguments as dicts, the reasoning in reasoning_content),
    the episode's tool schemas under "tools", the row's id; chat_template_kwargs.enable_thinking when the mode was
    set, so the student is trained in the mode the teacher answered in; `source` fields as metadata. OpenRouter's
    reasoning_details (provider blocks, possibly encrypted) are left out: the text is in reasoning_content. Messages
    after the
    last assistant turn (the results of a call that ended the episode) are left out: they train nothing."""
    messages = [{k: v for k, v in m.items() if k != "reasoning_details"} for m in episode.messages]
    while messages and messages[-1].get("role") != "assistant":
        messages.pop()
    row: dict[str, Any] = {"id": episode.row.get("id"), "messages": messages}
    if episode.tools:
        row["tools"] = episode.tools
    if thinking is not None:
        row["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
    row["reward"] = episode.reward
    if source:
        row["source"] = source
    return row
