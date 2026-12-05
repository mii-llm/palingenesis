"""pgs env run against an OpenAI-compatible endpoint: episodes played through a local HTTP server that answers as the
environment's oracle (or a degenerate policy), and the passing episodes written as `pgs train` rows."""

import http.server
import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from palingenesis.rl.catalog import registry  # noqa: E402
from palingenesis.rl.catalog.cli import main  # noqa: E402
from palingenesis.rl.catalog.endpoint import (  # noqa: E402
    EndpointError,
    EndpointPolicy,
    parse_arguments,
    wire_messages,
)
from palingenesis.rl.catalog.runner import load_rows  # noqa: E402
from palingenesis.rl.data import prompt_messages  # noqa: E402
from palingenesis.validate_data import normalize_messages, normalize_tools  # noqa: E402

ENVS = ["tools-shop", "tools-calendar", "tools-function-call", "math-boxed"]


class Server:
    """A chat-completions server: `answer(request) -> (status, body)` decides each reply; every request is kept."""

    def __init__(self, answer):
        self.requests, self.headers = [], []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                outer.headers.append(dict(self.headers))
                status, reply = answer(body)
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def completion(content="", calls=(), reasoning="", finish="stop", field="reasoning_content", details=None):
    message = {"role": "assistant", "content": content}
    if reasoning and field:
        message[field] = reasoning
    if details is not None:
        message["reasoning_details"] = details
    if calls:
        message["tool_calls"] = [
            {"id": f"c{k}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for k, (n, a) in enumerate(calls)
        ]
        finish = "tool_calls" if finish == "stop" else finish
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": {"completion_tokens": 7}}


def distinct_rows(spec, n):
    """n rows whose prompts differ (the fake server finds a row by its prompt; generators repeat questions over
    different data)."""
    seen, rows = set(), []
    for row in load_rows(spec, n=8 * n, seed=0):
        prompt = prompt_messages(dict(row))[-1]["content"]
        if not any(prompt.startswith(p) or p.startswith(prompt) for p in seen):
            seen.add(prompt)
            rows.append(row)
        if len(rows) == n:
            return rows
    pytest.skip(f"{spec.name}: fewer than {n} distinct prompts")


def oracle_server(spec, rows, **reply):
    """Answers as spec.oracle on the row whose prompt opens the conversation, with a reasoning text per turn (in
    reply["field"]; reply["details"]: OpenRouter-style reasoning_details too)."""
    by_prompt = {prompt_messages(dict(r))[-1]["content"]: r for r in rows}
    reply_fields = reply

    def answer(body):
        first_user = next(m for m in body["messages"] if m["role"] == "user")["content"]
        row = next(r for p, r in by_prompt.items() if first_user.startswith(p))
        messages = [
            dict(m, tool_calls=[{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}}
                                for c in m["tool_calls"]]) if m.get("tool_calls") else m
            for m in body["messages"]
        ]  # fmt: skip
        reply, extra = spec.oracle(row, messages), dict(reply_fields)
        if isinstance(reply, str):
            return 200, completion(reply, reasoning="I can answer now.", **extra)
        if isinstance(reply, dict):
            return 200, completion(reply.get("content") or "", reply.get("calls") or [], reasoning="Planning.", **extra)
        calls = [reply] if isinstance(reply, tuple) else list(reply)
        return 200, completion("", calls, reasoning="I need a tool.", **extra)

    return answer


@pytest.mark.parametrize("name", ENVS)
def test_oracle_endpoint_passes_and_writes_sft_rows(name, tmp_path, monkeypatch, capsys):
    pytest.importorskip("transformers")  # tool schemas from the environment's docstrings
    spec = registry.get(name)
    rows = distinct_rows(spec, 3)
    dataset = tmp_path / "rows.jsonl"
    dataset.write_text("".join(json.dumps(r) + "\n" for r in rows))
    server = Server(oracle_server(spec, rows))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    out = tmp_path / "sft.jsonl"
    try:
        code = main(["run", name, "--dataset", str(dataset), "--base_url", server.url, "--model", "teacher",
                     "--n", "3", "--k", "2", "--thinking", "on", "--sft_out", str(out), "--json"])  # fmt: skip
    finally:
        server.close()
    assert code == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["pass@1"] == 1.0 and summary["backend"] == "endpoint"
    assert summary["sft_rows"] == 3  # one passing episode per row by default
    assert all(h.get("Authorization") == "Bearer test-key" for h in server.headers)
    assert all(r["chat_template_kwargs"] == {"enable_thinking": True} for r in server.requests)
    with_tools = [r for r in server.requests if r.get("tools")]
    if any(m.get("tool_calls") for r in server.requests for m in r["messages"]):
        assert with_tools  # the schemas went to the model
        later = [m for r in server.requests for m in r["messages"] if m.get("role") == "assistant"]
        assert all(m.get("reasoning_content") for m in later)  # earlier reasoning sent back
        assert all(isinstance(c["function"]["arguments"], str) for m in later for c in m.get("tool_calls") or [])

    written = [json.loads(line) for line in out.read_text().splitlines()]
    for row in written:
        assert row["reward"] >= spec.success_threshold
        assert row["chat_template_kwargs"] == {"enable_thinking": True}
        assert row["source"]["env"] == name
        assistants = [m for m in row["messages"] if m["role"] == "assistant"]
        assert assistants and all(m.get("reasoning_content") for m in assistants)
        normalized = normalize_messages(row)
        assert normalized and normalized[-1]["role"] == "assistant"
        if any(m.get("tool_calls") for m in assistants):
            assert normalize_tools(row["tools"])


def test_degenerate_endpoint_writes_nothing(tmp_path, capsys):
    pytest.importorskip("transformers")  # tool schemas from the environment's docstrings
    server = Server(lambda body: (200, completion("I don't know.")))
    out = tmp_path / "sft.jsonl"
    try:
        code = main(["run", "tools-shop", "--base_url", server.url, "--model", "m", "--n", "4", "--k", "1",
                     "--sft_out", str(out), "--json"])  # fmt: skip
    finally:
        server.close()
    assert code == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["pass@1"] == 0.0 and summary["sft_rows"] == 0
    assert out.read_text() == ""


def test_cut_off_turn_ends_the_episode_and_is_not_kept(tmp_path, capsys):
    pytest.importorskip("transformers")  # tool schemas from the environment's docstrings
    spec = registry.get("math-boxed")
    rows = distinct_rows(spec, 2)
    dataset = tmp_path / "rows.jsonl"
    dataset.write_text("".join(json.dumps(r) + "\n" for r in rows))
    oracle = oracle_server(spec, rows)

    def truncated(body):
        status, reply = oracle(body)
        reply["choices"][0]["finish_reason"] = "length"
        return status, reply

    server = Server(truncated)
    out = tmp_path / "sft.jsonl"
    try:
        main(["run", "math-boxed", "--dataset", str(dataset), "--base_url", server.url, "--model", "m", "--n", "2",
              "--k", "1", "--sft_out", str(out), "--json"])  # fmt: skip
    finally:
        server.close()
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["finishes"] == {"length": 1.0}
    assert summary["sft_rows"] == 0


def test_openrouter_request_shape(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    policy = EndpointPolicy(
        "https://openrouter.ai/api/v1", "moonshotai/kimi-k2-thinking", thinking=True, reasoning_effort="high"
    )
    assert policy.api_key == "or-key"
    assert policy.body["reasoning"] == {"enabled": True, "effort": "high"}
    assert "chat_template_kwargs" not in policy.body and "reasoning_effort" not in policy.body
    local = EndpointPolicy("http://localhost:8080/v1", "qwen", thinking=True, reasoning_effort="low")
    assert local.body["chat_template_kwargs"] == {"enable_thinking": True}
    assert local.body["reasoning_effort"] == "low"
    with pytest.raises(ValueError):
        EndpointPolicy("http://x/v1", "m", thinking=False, reasoning_effort="high")
    monkeypatch.setenv("MY_KEY", "mine")
    assert EndpointPolicy("https://api.example.com/v1", "m", api_key_env="MY_KEY").api_key == "mine"


def test_wire_messages_reasoning_field_and_arguments():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "reasoning_content": "think",
         "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "f", "arguments": {"a": 1}}}]},
    ]  # fmt: skip
    for field in ("reasoning_content", "reasoning"):
        sent = wire_messages(messages, field)[1]
        assert sent[field] == "think" and json.loads(sent["tool_calls"][0]["function"]["arguments"]) == {"a": 1}
    assert "reasoning_content" not in wire_messages(messages, "none")[1]
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == {"a": 1}  # the episode's copy is unchanged


def test_parse_arguments():
    assert parse_arguments('{"x": 1}') == {"x": 1}
    assert parse_arguments({"x": 1}) == {"x": 1}
    assert parse_arguments("") == {} and parse_arguments(None) == {}
    assert parse_arguments("{not json") == {"_unparsed_arguments": "{not json"}
    assert parse_arguments("[1, 2]") == {"_unparsed_arguments": "[1, 2]"}


def test_errors_in_a_200_answer_are_retried_or_raised():
    import asyncio

    calls = {"n": 0}

    def flaky(body):
        calls["n"] += 1
        if calls["n"] == 1:  # OpenRouter: a provider's rate limit reported inside a 200 answer
            return 200, {"error": {"code": 429, "message": "rate limited upstream"}}
        return 200, completion("ok")

    server = Server(flaky)
    try:
        reply = asyncio.run(EndpointPolicy(server.url, "m", retries=2)({}, [{"role": "user", "content": "hi"}]))
    finally:
        server.close()
    assert reply["content"] == "ok" and calls["n"] == 2

    server = Server(lambda body: (400, {"error": {"message": "bad request"}}))
    try:
        with pytest.raises(EndpointError, match="HTTP 400"):
            asyncio.run(EndpointPolicy(server.url, "m", retries=2)({}, [{"role": "user", "content": "hi"}]))
    finally:
        server.close()
    assert len(server.requests) == 1  # a client error is not retried


def test_every_episode_failing_exits_with_the_error(capsys):
    pytest.importorskip("transformers")  # tool schemas from the environment's docstrings
    server = Server(lambda body: (401, {"error": {"message": "invalid api key"}}))
    try:
        with pytest.raises(SystemExit, match="invalid api key"):
            main(["run", "tools-shop", "--base_url", server.url, "--model", "m", "--n", "2", "--k", "1"])
    finally:
        server.close()


@pytest.mark.parametrize(
    "field, details, sent",
    [
        ("reasoning", None, "reasoning"),  # vLLM >= 0.16, Ollama, OpenRouter
        ("reasoning_content", None, "reasoning_content"),  # llama-server, SGLang, DeepSeek, Kimi
        (None, None, None),  # OpenAI: no reasoning shown, none sent
        ("reasoning", [{"type": "reasoning.encrypted", "data": "opaque"}], "reasoning_details"),  # OpenRouter blocks
    ],
)
def test_reasoning_goes_back_in_the_endpoints_own_field(field, details, sent, tmp_path, capsys):
    pytest.importorskip("transformers")
    spec = registry.get("tools-shop")
    rows = distinct_rows(spec, 2)
    dataset = tmp_path / "rows.jsonl"
    dataset.write_text("".join(json.dumps(r) + "\n" for r in rows))
    server = Server(oracle_server(spec, rows, field=field, details=details))
    out = tmp_path / "sft.jsonl"
    try:
        main(["run", "tools-shop", "--dataset", str(dataset), "--base_url", server.url, "--model", "m", "--n", "2",
              "--k", "1", "--sft_out", str(out), "--json"])  # fmt: skip
    finally:
        server.close()
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["pass@1"] == 1.0
    replayed = [m for r in server.requests for m in r["messages"] if m.get("role") == "assistant"]
    assert replayed
    names = ("reasoning", "reasoning_content", "reasoning_details")
    for m in replayed:
        assert [n for n in names if n in m] == ([sent] if sent else [])
        if sent == "reasoning_details":
            assert m["reasoning_details"] == details  # unchanged
    for row in (json.loads(line) for line in out.read_text().splitlines()):
        for m in row["messages"]:
            assert "reasoning_details" not in m
            if m["role"] == "assistant":
                assert bool(m.get("reasoning_content")) == bool(field)


def test_thinking_controls_per_endpoint():
    from palingenesis.rl.catalog.endpoint import request_dialect, thinking_fields

    assert request_dialect("https://openrouter.ai/api/v1") == "openrouter"
    assert request_dialect("https://api.deepseek.com/v1") == "deepseek"
    assert request_dialect("https://api.openai.com/v1") == "openai"
    assert request_dialect("https://api.moonshot.ai/v1") == "openai"
    assert request_dialect("http://localhost:8080/v1") == "server"
    assert thinking_fields("deepseek", False, None) == {"thinking": {"type": "disabled"}}
    assert thinking_fields("deepseek", True, "max") == {"thinking": {"type": "enabled"}, "reasoning_effort": "max"}
    assert thinking_fields("openai", False, None) == {"reasoning_effort": "none"}
    assert thinking_fields("openai", True, "high") == {"reasoning_effort": "high"}
    assert thinking_fields("server", False, None) == {"chat_template_kwargs": {"enable_thinking": False}}
    assert thinking_fields("server", None, "none") == {"reasoning_effort": "none"}
    assert thinking_fields("openrouter", None, None) == {}
    EndpointPolicy("http://x/v1", "m", thinking=False, reasoning_effort="none")  # "none" agrees with thinking off
