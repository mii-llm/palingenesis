"""MCP servers of Harbor tasks as tools of the policy (palingenesis.rl.envs.harbor_mcp and its relay): the JSON-RPC
client over stdio, the HTTP relay for streamable-http and sse, naming per harness, header templating, HarborEnv's
presentation of MCP servers and skills per profile. Servers are subprocesses on this machine (a dependency-free mock,
and the official SDK's when it is installed); the Docker tests in test_harbor_docker_more.py run them in containers."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_harbor_format import FakeDaemon, make_task  # noqa: E402

from palingenesis.rl.env import ToolFailed, ToolOutput  # noqa: E402
from palingenesis.rl.envs import harbor, harbor_mcp  # noqa: E402
from palingenesis.rl.envs.harbor_spec import MCPServer, TaskFormatError  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
LINE = FIXTURES / "mcp_line_server.py"
BASKET = FIXTURES / "mcp_basket_server.py"
RELAY = Path(harbor_mcp.__file__).with_name("harbor_mcp_relay.py")


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait(port: int, proc: subprocess.Popen) -> None:
    deadline = time.time() + 30
    while time.time() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        if proc.poll() is not None:
            raise RuntimeError("the test server exited")
        time.sleep(0.1)
    raise TimeoutError("the test server did not start")


@pytest.fixture
def http_server(tmp_path, monkeypatch):
    """Start the mock server in an HTTP mode: serve(mode, *extra, env={}) -> (url, request log path)."""
    procs = []

    def serve(mode: str, *extra: str, env: dict | None = None):
        port = _port()
        log = tmp_path / f"requests-{port}.jsonl"
        proc = subprocess.Popen([sys.executable, str(LINE), mode, str(port), *extra],
                                env={"PATH": "/usr/bin:/bin", "MCP_TEST_LOG": str(log), **(env or {})},
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
        procs.append(proc)
        _wait(port, proc)
        path = "/mcp" if mode == "streamable-http" else "/sse"
        return f"http://127.0.0.1:{port}{path}", log

    yield serve
    for proc in procs:
        proc.kill()
        proc.wait(10)


def _relay(transport: str, url: str, headers: dict | None = None, timeout: float = 10) -> harbor_mcp.LineClient:
    config = json.dumps({"transport": transport, "url": url, "headers": headers or {}, "timeout": timeout})
    return harbor_mcp.LineClient([sys.executable, "-I", "-u", str(RELAY)], transport, prelude=config)


def _stdio(env: dict | None = None) -> harbor_mcp.LineClient:
    return harbor_mcp.LineClient([sys.executable, "-u", str(LINE), "stdio"], "line")


def _exercise(client: harbor_mcp.LineClient) -> dict:
    client.start()
    try:
        client.initialize(10)
        tools = client.list_tools(10)
        echo = client.call_tool("echo", {"text": "hi"}, 10)
        fail = client.call_tool("fail", {}, 10)
        picture = client.call_tool("picture", {}, 10)
        whoami = client.call_tool("whoami", {}, 10)
        return {"version": client.protocol_version, "tools": [t["name"] for t in tools], "echo": echo,
                "fail": fail, "picture": picture, "whoami": whoami}  # fmt: skip
    finally:
        client.close()


def _check(result: dict) -> None:
    assert result["version"] == harbor_mcp.PROTOCOL_VERSION
    assert result["tools"][:5] == ["echo", "fail", "picture", "slow", "whoami"] and len(result["tools"]) == 8  # 3 pages
    assert harbor_mcp.result_content(result["echo"], False) == ("echo: hi", [])
    assert result["fail"]["isError"] is True
    text, pictures = harbor_mcp.result_content(result["picture"], True)
    assert text == "a picture" and pictures == [b"\x89PNG\r\n\x1a\nfake"]
    assert harbor_mcp.result_content(result["picture"], False)[0] == "a picture\n[image content omitted]"


# ====================================================================== the client and the relay


def test_stdio_client_answers_server_pings_paginates_and_reads_every_content_kind():
    """The mock pings the client before every tools/call: a client that ignored server requests would hang."""
    _check(_exercise(_stdio()))


def test_a_call_that_times_out_is_cancelled_and_a_dead_server_is_reported():
    client = _stdio()
    client.start()
    try:
        client.initialize(10)
        with pytest.raises(harbor_mcp.MCPError, match="did not answer tools/call within"):
            client.call_tool("slow", {"seconds": 5}, 0.5)
        assert client.call_tool("echo", {"text": "after"}, 10)["content"][0]["text"] == "echo: after"
        client.proc.kill()
        client.proc.wait()
        time.sleep(0.2)
        with pytest.raises(harbor_mcp.MCPError, match="exited"):
            client.call_tool("echo", {"text": "x"}, 5)
    finally:
        client.close()


@pytest.mark.parametrize("mode", [("streamable-http",), ("streamable-http", "sse"), ("sse",)])
def test_relay_carries_every_http_transport_with_headers_session_and_version(http_server, mode):
    """streamable-http with JSON and with event-stream answers, and the 2024-11-05 SSE transport; the relay sends
    the task's headers, the session id and (streamable-http) MCP-Protocol-Version, and closes the session."""
    url, log = http_server(*mode, env={"MCP_TEST_TOKEN": "s3cret"})
    result = _exercise(_relay(mode[0], url, {"Authorization": "Bearer s3cret", "X-Task": "t1"}))
    _check(result)
    seen = result["whoami"]["structuredContent"]
    assert seen["authorization"] == "Bearer s3cret" and seen["x-task"] == "t1"
    requests = [json.loads(line) for line in log.read_text().splitlines()]
    if mode[0] == "streamable-http":
        posts = [r for r in requests if r["method"] == "POST"]
        assert all(r["headers"].get("Mcp-Session-Id") for r in posts[1:])
        assert all(r["headers"].get("MCP-Protocol-Version") == harbor_mcp.PROTOCOL_VERSION for r in posts[1:])
        assert requests[-1]["method"] == "DELETE"  # the session is closed when the client is
    else:
        assert requests[0]["method"] == "GET" and all(r["path"].startswith("/messages") for r in requests[1:])


def test_relay_turns_http_failures_into_errors_of_the_failed_request(http_server):
    url, _ = http_server("streamable-http", env={"MCP_TEST_TOKEN": "right"})
    client = _relay("streamable-http", url, {"Authorization": "Bearer wrong"})
    client.start()
    try:
        with pytest.raises(harbor_mcp.MCPError, match="HTTP 401"):
            client.initialize(10)
    finally:
        client.close()
    client = _relay("streamable-http", "http://127.0.0.1:1/mcp")
    client.start()
    try:
        with pytest.raises(harbor_mcp.MCPError, match="cannot reach"):
            client.initialize(10)
    finally:
        client.close()


def test_a_server_that_answers_an_unsupported_version_is_refused(http_server):
    url, _ = http_server("streamable-http", env={"MCP_TEST_VERSION": "2026-07-28"})
    client = _relay("streamable-http", url)
    client.start()
    try:
        with pytest.raises(harbor_mcp.MCPError, match="2026-07-28"):
            client.initialize(10)
    finally:
        client.close()


def test_the_official_sdk_servers_over_stdio_sse_and_streamable_http():
    """Conformance with the reference implementation (the mcp SDK): its servers on the three transports."""
    pytest.importorskip("mcp")

    def run(client):
        client.start()
        try:
            client.initialize(20)
            names = [t["name"] for t in client.list_tools(20)]
            made = client.call_tool("create_basket", {}, 20)
            basket = json.loads(made["content"][0]["text"])["basket_id"]
            added = client.call_tool("add_item", {"basket_id": basket, "sku": "apple"}, 20)
            refused = client.call_tool("add_item", {"basket_id": basket, "sku": "kiwi"}, 20)
            return names, added, refused
        finally:
            client.close()

    results = [run(harbor_mcp.LineClient([sys.executable, str(BASKET)], "basket"))]
    for transport in ("streamable-http", "sse"):
        port = _port()
        code = (f"import runpy; g = runpy.run_path({str(BASKET)!r}, run_name='lib'); "
                f"g['server'].run({transport!r}, port={port})")  # fmt: skip
        proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            _wait(port, proc)
            path = "/mcp" if transport == "streamable-http" else "/sse"
            results.append(run(_relay(transport, f"http://127.0.0.1:{port}{path}", timeout=20)))
        finally:
            proc.kill()
            proc.wait(10)
    for names, added, refused in results:
        assert {"create_basket", "add_item", "total"} <= set(names)
        assert "added apple" in added["content"][0]["text"] and not added.get("isError")
        assert refused["isError"] and "unknown sku" in refused["content"][0]["text"]


# ====================================================================== the bridge


def test_bridge_names_tools_per_harness_and_routes_calls():
    servers = [MCPServer("files", "stdio", command="x"), MCPServer("my server.v2", "stdio", command="y")]
    bridge = harbor_mcp.MCPBridge(servers, lambda s: _stdio(), harbor_mcp.claude_code_name, 20, 10)
    bridge.connect()
    try:
        names = [s["function"]["name"] for s in bridge.schemas()]
        assert "mcp__files__echo" in names and "mcp__my_server_v2__echo" in names and len(names) == 16
        echo = next(s for s in bridge.schemas() if s["function"]["name"] == "mcp__files__echo")["function"]
        assert echo["parameters"]["required"] == ["text"] and echo["description"] == "Echo text."  # passed through
        assert bridge.call("mcp__files__echo", {"text": "a"}) == ("echo: a", [], False)
        assert bridge.call("mcp__files__fail", {})[2] is True
        first = bridge.clients["files"].proc.pid
        bridge.restart_stdio()  # a fresh agent session: its stdio servers start anew
        assert bridge.clients["files"].proc.pid != first and bridge.call("mcp__files__echo", {"text": "b"})[0] == "echo: b"
    finally:
        bridge.close()
    assert harbor_mcp.NAMING["single"]("db", "query") == "db_query"
    assert harbor_mcp.NAMING["double"]("db", "query") == "db__query"
    long = harbor_mcp._fit("mcp__" + "s" * 40 + "__" + "t" * 40, set())
    assert len(long) == 64 and long != harbor_mcp._fit("mcp__" + "s" * 40 + "__" + "t" * 41, set())


def test_a_server_that_never_comes_up_fails_within_the_startup_timeout():
    servers = [MCPServer("dead", "stdio", command="x")]
    bridge = harbor_mcp.MCPBridge(servers, lambda s: harbor_mcp.LineClient([sys.executable, "-c", "pass"], "dead"),
                                  startup_timeout=2.5)  # fmt: skip
    start = time.monotonic()
    with pytest.raises(harbor_mcp.MCPError, match="'dead' .* could not be used within 2.5 s"):
        bridge.connect()
    assert time.monotonic() - start < 10


def test_header_templates_read_the_agent_environment_and_only_allowed_host_variables(monkeypatch):
    server = MCPServer("api", "streamable-http", url="http://api/mcp",
                       headers=(("Authorization", "Bearer ${TOKEN}"), ("X-Region", "${REGION:-eu}")))  # fmt: skip
    monkeypatch.setenv("TOKEN", "from-host")
    with pytest.raises(TaskFormatError, match="mcp_host_variables"):
        harbor_mcp.header_values(server, {}, ())  # Harbor asks before a task reads host variables: refused here
    assert harbor_mcp.header_values(server, {}, ["TOKEN"]) == {"Authorization": "Bearer from-host", "X-Region": "eu"}
    assert harbor_mcp.header_values(server, {"TOKEN": "agent", "REGION": "us"}, True) == {
        "Authorization": "Bearer agent", "X-Region": "us"}  # fmt: skip


def test_prompt_listing_is_terminus_and_swe_agent_wording():
    servers = [MCPServer("db", "stdio", command="python", args=("srv.py", "a b")), MCPServer("web", "sse", url="http://w/sse")]
    assert harbor_mcp.prompt_listing(servers) == (
        "\n\nMCP Servers:\nThe following MCP servers are available for this task.\n"
        "- db: stdio transport, command: python srv.py a b\n- web: sse transport, url: http://w/sse\n"
    )
    assert "command: python srv.py 'a b'\n" in harbor_mcp.prompt_listing(servers, quoted=True)


def test_docker_launcher_runs_stdio_in_the_agent_container_and_http_through_a_helper(monkeypatch):
    daemon = FakeDaemon()
    monkeypatch.setattr(harbor, "_docker", daemon)
    monkeypatch.setattr(harbor, "_live", set())  # (the stand-in runtime below is never stopped)

    class Runtime:
        name, workdir, sidecar, helpers = "pgs-abc", "/app", "pgs-abc-net", []

    rt = Runtime()
    launcher = harbor_mcp.DockerLauncher(rt, "agent", {"TOKEN": "t0k"}, (), daemon)
    stdio = launcher(MCPServer("fs", "stdio", command="mcp-fs", args=("--root", "/app")))
    assert stdio.argv[:3] == ["docker", "exec", "-i"] and stdio.argv[stdio.argv.index("-u") + 1] == "agent"
    assert stdio.argv[-6:] == ["-w", "/app", "pgs-abc", "mcp-fs", "--root", "/app"]  # as the agent, in its workdir
    http = launcher(MCPServer("db", "streamable-http", url="http://db:8000/mcp", headers=(("Authorization", "Bearer ${TOKEN}"),)))
    run = next(c for c in daemon.calls if c[0] == "run")
    assert "--network" in run and run[run.index("--network") + 1] == "container:pgs-abc-net"  # the egress namespace
    assert rt.helpers == ["pgs-abc-mcp"] and "t0k" not in " ".join(http.argv)  # credentials go on stdin only
    assert json.loads(http.prelude)["headers"] == {"Authorization": "Bearer t0k"}
    assert http.argv[:4] == ["docker", "exec", "-i", "pgs-abc-mcp"] and http.argv[4:8] == ["python3", "-I", "-u", "-c"]


# ====================================================================== HarborEnv: presentation per profile


class LocalLauncher:
    """DockerLauncher's stand-in: every server is the local stdio mock."""

    def __init__(self, rt, user, agent_env, host_variables, docker, timeout=30.0):
        self.rt = rt

    def __call__(self, server):
        return _stdio()


MCP_TASK = """schema_version = "1.4"
[environment]
skills_dir = "/skills"
[[environment.mcp_servers]]
name = "notes"
transport = "stdio"
command = "notes-server"
args = ["--db", "/data/n.db"]
[[environment.mcp_servers]]
name = "search"
transport = "streamable-http"
url = "http://search:8000/mcp"
"""

SKILL = "---\nname: pdf-tools\ndescription: Read and fill PDF forms.\n---\n# PDF tools\nUse pdftk.\n"


@pytest.fixture
def mcp_daemon(monkeypatch):
    daemon = FakeDaemon().install(monkeypatch)
    monkeypatch.setattr(harbor_mcp, "DockerLauncher", LocalLauncher)

    def skills(name, user, cmd, env, workdir):
        if "/skills" not in cmd:
            return 0, b""
        return 0, b"\x1e/skills/pdf-tools/SKILL.md\x1f" + SKILL.encode() + b"\x1e/skills/broken/SKILL.md\x1fno front matter"

    daemon.on(lambda c: "SKILL.md" in c, skills)
    return daemon


def test_default_dialect_gets_mcp_tools_and_the_skills_listing(tmp_path, mcp_daemon):
    root = make_task(tmp_path / "t", MCP_TASK)
    env = harbor.HarborEnv()
    extra = env.reset(task_dir=str(root))
    try:
        names = [s["function"]["name"] for s in env.tool_schemas()]
        assert names[:5] == list(harbor.TOOL_SCHEMAS) and "mcp__notes__echo" in names and "mcp__search__echo" in names
        assert env.call_tool("mcp__notes__echo", {"text": "hello"}) == "echo: hello"
        with pytest.raises(ToolFailed, match="it broke"):  # isError: the policy sees "Error: ..." (a tool error)
            env.call_tool("mcp__search__fail", {})
        assert env.call_tool("mcp__notes__picture", {}) == "a picture\n[image content omitted]"
        # skills: name, description and SKILL.md location of each valid skill, appended to the instruction
        assert "<name>pdf-tools</name>" in extra and "<location>/skills/pdf-tools/SKILL.md</location>" in extra
        assert "Read and fill PDF forms." in extra and "broken" not in extra and extra.startswith("Skills")
        skill_reads = [e for e in mcp_daemon.execs if "SKILL.md" in e["cmd"]]
        assert skill_reads and skill_reads[0]["container"] == env.rt.name
    finally:
        env.close()
    env = harbor.HarborEnv(mcp_images=True, skills=False, mcp="tools")
    assert env.reset(task_dir=str(root)) is None
    try:
        out = env.call_tool("mcp__notes__picture", {})
        assert isinstance(out, ToolOutput) and out.text == "a picture" and out.images == [b"\x89PNG\r\n\x1a\nfake"]
    finally:
        env.close()


def test_harness_profiles_present_mcp_and_skills_as_their_harbor_integration_does(tmp_path, mcp_daemon):
    root = make_task(tmp_path / "t", MCP_TASK)
    env = harbor.HarborEnv(profile="opencode")
    conversation = env.reset(task_dir=str(root))
    try:  # a native harness: its own tool names (opencode: <server>_<tool>); skills listed in the instruction
        names = [s["function"]["name"] for s in env.tool_schemas()]
        assert "notes_echo" in names and "search_whoami" in names and "bash" in names
        assert env.call_tool("notes_echo", {"text": "x"}) == "echo: x"
        assert "<available_skills>" in conversation[-1]["content"]
    finally:
        env.close()
    env = harbor.HarborEnv(profile="terminus-2")
    conversation = env.reset(task_dir=str(root))
    try:  # terminus-2: the servers listed in the instruction, its own skills block, no MCP tools
        text = conversation[-1]["content"]
        assert "MCP Servers:\nThe following MCP servers are available for this task.\n" in text
        assert "- notes: stdio transport, command: notes-server --db /data/n.db" in text
        assert "- search: streamable-http transport, url: http://search:8000/mcp" in text
        assert "\n<available_skills>\n  <skill>\n    <name>pdf-tools</name>" in text and "Skills (folders" not in text
        assert env.bridge is None
    finally:
        env.close()
    env = harbor.HarborEnv(profile="mini-swe-agent")
    conversation = env.reset(task_dir=str(root))
    try:  # mini-swe-agent: MCP listed, no skills (its Harbor integration has none)
        text = conversation[-1]["content"]
        assert "MCP Servers:" in text and "available_skills" not in text
    finally:
        env.close()
    env = harbor.HarborEnv(mcp="off")
    env.reset(task_dir=str(root))
    try:
        assert not any(s["function"]["name"].startswith("mcp__") for s in env.tool_schemas())
    finally:
        env.close()
    with pytest.raises(TaskFormatError, match="text protocol"):
        harbor.HarborEnv(profile="terminus-2", mcp="tools").reset(task_dir=str(root))


def test_describe_task_lists_mcp_servers_and_skills(tmp_path):
    root = make_task(tmp_path / "t", MCP_TASK.replace('url = "http://search:8000/mcp"',
                                                      'url = "http://search:8000/mcp"\nheaders = {Authorization = "Bearer ${K}"}'))  # fmt: skip
    out = harbor.describe_task(root)
    assert out["mcp_servers"][0] == {"name": "notes", "transport": "stdio", "command": "notes-server --db /data/n.db"}
    assert out["mcp_servers"][1]["headers"] == ["Authorization"] and out["skills_dir"] == "/skills"
    assert not out["warnings"]
