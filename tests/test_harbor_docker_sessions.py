"""Real-container checks of multi-step sessions, MCP servers, skills and registry fetches (skipped without Docker).

    pytest tests/test_harbor_docker_sessions.py            # on a Docker host (no GPU); images: python:3.12-slim,
                                                           # the MCP bridge's python:3.12-alpine, the egress sidecar

scripts/gpu_checks/harbor_conformance.sh runs them with a disk guard and removes the images they built."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_harbor_format import _docker_ok, _multi_step_task, make_task  # noqa: E402

from palingenesis.rl.envs import harbor  # noqa: E402
from palingenesis.rl.scenarios import build_scenario, play  # noqa: E402
from palingenesis.rl.scenarios.runtime import EndSession  # noqa: E402

pytestmark = pytest.mark.skipif(not _docker_ok(), reason="docker unavailable")
FIXTURES = Path(__file__).parent / "fixtures"


async def _call(tools, name, **arguments):
    try:
        return await tools[name](**arguments)
    except EndSession as end:
        return str(end)


def _step_tests(root: Path) -> None:
    for name in ("one", "two"):
        (root / "steps" / name / "tests" / "test.sh").write_text(
            f"#!/bin/bash\n[ -f /app/{name}.txt ] && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt\n"
        )


@pytest.mark.parametrize("mode", ["fresh", "continue"])
def test_docker_two_step_task_runs_one_session_per_step_in_one_container(tmp_path, mode):
    root = _multi_step_task(tmp_path)
    _step_tests(root)
    seen = {}

    async def worker(messages, tools):
        task = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        step = "two" if "Write two." in task else "one"
        seen[step] = await _call(tools, "bash", command="ls /app")  # the container persists between sessions
        await _call(tools, "bash", command=f"echo 1 > /app/{step}.txt")
        await _call(tools, "submit")
        return f"Wrote {step}."

    scenario = build_scenario("harbor_steps", {"env_args": {"step_sessions": mode}})
    episode = play(scenario, harbor.harbor_rows(root), {"agent": worker})[0][0]
    first, second = episode.sessions
    assert first.rewards["trial"] == second.rewards["trial"] == 1.0 and scenario.episode_outcome(episode) == 1.0
    assert (first.rewards["step"], second.rewards["step"]) == (1.0, 1.0)
    assert "one.txt" in seen["two"] and "seed_two.txt" in seen["two"]  # step one's work and step two's files
    remembered = any("Write one." in str(m.get("content")) for m in second.messages)
    assert remembered == (mode == "continue")
    r = harbor.check_task(root)  # oracle and nop through every step: the trial reward
    assert r["valid"] and r["oracle"] == 1.0 and r["nop"] == 0.0, r


MCP_TOML = """schema_version = "1.4"
[environment]
network_mode = "{network}"
skills_dir = "/skills"
[[environment.mcp_servers]]
name = "http"
transport = "streamable-http"
url = "http://mcp-http:8000/mcp"
headers = {{Authorization = "Bearer ${{MCP_TOKEN}}"}}
[[environment.mcp_servers]]
name = "sse"
transport = "sse"
url = "http://mcp-sse:8001/sse"
[[environment.mcp_servers]]
name = "local"
transport = "stdio"
command = "python3"
args = ["/opt/mcp_line_server.py", "stdio"]
"""

COMPOSE = """services:
  mcp-http:
    build: ./mcp
    command: ["python3", "/opt/mcp_line_server.py", "streamable-http", "8000"]
    environment: {MCP_TEST_TOKEN: "tkn"}
  mcp-sse:
    build: ./mcp
    command: ["python3", "/opt/mcp_line_server.py", "sse", "8001"]
"""


def _mcp_task(tmp_path: Path, network: str) -> Path:
    dockerfile = "FROM python:3.12-slim\nCOPY mcp_line_server.py /opt/mcp_line_server.py\nCOPY skills/ /skills/\nWORKDIR /app\n"
    root = make_task(tmp_path / f"mcp-{network}", MCP_TOML.format(network=network), dockerfile=dockerfile,
                     files={"environment/docker-compose.yaml": COMPOSE,
                            "environment/mcp/Dockerfile": "FROM python:3.12-slim\nCOPY mcp_line_server.py /opt/\n",
                            "environment/skills/pdf-tools/SKILL.md":
                                "---\nname: pdf-tools\ndescription: Read and fill PDF forms.\n---\nUse pdftk.\n"})  # fmt: skip
    for where in ("environment", "environment/mcp"):
        shutil.copy(FIXTURES / "mcp_line_server.py", root / where / "mcp_line_server.py")
    return root


@pytest.mark.parametrize("network", ["no-network", "public"])
def test_docker_mcp_sidecars_are_reached_through_the_task_network_and_skills_are_listed(tmp_path, network):
    """Compose sidecars on streamable-http and sse, a stdio server in the agent's container. With no-network every
    service shares the egress sidecar's namespace (the bridge joins it: the policy blocks the internet, not the
    sidecars); with public the bridge joins the agent container's namespace and resolves the service names."""
    root = _mcp_task(tmp_path, network)
    env = harbor.HarborEnv(mcp_env={"MCP_TOKEN": "tkn"}, mcp_startup_timeout=90)
    extra = env.reset(task_dir=str(root))
    helper = f"{env.rt.name}-mcp"
    try:
        names = {s["function"]["name"] for s in env.tool_schemas()}
        assert {"mcp__http__echo", "mcp__sse__echo", "mcp__local__echo"} <= names
        for server in ("http", "sse", "local"):
            assert env.call_tool(f"mcp__{server}__echo", {"text": server}) == f"echo: {server}"
        assert "Bearer tkn" in env.call_tool("mcp__http__whoami", {})
        assert helper in env.rt.helpers
        # the URL resolves only inside the task's network: not on this host
        if shutil.which("getent"):
            assert subprocess.run(["getent", "hosts", "mcp-http"], capture_output=True).returncode != 0
        # skills: listed in the instruction and readable by the agent
        assert "<location>/skills/pdf-tools/SKILL.md</location>" in extra
        assert "Use pdftk." in env.call_tool("bash", {"command": "cat /skills/pdf-tools/SKILL.md"})
        if network == "no-network":
            probe = "python3 -c \"import urllib.request; urllib.request.urlopen('https://pypi.org', timeout=5)\" 2>/dev/null && echo online || echo offline"
            assert env.call_tool("bash", {"command": probe, "timeout": 30}).strip().endswith("offline")
    finally:
        env.close()
    left = subprocess.run(["docker", "ps", "-aq", "--filter", f"name={helper}"], capture_output=True, text=True)
    assert left.stdout.strip() == ""  # the bridge's helper container goes with the episode


def test_docker_registry_fetch_from_a_local_repository_then_check(tmp_path):
    if not shutil.which("git"):
        pytest.skip("git unavailable")
    repo = tmp_path / "repo"
    make_task(repo / "tasks" / "hello", 'schema_version = "1.4"\n[environment]\nnetwork_mode = "no-network"\n',
              test='[ "$(cat /app/out.txt)" = done ] && echo 1 > /logs/verifier/reward.txt '
                   "|| echo 0 > /logs/verifier/reward.txt")  # fmt: skip
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}  # fmt: skip
    for args in (["init", "-q", "-b", "main"], ["add", "."], ["commit", "-qm", "tasks"]):
        subprocess.run(["git", *args], cwd=repo, env=env, check=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps([{"name": "local", "version": "1.0", "description": "", "tasks": [
        {"name": "hello", "git_url": f"file://{repo}", "git_commit_id": commit, "path": "tasks/hello"}]}]))  # fmt: skip
    out = tmp_path / "out"
    assert harbor.main(["fetch", "registry:local@1.0", "--registry-path", str(registry), "--out", str(out),
                        "--require-pinned"]) == 0  # fmt: skip
    r = harbor.check_task(out / "hello")
    assert r["valid"] and r["oracle"] == 1.0 and r["nop"] == 0.0, r
