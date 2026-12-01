"""MCP servers of a Harbor task ([[environment.mcp_servers]]) as tools of the policy.

Harbor declares the servers and leaves their registration to the agent harness (Claude Code, Codex, ... register them
natively; terminus-2 and mini-swe-agent list them in the instruction). Here the policy is the agent, so HarborEnv
bridges them: at the start of an episode it connects to every declared server, lists its tools, gives them to the
policy as function tools and routes the calls.

Where the client runs. A task's MCP servers are usually Compose sidecars reachable only from the task's network
(`http://mcp-server:8000/mcp`), and the task's network policy must hold for them as for anything the agent does. So the
connection is made from inside the sandbox's network namespace, never from the training host:

  stdio            the server command runs in the agent's container, as the agent's user, in the working directory,
                   with the container's environment (`docker exec -i`), exactly where a harness running in the task
                   would spawn it; this process speaks MCP over that pipe.
  sse /            a small helper container joins the sandbox's network namespace (the egress-control sidecar's when
  streamable-http  the task has one, else the agent container's: `docker run --network container:<name>`) and runs
                   harbor_mcp_relay, which carries the messages over HTTP. Service names resolve as in the task, the
                   egress rules apply to its connections, and the agent cannot see or alter it (it shares the network
                   only: no files, no processes). Its image is a digest-pinned python:alpine, pulled once.

Running the client in the agent's own container was rejected: the image may have no Python or curl, and the policy
could read or kill the client (and the resolved header credentials in its environment). Running it on the host was
rejected: compose service names do not resolve there and the task's egress policy would not apply.

The protocol is MCP's (modelcontextprotocol.io, "Base Protocol", "Lifecycle", "Transports", "Tools"): JSON-RPC 2.0,
the initialize handshake (this client offers 2025-11-25 and accepts 2024-11-05, 2025-03-26, 2025-06-18 and
2025-11-25; a server answering with another version is refused), notifications/initialized, tools/list with its
pagination, tools/call, notifications/cancelled for a call that timed out, answers to the server's ping. The client
declares no capabilities (no sampling, roots or elicitation): other server requests get "method not found". The tool
list is read once per connection (notifications/tools/list_changed is ignored). A stdio server is restarted for every
agent session (a fresh harness process spawns its servers anew); HTTP servers persist with the sandbox.
"""

from __future__ import annotations

import base64
import hashlib
import itertools
import json
import logging
import os
import re
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from palingenesis.rl.envs.harbor_spec import MCPServer, TaskFormatError, resolve_header

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "2025-11-25"
SUPPORTED_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
# The relay's image: python:3.12-alpine3.22 (multi-platform index), pinned by digest.
BRIDGE_IMAGE = "python:3.12-alpine3.22@sha256:a190708a2dec1bd18b1decb539f8e8f5407abaa9bf39cacda583f7f8c11db322"
RELAY_SOURCE = (Path(__file__).with_name("harbor_mcp_relay.py")).read_text(encoding="utf-8")
STDERR_KEPT = 4096
_NAME_BAD = re.compile(r"[^A-Za-z0-9_-]")


class MCPError(RuntimeError):
    """An MCP server failed: it could not be reached, answered with an error, or did not answer in time."""


# ------------------------------------------------------------------ naming


def _clean(text: str) -> str:
    return _NAME_BAD.sub("_", text)


def claude_code_name(server: str, tool: str) -> str:
    """Claude Code's MCP tool names: mcp__<server>__<tool>, characters outside [A-Za-z0-9_-] replaced by _."""
    return f"mcp__{_clean(server)}__{_clean(tool)}"


def single_underscore_name(server: str, tool: str) -> str:
    """opencode's names: <server>_<tool>, sanitised the same way."""
    return f"{_clean(server)}_{_clean(tool)}"


def double_underscore_name(server: str, tool: str) -> str:
    """goose's names (an extension's tools): <server>__<tool>."""
    return f"{_clean(server)}__{_clean(tool)}"


NAMING = {"claude-code": claude_code_name, "single": single_underscore_name, "double": double_underscore_name}


def _fit(name: str, taken: set[str], limit: int = 64) -> str:
    """A function name within the usual 64-character limit, unique among taken (a short hash keeps it so)."""
    if len(name) <= limit and name not in taken:
        return name
    digest = hashlib.sha256(name.encode()).hexdigest()[:8]
    return f"{name[: limit - 9]}_{digest}"


# ------------------------------------------------------------------ results


def result_content(result: dict, images: bool) -> tuple[str, list[bytes]]:
    """(text, images) of a tools/call result: text items and embedded text resources as text; images as bytes when
    `images` (else a placeholder); audio, binary resources and resource links as short placeholders; the structured
    content when there is no content."""
    parts, pictures = [], []
    for item in result.get("content") or []:
        kind = item.get("type") if isinstance(item, dict) else None
        if kind == "text":
            parts.append(str(item.get("text", "")))
        elif kind == "image" and images and item.get("data"):
            try:
                pictures.append(base64.b64decode(item["data"]))
            except ValueError:
                parts.append("[image omitted: invalid data]")
        elif kind == "resource":
            resource = item.get("resource") or {}
            text = resource.get("text")
            parts.append(text if text is not None else f"[binary resource {resource.get('uri', '')}]")
        elif kind == "resource_link":
            parts.append(f"[resource {item.get('uri', '')}]")
        else:
            parts.append(f"[{kind or 'unknown'} content omitted]")
    if not parts and not pictures and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    return "\n".join(parts), pictures


# ------------------------------------------------------------------ JSON-RPC over a line stream


class LineClient:
    """An MCP client over a subprocess's stdin / stdout, one JSON-RPC message per line (the stdio transport, and the
    relay's interface). Thread-safe: requests from several threads interleave and are matched by id."""

    def __init__(self, argv: list[str], name: str, prelude: str | None = None, on_close: Callable | None = None):
        self.argv, self.name, self.prelude, self.on_close = argv, name, prelude, on_close
        self.proc: subprocess.Popen | None = None
        self._ids = itertools.count(1)
        self._pending: dict[Any, list] = {}  # id -> [threading.Event, response]
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._stderr = bytearray()
        self._dead = threading.Event()
        self.server_info: dict = {}
        self.protocol_version = ""
        self.capabilities: dict = {}
        self.tools: list[dict] = []

    # ---------------------------------------------------------------- process

    def start(self) -> None:
        self.proc = subprocess.Popen(
            self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
        )
        threading.Thread(target=self._read, daemon=True, name=f"mcp-{self.name}").start()
        threading.Thread(target=self._drain, daemon=True, name=f"mcp-{self.name}-err").start()
        if self.prelude is not None:
            self._write(self.prelude)

    def _drain(self) -> None:
        for chunk in iter(lambda: self.proc.stderr.read(4096), b""):
            self._stderr += chunk
            if len(self._stderr) > STDERR_KEPT:
                del self._stderr[: len(self._stderr) - STDERR_KEPT]

    @property
    def stderr_tail(self) -> str:
        return bytes(self._stderr).decode(errors="replace").strip()[-600:]

    def _read(self) -> None:
        try:
            for raw in iter(self.proc.stdout.readline, b""):
                line = raw.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except ValueError:
                    logger.debug("MCP server %s wrote a line that is not JSON: %r", self.name, line[:200])
                    continue
                for m in message if isinstance(message, list) else [message]:
                    if isinstance(m, dict):
                        self._dispatch(m)
        finally:
            self._dead.set()
            with self._lock:
                pending, self._pending = self._pending, {}
            for slot in pending.values():
                slot[0].set()

    def _dispatch(self, m: dict) -> None:
        if "method" in m and m.get("id") is not None:  # a request from the server
            if m["method"] == "ping":
                self._send({"jsonrpc": "2.0", "id": m["id"], "result": {}})
            else:
                error = {"code": -32601, "message": f"method not found: {m['method']} (the client declares none)"}
                self._send({"jsonrpc": "2.0", "id": m["id"], "error": error})
            return
        if "method" in m:  # a notification: logging, progress, list_changed; nothing to do
            return
        with self._lock:
            slot = self._pending.pop(m.get("id"), None)
        if slot is not None:
            slot[1] = m
            slot[0].set()

    def _write(self, line: str) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise MCPError(f"MCP server {self.name!r} is not running")
        with self._write_lock:
            try:
                self.proc.stdin.write(line.encode() + b"\n")
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                raise MCPError(f"MCP server {self.name!r} has exited: {self.stderr_tail or 'no output'}") from None

    def _send(self, message: dict) -> None:
        self._write(json.dumps(message, ensure_ascii=False, separators=(",", ":")))

    @property
    def alive(self) -> bool:
        return self.proc is not None and not self._dead.is_set() and self.proc.poll() is None

    # ---------------------------------------------------------------- JSON-RPC

    def notify(self, method: str, params: dict | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})})

    def request(self, method: str, params: dict | None = None, timeout: float = 30.0) -> dict:
        rid = next(self._ids)
        slot: list = [threading.Event(), None]
        with self._lock:
            if self._dead.is_set():
                raise MCPError(f"MCP server {self.name!r} has exited: {self.stderr_tail or 'no output'}")
            self._pending[rid] = slot
        message = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            message["params"] = params
        try:
            self._send(message)
        except MCPError:
            with self._lock:
                self._pending.pop(rid, None)
            raise
        if not slot[0].wait(max(0.0, timeout)):
            with self._lock:
                self._pending.pop(rid, None)
            try:
                self.notify("notifications/cancelled", {"requestId": rid, "reason": "timed out"})
            except MCPError:
                pass
            raise MCPError(f"MCP server {self.name!r} did not answer {method} within {timeout:g} s")
        response = slot[1]
        if response is None:
            raise MCPError(f"MCP server {self.name!r} has exited: {self.stderr_tail or 'no output'}")
        if "error" in response:
            error = response["error"] or {}
            raise MCPError(f"MCP error {error.get('code')}: {error.get('message')}")
        return response.get("result") or {}

    # ---------------------------------------------------------------- MCP

    def initialize(self, timeout: float) -> None:
        from palingenesis import __version__

        result = self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "palingenesis", "version": str(__version__)},
            },
            timeout,
        )
        version = result.get("protocolVersion")
        if version not in SUPPORTED_VERSIONS:
            raise MCPError(
                f"MCP server {self.name!r} answered with protocol version {version!r}; this client speaks "
                f"{', '.join(SUPPORTED_VERSIONS)} (servers that serve only the stateless 2026-07-28 revision are "
                "not supported)"
            )
        self.protocol_version = version
        self.server_info = result.get("serverInfo") or {}
        self.capabilities = result.get("capabilities") or {}
        self.notify("notifications/initialized")

    def list_tools(self, timeout: float) -> list[dict]:
        tools, cursor, pages = [], None, 0
        while True:
            try:
                page = self.request("tools/list", {"cursor": cursor} if cursor else {}, timeout)
            except MCPError as error:
                if "-32601" in str(error) and not tools:  # a server without tools
                    return []
                raise
            tools += [t for t in page.get("tools") or [] if isinstance(t, dict) and t.get("name")]
            cursor = page.get("nextCursor")
            pages += 1
            if not cursor or pages > 1000:
                return tools

    def call_tool(self, name: str, arguments: dict, timeout: float) -> dict:
        return self.request("tools/call", {"name": name, "arguments": arguments}, timeout)

    def close(self) -> None:
        proc = self.proc
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if self.on_close is not None:
            try:
                self.on_close()
            except Exception:  # noqa: BLE001 — cleanup is best effort
                logger.debug("MCP server %s: cleanup failed", self.name, exc_info=True)


# ------------------------------------------------------------------ the episode's servers


@dataclass
class Route:
    server: str
    tool: str
    schema: dict


@dataclass
class MCPBridge:
    """The MCP servers of one episode. `launcher(server) -> LineClient` starts a connection (DockerLauncher in
    episodes; tests pass their own); `naming(server, tool)` gives the policy's name of a tool."""

    servers: list[MCPServer]
    launcher: Callable[[MCPServer], LineClient]
    naming: Callable[[str, str], str] = claude_code_name
    startup_timeout: float = 30.0
    call_timeout: float = 120.0
    images: bool = False
    clients: dict[str, LineClient] = field(default_factory=dict)
    routes: dict[str, Route] = field(default_factory=dict)

    def connect(self, only: Callable[[MCPServer], bool] | None = None) -> None:
        """Connect (or reconnect) the servers (those `only` selects), list their tools and rebuild the routes."""
        for server in self.servers:
            if only is not None and not only(server):
                continue
            old = self.clients.pop(server.name, None)
            if old is not None:
                old.close()
            self.clients[server.name] = self._connect(server)
        self._route()

    def _connect(self, server: MCPServer) -> LineClient:
        deadline = time.monotonic() + self.startup_timeout
        last = ""
        while True:
            client = self.launcher(server)
            try:
                client.start()
                client.initialize(max(1.0, min(15.0, deadline - time.monotonic())))
                client.tools = client.list_tools(max(1.0, deadline - time.monotonic()))
                return client
            except (MCPError, OSError) as error:
                last = f"{error}" + (f" (stderr: {client.stderr_tail})" if client.stderr_tail else "")
                client.close()
            if time.monotonic() + 1.0 >= deadline:
                where = server.url if server.transport != "stdio" else " ".join([server.command or "", *server.args])
                raise MCPError(
                    f"MCP server {server.name!r} ({server.transport}, {where.strip()}) could not be used within "
                    f"{self.startup_timeout:g} s: {last}"
                )
            time.sleep(1.0)

    def _route(self) -> None:
        routes: dict[str, Route] = {}
        for server in self.servers:
            client = self.clients.get(server.name)
            for tool in getattr(client, "tools", None) or []:
                name = _fit(self.naming(server.name, tool["name"]), set(routes))
                parameters = tool.get("inputSchema")
                if not isinstance(parameters, dict) or not parameters:
                    parameters = {"type": "object", "properties": {}}
                description = tool.get("description") or tool.get("title") or ""
                schema = {"type": "function",
                          "function": {"name": name, "description": description, "parameters": parameters}}  # fmt: skip
                routes[name] = Route(server.name, tool["name"], schema)
        self.routes = routes

    def schemas(self) -> list[dict]:
        return [r.schema for r in self.routes.values()]

    def call(self, name: str, arguments: dict, timeout: float | None = None) -> tuple[str, list[bytes], bool]:
        """(text, images, is_error) of a call; MCPError when the server fails (unreachable, timeout, protocol)."""
        route = self.routes[name]
        client = self.clients.get(route.server)
        if client is None or not client.alive:
            tail = client.stderr_tail if client is not None else ""
            raise MCPError(f"MCP server {route.server!r} is not running" + (f": {tail}" if tail else ""))
        limit = self.call_timeout if timeout is None else max(1.0, min(timeout, self.call_timeout))
        result = client.call_tool(route.tool, arguments if isinstance(arguments, dict) else {}, limit)
        text, pictures = result_content(result, self.images)
        return text, pictures, bool(result.get("isError"))

    def restart_stdio(self) -> None:
        """A fresh agent session: its stdio servers start anew (HTTP servers keep running)."""
        if any(s.transport == "stdio" for s in self.servers):
            self.connect(lambda s: s.transport == "stdio")

    def close(self) -> None:
        clients, self.clients = self.clients, {}
        for client in clients.values():
            client.close()


# ------------------------------------------------------------------ prompt presentation


def prompt_listing(servers: list[MCPServer], quoted: bool = False) -> str:
    """How terminus-2, mini-swe-agent and swe-agent present MCP servers (harbor: src/harbor/agents/terminus_2/
    terminus_2.py, src/harbor/agents/installed/mini_swe_agent.py, swe_agent.py): appended to the instruction; quoted:
    swe-agent's shell-quoted command line."""
    import shlex

    if not servers:
        return ""
    text = "\n\nMCP Servers:\nThe following MCP servers are available for this task.\n"
    for s in servers:
        if s.transport == "stdio":
            command = shlex.join([s.command, *s.args]) if quoted else f"{s.command} {' '.join(s.args)}"
            text += f"- {s.name}: stdio transport, command: {command}\n"
        else:
            text += f"- {s.name}: {s.transport} transport, url: {s.url}\n"
    return text


# ------------------------------------------------------------------ Docker launcher


def header_values(server: MCPServer, agent_env: dict[str, str], host_variables) -> dict[str, str]:
    """A server's headers with ${VAR} templates resolved: the agent environment first (Harbor's --ae), then the
    host's variables that `host_variables` allows (a list of names, or True for any). Harbor asks before a task's
    headers read host variables; here they must be allowed explicitly."""

    def get(name: str) -> str | None:
        if name in agent_env:
            return agent_env[name]
        if host_variables is True or name in (host_variables or ()):
            return os.environ.get(name)
        return None

    out = {}
    for key, value in server.headers:
        try:
            out[key] = resolve_header(value, get)
        except TaskFormatError as error:
            raise TaskFormatError(
                f"MCP server {server.name!r} header {key!r}: {error} (give it in mcp_env, or allow the host variable "
                "with mcp_host_variables)"
            ) from None
    return out


class DockerLauncher:
    """Connections of one sandbox's servers: stdio commands through `docker exec -i` in the agent's container, HTTP
    servers through the relay in a helper container that joins the sandbox's network namespace."""

    def __init__(self, rt: Any, user: str | None, agent_env: dict[str, str], host_variables, docker: Callable,
                 timeout: float = 30.0):  # fmt: skip
        self.rt, self.user, self.agent_env, self.host_variables = rt, user, agent_env, host_variables
        self.docker = docker
        self.timeout = timeout
        self.helper: str | None = None

    def __call__(self, server: MCPServer) -> LineClient:
        if server.transport == "stdio":
            tag = uuid.uuid4().hex[:16]
            from palingenesis.rl.envs.harbor import EXEC_TAG

            argv = ["docker", "exec", "-i", "-e", f"{EXEC_TAG}={tag}"]
            if self.user is not None:
                argv += ["-u", str(self.user)]
            argv += ["-w", self.rt.workdir, self.rt.name, server.command, *server.args]
            return LineClient(argv, server.name, on_close=lambda: self.rt._kill_tagged(tag, self.user))
        headers = header_values(server, self.agent_env, self.host_variables)
        helper = self.ensure_helper()
        config = {"transport": server.transport, "url": server.url, "headers": headers, "timeout": self.timeout}
        argv = ["docker", "exec", "-i", helper, "python3", "-I", "-u", "-c", RELAY_SOURCE]
        return LineClient(argv, server.name, prelude=json.dumps(config))

    def ensure_helper(self) -> str:
        if self.helper is not None:
            return self.helper
        from palingenesis.rl.envs import harbor

        if self.docker("image", "inspect", BRIDGE_IMAGE, check=False, timeout=60).returncode != 0:
            r = self.docker("pull", BRIDGE_IMAGE, check=False, timeout=900)
            if r.returncode != 0:
                raise MCPError(f"cannot pull the MCP bridge image {BRIDGE_IMAGE}: {r.stderr.decode(errors='replace')[-400:]}")
            harbor.created_images.add(BRIDGE_IMAGE)
        name = f"{self.rt.name}-mcp"
        namespace = self.rt.sidecar or self.rt.name
        with harbor._live_lock:
            harbor._live.add(name)
        self.rt.helpers.append(name)
        args = ["run", "-d", "--name", name, "--label", f"{harbor._LABEL}={harbor._owner_label()}", "--init",
                "--network", f"container:{namespace}", "--memory", "256m", "--cpus", "0.5", "--pids-limit", "128",
                "--read-only", "--entrypoint", "sleep", BRIDGE_IMAGE, "infinity"]  # fmt: skip
        r = self.docker(*args, check=False, timeout=120)
        if r.returncode != 0:
            raise MCPError(f"cannot start the MCP bridge container: {r.stderr.decode(errors='replace')[-400:]}")
        self.helper = name
        return name
