"""A dependency-free MCP server for the Harbor MCP bridge tests (standard library only, Python 3.8+).

    python mcp_line_server.py stdio                          # newline-delimited JSON-RPC on stdin / stdout
    python mcp_line_server.py streamable-http PORT [sse]     # POST /mcp (JSON bodies; "sse": event-stream bodies)
    python mcp_line_server.py sse PORT                       # the 2024-11-05 transport: GET /sse + POST /messages

Tools: echo(text), fail() (isError), picture() (an image), slow(seconds), whoami() (the request headers seen),
and 3 more pages of filler tools (tools/list paginates). Before answering a tools/call the server pings the client
and waits for the answer, so a client that ignores server requests hangs that call. MCP_TEST_TOKEN set: every HTTP
request must carry "Authorization: Bearer <token>" (401 otherwise). MCP_TEST_VERSION set: the protocol version the
server answers with. MCP_TEST_LOG: a file that receives one JSON line per HTTP request (method, path, headers).
"""

import base64
import json
import os
import queue
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()
TOOLS = [
    {"name": "echo", "description": "Echo text.", "inputSchema": {"type": "object", "properties": {
        "text": {"type": "string"}}, "required": ["text"]}},
    {"name": "fail", "description": "Always fails.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "picture", "description": "An image.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "slow", "description": "Sleeps.", "inputSchema": {"type": "object", "properties": {
        "seconds": {"type": "number"}}}},
    {"name": "whoami", "description": "Headers seen.", "inputSchema": {"type": "object", "properties": {}}},
] + [{"name": f"filler_{i}", "inputSchema": {"type": "object", "properties": {}}} for i in range(3)]
PAGE = 3


def answer(message, headers=None, ping=None):
    """The response to one client message (None for notifications and responses)."""
    if "method" not in message or message.get("id") is None:
        return None
    method, params, rid = message["method"], message.get("params") or {}, message["id"]
    if method == "initialize":
        version = os.environ.get("MCP_TEST_VERSION") or params.get("protocolVersion")
        return {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": version, "capabilities": {"tools": {}},
                                                       "serverInfo": {"name": "line", "version": "1"}}}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": rid, "result": {}}
    if method == "tools/list":
        start = int(params.get("cursor") or 0)
        page = {"tools": TOOLS[start:start + PAGE]}
        if start + PAGE < len(TOOLS):
            page["nextCursor"] = str(start + PAGE)
        return {"jsonrpc": "2.0", "id": rid, "result": page}
    if method == "tools/call":
        if ping is not None and not ping():
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "the client did not answer ping"}}
        name, args = params.get("name"), params.get("arguments") or {}
        if name == "echo":
            content = [{"type": "text", "text": "echo: " + str(args.get("text"))}]
            return {"jsonrpc": "2.0", "id": rid, "result": {"content": content}}
        if name == "fail":
            return {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": "it broke"}],
                                                           "isError": True}}
        if name == "picture":
            return {"jsonrpc": "2.0", "id": rid, "result": {"content": [
                {"type": "text", "text": "a picture"}, {"type": "image", "data": PNG, "mimeType": "image/png"}]}}
        if name == "slow":
            time.sleep(float(args.get("seconds", 5)))
            return {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": "slept"}]}}
        if name == "whoami":
            seen = {k.lower(): v for k, v in (headers or {}).items()}
            return {"jsonrpc": "2.0", "id": rid, "result": {"content": [], "structuredContent": seen}}
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "unknown tool " + str(name)}}
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "method not found"}}


# ------------------------------------------------------------------ stdio


def stdio():
    lock = threading.Lock()
    pongs = {}

    def send(message):
        with lock:
            sys.stdout.write(json.dumps(message) + "\n")
            sys.stdout.flush()

    def handle(message):
        def ping():
            pid = "srv-" + uuid.uuid4().hex[:6]
            pongs[pid] = threading.Event()
            send({"jsonrpc": "2.0", "id": pid, "method": "ping"})
            return pongs[pid].wait(5)

        reply = answer(message, ping=ping)
        if reply is not None:
            send(reply)

    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        if "method" not in message and message.get("id") in pongs:
            pongs[message["id"]].set()
            continue
        threading.Thread(target=handle, args=(message,), daemon=True).start()


# ------------------------------------------------------------------ HTTP


def log_request(handler):
    path = os.environ.get("MCP_TEST_LOG")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"method": handler.command, "path": handler.path, "headers": dict(handler.headers)}) + "\n")


def authorized(handler):
    token = os.environ.get("MCP_TEST_TOKEN")
    if token and handler.headers.get("Authorization") != "Bearer " + token:
        handler.send_response(401)
        handler.end_headers()
        return False
    return True


class Streamable(BaseHTTPRequestHandler):
    sessions = set()
    use_sse = False

    def log_message(self, *args):
        pass

    def do_POST(self):
        log_request(self)
        if not authorized(self):
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        session = self.headers.get("Mcp-Session-Id")
        if body.get("method") != "initialize":
            if session not in self.sessions:
                self.send_response(404)
                self.end_headers()
                return
            if not self.headers.get("MCP-Protocol-Version"):
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"missing MCP-Protocol-Version")
                return
        reply = answer(body, headers=dict(self.headers))
        if reply is None:
            self.send_response(202)
            self.end_headers()
            return
        self.send_response(200)
        if body.get("method") == "initialize":
            session = uuid.uuid4().hex
            self.sessions.add(session)
            self.send_header("Mcp-Session-Id", session)
        if self.use_sse:
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            notice = {"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "x"}}
            self.wfile.write(("event: message\ndata: " + json.dumps(notice) + "\n\n").encode())
            self.wfile.write((": keep-alive\n\nid: 1\ndata: " + json.dumps(reply) + "\n\n").encode())
        else:
            data = json.dumps(reply).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def do_DELETE(self):
        log_request(self)
        self.sessions.discard(self.headers.get("Mcp-Session-Id"))
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()


class LegacySSE(BaseHTTPRequestHandler):
    streams = {}

    def log_message(self, *args):
        pass

    def do_GET(self):
        log_request(self)
        if not authorized(self):
            return
        sid = uuid.uuid4().hex
        outbox = queue.Queue()
        self.streams[sid] = outbox
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(("event: endpoint\ndata: /messages?session_id=" + sid + "\n\n").encode())
        self.wfile.flush()
        while True:
            message = outbox.get()
            if message is None:
                return
            self.wfile.write(("event: message\ndata: " + json.dumps(message) + "\n\n").encode())
            self.wfile.flush()

    def do_POST(self):
        log_request(self)
        if not authorized(self):
            return
        sid = self.path.split("session_id=")[-1]
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        outbox = self.streams.get(sid)
        if outbox is None:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(202)
        self.send_header("Content-Length", "0")
        self.end_headers()
        reply = answer(body, headers=dict(self.headers))
        if reply is not None:
            outbox.put(reply)


def main():
    mode = sys.argv[1]
    if mode == "stdio":
        stdio()
        return
    port = int(sys.argv[2])
    if mode == "streamable-http":
        Streamable.use_sse = sys.argv[3:4] == ["sse"]
        ThreadingHTTPServer(("0.0.0.0", port), Streamable).serve_forever()
    else:
        ThreadingHTTPServer(("0.0.0.0", port), LegacySSE).serve_forever()


if __name__ == "__main__":
    main()
