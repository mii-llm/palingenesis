"""An MCP HTTP transport turned into stdio: the relay HarborEnv runs inside a task's network namespace.

HarborEnv speaks MCP (JSON-RPC 2.0, one message per line) to this program over `docker exec -i`; the program carries
the messages to an MCP server over HTTP, from inside the network namespace of the task's sandbox, so the server's URL
resolves as it would for an agent running in the task (a Compose sidecar by its service name) and the task's egress
policy applies to the connection. Standard library only (it runs in a small Python image), Python 3.8 or newer.

    stdin   line 1: {"transport": "streamable-http" | "sse", "url": ..., "headers": {...}, "timeout": seconds}
            then:   JSON-RPC messages to send (an object or a batch array per line)
    stdout  JSON-RPC messages from the server, one per line
    stderr  diagnostics; the exit code is non-zero when the transport fails

Transports (MCP specification, "Transports"):

  streamable-http (2025-03-26 and later)  every message is POSTed to the URL with Accept: application/json,
      text/event-stream; a request's answer comes back as a JSON body or as a server-sent-event stream that may carry
      server messages before the response; notifications get 202. The Mcp-Session-Id header the server returns is
      sent with every later request, and MCP-Protocol-Version once the initialize result has named the version.
      A request the server answers with an HTTP error gets a JSON-RPC error response, so the client fails that call
      only. At the end of stdin the session is closed with DELETE. The optional GET stream for server-initiated
      messages is not opened (a client MAY skip it): server requests arrive inside POST responses.
  sse (2024-11-05)  a GET opens the event stream; its first event, "endpoint", gives the URI (same origin) messages
      are POSTed to; every server message arrives on the stream as a "message" event.

No message is interpreted beyond what the transport needs (the session header, the negotiated version, the ids of
requests that failed at the HTTP level). Headers arrive on stdin, never on the command line.
"""

import http.client
import json
import ssl
import sys
import threading
import time
from urllib.parse import urljoin, urlsplit

_out = threading.Lock()


def emit(message) -> None:
    line = json.dumps(message, separators=(",", ":"))
    with _out:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def log(text: str) -> None:
    sys.stderr.write(text.rstrip() + "\n")
    sys.stderr.flush()


def connection(url: str, timeout: float):
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ValueError("unsupported URL scheme %r" % parts.scheme)
    if parts.scheme == "https":
        return http.client.HTTPSConnection(parts.hostname, parts.port, timeout=timeout,
                                           context=ssl.create_default_context())  # fmt: skip
    return http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)


def target(url: str) -> str:
    parts = urlsplit(url)
    return (parts.path or "/") + ("?" + parts.query if parts.query else "")


def events(response):
    """Server-sent events of a response: (event, data) pairs, data lines joined with newlines."""
    event, data = "", []
    while True:
        raw = response.readline()
        if not raw:
            break
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if not line:
            if data:
                yield event or "message", "\n".join(data)
            event, data = "", []
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if name == "event":
            event = value
        elif name == "data":
            data.append(value)
    if data:
        yield event or "message", "\n".join(data)


def request_ids(message) -> list:
    batch = message if isinstance(message, list) else [message]
    return [m["id"] for m in batch if isinstance(m, dict) and "method" in m and m.get("id") is not None]


def fail(message, text: str) -> None:
    for rid in request_ids(message):
        emit({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": text}})


def forward(payload: str) -> None:
    try:
        decoded = json.loads(payload)
    except ValueError:
        log("relay: the server sent a message that is not JSON: %r" % payload[:200])
        return
    emit(decoded)


class StreamableHTTP:
    def __init__(self, url: str, headers: dict, timeout: float):
        self.url, self.headers, self.timeout = url, headers, timeout
        self.session = None
        self.version = None

    def _headers(self) -> dict:
        out = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        out.update(self.headers)
        if self.session:
            out["Mcp-Session-Id"] = self.session
        if self.version:
            out["MCP-Protocol-Version"] = self.version
        return out

    def _note_version(self, message) -> None:
        for m in message if isinstance(message, list) else [message]:
            result = m.get("result") if isinstance(m, dict) else None
            if isinstance(result, dict) and isinstance(result.get("protocolVersion"), str) and "serverInfo" in result:
                self.version = result["protocolVersion"]

    def send(self, message) -> None:
        body = json.dumps(message).encode()
        conn = connection(self.url, self.timeout)
        try:
            conn.request("POST", target(self.url), body=body, headers=self._headers())
            response = conn.getresponse()
            session = response.getheader("Mcp-Session-Id")
            if session:
                self.session = session
            kind = (response.getheader("Content-Type") or "").split(";")[0].strip().lower()
            if response.status >= 400:
                detail = response.read(400).decode("utf-8", "replace").strip()
                expired = " (the session expired)" if response.status == 404 and self.session else ""
                fail(message, "HTTP %d from the MCP server%s: %s" % (response.status, expired, detail))
                return
            if kind == "text/event-stream":
                for _, data in events(response):
                    try:
                        decoded = json.loads(data)
                    except ValueError:
                        log("relay: an event that is not JSON: %r" % data[:200])
                        continue
                    self._note_version(decoded)
                    emit(decoded)
                return
            raw = response.read()
            if raw.strip():
                try:
                    decoded = json.loads(raw)
                except ValueError:
                    fail(message, "the MCP server answered with a body that is not JSON")
                    return
                self._note_version(decoded)
                emit(decoded)
            elif request_ids(message):
                fail(message, "the MCP server answered a request with an empty body (HTTP %d)" % response.status)
        except (OSError, http.client.HTTPException, ValueError) as error:
            fail(message, "cannot reach the MCP server at %s: %s" % (self.url, error))
        finally:
            conn.close()

    def close(self) -> None:
        if not self.session:
            return
        conn = connection(self.url, min(self.timeout, 5.0))
        try:
            conn.request("DELETE", target(self.url), headers=self._headers())
            conn.getresponse().read()
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()


class LegacySSE:
    def __init__(self, url: str, headers: dict, timeout: float):
        self.url, self.headers, self.timeout = url, headers, timeout
        self.endpoint = None
        self.ready = threading.Event()
        self.closed = threading.Event()
        self.error = ""
        self.stream = None
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        try:
            self.stream = connection(self.url, None)
            headers = {"Accept": "text/event-stream"}
            headers.update(self.headers)
            self.stream.request("GET", target(self.url), headers=headers)
            response = self.stream.getresponse()
            if response.status >= 400:
                raise OSError("HTTP %d: %s" % (response.status, response.read(400).decode("utf-8", "replace")))
            for event, data in events(response):
                if event == "endpoint":
                    endpoint = urljoin(self.url, data.strip())
                    a, b = urlsplit(endpoint), urlsplit(self.url)
                    if (a.scheme, a.hostname, a.port) != (b.scheme, b.hostname, b.port):
                        raise OSError("the endpoint event names another origin: %s" % endpoint)
                    self.endpoint = endpoint
                    self.ready.set()
                elif event == "message":
                    forward(data)
            self.error = "the server closed the event stream"
        except (OSError, http.client.HTTPException, ValueError) as error:
            self.error = "the event stream at %s failed: %s" % (self.url, error)
        finally:
            self.closed.set()
            self.ready.set()
            if not stopping.is_set():
                log("relay: " + self.error)
                sys.stdout.flush()
                import os

                os._exit(3)

    def send(self, message) -> None:
        if not self.ready.wait(self.timeout) or self.endpoint is None:
            fail(message, "no endpoint event from the MCP server within %g s: %s" % (self.timeout, self.error))
            return
        conn = connection(self.endpoint, self.timeout)
        try:
            headers = {"Content-Type": "application/json"}
            headers.update(self.headers)
            conn.request("POST", target(self.endpoint), body=json.dumps(message).encode(), headers=headers)
            response = conn.getresponse()
            detail = response.read(400).decode("utf-8", "replace").strip()
            if response.status >= 400:
                fail(message, "HTTP %d from the MCP server: %s" % (response.status, detail))
        except (OSError, http.client.HTTPException, ValueError) as error:
            fail(message, "cannot reach the MCP server at %s: %s" % (self.endpoint, error))
        finally:
            conn.close()

    def close(self) -> None:
        if self.stream is not None:
            try:
                self.stream.close()
            except OSError:
                pass


stopping = threading.Event()


def main() -> int:
    first = sys.stdin.readline()
    if not first:
        return 2
    config = json.loads(first)
    transport = config.get("transport")
    headers = {str(k): str(v) for k, v in (config.get("headers") or {}).items()}
    timeout = float(config.get("timeout") or 30.0)
    if transport == "streamable-http":
        link = StreamableHTTP(config["url"], headers, timeout)
    elif transport == "sse":
        link = LegacySSE(config["url"], headers, timeout)
    else:
        log("relay: unknown transport %r" % transport)
        return 2
    workers = []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            log("relay: a line from the client is not JSON")
            continue
        if request_ids(message):  # a request: its answer may take long; others go on meanwhile
            worker = threading.Thread(target=link.send, args=(message,), daemon=True)
            worker.start()
            workers = [w for w in workers if w.is_alive()] + [worker]
        else:  # notifications and responses in order (initialized must reach the server before the next request)
            link.send(message)
    stopping.set()
    deadline = time.monotonic() + 2.0
    for worker in workers:
        worker.join(max(0.0, deadline - time.monotonic()))
    link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
