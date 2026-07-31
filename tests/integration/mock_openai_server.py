"""A minimal, controllable OpenAI-compatible HTTP server for integration tests
(spec section 20.2). Not part of the qeval package — test infrastructure only.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class Script:
    """Queue of behaviors to play back, one per request to /chat/completions."""

    def __init__(self) -> None:
        self.behaviors: list[dict[str, Any]] = []
        self.received_bodies: list[dict[str, Any]] = []
        self.received: list[tuple[str, dict[str, Any]]] = []
        # Fixed per-path responses (path -> JSON body). Checked before the
        # default queue, so fidelity endpoints can be scripted independently.
        self.post_routes: dict[str, dict[str, Any]] = {}
        self.get_routes: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()

    def push(self, **behavior: Any) -> None:
        self.behaviors.append(behavior)

    def next_behavior(self) -> dict[str, Any]:
        with self.lock:
            if not self.behaviors:
                return {"status": 200, "body": ok_body("default")}
            return self.behaviors.pop(0)


def ok_body(
    text: str, reasoning: str | None = None, finish_reason: str = "stop"
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": text}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return {
        "id": "chatcmpl-test",
        "model": "mock-model",
        "choices": [{"message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


def make_handler(script: Script) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass  # silence test output

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            elif self.path in script.get_routes:
                payload = script.get_routes[self.path]
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode("utf-8"))
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError:
                parsed = {"_raw": body.decode("utf-8", "replace")}
            script.received_bodies.append(parsed)
            script.received.append((self.path, parsed))

            # Per-path routing takes precedence over the default script queue,
            # so /v1/completions, /completion and /tokenize can be scripted
            # independently of /chat/completions.
            if self.path in script.post_routes:
                payload = script.post_routes[self.path]
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode("utf-8"))
                return

            behavior = script.next_behavior()
            if behavior.get("sleep"):
                time.sleep(behavior["sleep"])
            if behavior.get("close_without_response"):
                self.close_connection = True
                return

            status = behavior.get("status", 200)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            payload = behavior.get("body", ok_body("ok"))
            if isinstance(payload, bytes):
                self.wfile.write(payload)
            else:
                self.wfile.write(json.dumps(payload).encode("utf-8"))

    return Handler


class MockOpenAIServer:
    def __init__(self) -> None:
        self.script = Script()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.script))
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
