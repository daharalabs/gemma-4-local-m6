"""Shared integration fixtures: a local stub of llama-server's HTTP API.

pytest runs in importlib mode with no ``__init__.py``, so the stub lives here (conftest is
the one place every integration test can reach without an import path). S7's concurrency
ramp reuses the ``stub_llama_server`` fixture.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class StubLlamaServer:
    """``GET /health`` and a streaming ``POST /v1/chat/completions`` on 127.0.0.1:<free port>."""

    def __init__(
        self,
        health_status: int = 200,
        tokens: tuple[str, ...] = ("Hel", "lo", " world"),
        send_usage: bool = True,
        send_done: bool = True,
        chat_status: int = 200,
        empty_deltas: int = 0,
    ) -> None:
        self.health_status = health_status
        self.tokens = tokens
        self.send_usage = send_usage
        self.send_done = send_done
        self.chat_status = chat_status
        self.empty_deltas = empty_deltas
        self.requests: list[tuple[str, dict | None]] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def do_GET(self):
                stub.requests.append((self.path, None))
                self.send_response(stub.health_status if self.path == "/health" else 404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append((self.path, body))
                if stub.chat_status != 200:
                    self.send_response(stub.chat_status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for _ in range(stub.empty_deltas):
                    self._event({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
                for tok in stub.tokens:
                    self._event({"choices": [{"delta": {"content": tok}}]})
                if stub.send_usage:
                    self._event(
                        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 42}}
                    )
                if stub.send_done:
                    self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def _event(self, obj):
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                self.wfile.flush()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> StubLlamaServer:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def stub_llama_server():
    """Factory: ``stub_llama_server(**options)`` starts a stub; all stubs stop at teardown."""
    started: list[StubLlamaServer] = []

    def make(**options) -> StubLlamaServer:
        stub = StubLlamaServer(**options)
        stub.__enter__()
        started.append(stub)
        return stub

    yield make
    for stub in started:
        stub.__exit__()
