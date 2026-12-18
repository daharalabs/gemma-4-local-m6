"""Shared integration fixtures: a local stub of llama-server's HTTP API.

pytest runs in importlib mode with no ``__init__.py``, so the stub lives here (conftest is
the one place every integration test can reach without an import path). S7's concurrency
ramp reuses the ``stub_llama_server`` fixture.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class _QuietServer(ThreadingHTTPServer):
    """A client closing a keep-alive connection is normal here, not an error worth a traceback."""

    daemon_threads = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


class StubLlamaServer:
    """``GET /health`` and a streaming ``POST /v1/chat/completions`` on 127.0.0.1:<free port>.

    Timing and server-behaviour options (all off by default, so older tests are unchanged):

    - ``delay_s``: seconds slept before each token; with ``slowdown`` it is multiplied by the
      number of requests being processed (a shared-bandwidth model).
    - ``slots``: at most this many requests are processed at once; extra requests queue.
    - ``hold_until``: a request waits (5 s timeout) until this many requests are in flight,
      so overlap does not depend on connection skew. Settable between levels.
    - ``timings``: a dict sent as the server's ``timings`` object (final stream chunk, or the
      JSON body of a non-streaming request); ``cache_n`` is added by the stub: 0, or the
      prompt size when ``cache_ignored`` and the same prompt was seen before.
    - ``props``: serve ``GET /props`` with ``total_slots`` (``slots``, else 1).
    - ``active`` / ``peak_active``: requests being processed now / at most so far.
    """

    def __init__(
        self,
        health_status: int = 200,
        tokens: tuple[str, ...] = ("Hel", "lo", " world"),
        send_usage: bool = True,
        send_done: bool = True,
        chat_status: int = 200,
        empty_deltas: int = 0,
        delay_s: float = 0.0,
        slowdown: bool = False,
        slots: int | None = None,
        hold_until: int | None = None,
        timings: dict | None = None,
        cache_ignored: bool = False,
        props: bool = False,
        delta_field: str = "content",
        also_content: str | None = None,
    ) -> None:
        self.health_status = health_status
        self.tokens = tokens
        self.send_usage = send_usage
        self.send_done = send_done
        self.chat_status = chat_status
        self.empty_deltas = empty_deltas
        self.delay_s = delay_s
        self.slowdown = slowdown
        self.slots = slots
        self.hold_until = hold_until
        self.timings = timings
        self.cache_ignored = cache_ignored
        self.props = props
        self.delta_field = delta_field
        self.also_content = also_content
        self.requests: list[tuple[str, dict | None]] = []
        self.active = 0
        self.peak_active = 0
        self._inflight = 0
        self._seen_prompts: set[str] = set()
        self._cond = threading.Condition()
        self._slot_gate = threading.Semaphore(slots) if slots else None
        stub = self

        class Handler(BaseHTTPRequestHandler):
            # HTTP/1.1 with chunked streaming, like llama-server: each SSE event reaches the
            # client as it is sent. A close-delimited HTTP/1.0 stream is read in 512-byte
            # blocks by requests, which would batch small events and flatten every gap.
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # keep test output quiet
                pass

            def do_GET(self):
                with stub._cond:
                    stub.requests.append((self.path, None))
                if self.path == "/props" and stub.props:
                    payload = json.dumps({"total_slots": stub.slots or 1}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(stub.health_status if self.path == "/health" else 404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with stub._cond:
                    stub.requests.append((self.path, body))
                if stub.chat_status != 200:
                    self.send_response(stub.chat_status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                with stub._cond:
                    stub._inflight += 1
                    stub._cond.notify_all()
                    if stub.hold_until:
                        stub._cond.wait_for(lambda: stub._inflight >= stub.hold_until, timeout=5)
                gate = stub._slot_gate
                if gate:
                    gate.acquire()
                with stub._cond:
                    stub.active += 1
                    stub.peak_active = max(stub.peak_active, stub.active)
                try:
                    self._respond(body)
                finally:
                    with stub._cond:
                        stub.active -= 1
                        stub._inflight -= 1
                        stub._cond.notify_all()
                    if gate:
                        gate.release()

            def _server_timings(self, body):
                if stub.timings is None:
                    return None
                key = json.dumps(body.get("messages"), sort_keys=True)
                with stub._cond:
                    repeated = key in stub._seen_prompts
                    stub._seen_prompts.add(key)
                prompt_n = stub.timings.get("prompt_n", 7)
                cache_n = prompt_n if (stub.cache_ignored and repeated) else 0
                return {**stub.timings, "prompt_n": prompt_n, "cache_n": cache_n}

            def _sleep_per_token(self):
                if stub.delay_s:
                    with stub._cond:
                        load = max(stub.active, 1) if stub.slowdown else 1
                    time.sleep(stub.delay_s * load)

            def _respond(self, body):
                timings = self._server_timings(body)
                if body.get("stream") is False:  # e.g. the cache check: one JSON body
                    payload = {
                        "choices": [{"message": {"content": "".join(stub.tokens)}}],
                        "usage": {"prompt_tokens": 7, "completion_tokens": len(stub.tokens)},
                    }
                    if timings is not None:
                        payload["timings"] = timings
                    data = json.dumps(payload).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for _ in range(stub.empty_deltas):
                    self._event({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
                for tok in stub.tokens:
                    self._sleep_per_token()
                    delta = {stub.delta_field: tok}
                    if stub.also_content is not None:
                        delta["content"] = stub.also_content
                    self._event({"choices": [{"delta": delta}]})
                final: dict = {"choices": []}
                if stub.send_usage:
                    final["usage"] = {"prompt_tokens": 7, "completion_tokens": 42}
                if timings is not None:
                    final["timings"] = timings
                if len(final) > 1:
                    self._event(final)
                if stub.send_done:
                    self._chunk(b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")  # end of the chunked body
                self.wfile.flush()

            def _chunk(self, data: bytes):
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            def _event(self, obj):
                self._chunk(b"data: " + json.dumps(obj).encode() + b"\n\n")

        self._server = _QuietServer(("127.0.0.1", 0), Handler)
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
