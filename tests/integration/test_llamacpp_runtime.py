"""LlamaCppRuntime against a local stub llama-server (HTTP, no model, no GPU)."""

from __future__ import annotations

import math

import pytest
import requests

from harness.runtimes import load_runtime
from harness.runtimes.llamacpp_runtime import LlamaCppRuntime

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("LLAMA_SERVER_URL", raising=False)
    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)


def _loaded(stub, **kw) -> LlamaCppRuntime:
    rt = LlamaCppRuntime(server_url=stub.url, **kw)
    rt.load("ignored.gguf")
    return rt


def test_attach_succeeds_on_a_healthy_server(stub_llama_server):
    stub = stub_llama_server()
    rt = _loaded(stub)
    assert ("/health", None) in stub.requests
    assert rt.cold_start_seconds is None  # attaching does not measure a cold start


def test_attach_to_an_unhealthy_server_names_the_url_and_the_make_target(stub_llama_server):
    stub = stub_llama_server(health_status=503)
    with pytest.raises(RuntimeError) as err:
        LlamaCppRuntime(server_url=stub.url).load("x")
    assert stub.url in str(err.value)
    assert "make serve-gguf GGUF=" in str(err.value)


def test_attach_to_nothing_raises_not_a_connection_error():
    with pytest.raises(RuntimeError, match="no llama-server"):
        LlamaCppRuntime(server_url="http://127.0.0.1:9").load("x")


def test_generate_sends_the_openai_request_and_parses_the_stream(stub_llama_server):
    stub = stub_llama_server()
    res = _loaded(stub).generate("Say hi", max_tokens=9, temperature=0.3)
    path, body = stub.requests[-1]
    assert path == "/v1/chat/completions"
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["cache_prompt"] is False  # TTFT must be a real prefill
    assert body["max_tokens"] == 9 and body["temperature"] == 0.3
    assert body["messages"] == [{"role": "user", "content": "Say hi"}]
    assert res.text == "Hello world"
    assert res.prompt_tokens == 7 and res.generated_tokens == 42  # from the usage chunk
    assert len(res.per_token_ms) == 3 and all(t >= 0 for t in res.per_token_ms)


def test_empty_content_deltas_are_not_tokens(stub_llama_server):
    res = _loaded(stub_llama_server(empty_deltas=2, send_usage=False)).generate("x")
    assert len(res.per_token_ms) == 3
    assert res.generated_tokens == 3  # falls back to the number of timed deltas


def test_no_usage_chunk_falls_back_to_counting_deltas(stub_llama_server):
    res = _loaded(stub_llama_server(send_usage=False)).generate("x")
    assert res.generated_tokens == 3 and res.prompt_tokens == 0


def test_a_stream_without_done_still_returns(stub_llama_server):
    res = _loaded(stub_llama_server(send_done=False)).generate("x")
    assert res.text == "Hello world"


def test_no_tokens_gives_nan_stats(stub_llama_server):
    res = _loaded(stub_llama_server(tokens=(), send_usage=False)).generate("x")
    assert res.generated_tokens == 0
    assert math.isnan(res.ttft_ms) and math.isnan(res.tpot_ms())


def test_http_error_raises_and_returns_nothing(stub_llama_server):
    stub = stub_llama_server()
    rt = _loaded(stub)
    stub.chat_status = 500
    with pytest.raises(requests.HTTPError):
        rt.generate("x")


def test_generate_before_load_raises(stub_llama_server):
    with pytest.raises(RuntimeError, match="call load"):
        LlamaCppRuntime(server_url=stub_llama_server().url).generate("x")


def test_server_url_precedence(monkeypatch):
    assert LlamaCppRuntime(port=9999).server_url == "http://127.0.0.1:9999"
    monkeypatch.setenv("LLAMA_SERVER_URL", "http://env-host:1/")
    assert LlamaCppRuntime().server_url == "http://env-host:1"  # trailing slash stripped
    assert LlamaCppRuntime(server_url="http://arg-host:2").server_url == "http://arg-host:2"


def test_load_runtime_builds_it():
    assert isinstance(load_runtime("llamacpp", server_url="http://x"), LlamaCppRuntime)
    assert isinstance(load_runtime("GGUF"), LlamaCppRuntime)


def test_tokens_streamed_as_reasoning_content_are_counted(stub_llama_server):
    # Real llama-server 1.1.1 streams a Gemma 4 generation as "reasoning_content" deltas; a
    # reader that looks only at "content" sees zero tokens and the run has no measurement.
    stub = stub_llama_server(delta_field="reasoning_content")
    res = _loaded(stub).generate("Say hi", max_tokens=9)
    assert len(res.per_token_ms) == 3 and all(t >= 0 for t in res.per_token_ms)
    assert res.text == "Hello world"


def test_a_delta_with_both_fields_keeps_both_pieces_and_counts_one_gap(stub_llama_server):
    stub = stub_llama_server(tokens=("a", "b"), delta_field="reasoning_content", also_content="Z")
    res = _loaded(stub).generate("Say hi", max_tokens=9)
    assert res.text == "aZbZ" and len(res.per_token_ms) == 2
