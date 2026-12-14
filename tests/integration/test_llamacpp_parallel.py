"""LlamaCppRuntime against the stub: server timings, the prompt-cache check, slot count."""

from __future__ import annotations

import pytest

from harness.runtimes.llamacpp_runtime import LlamaCppRuntime

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("LLAMA_SERVER_URL", raising=False)


def _attached(stub) -> LlamaCppRuntime:
    rt = LlamaCppRuntime(server_url=stub.url)
    rt.load("")
    return rt


def test_server_timings_surface_on_the_result(stub_llama_server):
    with_timings = _attached(stub_llama_server(timings={"predicted_n": 3}))
    assert with_timings.generate("hi").server_timings == {
        "predicted_n": 3, "prompt_n": 7, "cache_n": 0,
    }
    assert _attached(stub_llama_server()).generate("hi").server_timings is None


def test_cache_check_reports_a_bypassed_cache_only_with_evidence(stub_llama_server):
    stub = stub_llama_server(timings={})
    check = _attached(stub).cache_check("hello")
    assert check == {
        "first_cache_n": 0, "second_cache_n": 0, "second_prompt_n": 7, "bypassed": True,
    }
    posts = [body for path, body in stub.requests if body]
    assert len(posts) == 2 and posts[0] == posts[1]  # the identical request, twice
    assert posts[0]["cache_prompt"] is False and posts[0]["stream"] is False
    assert posts[0]["max_tokens"] == 1


def test_cache_check_detects_a_server_that_ignores_cache_prompt_false(stub_llama_server):
    check = _attached(stub_llama_server(timings={}, cache_ignored=True)).cache_check("hello")
    assert check["bypassed"] is False and check["second_cache_n"] == 7


def test_cache_check_is_unknown_without_timings_or_when_the_server_fails(stub_llama_server):
    unknown = _attached(stub_llama_server()).cache_check("hello")  # no timings object
    assert unknown["bypassed"] is None
    assert unknown["first_cache_n"] is None and unknown["second_cache_n"] is None

    stub = stub_llama_server(timings={})
    rt = _attached(stub)
    stub.chat_status = 500
    failed = rt.cache_check("hello")
    assert failed["bypassed"] is None and failed["error"] == "HTTPError"


def test_total_slots_comes_from_props_and_is_none_when_missing(stub_llama_server):
    assert _attached(stub_llama_server(props=True, slots=4)).total_slots() == 4
    assert _attached(stub_llama_server()).total_slots() is None
