"""The ramp against the stub llama-server with a timing profile (issue #24).

Assertions are about ordering and overlap, never absolute milliseconds: the stub's sleeps
are test inputs, not evidence.
"""

from __future__ import annotations

import time

import pytest

from harness.concurrency import find_max_users, run_level
from harness.runtimes.llamacpp_runtime import LlamaCppRuntime

pytestmark = pytest.mark.integration

TOKENS = tuple("abcdefgh")  # 8 tokens x delay_s is well above connection skew


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("LLAMA_SERVER_URL", raising=False)


def _attached(stub) -> LlamaCppRuntime:
    rt = LlamaCppRuntime(server_url=stub.url)
    rt.load("")
    return rt


def _wait_idle(stub):
    """The client sees [DONE] before the handler's bookkeeping runs: wait for it."""
    deadline = time.monotonic() + 5
    while (stub.active or stub._inflight) and time.monotonic() < deadline:
        time.sleep(0.005)
    assert stub.active == 0 and stub._inflight == 0


def test_ramp_against_stub_with_a_timing_profile(stub_llama_server):
    stub = stub_llama_server(tokens=TOKENS, delay_s=0.01, slowdown=True)
    rt = _attached(stub)
    levels = {}
    for level in (1, 4):
        _wait_idle(stub)
        stub.hold_until, stub.peak_active = level, 0
        levels[level] = run_level(lambda: rt.generate("hi", max_tokens=8), level)
        assert stub.peak_active == level  # the requests really overlapped
    assert levels[4].p95_tpot_ms > levels[1].p95_tpot_ms  # more users, slower tokens
    four = levels[4]  # the stub reports 42 completion tokens per request
    assert four.aggregate_tokens_per_sec == pytest.approx(4 * 42 / four.wall_s, rel=0.05)
    assert all(lv.completed == lv.concurrency and lv.errors == 0 for lv in levels.values())


def test_stub_with_two_slots_skips_level_four(stub_llama_server):
    stub = stub_llama_server(tokens=TOKENS, delay_s=0.002, props=True, slots=2)
    rt = _attached(stub)
    res = find_max_users(
        lambda: rt.generate("hi", max_tokens=8),
        budget_ms=5000, levels=[1, 2, 4], parallel_slots=rt.total_slots(),
    )
    assert [lv.concurrency for lv in res.levels] == [1, 2]
    assert res.skipped_levels == [4] and res.limited_by == "slots"
    assert res.max_users_within_budget == 2
