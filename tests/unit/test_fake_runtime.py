"""The deterministic FakeRuntime (synthetic timings: test inputs, never evidence)."""

from __future__ import annotations

import math

import pytest

from harness.runtimes import load_runtime
from harness.runtimes.fake import FakeRuntime


def _loaded(**kw) -> FakeRuntime:
    rt = FakeRuntime(**kw)
    rt.load("fake/path")
    return rt


def test_is_deterministic():
    a, b = _loaded().generate("hi there"), _loaded().generate("hi there")
    assert a == b


def test_max_tokens_truncates_timings():
    res = _loaded().generate("hi", max_tokens=3)
    assert res.generated_tokens == 3
    assert len(res.per_token_ms) == 3


def test_zero_max_tokens_gives_nan_stats():
    res = _loaded().generate("hi", max_tokens=0)
    assert res.generated_tokens == 0
    assert math.isnan(res.ttft_ms)
    assert math.isnan(res.tpot_ms())


def test_prompt_tokens_counts_words():
    assert _loaded().generate("one two three").prompt_tokens == 3


def test_generate_before_load_raises():
    with pytest.raises(RuntimeError, match="call load"):
        FakeRuntime().generate("hi")


def test_fail_on_load_raises_and_stays_unloaded():
    rt = FakeRuntime(fail_on_load=True)
    with pytest.raises(RuntimeError):
        rt.load("p")
    with pytest.raises(RuntimeError, match="call load"):
        rt.generate("hi")


def test_close_is_idempotent_and_recorded():
    rt = _loaded()
    assert not rt.closed
    rt.close()
    rt.close()
    assert rt.closed


def test_counts_generate_calls_and_records_path():
    rt = _loaded()
    rt.generate("a")
    rt.generate("b")
    assert rt.generate_calls == 2
    assert rt.loaded_path == "fake/path"


def test_version_is_never_unknown():
    assert FakeRuntime().version() not in ("", "unknown")


def test_load_runtime_builds_the_fake():
    assert isinstance(load_runtime("fake"), FakeRuntime)
    assert isinstance(load_runtime("FAKE", text="t"), FakeRuntime)


def test_load_runtime_unknown_name_is_named_in_the_error():
    with pytest.raises(ValueError, match="bogus"):
        load_runtime("bogus")


def test_max_tokens_above_the_timing_list_returns_the_whole_list():
    res = _loaded().generate("hi", max_tokens=128)
    assert res.generated_tokens == len(res.per_token_ms) == 5


def test_generate_after_close_raises():
    rt = _loaded()
    rt.close()
    with pytest.raises(RuntimeError, match="call load"):
        rt.generate("hi")
