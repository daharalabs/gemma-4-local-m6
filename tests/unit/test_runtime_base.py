"""GenerationResult statistics and the Runtime.load contract (no hardware)."""

from __future__ import annotations

import math

import pytest

from harness.runtimes.base import GenerationResult, Runtime


def test_ttft_is_the_first_timing():
    assert GenerationResult("x", 1, 3, [40.0, 10.0, 20.0]).ttft_ms == 40.0


def test_tpot_is_the_median_after_warmup():
    r = GenerationResult("x", 1, 5, [99.0, 10.0, 30.0, 20.0, 40.0])
    assert r.tpot_ms(warmup=1) == 25.0  # median of 10, 20, 30, 40
    assert r.tpot_ms(warmup=2) == 30.0  # median of 30, 20, 40


def test_tokens_per_sec_is_1000_over_tpot():
    r = GenerationResult("x", 1, 3, [50.0, 10.0, 10.0])
    assert r.tokens_per_sec(warmup=1) == 100.0


@pytest.mark.parametrize("timings", [[], [5.0]])
def test_empty_or_warmup_only_gives_nan(timings):
    r = GenerationResult("", 0, len(timings), timings)
    assert math.isnan(r.tpot_ms(warmup=1))
    assert math.isnan(r.tokens_per_sec(warmup=1))


def test_empty_timings_have_nan_ttft():
    assert math.isnan(GenerationResult("", 0, 0, []).ttft_ms)


class _Minimal(Runtime):
    name = "minimal"

    def version(self) -> str:
        return "1"

    def _load(self, model_path: str, **kwargs) -> None:
        self.path = model_path

    def generate(self, prompt, max_tokens=128, temperature=0.0):
        return GenerationResult("", 0, 0, [])


def test_load_returns_and_stores_cold_start_seconds():
    rt = _Minimal()
    assert rt.cold_start_seconds is None
    secs = rt.load("some/path")
    assert secs >= 0.0
    assert rt.cold_start_seconds == secs
    assert rt.path == "some/path"


def test_runtime_without_generate_cannot_be_instantiated():
    class Broken(Runtime):
        def version(self) -> str:
            return "1"

        def _load(self, model_path: str, **kwargs) -> None:
            pass

    with pytest.raises(TypeError):
        Broken()
