"""run_bench refuses a roofline-less run before measuring, threads --bandwidth-gb-s into the
envelope, and always closes the runtime."""

from __future__ import annotations

import argparse

import pytest

from harness import bench
from harness.hardware import BandwidthUnknownError
from harness.runtimes.base import GenerationResult


class _Stop(Exception):
    pass


class FakeRuntime:
    name = "fake"

    def __init__(self) -> None:
        self.closed = False

    def version(self) -> str:
        return "0.0"

    def load(self, model_path: str, **kwargs) -> float:
        return 0.1

    def generate(self, prompt, max_tokens=8, temperature=0.0, **kw):
        return GenerationResult("x", 1, 3, [10.0, 10.0, 10.0])

    def close(self) -> None:
        self.closed = True


class _Sampler:
    """Stands in for PowerSampler / MemorySampler (no powermetrics, no psutil in the test)."""

    def __init__(self, *a, **k) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def reading(self):
        return type("R", (), {"source": None, "avg_watts": None})()


def _args(**over) -> argparse.Namespace:
    ns = argparse.Namespace(
        model="m", variant="E4B", runtime="mlx", llama_server_url=None, spawn_server=False,
        context=4096, prompt="p", max_tokens=4, iters=1, warmup=1, memory_limit_gb=32.0,
        bandwidth_gb_s=None,
    )
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


def test_refuses_before_loading_a_runtime(monkeypatch):
    def refuse(override):
        raise BandwidthUnknownError("memory bandwidth unknown: pass --bandwidth-gb-s")

    def must_not_load(*a, **k):
        raise AssertionError("runtime was loaded before the bandwidth check")

    monkeypatch.setattr(bench, "resolve_bandwidth", refuse)
    monkeypatch.setattr(bench, "load_runtime", must_not_load)
    with pytest.raises(SystemExit, match="--bandwidth-gb-s"):
        bench.run_bench(_args())


def test_override_reaches_capture_env_and_runtime_is_closed(monkeypatch):
    rt = FakeRuntime()
    seen = {}

    def spy(**kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(bench, "load_runtime", lambda *a, **k: rt)
    monkeypatch.setattr(bench, "capture_env", spy)
    monkeypatch.setattr(bench, "resolve_bandwidth", lambda override: override or 170)
    monkeypatch.setattr(bench, "PowerSampler", _Sampler)
    monkeypatch.setattr(bench, "MemorySampler", _Sampler)
    with pytest.raises(_Stop):
        bench.run_bench(_args(bandwidth_gb_s=123))
    assert seen["bandwidth_override"] == 123
    assert rt.closed
