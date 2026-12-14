"""bench.run_bench driven end to end by the FakeRuntime (no GPU, no powermetrics)."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness import bench
from harness.report import Env
from harness.runtimes.fake import FakeRuntime

pytestmark = pytest.mark.integration


class _Sampler:
    def __init__(self, *a, **k) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def reading(self):
        return SimpleNamespace(
            source=None, avg_watts=None, peak_rss_gb=1.0, limit_gb=32.0, spilled=False,
            headroom_gb=31.0,
        )


def _args(**over) -> argparse.Namespace:
    ns = argparse.Namespace(
        model="m", variant="E4B", runtime="fake", llama_server_url=None, spawn_server=False,
        context=4096, prompt="hello world", max_tokens=5, iters=2, warmup=1,
        memory_limit_gb=32.0, bandwidth_gb_s=170, quant="four_bit", quant_detail="test",
        concurrency=False, budget_ms=50.0, electricity_rate=0.30, machine_cost=1999.0,
        power_watts=None,
    )
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


@pytest.fixture
def patched(monkeypatch):
    built: list[FakeRuntime] = []
    real_load_runtime = bench.load_runtime

    def spy(name, **kw):
        rt = real_load_runtime(name, **kw)
        built.append(rt)
        return rt

    def env(**kw):
        return Env(
            chip="Apple M6", runtime=kw["runtime"], runtime_version=kw["runtime_version"],
            memory_bandwidth_gb_s=kw["bandwidth_override"],
        )

    monkeypatch.setattr(bench, "load_runtime", spy)
    monkeypatch.setattr(bench, "capture_env", env)
    monkeypatch.setattr(bench, "resolve_bandwidth", lambda override: override or 170)
    monkeypatch.setattr(bench, "PowerSampler", _Sampler)
    monkeypatch.setattr(bench, "MemorySampler", _Sampler)
    return built


def test_run_bench_with_the_fake_runtime_builds_a_full_report(patched):
    report = bench.run_bench(_args())
    assert isinstance(patched[0], FakeRuntime)
    assert patched[0].closed
    metrics = {r.metric for r in report.runs}
    assert {"tpot_ms", "ttft_ms", "tokens_per_sec", "cold_start_s", "peak_rss_gb"} <= metrics
    assert all(r.runtime == "fake" and r.label == "MEASURE" for r in report.runs)
    assert "roofline" in report.derived
    values = {r.metric: r.value for r in report.runs}
    assert values["ttft_ms"] == 40.0
    assert values["tpot_ms"] == 10.0
    assert values["tokens_per_sec"] == 100.0


def test_concurrency_path_runs_against_the_fake(patched):
    report = bench.run_bench(_args(concurrency=True))
    assert "max_concurrent_users" in {r.metric for r in report.runs}
    assert "concurrency" in report.derived


def test_runtime_is_closed_when_measuring_fails(patched, monkeypatch):
    def boom(**kw):
        raise RuntimeError("envelope")

    monkeypatch.setattr(bench, "capture_env", boom)
    with pytest.raises(RuntimeError, match="envelope"):
        bench.run_bench(_args())
    assert patched[0].closed


@pytest.mark.parametrize("out", ["results/nested/x.json", "Results/x.json", "RESULTS/x.json"])
def test_main_refuses_any_spelling_of_results(patched, monkeypatch, out):
    monkeypatch.chdir(Path(bench.__file__).resolve().parent.parent)
    monkeypatch.setattr(bench, "run_bench", lambda a: pytest.fail("must refuse first"))
    base = ["--model", "m", "--variant", "E4B", "--runtime", "fake", "--bandwidth-gb-s", "170"]
    with pytest.raises(SystemExit, match="synthetic"):
        bench.main([*base, "--out", out])


def test_main_refuses_the_fake_runtime_under_results(patched, monkeypatch):
    monkeypatch.chdir(Path(bench.__file__).resolve().parent.parent)
    monkeypatch.setattr(bench, "run_bench", lambda a: pytest.fail("must refuse first"))
    base = ["--model", "m", "--variant", "E4B", "--runtime", "fake", "--bandwidth-gb-s", "170"]
    with pytest.raises(SystemExit, match="synthetic"):
        bench.main(base)  # default --out is results/results.json


def test_main_writes_a_fake_run_outside_results(patched, tmp_path):
    out = tmp_path / "fake.json"
    rc = bench.main(
        ["--model", "m", "--variant", "E4B", "--runtime", "fake", "--bandwidth-gb-s", "170",
         "--iters", "2", "--max-tokens", "5", "--out", str(out)]
    )
    assert rc == 0 and out.is_file()


def _cold_start_runs(report):
    return [r for r in report.runs if r.metric == "cold_start_s"]


def test_attached_llama_server_records_no_cold_start(patched, stub_llama_server, monkeypatch):
    monkeypatch.delenv("LLAMA_SERVER_URL", raising=False)
    from harness.runtimes.llamacpp_runtime import LlamaCppRuntime

    # CI has no llama-server binary; never shell out to it from this test.
    monkeypatch.setattr(LlamaCppRuntime, "version", lambda self: "test-build")
    stub = stub_llama_server()
    report = bench.run_bench(_args(runtime="llamacpp", llama_server_url=stub.url))
    assert _cold_start_runs(report) == []  # the health-check time is not a cold start
    assert "tpot_ms" in {r.metric for r in report.runs}


def test_a_measured_cold_start_is_recorded(patched):
    report = bench.run_bench(_args())
    [run] = _cold_start_runs(report)
    assert run.value >= 0 and run.label == "MEASURE"


def test_a_measured_zero_cold_start_is_kept(patched, monkeypatch):
    real = bench.load_runtime

    def zero(name, **kw):
        rt = real(name, **kw)
        def load(path, **k):
            rt._cold_start_s, rt._loaded = 0.0, True
            return 0.0

        rt.load = load
        return rt

    monkeypatch.setattr(bench, "load_runtime", zero)
    [run] = _cold_start_runs(bench.run_bench(_args()))
    assert run.value == 0.0
