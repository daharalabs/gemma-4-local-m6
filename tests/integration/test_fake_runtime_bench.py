"""bench.run_bench driven by the FakeRuntime (no GPU, no powermetrics; real MemorySampler)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from harness import bench
from harness.power import PowerReading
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
        return PowerReading(None, 0, "unavailable", "off")


def _args(**over) -> argparse.Namespace:
    ns = argparse.Namespace(
        model="m", variant="E4B", runtime="fake", llama_server_url=None, spawn_server=False,
        context=4096, prompt="hello world", max_tokens=5, iters=2, warmup=1,
        memory_limit_gb=32.0, bandwidth_gb_s=170, quant="four_bit", quant_detail="test",
        concurrency=False, budget_ms=50.0, power_watts=None, server_pid=None,
        electricity_rate=None, machine_cost=None, currency=None, units_per_usd=None,
        electricity_rate_source=None, machine_cost_source=None, units_per_usd_source=None,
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
    monkeypatch.setattr(bench, "resolve_bandwidth", lambda override, runner=None: override or 170)
    # No powermetrics in tests; the memory sampler stays real.
    monkeypatch.setattr(bench, "PowerSampler", _Sampler)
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
    monkeypatch.setattr(bench, "run_bench", lambda a, r=None: pytest.fail("must refuse first"))
    base = ["--model", "m", "--variant", "E4B", "--runtime", "fake", "--bandwidth-gb-s", "170"]
    with pytest.raises(SystemExit, match="synthetic"):
        bench.main([*base, "--out", out])


def test_main_refuses_the_fake_runtime_under_results(patched, monkeypatch):
    monkeypatch.chdir(Path(bench.__file__).resolve().parent.parent)
    monkeypatch.setattr(bench, "run_bench", lambda a, r=None: pytest.fail("must refuse first"))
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


# --- #20: observed memory, protocol, per-iteration values, early envelope -------------------

GIB = 2**30
RUNNER = {"machdep.cpu.brand_string": "Apple M6", "hw.memsize": str(32 * GIB)}.get


class _Varying(FakeRuntime):
    """A fake whose iterations differ: warm-up, then TPOT 10, 10 and 40 ms (median 10, mean 20)."""

    def __init__(self):
        super().__init__()
        self.steps = iter([10.0, 10.0, 10.0, 40.0])

    def generate(self, prompt, max_tokens=128, temperature=0.0):
        step = next(self.steps)
        res = super().generate(prompt, max_tokens, temperature)
        res.per_token_ms = [step * 4, step, step, step, step][:max_tokens]
        return res


def test_the_headline_is_the_median_and_every_iteration_is_kept(patched, monkeypatch):
    rt = _Varying()
    monkeypatch.setattr(bench, "load_runtime", lambda name, **kw: rt)
    report = bench.run_bench(_args(iters=3), RUNNER)
    tpot = next(r for r in report.runs if r.metric == "tpot_ms")
    assert tpot.value == 10.0 and tpot.iterations == [10.0, 10.0, 40.0]
    assert tpot.n_iters == 3 and tpot.stdev == pytest.approx(17.321, abs=1e-3)


def test_observed_memory_and_protocol_are_written_and_derived_has_no_memory(patched):
    report = bench.run_bench(_args(), RUNNER)
    mem = report.observed["memory"]
    assert report.observed["label"] == "MEASURE" and "memory" not in report.derived
    assert mem["rss_scope"] == "process-tree" and isinstance(mem["spilled"], bool)
    assert mem["limit_source"] == "what-if" and mem["limit_gb"] == 32.0  # _args passes 32.0
    assert mem["memory_total_gb"] == pytest.approx(34.36, abs=1e-3)
    proto = report.protocol
    import hashlib

    assert proto["prompt_sha256"] == hashlib.sha256(b"hello world").hexdigest()
    assert (proto["max_tokens"], proto["iters"], proto["warmup_generations"]) == (5, 2, 1)
    assert proto["generated_tokens"] == [5, 5] and proto["warmup_max_tokens"] == 5


def test_the_detected_limit_is_used_without_a_what_if(patched):
    report = bench.run_bench(_args(memory_limit_gb=None), RUNNER)
    mem = report.observed["memory"]
    assert mem["limit_source"] == "detected"
    assert mem["limit_gb"] == pytest.approx(34.36, abs=1e-3)


def test_an_unreadable_memory_size_gives_null_not_32(patched):
    no_mem = {"machdep.cpu.brand_string": "Apple M6"}.get
    with pytest.warns(UserWarning, match="hw.memsize"):
        report = bench.run_bench(_args(memory_limit_gb=None), no_mem)
    mem = report.observed["memory"]
    assert mem["limit_gb"] is None and mem["limit_source"] == "unavailable"
    assert mem["headroom_gb"] is None


def test_the_warm_up_uses_the_measured_shape(patched, monkeypatch):
    seen = []
    real = FakeRuntime.generate

    def spy(self, prompt, max_tokens=128, temperature=0.0):
        seen.append((prompt, max_tokens))
        return real(self, prompt, max_tokens, temperature)

    monkeypatch.setattr(FakeRuntime, "generate", spy)
    bench.run_bench(_args(iters=3), RUNNER)
    assert seen == [("hello world", 5)] * 4  # one warm-up plus three iterations


def test_an_unknown_runtime_version_fails_before_the_model_is_loaded(monkeypatch):
    loaded = []

    class _Unversioned(FakeRuntime):
        def version(self):
            return "unknown"

        def _load(self, model_path, **kwargs):
            loaded.append(model_path)

    monkeypatch.setattr(bench, "load_runtime", lambda name, **kw: _Unversioned())
    monkeypatch.setattr(bench, "PowerSampler", _Sampler)
    monkeypatch.setattr(bench, "resolve_bandwidth", lambda override, runner=None: 170)
    with pytest.raises(Exception, match="runtime_version"):
        bench.run_bench(_args(), RUNNER)
    assert loaded == []  # the long part never started


def test_an_attached_llama_server_is_reported_client_only(
    patched, stub_llama_server, monkeypatch
):
    from harness.runtimes.llamacpp_runtime import LlamaCppRuntime

    monkeypatch.delenv("LLAMA_SERVER_URL", raising=False)
    monkeypatch.setattr(LlamaCppRuntime, "version", lambda self: "test-build")
    stub = stub_llama_server()
    report = bench.run_bench(_args(runtime="llamacpp", llama_server_url=stub.url), RUNNER)
    assert report.observed["memory"]["rss_scope"] == "client-only"
    assert report.observed["memory"]["metal_peak_gb"] is None  # not an MLX run


def test_an_attached_server_with_a_server_pid_is_sampled_as_a_process_tree(
    patched, stub_llama_server, monkeypatch
):
    import os

    from harness.runtimes.llamacpp_runtime import LlamaCppRuntime

    monkeypatch.delenv("LLAMA_SERVER_URL", raising=False)
    monkeypatch.setattr(LlamaCppRuntime, "version", lambda self: "test-build")
    stub = stub_llama_server()
    args = _args(runtime="llamacpp", llama_server_url=stub.url, server_pid=os.getpid())
    report = bench.run_bench(args, RUNNER)
    mem = report.observed["memory"]
    assert mem["rss_scope"] == "process-tree" and mem["peak_rss_gb"] > 0
    assert any(r.metric == "peak_rss_gb" for r in report.runs)


def test_a_client_only_rss_is_not_written_as_a_run_and_has_no_headroom(
    patched, stub_llama_server, monkeypatch
):
    from harness.runtimes.llamacpp_runtime import LlamaCppRuntime

    monkeypatch.delenv("LLAMA_SERVER_URL", raising=False)
    monkeypatch.setattr(LlamaCppRuntime, "version", lambda self: "test-build")
    stub = stub_llama_server()
    report = bench.run_bench(
        _args(runtime="llamacpp", llama_server_url=stub.url, memory_limit_gb=None), RUNNER
    )
    mem = report.observed["memory"]
    assert mem["rss_scope"] == "client-only"
    assert (mem["headroom_gb"], mem["over_limit"]) == (None, None)
    assert not any(r.metric == "peak_rss_gb" for r in report.runs)


def test_an_unreadable_server_pid_is_reported_not_zero(patched, stub_llama_server, monkeypatch):
    from harness.runtimes.llamacpp_runtime import LlamaCppRuntime

    monkeypatch.delenv("LLAMA_SERVER_URL", raising=False)
    monkeypatch.setattr(LlamaCppRuntime, "version", lambda self: "test-build")
    stub = stub_llama_server()
    args = _args(runtime="llamacpp", llama_server_url=stub.url, server_pid=2**22 + 777)
    mem = bench.run_bench(args, RUNNER).observed["memory"]
    assert mem["rss_scope"] == "unreadable" and mem["peak_rss_gb"] is None


def test_metal_is_wired_only_for_the_mlx_runtime(patched, monkeypatch):
    seen = []
    monkeypatch.setattr(bench, "metal_reset", lambda: seen.append("reset"))
    monkeypatch.setattr(bench, "metal_read", lambda: (3.0, 26.8))

    class _FakeMlx(FakeRuntime):
        name = "mlx-lm"

    monkeypatch.setattr(bench, "load_runtime", lambda name, **kw: _FakeMlx())
    mem = bench.run_bench(_args(runtime="mlx", memory_limit_gb=None), RUNNER).observed["memory"]
    assert seen == ["reset"] and mem["metal_peak_gb"] == 3.0
    assert mem["headroom_basis"] == "metal-recommended-working-set"
    seen.clear()
    monkeypatch.setattr(bench, "load_runtime", lambda name, **kw: FakeRuntime())
    mem = bench.run_bench(_args(), RUNNER).observed["memory"]  # runtime "fake"
    assert seen == [] and mem["metal_peak_gb"] is None


def test_every_protocol_key_the_bench_writes_is_documented_in_the_schema(patched):
    from pathlib import Path

    schema = (Path(__file__).resolve().parents[2] / "results" / "SCHEMA.md").read_text()
    report = bench.run_bench(_args(), RUNNER)
    for key in report.protocol:
        assert key in schema, f"protocol.{key} is not in SCHEMA.md"
    for key in report.observed["memory"]:
        assert f"`{key}`" in schema, f"observed.memory.{key} is not in SCHEMA.md"


def test_server_pid_is_refused_for_any_runtime_but_an_attached_llama_server(patched):
    with pytest.raises(SystemExit, match="--server-pid"):
        bench.run_bench(_args(runtime="mlx", server_pid=123), RUNNER)
    with pytest.raises(SystemExit, match="--server-pid"):
        bench.run_bench(_args(runtime="llamacpp", spawn_server=True, server_pid=123), RUNNER)


# --- #23: conditions recorded, --require-quiet fails closed ---------------------------------

LOUD = {"ac_power": False, "low_power_mode": None, "pressure_level": 2, "swap_used_gb": 17.0,
        "load_average_1m": 9.0, "other_llama_servers": 1, "free_disk_gb": 80.0}


def test_conditions_are_recorded_in_observed_for_every_run(patched):
    report = bench.run_bench(_args(), RUNNER)
    assert report.observed["conditions"]["ac_power"] is True  # the conftest's canned quiet state


def test_require_quiet_refuses_before_anything_is_built(monkeypatch):
    monkeypatch.setattr(bench, "observe_conditions", lambda ignore_pids=(): dict(LOUD))
    monkeypatch.setattr(bench, "load_runtime", lambda *a, **k: pytest.fail("must refuse first"))
    monkeypatch.setattr(bench, "resolve_bandwidth", lambda override, runner=None: 170)
    with pytest.raises(SystemExit) as err:
        bench.run_bench(_args(require_quiet=True), RUNNER)
    message = str(err.value)
    for needle in ("plugged in", "Low Power Mode", "pressure", "llama-server"):
        assert needle in message


def test_without_require_quiet_a_loud_machine_still_runs_and_is_recorded(patched, monkeypatch):
    monkeypatch.setattr(bench, "observe_conditions", lambda ignore_pids=(): dict(LOUD))
    report = bench.run_bench(_args(require_quiet=False), RUNNER)
    assert report.observed["conditions"]["other_llama_servers"] == 1


def test_the_attached_server_pid_is_excluded_from_the_other_servers_count(
    patched, stub_llama_server, monkeypatch
):
    import os

    from harness.runtimes.llamacpp_runtime import LlamaCppRuntime

    seen = []
    monkeypatch.setattr(bench, "observe_conditions",
                        lambda ignore_pids=(): seen.append(list(ignore_pids)) or {})
    monkeypatch.delenv("LLAMA_SERVER_URL", raising=False)
    monkeypatch.setattr(LlamaCppRuntime, "version", lambda self: "test-build")
    stub = stub_llama_server()
    bench.run_bench(
        _args(runtime="llamacpp", llama_server_url=stub.url, server_pid=os.getpid()), RUNNER
    )
    assert seen == [[os.getpid()]]


def test_require_quiet_passes_on_a_quiet_machine(patched):
    report = bench.run_bench(_args(require_quiet=True), RUNNER)
    assert report.runs  # ran normally
