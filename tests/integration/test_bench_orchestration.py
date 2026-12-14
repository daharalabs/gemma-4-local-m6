"""bench.main end to end with the FakeRuntime and the REAL envelope, memory sampler and writer.

Only the hardware facts (a canned sysctl runner) and powermetrics (absent) are stand-ins; the
file that comes out is parsed back and checked, so the orchestration is tested as a whole.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from harness import bench
from harness.report import Report
from harness.runtimes.fake import FakeRuntime

pytestmark = pytest.mark.integration

GIB = 2**30
RUNNER = {"machdep.cpu.brand_string": "Apple M6", "hw.memsize": str(32 * GIB)}.get


@pytest.fixture(autouse=True)
def _no_powermetrics(monkeypatch):
    # harness.power does `import shutil`; give it a stand-in module so the global is untouched.
    monkeypatch.setattr("harness.power.shutil", SimpleNamespace(which=lambda name: None))


@pytest.fixture
def runtime_kwargs() -> dict:
    return {}


@pytest.fixture
def runtimes(monkeypatch, runtime_kwargs):
    built: list[FakeRuntime] = []

    def make(name, **kw):
        rt = FakeRuntime(**runtime_kwargs)
        built.append(rt)
        return rt

    monkeypatch.setattr(bench, "load_runtime", make)
    return built


def argv(out, *extra, iters=3):
    return [
        "--model", "m", "--variant", "E4B", "--runtime", "fake", "--bandwidth-gb-s", "170",
        "--iters", str(iters), "--max-tokens", "5", "--out", str(out), *extra,
    ]


def test_main_writes_a_parsed_envelope_runs_observed_and_protocol(tmp_path, runtimes):
    out = tmp_path / "nested" / "dir" / "fake.json"  # the parent directory is created
    assert bench.main(argv(out), RUNNER) == 0
    data = json.loads(out.read_text())
    assert data["schema_version"] == Report.__dataclass_fields__["schema_version"].default
    env = data["env"]
    assert (env["chip"], env["runtime"], env["runtime_version"]) == (
        "Apple M6", "fake", "fake-1.0"
    )
    assert env["memory_bandwidth_gb_s"] == 170 and env["unified_memory_gb"] == 32
    metrics = {r["metric"] for r in data["runs"]}
    assert {"tpot_ms", "ttft_ms", "tokens_per_sec", "cold_start_s", "peak_rss_gb"} <= metrics
    assert data["observed"]["label"] == "MEASURE" and "memory" in data["observed"]
    assert data["protocol"]["iters"] == 3 and data["protocol"]["generated_tokens"] == [5, 5, 5]
    assert "memory" not in data["derived"] and "roofline" in data["derived"]


def test_one_warm_up_then_exactly_iters_measured_generations(tmp_path, runtimes):
    bench.main(argv(tmp_path / "f.json", iters=4), RUNNER)
    assert runtimes[0].generate_calls == 1 + 4
    data = json.loads((tmp_path / "f.json").read_text())
    tpot = next(r for r in data["runs"] if r["metric"] == "tpot_ms")
    assert tpot["n_iters"] == 4 and len(tpot["iterations"]) == 4


def test_one_runtime_is_built_loaded_once_and_closed(tmp_path, runtimes, monkeypatch):
    loads = []
    real = FakeRuntime._load
    monkeypatch.setattr(FakeRuntime, "_load", lambda self, p, **k: (loads.append(p), real(self, p)))
    bench.main(argv(tmp_path / "f.json"), RUNNER)
    assert len(runtimes) == 1 and loads == ["m"] and runtimes[0].closed


def test_the_warm_up_call_has_the_measured_prompt_and_max_tokens(tmp_path, runtimes, monkeypatch):
    calls = []
    real = FakeRuntime.generate

    def spy(self, prompt, max_tokens=128, temperature=0.0):
        calls.append((prompt, max_tokens, temperature))
        return real(self, prompt, max_tokens, temperature)

    monkeypatch.setattr(FakeRuntime, "generate", spy)
    bench.main(argv(tmp_path / "f.json", iters=2), RUNNER)
    assert len(calls) == 3 and len(set(calls)) == 1  # warm-up and iterations are identical
    assert calls[0][1] == 5 and calls[0][2] == 0.0


def test_a_zero_token_run_returns_1_writes_nothing_and_shows_no_table(
    tmp_path, runtimes, runtime_kwargs, capsys
):
    runtime_kwargs["per_token_ms"] = ()
    out = tmp_path / "a" / "b" / "f.json"
    assert bench.main(argv(out), RUNNER) == 1
    assert list(tmp_path.iterdir()) == []  # no file, no temp file, not even the empty directories
    cap = capsys.readouterr()
    assert "NaN or infinite" in cap.err
    assert "[MEASURE]" not in cap.out  # a refused run is not shown as a measurement


def test_zero_iterations_return_1_and_write_nothing(tmp_path, runtimes):
    out = tmp_path / "nested" / "f.json"
    assert bench.main(argv(out, iters=0), RUNNER) == 1
    assert list(tmp_path.iterdir()) == []


def test_a_nan_anywhere_in_the_report_writes_nothing(tmp_path, runtimes, monkeypatch):
    class _Conc:
        max_users_within_budget = 1

        def as_dict(self):
            return {"levels": [{"p95_tpot_ms": float("nan")}]}

    monkeypatch.setattr(bench, "find_max_users", lambda **kw: _Conc())
    out = tmp_path / "x" / "f.json"
    assert bench.main(argv(out, "--concurrency"), RUNNER) == 1
    assert list(tmp_path.iterdir()) == []


def test_the_terminal_table_is_printed(tmp_path, runtimes, capsys):
    bench.main(argv(tmp_path / "f.json"), RUNNER)
    out = capsys.readouterr().out
    assert "Gemma 4 local" in out and "observed memory:" in out and "wrote" in out


def test_a_second_run_leaves_exactly_one_complete_file(tmp_path, runtimes):
    out = tmp_path / "f.json"
    bench.main(argv(out), RUNNER)
    bench.main(argv(out, "--force", iters=4), RUNNER)
    assert [p.name for p in tmp_path.iterdir()] == ["f.json"]
    assert json.loads(out.read_text())["protocol"]["iters"] == 4  # --force replaced it


def test_without_force_a_second_run_does_not_touch_the_first_file(tmp_path, runtimes):
    out = tmp_path / "f.json"
    bench.main(argv(out), RUNNER)
    before = out.read_text()
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        bench.main(argv(out, iters=4), RUNNER)
    assert out.read_text() == before
