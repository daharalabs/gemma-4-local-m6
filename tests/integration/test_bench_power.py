"""bench's --power modes and the observed.power block (issue #25)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from harness import bench
from harness.power import PowerReading
from harness.runtimes.fake import FakeRuntime

pytestmark = pytest.mark.integration

GIB = 2**30
RUNNER = {"machdep.cpu.brand_string": "Apple M6", "hw.memsize": str(32 * GIB)}.get
POWER_KEYS = {
    "status", "detail", "avg_watts", "samples", "interval_ms", "window_s", "expected_samples",
    "min_watts", "max_watts", "scope",
}


@pytest.fixture(autouse=True)
def _no_powermetrics(monkeypatch):
    monkeypatch.setattr("harness.power.shutil", SimpleNamespace(which=lambda name: None))


@pytest.fixture
def runtimes(monkeypatch):
    built: list[FakeRuntime] = []

    def make(name, **kw):
        built.append(FakeRuntime())
        return built[-1]

    monkeypatch.setattr(bench, "load_runtime", make)
    return built


# Synthetic cost inputs, so a crossover is written: test inputs, not a price or a rate.
COST = ["--machine-cost", "998", "--electricity-rate", "0.10", "--currency", "USD",
        "--machine-cost-source", "synthetic test input",
        "--electricity-rate-source", "synthetic test input"]


def argv(out, *extra):
    return [
        "--model", "m", "--variant", "E4B", "--runtime", "fake", "--bandwidth-gb-s", "170",
        "--iters", "2", "--max-tokens", "5", "--out", str(out), *extra,
    ]


class _MeasuredSampler:
    """Stands in for PowerSampler and hands back a measurement (a test input, not evidence)."""

    modes: list[str] = []

    def __init__(self, interval_ms=500, mode="auto", **kw):
        type(self).modes.append(mode)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def reading(self):
        return PowerReading(
            avg_watts=4.5, samples=40, source="powermetrics", status="measured",
            window_s=20.0, expected_samples=40, min_watts=4.0, max_watts=5.0,
        )


@pytest.fixture
def measured(monkeypatch):
    _MeasuredSampler.modes = []
    monkeypatch.setattr(bench, "PowerSampler", _MeasuredSampler)
    return _MeasuredSampler


def test_observed_power_is_written_for_every_run_with_a_reason(tmp_path, runtimes):
    out = tmp_path / "f.json"
    assert bench.main(argv(out), RUNNER) == 0
    data = json.loads(out.read_text())
    power = data["observed"]["power"]
    assert set(power) == POWER_KEYS  # no label: nothing was measured
    assert power["status"] == "not-installed" and power["avg_watts"] is None
    assert data["env"]["power_source"] is None


def test_power_off_is_recorded_and_samples_nothing(tmp_path, runtimes):
    out = tmp_path / "f.json"
    assert bench.main(argv(out, "--power", "off"), RUNNER) == 0
    assert json.loads(out.read_text())["observed"]["power"]["status"] == "off"


def test_a_measured_reading_sets_the_envelope_the_label_and_the_cost_source(
    tmp_path, runtimes, measured
):
    out = tmp_path / "f.json"
    assert bench.main(argv(out, *COST), RUNNER) == 0
    data = json.loads(out.read_text())
    assert data["env"]["power_source"] == "powermetrics"
    power = data["observed"]["power"]
    assert power["label"] == "MEASURE" and power["avg_watts"] == 4.5 and power["samples"] == 40
    assert data["derived"]["cost_crossover"]["power_source"] == "measured (powermetrics)"
    rows = data["derived"]["cost_crossover"]["vs_api"]
    assert rows and all("power measured" in r["label"] for r in rows)


def test_power_watts_is_still_an_assumption_when_nothing_was_measured(tmp_path, runtimes):
    out = tmp_path / "f.json"
    assert bench.main(argv(out, "--power-watts", "20", *COST), RUNNER) == 0
    data = json.loads(out.read_text())
    assert "assumed" in data["derived"]["cost_crossover"]["power_source"]
    assert all("power assumed" in r["label"] for r in data["derived"]["cost_crossover"]["vs_api"])
    assert data["env"]["power_source"] is None
    assert data["observed"]["power"]["status"] == "not-installed"


def test_sudo_mode_reaches_the_sampler_and_is_checked_twice(
    tmp_path, runtimes, measured, monkeypatch
):
    checks = []
    monkeypatch.setattr(bench, "sudo_ready", lambda: checks.append(1) or True)
    assert bench.main(argv(tmp_path / "f.json", "--power", "sudo"), RUNNER) == 0
    assert measured.modes == ["sudo"]
    assert len(checks) == 2  # at the start, and again right before the sampler


def test_a_failing_sudo_preflight_exits_before_the_model_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "sudo_ready", lambda: False)
    monkeypatch.setattr(bench, "load_runtime", lambda *a, **k: pytest.fail("runtime was built"))
    with pytest.raises(SystemExit, match="sudo -v"):
        bench.main(argv(tmp_path / "f.json", "--power", "sudo"), RUNNER)
    assert list(tmp_path.iterdir()) == []


def test_a_credential_that_expired_during_load_aborts_before_the_sampler(
    tmp_path, runtimes, measured, monkeypatch
):
    answers = iter([True, False])
    monkeypatch.setattr(bench, "sudo_ready", lambda: next(answers))
    with pytest.raises(SystemExit, match="sudo -v"):
        bench.main(argv(tmp_path / "f.json", "--power", "sudo"), RUNNER)
    assert list(tmp_path.iterdir()) == [] and runtimes[0].closed
    assert measured.modes == []  # the sampler was never started


def test_an_unknown_power_mode_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as exc:
        bench.main(argv(tmp_path / "f.json", "--power", "always"), RUNNER)
    assert exc.value.code == 2
