"""bench writes a cost crossover only from complete, sourced inputs (issue #26).

The fake runtime and every price here are TEST INPUTS, not evidence.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from harness import bench
from harness.runtimes.fake import FakeRuntime

pytestmark = pytest.mark.integration

GIB = 2**30
RUNNER = {"machdep.cpu.brand_string": "Apple M6", "hw.memsize": str(32 * GIB)}.get

FULL = [
    "--power-watts", "20", "--electricity-rate", "0.10", "--machine-cost", "998",
    "--currency", "USD", "--electricity-rate-source", "test rate source",
    "--machine-cost-source", "test price source",
]


@pytest.fixture(autouse=True)
def _no_powermetrics(monkeypatch):
    monkeypatch.setattr("harness.power.shutil", SimpleNamespace(which=lambda name: None))
    monkeypatch.setattr(bench, "load_runtime", lambda name, **kw: FakeRuntime())


def argv(out, *extra):
    return [
        "--model", "m", "--variant", "E4B", "--runtime", "fake", "--bandwidth-gb-s", "170",
        "--iters", "2", "--max-tokens", "5", "--out", str(out), *extra,
    ]


def _run(tmp_path, *extra):
    out = tmp_path / "f.json"
    assert bench.main(argv(out, *extra), RUNNER) == 0
    return json.loads(out.read_text())


def test_sources_are_recorded(tmp_path):
    data = _run(tmp_path, *FULL)
    prov = data["derived"]["cost_crossover"]["inputs"]["provenance"]
    assert prov["machine_cost_source"] == "test price source"
    assert prov["electricity_rate_source"] == "test rate source"
    assert prov["currency"] == "USD"
    assert prov["power_source"].startswith("assumed")
    assert data["derived"]["cost_crossover"]["power_source"].startswith("assumed")


@pytest.mark.parametrize(
    "drop, said",
    [
        ("--power-watts", "power"),
        ("--electricity-rate", "--electricity-rate"),
        ("--machine-cost", "--machine-cost"),
        ("--currency", "--currency"),
        ("--electricity-rate-source", "--electricity-rate-source"),
        ("--machine-cost-source", "--machine-cost-source"),
    ],
)
def test_missing_input_means_no_crossover(tmp_path, capsys, drop, said):
    args = list(FULL)
    i = args.index(drop)
    del args[i:i + 2]
    data = _run(tmp_path, *args)
    assert "cost_crossover" not in data["derived"]
    err = capsys.readouterr().err
    assert "no cost crossover" in err and said in err


def test_non_usd_needs_a_rate_and_its_source(tmp_path, capsys):
    args = [a if a != "USD" else "XTS" for a in FULL]
    data = _run(tmp_path, *args)
    assert "cost_crossover" not in data["derived"]
    err = capsys.readouterr().err
    assert "--units-per-usd" in err and "--units-per-usd-source" in err


def test_non_usd_converts_and_records_the_fx(tmp_path):
    args = [a if a != "USD" else "XTS" for a in FULL]
    args += ["--units-per-usd", "50", "--units-per-usd-source", "fx test source"]
    cc = _run(tmp_path, *args)["derived"]["cost_crossover"]
    assert cc["inputs"]["machine_cost_usd"] == pytest.approx(998 / 50)
    assert cc["inputs"]["electricity_rate_per_kwh"] == pytest.approx(0.10 / 50)
    prov = cc["inputs"]["provenance"]
    assert prov["machine_cost"] == 998 and prov["electricity_rate_per_kwh"] == 0.10
    assert prov["units_per_usd"] == 50 and prov["units_per_usd_source"] == "fx test source"


@pytest.mark.parametrize("bad", ["0", "-5", "nan", "inf"])
def test_power_watts_zero_is_an_error(tmp_path, bad):
    out = tmp_path / "f.json"
    with pytest.raises(SystemExit) as e:
        bench.main(argv(out, "--power-watts", bad), RUNNER)
    assert e.value.code == 2


@pytest.mark.parametrize("flag", ["--electricity-rate", "--machine-cost", "--units-per-usd"])
def test_other_cost_flags_reject_non_positive_values(tmp_path, flag):
    with pytest.raises(SystemExit):
        bench.main(argv(tmp_path / "f.json", flag, "0"), RUNNER)


def test_a_blank_source_counts_as_missing(tmp_path, capsys):
    args = list(FULL)
    args[args.index("--machine-cost-source") + 1] = "  "
    assert "cost_crossover" not in _run(tmp_path, *args)["derived"]
    assert "--machine-cost-source" in capsys.readouterr().err
