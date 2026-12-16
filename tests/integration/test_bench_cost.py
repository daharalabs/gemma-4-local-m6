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
    assert prov["machine_cost"] == 998 and prov["electricity_rate"] == 0.10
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


def test_usd_with_an_exchange_rate_fails_before_the_run(tmp_path, capsys, monkeypatch):
    loaded = []
    monkeypatch.setattr(bench, "load_runtime", lambda name, **kw: loaded.append(1) or FakeRuntime())
    out = tmp_path / "f.json"
    rc = bench.main(argv(out, *FULL, "--units-per-usd", "85", "--units-per-usd-source", "fx"),
                    RUNNER)
    assert rc == 2 and not out.exists() and not loaded
    assert "USD" in capsys.readouterr().err


def test_a_missing_input_is_announced_before_the_run_when_any_cost_flag_is_given(
    tmp_path, capsys
):
    _run(tmp_path, "--currency", "XTS")
    err = capsys.readouterr().err
    assert "will not be written" in err and "--units-per-usd" in err


def test_an_ordinary_run_with_no_cost_flags_says_nothing_before_the_run(tmp_path, capsys):
    _run(tmp_path)
    assert "will not be written" not in capsys.readouterr().err


def test_a_measured_zero_watts_still_writes_the_report_without_a_crossover(
    tmp_path, capsys, monkeypatch
):
    from harness.power import PowerReading

    class ZeroSampler:
        def __init__(self, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def reading(self):
            return PowerReading(avg_watts=0.0, samples=40, source="powermetrics",
                                status="measured", window_s=20.0, expected_samples=40,
                                min_watts=0.0, max_watts=0.0)

    monkeypatch.setattr(bench, "PowerSampler", ZeroSampler)
    args = [a for a in FULL if a not in ("--power-watts", "20")]
    data = _run(tmp_path, *args)
    assert "cost_crossover" not in data["derived"]
    assert data["observed"]["power"]["status"] == "measured"  # the evidence is kept
    assert "power_watts must be a positive" in capsys.readouterr().err


def test_the_row_labels_say_the_power_was_assumed(tmp_path):
    rows = _run(tmp_path, *FULL)["derived"]["cost_crossover"]["vs_api"]
    assert rows and all("assumed" in r["label"] for r in rows)


def test_the_block_bench_writes_has_exactly_the_documented_keys(tmp_path):
    cc = _run(tmp_path, *FULL)["derived"]["cost_crossover"]
    assert set(cc) == {"inputs", "local_usd_per_1m_output_tokens", "vs_api", "notes",
                       "power_source"}
    assert set(cc["inputs"]["provenance"]) == {
        "machine_cost", "electricity_rate", "currency", "machine_cost_source",
        "electricity_rate_source", "power_source",
    }
    assert cc["inputs"]["provenance"]["power_source"] == cc["power_source"]


def test_an_absurd_price_keeps_the_measurements_and_leaves_the_crossover_out(tmp_path, capsys):
    args = list(FULL)
    args[args.index("--machine-cost") + 1] = "1e308"
    data = _run(tmp_path, *args)
    assert "cost_crossover" not in data["derived"] and data["runs"]
    assert "no cost crossover" in capsys.readouterr().err


def test_power_off_with_no_watts_is_announced_before_the_run(tmp_path, capsys):
    args = [a for a in FULL if a not in ("--power-watts", "20")]
    _run(tmp_path, *args, "--power", "off")
    err = capsys.readouterr().err
    assert "will not be written" in err.split("no cost crossover")[0]
    assert "power" in err.split("no cost crossover")[0]


def test_power_alone_or_an_ordinary_run_prints_nothing_about_cost(tmp_path, capsys):
    _run(tmp_path)
    assert capsys.readouterr().err == ""
    out = tmp_path / "g.json"
    assert bench.main(argv(out, "--power-watts", "20"), RUNNER) == 0
    assert "will not be written" not in capsys.readouterr().err  # only a cost flag triggers it


def test_a_nan_decode_rate_says_why_there_is_no_crossover(tmp_path, capsys, monkeypatch):
    class Nothing(FakeRuntime):
        pass

    monkeypatch.setattr(bench, "load_runtime", lambda name, **kw: Nothing())
    monkeypatch.setattr(bench.statistics, "median", lambda xs: float("nan"))
    out = tmp_path / "n.json"
    rc = bench.main(argv(out, *FULL), RUNNER)
    err = capsys.readouterr().err
    assert rc == 1 and "no usable tokens/s" in err  # and a run with no measurement is not written
