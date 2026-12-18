"""bench -> results.json -> verdict -> plots, driven by the fake runtime, in CI (design §5 E2E a).

The hardware (a canned Apple M6) and the power figure (a labelled synthetic 20 W) are test
inputs; everything is written under tmp_path, never under results/. The output is a
synthetic result and the verdict says so.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from analysis import plots, when_local_wins
from harness import bench

pytestmark = pytest.mark.e2e

GIB = 2**30
RUNNER = {"machdep.cpu.brand_string": "Apple M6", "hw.memsize": str(32 * GIB)}.get
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(autouse=True)
def _no_powermetrics(monkeypatch):
    monkeypatch.setattr("harness.power.shutil", SimpleNamespace(which=lambda name: None))


def test_bench_verdict_and_plots_run_end_to_end(tmp_path, capsys):
    results = tmp_path / "run" / "fake.json"
    rc = bench.main(
        ["--model", "m", "--variant", "E4B", "--runtime", "fake", "--bandwidth-gb-s", "170",
         "--iters", "3", "--max-tokens", "5", "--concurrency", "--levels", "1,2",
         "--power-watts", "20",  # synthetic test inputs, not evidence: an assumed power,
         "--machine-cost", "998", "--electricity-rate", "0.10", "--currency", "USD",  # a made-up
         "--machine-cost-source", "synthetic test input",  # price and rate
         "--electricity-rate-source", "synthetic test input",
         "--out", str(results)],
        RUNNER,
    )
    assert rc == 0 and results.is_file()
    data = json.loads(results.read_text())
    assert data["env"]["runtime"] == "fake" and data["derived"]["cost_crossover"]["power_source"]\
        .startswith("assumed")

    capsys.readouterr()
    assert when_local_wins.main(["--results", str(results)]) == 0
    text = capsys.readouterr().out
    assert text.splitlines()[0] == "SYNTHETIC RESULT (runtime 'fake'): not a measurement."
    lines = text.splitlines()
    for section in ("Latency", "Privacy", "Cost", "Memory", "Efficiency"):
        assert section in lines
    assert "Observed: peak RSS" in text and "spilled:" in text  # the memory section has content

    figures = tmp_path / "figures"
    assert plots.main([str(results), "--out-dir", str(figures)]) == 0
    pngs = sorted(p.name for p in figures.iterdir())
    assert pngs == ["concurrency.png", "cost_crossover.png", "tpot_by_quant.png",
                    "tps_vs_ceiling.png"]
    for p in figures.iterdir():
        blob = p.read_bytes()
        assert blob.startswith(PNG_MAGIC) and len(blob) > 1000
