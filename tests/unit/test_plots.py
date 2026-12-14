"""analysis.plots helpers and guards. Needs matplotlib (CI installs the `analysis` extra)."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("matplotlib")

from analysis import plots  # noqa: E402


def _file(tmp_path, name="r.json", runtime="mlx-lm", ceiling=100.0, cost=True):
    data = {
        "schema_version": "1.2",
        "env": {"runtime": runtime},
        "runs": [
            {"metric": "tpot_ms", "value": 20.0, "stdev": 1.0, "model": "E4B",
             "quant_detail": "mlx-int4"},
            {"metric": "tokens_per_sec", "value": 50.0, "model": "E4B",
             "quant_detail": "mlx-int4"},
        ],
        "derived": {"roofline": {"tokens_per_sec_ceiling": ceiling}},
    }
    if cost:
        data["derived"]["cost_crossover"] = {
            "inputs": {"machine_cost_usd": 1000.0},
            "local_usd_per_1m_output_tokens": 0.1,
            "vs_api": [{"api_name": "X", "api_output_usd_per_1m": 0.4,
                        "breakeven_output_tokens": 1_000_000}],
        }
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return str(path)


def test_fake_runtime_files_are_labelled_synthetic():
    run = {"model": "E4B", "quant_detail": "q"}
    assert plots._series_label({"env": {"runtime": "fake"}}, run) == "E4B q (synthetic)"
    assert plots._series_label({"env": {"runtime": "mlx-lm"}}, run) == "E4B q"


def test_a_missing_ceiling_does_not_crash_and_skips_that_plot(tmp_path):
    data = plots._load([_file(tmp_path, ceiling=None)])
    assert plots.plot_tps_vs_ceiling(data, str(tmp_path / "t.png")) is None


def test_without_a_cost_crossover_that_plot_is_skipped_and_the_others_are_written(tmp_path):
    out = tmp_path / "out"
    rc = plots.main([_file(tmp_path, cost=False), "--out-dir", str(out)])
    assert rc == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == ["tpot_by_quant.png", "tps_vs_ceiling.png"]


def test_no_matching_files_is_a_clean_failure(tmp_path, capsys):
    assert plots.main([str(tmp_path / "nothing*.json"), "--out-dir", str(tmp_path)]) == 1
    assert "no results files matched" in capsys.readouterr().out


def test_a_file_with_no_plottable_field_returns_1(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text(json.dumps({"schema_version": "1.2", "env": {}, "runs": [], "derived": {}}))
    assert plots.main([str(path), "--out-dir", str(tmp_path / "o")]) == 1
