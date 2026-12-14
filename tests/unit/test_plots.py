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


def _capture_figures(monkeypatch):
    figures = []
    monkeypatch.setattr(plots.plt, "close", lambda fig: figures.append(fig))
    return figures


def test_the_tpot_label_is_model_then_quant_then_a_synthetic_line():
    run = {"model": "gemma 4 E4B", "quant_detail": "Q4_K_M"}
    assert plots._tpot_label({"env": {"runtime": "mlx-lm"}}, run) == "gemma 4 E4B\nQ4_K_M"
    assert plots._tpot_label({"env": {"runtime": "fake"}}, run) == (
        "gemma 4 E4B\nQ4_K_M\n(synthetic)"
    )


def test_a_fake_file_marks_every_plot_synthetic_and_drops_measured(tmp_path, monkeypatch):
    figures = _capture_figures(monkeypatch)
    out = tmp_path / "o"
    assert plots.main([_file(tmp_path, runtime="fake"), "--out-dir", str(out)]) == 0
    titles = [f.axes[0].get_title() for f in figures]
    assert len(titles) == 3 and all("SYNTHETIC" in t for t in titles)
    assert "measured" not in figures[0].axes[0].get_ylabel()


def test_a_real_file_is_not_marked_synthetic_and_the_cost_plot_names_the_power_source(
    tmp_path, monkeypatch
):
    figures = _capture_figures(monkeypatch)
    path = _file(tmp_path)
    data = json.loads(open(path).read())
    data["derived"]["cost_crossover"]["power_source"] = "assumed via --power-watts (not measured)"
    open(path, "w").write(json.dumps(data))
    assert plots.main([path, "--out-dir", str(tmp_path / "o")]) == 0
    titles = [f.axes[0].get_title() for f in figures]
    assert not any("SYNTHETIC" in t for t in titles)
    assert "power: assumed via --power-watts (not measured)" in titles[2]
    assert "measured, lower is better" in figures[0].axes[0].get_ylabel()
