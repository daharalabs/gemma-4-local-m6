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


def test_fake_runtime_files_are_labelled_synthetic(tmp_path):
    fake = plots.tpot_series(plots._load([_file(tmp_path, runtime="fake")]))
    real = plots.tpot_series(plots._load([_file(tmp_path, name="s.json")]))
    assert fake[0]["synthetic"] is True and real[0]["synthetic"] is False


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


def test_the_label_carries_model_quant_runtime_and_file_stem(tmp_path):
    row = plots.tpot_series(plots._load([_file(tmp_path, name="E4B-mlx-int4.json")]))[0]
    assert row["label"] == "E4B mlx-int4 / mlx-lm / E4B-mlx-int4"
    assert row["file"] == "E4B-mlx-int4" and row["runtime"] == "mlx-lm"


def test_a_fake_file_marks_every_plot_synthetic_and_drops_measured(tmp_path, monkeypatch):
    figures = _capture_figures(monkeypatch)
    out = tmp_path / "o"
    assert plots.main([_file(tmp_path, runtime="fake"), "--out-dir", str(out)]) == 0
    titles = [f.axes[0].get_title() for f in figures]
    assert len(titles) == 3 and all("SYNTHETIC" in t for t in titles)  # no ramp: three charts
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


def _ramp_file(tmp_path, name="ramp.json", limited_by="levels", spilled=False, errors=0,
               p95=30.0, slots=8, runtime="llama.cpp"):
    data = json.loads(open(_file(tmp_path, name=name, runtime=runtime)).read())
    data["observed"] = {"memory": {"spilled": spilled}}
    data["derived"]["concurrency"] = {
        "budget_ms_per_token": 50.0, "limited_by": limited_by, "parallel_slots": slots,
        "levels": [
            {"concurrency": 1, "completed": 1, "errors": 0, "short": 0, "p95_tpot_ms": 25.0,
             "aggregate_tokens_per_sec": 40.0, "within_budget": True},
            {"concurrency": 4, "completed": 4 - errors, "errors": errors, "short": 0,
             "p95_tpot_ms": p95, "aggregate_tokens_per_sec": 120.0, "within_budget": True},
        ],
    }
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return str(path)


def test_an_unknown_schema_file_is_skipped_with_a_message_and_the_rest_plot(tmp_path, capsys):
    bad = tmp_path / "future.json"
    bad.write_text(json.dumps({"schema_version": "9.9", "env": {}, "runs": [], "derived": {}}))
    good = _file(tmp_path, name="good.json")
    out = tmp_path / "o"
    assert plots.main([str(bad), good, "--out-dir", str(out)]) == 0
    err = capsys.readouterr().err
    assert "future.json" in err and "9.9" in err
    assert (out / "tpot_by_quant.png").exists()


def test_only_unknown_schema_files_is_a_clean_failure(tmp_path, capsys):
    bad = tmp_path / "future.json"
    bad.write_text(json.dumps({"schema_version": "9.9"}))
    assert plots.main([str(bad), "--out-dir", str(tmp_path / "o")]) == 1
    assert "known schema_version" in capsys.readouterr().out


def test_an_unreadable_file_and_a_non_object_are_skipped_not_crashed(tmp_path, capsys):
    (tmp_path / "bad.json").write_text("{not json")
    (tmp_path / "list.json").write_text("[1]")
    assert plots._load([str(tmp_path / "*.json")]) == []
    assert "not readable JSON" in capsys.readouterr().err


def test_the_spilled_state_is_true_false_or_none_and_is_marked_in_the_label(tmp_path):
    spilled = plots.tpot_series(plots._load([_ramp_file(tmp_path, "a.json", spilled=True)]))[0]
    clean = plots.tpot_series(plots._load([_ramp_file(tmp_path, "b.json", spilled=False)]))[0]
    unknown = plots.tpot_series(plots._load([_file(tmp_path, name="c.json")]))[0]
    assert (spilled["spilled"], clean["spilled"], unknown["spilled"]) == (True, False, None)
    assert "spilled" in plots._bar_label(spilled) and "spill unknown" in plots._bar_label(unknown)
    assert "spill" not in plots._bar_label(clean)


def test_two_files_of_the_same_rung_stay_two_bars_with_distinct_tags(tmp_path):
    names = ("E4B-mlx-int4.json", "E4B-mlx-int4-repeat.json")
    rows = plots.tpot_series(plots._load([_file(tmp_path, name=n) for n in names]))
    assert [r["file"] for r in rows] == ["E4B-mlx-int4", "E4B-mlx-int4-repeat"]
    assert rows[0]["label"] != rows[1]["label"]


def test_a_crossover_without_machine_cost_is_a_message_not_a_keyerror(tmp_path, capsys):
    path = _file(tmp_path)
    data = json.loads(open(path).read())
    del data["derived"]["cost_crossover"]["inputs"]["machine_cost_usd"]
    open(path, "w").write(json.dumps(data))
    loaded = plots._load([path])
    assert plots.cost_series(loaded) is None
    assert plots.plot_cost_crossover(loaded, str(tmp_path / "c.png")) is None
    assert "machine_cost_usd missing" in capsys.readouterr().err


def test_the_cost_series_names_its_source_file_and_skips_a_broken_one_for_the_next(tmp_path):
    broken = json.loads(open(_file(tmp_path, name="a.json")).read())
    del broken["derived"]["cost_crossover"]["local_usd_per_1m_output_tokens"]
    (tmp_path / "a.json").write_text(json.dumps(broken))
    _file(tmp_path, name="b.json")
    series = plots.cost_series(plots._load([str(tmp_path / "a.json"), str(tmp_path / "b.json")]))
    assert series["file"] == "b" and series["machine_cost_usd"] == 1000.0
    assert series["vs_api"][0]["api_name"] == "X"


def test_concurrency_plot_is_skipped_without_a_ramp_and_written_with_one(tmp_path):
    assert plots.plot_concurrency(plots._load([_file(tmp_path)]), str(tmp_path / "x.png")) is None
    out = plots.plot_concurrency(plots._load([_ramp_file(tmp_path)]), str(tmp_path / "x.png"))
    assert out and (tmp_path / "x.png").read_bytes()[:4] == b"\x89PNG"


def test_main_writes_the_concurrency_chart_after_the_cost_chart(tmp_path, monkeypatch):
    titles = []
    monkeypatch.setattr(plots.plt, "close", lambda fig: titles.append(fig.axes[0].get_title()))
    assert plots.main([_ramp_file(tmp_path), "--out-dir", str(tmp_path / "o")]) == 0
    assert len(titles) == 4 and "Cost crossover" in titles[2] and "Concurrency" in titles[3]


def test_a_level_with_errors_or_a_null_p95_does_not_crash_and_is_kept_as_none(tmp_path):
    rows = plots.concurrency_series(plots._load([_ramp_file(tmp_path, errors=2, p95=None)]))
    assert rows[0]["levels"][1]["errors"] == 2 and rows[0]["levels"][1]["p95_tpot_ms"] is None
    assert plots.plot_concurrency(plots._load([_ramp_file(tmp_path, errors=2, p95=None)]),
                                  str(tmp_path / "e.png"))


def test_a_lower_bound_ramp_says_at_least_in_its_title(tmp_path, monkeypatch):
    figures = []
    monkeypatch.setattr(plots.plt, "close", lambda fig: figures.append(fig))
    plots.plot_concurrency(plots._load([_ramp_file(tmp_path, limited_by="levels")]),
                           str(tmp_path / "l.png"))
    plots.plot_concurrency(plots._load([_ramp_file(tmp_path, name="b.json", limited_by="budget")]),
                           str(tmp_path / "b.png"))
    assert "at least" in figures[0].axes[0].get_title()
    assert "at least" not in figures[1].axes[0].get_title()


def test_a_ceiling_reached_is_flagged_and_not_drawn_as_a_fraction(tmp_path):
    path = _file(tmp_path)
    data = json.loads(open(path).read())
    data["runs"][1].update(value=100.5, stdev=0.1)
    open(path, "w").write(json.dumps(data))
    (row,) = plots.tps_ceiling_series(plots._load([path]))
    assert row["position"] == "above" and row["measured"] == 100.5 and row["ceiling"] == 100.0


def test_a_multi_slot_run_is_marked_in_its_label(tmp_path):
    row = plots.tpot_series(plots._load([_ramp_file(tmp_path)]))[0]
    assert row["parallel_slots"] == 8 and "8 slots" in plots._bar_label(row)


def test_a_test_input_fixture_is_synthetic_and_titled_so(tmp_path, monkeypatch):
    path = _file(tmp_path)
    data = json.loads(open(path).read())
    data["env"]["chip"] = "TEST INPUT machine"
    open(path, "w").write(json.dumps(data))
    assert plots.tpot_series(plots._load([path]))[0]["synthetic"] is True
    figures = []
    monkeypatch.setattr(plots.plt, "close", lambda fig: figures.append(fig))
    plots.plot_tpot_by_quant(plots._load([path]), str(tmp_path / "t.png"))
    assert "SYNTHETIC" in figures[0].axes[0].get_title()


def test_a_hand_edited_file_with_wrong_typed_blocks_does_not_crash_the_series(tmp_path):
    data = {"schema_version": "1.5", "env": None, "runs": [None, {"metric": "tpot_ms",
            "value": "x"}, {"metric": "tokens_per_sec", "value": 5}],
            "derived": {"roofline": [], "concurrency": {"levels": [None, {"concurrency": "x"}]},
                        "cost_crossover": {"inputs": 3, "vs_api": [None]}},
            "observed": "x"}
    path = tmp_path / "w.json"
    path.write_text(json.dumps(data))
    loaded = plots._load([str(path)])
    assert plots.tpot_series(loaded) == [] and plots.tps_ceiling_series(loaded) == []
    assert plots.concurrency_series(loaded) == [] and plots.cost_series(loaded) is None


def test_slots_come_from_the_server_block_when_there_is_no_ramp(tmp_path):
    path = _file(tmp_path, runtime="llama.cpp")
    data = json.loads(open(path).read())
    data["observed"] = {"server": {"parallel_slots": 4}}
    open(path, "w").write(json.dumps(data))
    assert plots.tpot_series(plots._load([path]))[0]["parallel_slots"] == 4


def test_a_level_outside_the_budget_is_kept_as_such(tmp_path):
    path = _ramp_file(tmp_path)
    data = json.loads(open(path).read())
    data["derived"]["concurrency"]["levels"][1]["within_budget"] = False
    open(path, "w").write(json.dumps(data))
    levels = plots.concurrency_series(plots._load([path]))[0]["levels"]
    assert [lv["within_budget"] for lv in levels] == [True, False]


def test_spilled_and_unknown_bars_are_hatched_and_clean_ones_are_not(tmp_path, monkeypatch):
    figures = []
    monkeypatch.setattr(plots.plt, "close", lambda fig: figures.append(fig))
    paths = [_ramp_file(tmp_path, "a.json", spilled=True), _ramp_file(tmp_path, "b.json"),
             _file(tmp_path, name="c.json")]
    plots.plot_tpot_by_quant(plots._load(paths), str(tmp_path / "t.png"))
    hatches = [bar.get_hatch() or "" for bar in figures[0].axes[0].patches]
    assert hatches == ["//", "", ".."]
