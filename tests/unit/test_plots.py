"""analysis.plots helpers and guards. Needs matplotlib (CI installs the `analysis` extra)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from analysis import plots  # noqa: E402

_REAL_CLOSE = plots.plt.close  # tests below replace plt.close to capture figures


@pytest.fixture(autouse=True)
def _close_all_figures():
    yield
    _REAL_CLOSE("all")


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
    data = json.loads(Path(path).read_text())
    data["derived"]["cost_crossover"]["power_source"] = "assumed via --power-watts (not measured)"
    Path(path).write_text(json.dumps(data))
    assert plots.main([path, "--out-dir", str(tmp_path / "o")]) == 0
    titles = [f.axes[0].get_title() for f in figures]
    assert not any("SYNTHETIC" in t for t in titles)
    assert "power: assumed via --power-watts (not measured)" in titles[2]
    assert "measured, lower is better" in figures[0].axes[0].get_ylabel()


def _ramp_file(tmp_path, name="ramp.json", limited_by="levels", spilled=False, errors=0,
               p95=30.0, slots=8, runtime="llama.cpp"):
    data = json.loads(Path(_file(tmp_path, name=name, runtime=runtime)).read_text())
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
    data = json.loads(Path(path).read_text())
    del data["derived"]["cost_crossover"]["inputs"]["machine_cost_usd"]
    Path(path).write_text(json.dumps(data))
    loaded = plots._load([path])
    assert plots.cost_series(loaded) is None
    assert plots.plot_cost_crossover(loaded, str(tmp_path / "c.png")) is None
    assert "machine_cost_usd missing" in capsys.readouterr().err


def test_the_cost_series_names_its_source_file_and_skips_a_broken_one_for_the_next(tmp_path):
    broken = json.loads(Path(_file(tmp_path, name="a.json")).read_text())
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
    data = json.loads(Path(path).read_text())
    data["runs"][1].update(value=100.5, stdev=0.1)
    Path(path).write_text(json.dumps(data))
    (row,) = plots.tps_ceiling_series(plots._load([path]))
    assert row["position"] == "above" and row["measured"] == 100.5 and row["ceiling"] == 100.0


def test_a_multi_slot_run_is_marked_in_its_label(tmp_path):
    row = plots.tpot_series(plots._load([_ramp_file(tmp_path)]))[0]
    assert row["parallel_slots"] == 8 and "8 slots" in plots._bar_label(row)


def test_a_test_input_fixture_is_synthetic_and_titled_so(tmp_path, monkeypatch):
    path = _file(tmp_path)
    data = json.loads(Path(path).read_text())
    data["env"]["chip"] = "TEST INPUT machine"
    Path(path).write_text(json.dumps(data))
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
    data = json.loads(Path(path).read_text())
    data["observed"] = {"server": {"parallel_slots": 4}}
    Path(path).write_text(json.dumps(data))
    assert plots.tpot_series(plots._load([path]))[0]["parallel_slots"] == 4


def test_a_level_outside_the_budget_is_kept_as_such(tmp_path):
    path = _ramp_file(tmp_path)
    data = json.loads(Path(path).read_text())
    data["derived"]["concurrency"]["levels"][1]["within_budget"] = False
    Path(path).write_text(json.dumps(data))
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


def _figures(monkeypatch):
    figures = []
    monkeypatch.setattr(plots.plt, "close", lambda fig: figures.append(fig))
    return figures


def _with_spill(path, spilled):
    data = json.loads(Path(path).read_text())
    data["observed"] = {"memory": {"spilled": spilled}} if spilled is not None else {}
    data["env"]["chip"] = "Apple M6"
    Path(path).write_text(json.dumps(data))
    return path


@pytest.mark.parametrize("spilled, marked", [(True, True), (None, True), (False, False)])
def test_the_cost_chart_marks_a_spilled_or_unknown_run_and_says_the_power_is_on_die(
    tmp_path, monkeypatch, spilled, marked
):
    figures = _figures(monkeypatch)
    path = _with_spill(_file(tmp_path), spilled)
    assert plots.plot_cost_crossover(plots._load([path]), str(tmp_path / "c.png"))
    title = figures[0].axes[0].get_title()
    assert ("not a headline" in title) is marked
    assert "on-die CPU+GPU+ANE, not wall power" in title


def test_the_concurrency_chart_marks_a_spilled_run_and_a_failed_level(tmp_path, monkeypatch):
    figures = _figures(monkeypatch)
    path = _ramp_file(tmp_path, spilled=True, errors=2, p95=None)
    plots.plot_concurrency(plots._load([path]), str(tmp_path / "c.png"))
    top = figures[0].axes[0]
    assert "not a headline" in top.get_title() and "hatched" not in top.get_title()
    assert any(t.get_text() == "failed or short" for t in top.texts)


def test_a_model_or_runtime_with_a_slash_keeps_its_file_tag_in_the_label(tmp_path):
    path = _file(tmp_path, name="x.json", runtime="a / b")
    data = json.loads(Path(path).read_text())
    data["runs"][0]["model"] = "E4B / it"
    Path(path).write_text(json.dumps(data))
    row = plots.tpot_series(plots._load([path]))[0]
    label = plots._bar_label(row)
    assert "E4B / it mlx-int4" in label and "a / b, x" in label


def test_two_different_files_with_one_stem_get_distinct_tags_and_one_file_is_read_once(tmp_path):
    for sub in ("b", "c"):
        (tmp_path / sub).mkdir()
        _file(tmp_path / sub, name="same.json")
    loaded = plots._load([str(tmp_path / "b" / "same.json"), str(tmp_path / "c" / "same.json")])
    assert [r["file"] for r in plots.tpot_series(loaded)] == ["same", "same#2"]
    twice = plots._load([str(tmp_path / "b" / "same.json"), str(tmp_path / "b" / "*.json")])
    assert len(twice) == 1


def test_negative_values_in_a_hand_edited_file_are_not_drawn_and_do_not_crash(tmp_path):
    path = _ramp_file(tmp_path)
    data = json.loads(Path(path).read_text())
    data["runs"][0]["stdev"] = -1.0
    data["runs"][1]["stdev"] = -1.0
    data["derived"]["roofline"]["tokens_per_sec_ceiling"] = -5.0
    data["derived"]["concurrency"]["parallel_slots"] = -2
    data["derived"]["cost_crossover"]["inputs"]["machine_cost_usd"] = -1.0
    Path(path).write_text(json.dumps(data))
    loaded = plots._load([path])
    assert plots.tpot_series(loaded)[0]["stdev"] is None
    assert plots.tps_ceiling_series(loaded) == [] and plots.cost_series(loaded) is None
    assert plots.tpot_series(loaded)[0]["parallel_slots"] is None
    assert plots.main([path, "--out-dir", str(tmp_path / "o")]) == 0


def test_one_slot_is_not_marked_as_a_multi_slot_run(tmp_path):
    row = plots.tpot_series(plots._load([_ramp_file(tmp_path, slots=1)]))[0]
    assert "slots" not in plots._bar_label(row)


def test_the_ceiling_series_uses_the_shared_predicate(tmp_path):
    from analysis.when_local_wins import reaches_ceiling

    path = _file(tmp_path)
    data = json.loads(Path(path).read_text())
    data["runs"][1].update(value=99.9, stdev=0.5)
    Path(path).write_text(json.dumps(data))
    (row,) = plots.tps_ceiling_series(plots._load([path]))
    assert row["reaches_ceiling"] is reaches_ceiling(99.9, 0.5, 100.0) is True
    assert row["position"] == "within"


def test_two_ramp_files_with_different_budgets_each_get_their_own_budget_line(
    tmp_path, monkeypatch
):
    figures = _figures(monkeypatch)
    one = _ramp_file(tmp_path, name="one.json")
    two = json.loads(Path(_ramp_file(tmp_path, name="two.json")).read_text())
    two["derived"]["concurrency"]["budget_ms_per_token"] = 80.0
    Path(tmp_path / "two.json").write_text(json.dumps(two))
    plots.plot_concurrency(plots._load([one, str(tmp_path / "two.json")]), str(tmp_path / "c.png"))
    labels = [t.get_text() for t in figures[0].axes[1].get_legend().get_texts()]
    assert "budget 50 ms" in labels and "budget 80 ms" in labels


def test_the_plot_functions_survive_a_hand_edited_file_too(tmp_path):
    data = {"schema_version": "1.5", "env": None, "runs": [None, {"metric": "tpot_ms",
            "value": "x"}], "derived": {"roofline": [], "concurrency": {"levels": [None]},
            "cost_crossover": {"inputs": 3, "vs_api": [None]}}, "observed": "x"}
    path = tmp_path / "w.json"
    path.write_text(json.dumps(data))
    loaded = plots._load([str(path)])
    for fn in (plots.plot_tpot_by_quant, plots.plot_tps_vs_ceiling, plots.plot_cost_crossover,
               plots.plot_concurrency):
        assert fn(loaded, str(tmp_path / "x.png")) is None


FIXTURES = Path(__file__).resolve().parents[1] / "regression" / "golden" / "inputs"


def test_a_failed_level_with_no_data_is_still_on_the_axis_and_marked(tmp_path, monkeypatch):
    figures = _figures(monkeypatch)
    plots.plot_concurrency(
        plots._load([str(FIXTURES / "unknown_failed_ramp.json")]), str(tmp_path / "f.png")
    )
    top, bottom = figures[0].axes
    assert top.get_xlim()[0] <= 4 <= top.get_xlim()[1]  # the 4-user level has no data point
    assert 4 in [int(t) for t in bottom.get_xticks()]
    assert any(t.get_text() == "failed or short" for t in top.texts)
    assert [int(t) for t in bottom.get_xticks()] == [1, 2, 4]
    for axis in (top, bottom):  # a band at the failed level, in both panels
        assert any(list(line.get_xdata()) == [4, 4] for line in axis.lines)


def test_the_cost_chart_prints_the_api_read_dates_and_notes_and_says_what_is_user_supplied(
    tmp_path, monkeypatch
):
    figures = _figures(monkeypatch)
    plots.plot_cost_crossover(
        plots._load([str(FIXTURES / "synthetic_cost_assumed.json")]), str(tmp_path / "c.png")
    )
    text = " ".join(t.get_text() for t in figures[0].texts)
    assert "API prices read 2026-12-14" in text and "user-supplied" in text
    assert "unconfirmed" in text  # the Flash-Lite retirement note travels with its price
    assert all(len(line) <= 90 for line in figures[0].axes[0].get_title().splitlines())


def test_the_cost_series_carries_each_rows_read_date_and_note():
    rows = plots.cost_series(plots._load([str(FIXTURES / "synthetic_cost_assumed.json")]))["vs_api"]
    assert all(r["read_date"] == "2026-12-14" for r in rows)
    assert any(r["api_note"] for r in rows) and any(not r["api_note"] for r in rows)


def test_a_dollar_sign_in_a_file_stem_prints_as_written(tmp_path):
    row = plots.tpot_series(plots._load([_file(tmp_path, name="a$b$c.json")]))[0]
    assert plots._bar_label(row).count("\\$") == 2


def test_nonpositive_values_and_fractional_or_duplicate_levels_are_not_drawn(tmp_path):
    path = _ramp_file(tmp_path)
    data = json.loads(Path(path).read_text())
    data["runs"][0]["value"] = -5.0
    ramp = data["derived"]["concurrency"]
    ramp["budget_ms_per_token"] = -3.0
    ramp["levels"] += [
        {"concurrency": 2.5, "completed": 2, "errors": 0, "short": 0, "p95_tpot_ms": 1.0,
         "aggregate_tokens_per_sec": 1.0},
        {"concurrency": 1, "completed": 1, "errors": 0, "short": 0, "p95_tpot_ms": 99.0,
         "aggregate_tokens_per_sec": 99.0},
    ]
    ramp["levels"][0]["errors"] = -2
    Path(path).write_text(json.dumps(data))
    loaded = plots._load([path])
    assert plots.tpot_series(loaded) == []
    (row,) = plots.concurrency_series(loaded)
    assert row["budget_ms"] is None
    assert [lv["users"] for lv in row["levels"]] == [1, 4]  # ascending, one per count
    assert row["levels"][0]["p95_tpot_ms"] == 25.0 and row["levels"][0]["errors"] == 0


def test_a_ramp_with_no_p95_and_no_budget_makes_no_empty_legend_warning(tmp_path, recwarn):
    path = _ramp_file(tmp_path, p95=None)
    data = json.loads(Path(path).read_text())
    for lv in data["derived"]["concurrency"]["levels"]:
        lv["p95_tpot_ms"] = None
    del data["derived"]["concurrency"]["budget_ms_per_token"]
    Path(path).write_text(json.dumps(data))
    assert plots.plot_concurrency(plots._load([path]), str(tmp_path / "n.png"))
    assert not [w for w in recwarn if "No artists" in str(w.message)]


def test_the_bar_annotations_say_above_or_at_the_ceiling(tmp_path, monkeypatch):
    figures = _figures(monkeypatch)
    above = _file(tmp_path, name="a.json")
    data = json.loads(Path(above).read_text())
    data["runs"][1].update(value=120.0, stdev=0.5)
    Path(above).write_text(json.dumps(data))
    within = _file(tmp_path, name="w.json")
    data["runs"][1].update(value=99.9, stdev=0.5)
    Path(within).write_text(json.dumps(data))
    plots.plot_tps_vs_ceiling(plots._load([above, within]), str(tmp_path / "t.png"))
    texts = [t.get_text() for t in figures[0].axes[0].texts]
    assert any("above the ceiling" in t and "inputs do not describe" in t for t in texts)
    assert any("at the ceiling" in t and "within its stdev" in t for t in texts)
