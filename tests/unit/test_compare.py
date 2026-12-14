"""harness.compare: does a repeat run land within the first file's own stdev?"""

from __future__ import annotations

import json

import pytest

from harness.compare import compare, main, within_stdev


def _file(value, stdev, metric="tpot_ms"):
    return {"runs": [{"metric": metric, "value": value, "stdev": stdev}]}


def test_within_the_first_files_stdev():
    assert within_stdev(_file(20.0, 1.0), _file(20.9, 0.1), "tpot_ms") is True
    assert within_stdev(_file(20.0, 1.0), _file(21.0, 0.1), "tpot_ms") is True  # boundary
    assert within_stdev(_file(20.0, 1.0), _file(21.1, 0.1), "tpot_ms") is False


def test_the_first_files_stdev_is_the_yardstick_not_the_seconds():
    assert within_stdev(_file(20.0, 0.1), _file(20.5, 5.0), "tpot_ms") is False


def test_a_zero_stdev_requires_equality():
    assert within_stdev(_file(20.0, 0.0), _file(20.0, 0.0), "tpot_ms") is True
    assert within_stdev(_file(20.0, 0.0), _file(20.001, 0.0), "tpot_ms") is False


def test_a_missing_metric_or_stdev_raises_rather_than_guessing():
    with pytest.raises(KeyError):
        within_stdev(_file(1, 1), {"runs": []}, "tpot_ms")
    with pytest.raises(ValueError, match="stdev"):
        within_stdev({"runs": [{"metric": "tpot_ms", "value": 1.0}]}, _file(1, 1), "tpot_ms")


def test_compare_reports_each_metric():
    a = {"runs": [*_file(20.0, 1.0)["runs"], *_file(50.0, 2.0, "tokens_per_sec")["runs"]]}
    b = {"runs": [*_file(20.5, 1.0)["runs"], *_file(55.0, 2.0, "tokens_per_sec")["runs"]]}
    rows = compare(a, b, ["tpot_ms", "tokens_per_sec"])
    assert [(r["metric"], r["within"]) for r in rows] == [("tpot_ms", True),
                                                          ("tokens_per_sec", False)]
    assert rows[1]["difference"] == 5.0 and rows[1]["first_stdev"] == 2.0


def test_the_cli_prints_a_verdict_and_returns_nonzero_when_outside(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for p, v in ((a, 20.0), (b, 30.0)):
        p.write_text(json.dumps({"runs": [*_file(v, 1.0)["runs"],
                                          *_file(v, 1.0, "tokens_per_sec")["runs"]]}))
    assert main([str(a), str(b)]) == 1
    assert "OUTSIDE" in capsys.readouterr().out
    assert main([str(a), str(a)]) == 0
