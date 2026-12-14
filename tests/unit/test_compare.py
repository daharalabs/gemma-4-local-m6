"""harness.compare: does a repeat run land within the first file's own stdev?"""

from __future__ import annotations

import json

import pytest

from harness.compare import compare, main, within_stdev


def _file(value, stdev, metric="tpot_ms", **over):
    run = {"metric": metric, "value": value, "stdev": stdev, "model": "E4B", "quant": "four_bit",
           "quant_detail": "int4", "runtime": "mlx-lm", "context_len": 4096, "n_iters": 5}
    run.update(over)
    return {"env": {"runtime_version": "1"}, "runs": [run]}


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
    no_stdev = _file(1.0, 1.0)
    del no_stdev["runs"][0]["stdev"]
    with pytest.raises(ValueError, match="stdev"):
        within_stdev(no_stdev, _file(1.0, 1.0), "tpot_ms")


def test_compare_reports_each_metric():
    a = {**_file(20.0, 1.0), "runs": [*_file(20.0, 1.0)["runs"],
                                      *_file(50.0, 2.0, "tokens_per_sec")["runs"]]}
    b = {**_file(20.5, 1.0), "runs": [*_file(20.5, 1.0)["runs"],
                                      *_file(55.0, 2.0, "tokens_per_sec")["runs"]]}
    rows = compare(a, b, ["tpot_ms", "tokens_per_sec"])
    assert [(r["metric"], r["within"]) for r in rows] == [("tpot_ms", True),
                                                          ("tokens_per_sec", False)]
    assert rows[1]["difference"] == 5.0 and rows[1]["first_stdev"] == 2.0


def test_the_cli_prints_a_verdict_and_returns_nonzero_when_outside(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for p, v in ((a, 20.0), (b, 30.0)):
        p.write_text(json.dumps({**_file(v, 1.0), "runs": [
            *_file(v, 1.0)["runs"], *_file(v, 1.0, "tokens_per_sec")["runs"]]}))
    assert main([str(a), str(b)]) == 1
    assert "OUTSIDE" in capsys.readouterr().out
    assert main([str(a), str(a)]) == 0


@pytest.mark.parametrize("key,other", [("quant_detail", "int8"), ("model", "12B"),
                                       ("runtime", "llama.cpp"), ("n_iters", 3),
                                       ("context_len", 8192), ("quant", "eight_bit")])
def test_files_that_measured_something_different_are_not_comparable(key, other):
    with pytest.raises(ValueError, match=f"not comparable: {key}"):
        within_stdev(_file(20.0, 1.0), _file(20.0, 1.0, **{key: other}), "tpot_ms")


def test_a_different_runtime_version_is_not_comparable():
    a, b = _file(20.0, 1.0), _file(20.0, 1.0)
    b["env"]["runtime_version"] = "2"
    with pytest.raises(ValueError, match="runtime_version"):
        within_stdev(a, b, "tpot_ms")


def test_the_cli_reports_incomparable_or_incomplete_files_without_a_traceback(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(_file(20.0, 1.0)))
    b.write_text(json.dumps(_file(20.0, 1.0, quant_detail="int8")))
    assert main([str(a), str(b), "--metrics", "tpot_ms"]) == 2
    assert "not comparable" in capsys.readouterr().out
    b.write_text(json.dumps({"env": {}, "runs": []}))
    assert main([str(a), str(b), "--metrics", "tpot_ms"]) == 2
