"""Every results.json must carry the full reproducibility envelope, and report.py must
refuse to write one that does not. This is the gate that keeps an un-reproducible
number from shipping (FACTS §9)."""

from __future__ import annotations

import json

import pytest

from harness.report import Env, IncompleteEnvelopeError, Report, Run, capture_env


def _complete_env() -> Env:
    return Env(
        chip="Apple M6",
        runtime="mlx-lm",
        runtime_version="0.18.2",
        unified_memory_gb=32,
        memory_bandwidth_gb_s=170,
        os="macOS 15.5",
        python="3.11.9",
    )


def _sample_run() -> Run:
    return Run(
        model="E4B", repo_id="google/gemma-4-E4B-it", quant="four_bit",
        quant_detail="mlx-int4", runtime="mlx-lm", context_len=4096,
        metric="tpot_ms", value=24.1, stdev=0.4, n_iters=5,
    )


def test_complete_report_writes(tmp_path):
    report = Report(env=_complete_env())
    report.add_run(_sample_run())
    report.derived["roofline"] = {
        "tokens_per_sec_ceiling": 45.5,
        "label": "DERIVED (ceiling, not observed)",
    }
    out = tmp_path / "results.json"
    report.write(str(out))

    data = json.loads(out.read_text())
    for key in (
        "schema_version", "written_at", "env", "runs", "derived", "observed", "protocol", "labels"
    ):
        assert key in data
    assert data["runs"][0]["label"] == "MEASURE"
    assert "derived" in data and data["derived"]["roofline"]["label"].startswith("DERIVED")


def test_missing_chip_is_refused(tmp_path):
    env = _complete_env()
    env.chip = ""
    report = Report(env=env)
    report.add_run(_sample_run())
    with pytest.raises(IncompleteEnvelopeError):
        report.write(str(tmp_path / "results.json"))


def test_unknown_runtime_version_is_refused(tmp_path):
    env = _complete_env()
    env.runtime_version = "unknown"
    report = Report(env=env)
    report.add_run(_sample_run())
    with pytest.raises(IncompleteEnvelopeError):
        report.write(str(tmp_path / "results.json"))


def test_every_run_is_labelled_measure():
    report = Report(env=_complete_env())
    report.add_run(_sample_run())
    for run in report.to_dict()["runs"]:
        assert run["label"] == "MEASURE"


def test_labels_block_names_the_three_kinds():
    report = Report(env=_complete_env())
    labels = report.to_dict()["labels"]
    assert set(labels) == {"published", "measure", "derived"}


def test_the_written_schema_version_is_the_code_default(tmp_path):
    report = Report(env=_complete_env())
    report.add_run(_sample_run())
    out = tmp_path / "results.json"
    report.write(str(out))
    default = Report.__dataclass_fields__["schema_version"].default
    assert json.loads(out.read_text())["schema_version"] == default


def test_roofline_requires_bandwidth():
    env = _complete_env()
    env.memory_bandwidth_gb_s = None
    env.validate()  # the plain envelope gate does not need it
    with pytest.raises(IncompleteEnvelopeError, match="bandwidth"):
        env.validate(require_bandwidth=True)


def _canned(key: str) -> str | None:
    return {"machdep.cpu.brand_string": "Apple M6", "hw.memsize": str(32 * 2**30)}.get(key)


def test_capture_env_detects_m6_bandwidth():
    env = capture_env("mlx-lm", "0.1", runner=_canned)
    assert (env.chip, env.unified_memory_gb, env.memory_bandwidth_gb_s) == ("Apple M6", 32, 170)


def test_capture_env_override_wins():
    with pytest.warns(UserWarning):
        env = capture_env("mlx-lm", "0.1", bandwidth_override=99, runner=_canned)
    assert env.memory_bandwidth_gb_s == 99


def test_override_that_differs_from_published_warns():
    with pytest.warns(UserWarning, match="overrides the published 170"):
        capture_env("mlx-lm", "0.1", bandwidth_override=99, runner=_canned)


def test_a_non_finite_value_is_refused_and_leaves_no_file(tmp_path):
    report = Report(env=_complete_env())
    bad = _sample_run()
    bad.value = float("nan")
    report.add_run(bad)
    out = tmp_path / "results.json"
    with pytest.raises(ValueError, match="NaN or infinite"):
        report.write(str(out))
    assert list(tmp_path.iterdir()) == []  # no file and no stray temp file


def test_infinity_in_derived_is_refused_too(tmp_path):
    report = Report(env=_complete_env())
    report.add_run(_sample_run())
    report.derived["x"] = float("inf")
    with pytest.raises(ValueError, match="NaN or infinite"):
        report.write(str(tmp_path / "results.json"))


def test_a_written_file_replaces_atomically_and_has_the_new_blocks(tmp_path):
    out = tmp_path / "results.json"
    out.write_text("old")
    report = Report(env=_complete_env())
    report.add_run(_sample_run())
    report.observed = {"label": "MEASURE", "memory": {"spilled": False}}
    report.protocol = {"max_tokens": 128}
    report.write(str(out))
    data = json.loads(out.read_text())
    assert data["observed"]["memory"]["spilled"] is False and data["protocol"]["max_tokens"] == 128
    assert list(tmp_path.iterdir()) == [out]  # the temp file is gone after a successful write


def test_a_failed_replace_cleans_up_the_temp_file(tmp_path, monkeypatch):
    import os

    report = Report(env=_complete_env())
    report.add_run(_sample_run())

    def boom(src, dst):
        raise OSError("disk went away")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk went away"):
        report.write(str(tmp_path / "results.json"))
    assert list(tmp_path.iterdir()) == []  # no results.json and no stray temp file


def test_a_rewrite_keeps_the_existing_file_mode(tmp_path):
    import os
    import stat

    out = tmp_path / "results.json"
    out.write_text("old")
    os.chmod(out, 0o644)
    report = Report(env=_complete_env())
    report.add_run(_sample_run())
    report.write(str(out))
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o644  # not mkstemp's 0600


def test_a_new_file_gets_the_mode_a_plain_open_would(tmp_path):
    import os
    import stat

    umask = os.umask(0)
    os.umask(umask)
    out = tmp_path / "fresh.json"
    report = Report(env=_complete_env())
    report.add_run(_sample_run())
    report.write(str(out))
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o666 & ~umask


def test_the_terminal_table_warns_about_a_sampler_error_and_shows_null_rss_as_a_dash():
    report = Report(env=_complete_env())
    report.add_run(_sample_run())
    report.observed = {"memory": {"peak_rss_gb": None, "rss_scope": "unreadable",
                                  "swap_increase_gb": 0.0, "spilled": False,
                                  "sampler_error": "RuntimeError: probe broke"}}
    text = report.human_table()
    assert "peak RSS - (unreadable)" in text and "None" not in text.split("observed memory")[1]
    assert "WARNING: memory sampling stopped early (RuntimeError: probe broke)" in text


def test_only_non_finite_values_are_labelled_as_such(tmp_path):
    from harness.report import NonFiniteError

    report = Report(env=_complete_env())
    report.add_run(_sample_run())
    loop: dict = {}
    loop["self"] = loop
    report.derived["loop"] = loop
    with pytest.raises(ValueError, match="Circular") as err:
        report.write(str(tmp_path / "r.json"))
    assert not isinstance(err.value, NonFiniteError)  # not mislabelled as NaN/inf
    bad = Report(env=_complete_env())
    bad.add_run(_sample_run())
    bad.derived["x"] = float("nan")
    with pytest.raises(NonFiniteError):
        bad.write(str(tmp_path / "r.json"))
