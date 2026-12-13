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
    for key in ("schema_version", "written_at", "env", "runs", "derived", "labels"):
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


def test_schema_version_is_1_1(tmp_path):
    report = Report(env=_complete_env())
    report.add_run(_sample_run())
    out = tmp_path / "results.json"
    report.write(str(out))
    assert json.loads(out.read_text())["schema_version"] == "1.1"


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
