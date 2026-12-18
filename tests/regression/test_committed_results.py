"""Every committed results/m6-32gb/*.json is a real, complete, protocol-conforming measurement.

This is the gate for design §9 / issue #23: a real E4B INT4 file that validates, and a repeat
that lands within the first file's own stdev. If the repeat misses, this test blocks the merge
on purpose and the numbers go to Sourav; nothing is edited to make it pass.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from analysis.when_local_wins import KNOWN_SCHEMAS
from harness.compare import within_stdev
from harness.report import Env

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "results" / "m6-32gb"
FILES = sorted(DIR.glob("*.json"))
CANONICAL = DIR / "E4B-mlx-int4.json"
REPEAT = DIR / "E4B-mlx-int4-repeat.json"


def _all_numbers(node):
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from _all_numbers(v)
    elif isinstance(node, list):
        for v in node:
            yield from _all_numbers(v)


def test_the_first_real_int4_result_and_its_repeat_are_committed():
    assert CANONICAL.is_file() and REPEAT.is_file()


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_a_committed_file_is_a_real_valid_measurement(path):
    data = json.loads(path.read_text())
    # A committed file is never edited, so older versions stay valid (the S6 files are 1.2).
    assert data["schema_version"] in KNOWN_SCHEMAS
    env = Env(**data["env"])
    env.validate(require_bandwidth=True)
    assert env.runtime != "fake" and env.runtime_version not in ("", "unknown", "fake-1.0")
    assert all(r["label"] == "MEASURE" and r["runtime"] != "fake" for r in data["runs"])
    assert all(math.isfinite(n) for n in _all_numbers(data))
    assert data["observed"]["label"] == "MEASURE"
    assert "memory" in data["observed"] and "conditions" in data["observed"]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_a_committed_file_followed_the_protocol(path):
    data = json.loads(path.read_text())
    proto = data["protocol"]
    assert (proto["max_tokens"], proto["iters"], proto["warmup_generations"]) == (128, 5, 1)
    assert proto["context_len"] == 4096
    assert proto["generated_tokens"] == [128] * 5, "a run that stopped early is not the protocol"
    tpot = next(r for r in data["runs"] if r["metric"] == "tpot_ms")
    assert tpot["n_iters"] == 5 and len(tpot["iterations"]) == 5
    assert len(proto["prompt_sha256"]) == 64


@pytest.mark.parametrize("path", [p for p in FILES if "mlx" in p.name], ids=lambda p: p.name)
def test_an_mlx_file_has_a_metal_reading(path):
    mem = json.loads(path.read_text())["observed"]["memory"]
    assert mem["metal_peak_gb"] is not None and mem["rss_scope"] == "process-tree"


def test_the_repeat_lands_within_the_first_files_own_stdev():
    first, second = (json.loads(p.read_text()) for p in (CANONICAL, REPEAT))
    for metric in ("tpot_ms", "tokens_per_sec"):
        assert within_stdev(first, second, metric), metric


CONCURRENCY = DIR / "E4B-llamacpp-Q4_K_M-concurrency.json"


def test_the_real_llamacpp_concurrency_ramp_is_committed_and_complete():
    """#27: every level finished every request, the server really bypassed its prompt cache, and
    no power or cost figure appears that nobody measured or sourced."""
    data = json.loads(CONCURRENCY.read_text())
    conc = data["derived"]["concurrency"]
    assert conc["label"] == "MEASURE" and conc["parallel_slots"] == 8
    assert [lv["concurrency"] for lv in conc["levels"]] == [1, 2, 4, 8]
    for lv in conc["levels"]:
        assert lv["completed"] == lv["concurrency"] and lv["errors"] == 0 and lv["short"] == 0
    assert data["env"]["runtime"] == "llama.cpp"
    assert {r["quant_detail"] for r in data["runs"]} == {"Q4_K_M"}
    assert conc["limited_by"] == "levels"  # 8 users is a lower bound, not the machine's limit
    assert data["observed"]["memory"]["spilled"] is True  # results/s7-concurrency-run.txt says so
    assert data["protocol"]["generated_tokens"] == [128] * 5
    assert data["observed"]["server"]["cache_check"]["bypassed"] is True
    assert data["observed"]["power"]["status"] == "off"
    assert data["observed"]["power"]["avg_watts"] is None
    assert "watt" not in (data["env"]["power_source"] or "").lower()
    assert "cost_crossover" not in data["derived"]  # no measured or sourced wattage exists


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_the_verdict_runs_on_every_committed_result_and_leads_with_its_limits(path):
    """Structural only, so it still holds when S9 replaces the files: no crash; a spilled file
    leads with its caveat; a dollar figure appears only where the file has a crossover, and then
    the on-die power line is with it."""
    from analysis.when_local_wins import verdict

    data = json.loads(path.read_text())
    text = verdict(data)
    if data["observed"]["memory"].get("spilled") is not False:
        assert "Read first" in text.splitlines()
        assert text.index("Read first") < text.index("Latency")
    if "cost_crossover" in data["derived"]:
        assert "on-die CPU+GPU+ANE power" in text
    else:
        assert "$" not in text


def test_the_plots_run_on_every_committed_result(tmp_path):
    """Structural only, so it still holds when S9 replaces the files: every committed file is a
    schema the plots know, the glob plots, and a spilled file is not drawn as clean."""
    pytest.importorskip("matplotlib")
    from analysis import plots

    loaded = plots._load([str(p) for p in FILES])
    assert len(loaded) == len(FILES)
    assert plots.main([str(DIR / "*.json"), "--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "tpot_by_quant.png").is_file()
    by_file = {r["file"]: r for r in plots.tpot_series(loaded)}
    for path in FILES:
        spilled = json.loads(path.read_text())["observed"]["memory"].get("spilled")
        assert by_file[path.stem]["spilled"] is spilled
