"""A fake-runtime results.json against a golden file, and a snapshot of the schema's key sets.

Volatile fields are replaced by key, not by "any number", so macOS (real pressure and swap
readings) and ubuntu (``None`` pressure) normalise to the same thing. A schema change must touch
the golden, the key snapshot, the ``schema_version`` and ``results/SCHEMA.md`` together.

To regenerate the golden after an intentional change::

    python - <<'PY'
    from tests.regression.test_results_golden import write_golden
    write_golden()
    PY
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness import bench
from harness.report import Report

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "regression" / "golden" / "results_fake_e4b.json"
SCHEMA_MD = (ROOT / "results" / "SCHEMA.md").read_text(encoding="utf-8")
GIB = 2**30
RUNNER = {"machdep.cpu.brand_string": "Apple M6", "hw.memsize": str(32 * GIB)}.get
VOLATILE = "<volatile>"
STABLE_MEMORY_KEYS = {
    "rss_scope", "limit_source", "limit_gb", "memory_total_gb", "headroom_basis",
    "swap_tolerance_gb", "metal_peak_gb", "metal_recommended_working_set_gb",
}


def normalised(data: dict) -> dict:
    """The report with every machine- or time-dependent field replaced by a placeholder."""
    out = json.loads(json.dumps(data))
    out["written_at"] = VOLATILE
    out["env"]["python"] = out["env"]["os"] = VOLATILE
    for run in out["runs"]:
        if run["metric"] in ("cold_start_s", "peak_rss_gb"):
            run["value"] = VOLATILE
    mem = out["observed"]["memory"]
    for key in mem:
        if key not in STABLE_MEMORY_KEYS:
            mem[key] = VOLATILE
    out["observed"]["power"] = VOLATILE  # status is platform-dependent; its keys are snapshotted
    for key in out["observed"]["conditions"]:  # pmset, pgrep, swap, load: all machine-specific
        out["observed"]["conditions"][key] = VOLATILE
    return out


def fake_report(tmp_path: Path, monkeypatch, *extra: str) -> dict:
    monkeypatch.setattr("harness.power.shutil", SimpleNamespace(which=lambda name: None))
    out = tmp_path / "fake.json"
    rc = bench.main(
        ["--model", "m", "--variant", "E4B", "--runtime", "fake", "--bandwidth-gb-s", "170",
         "--iters", "3", "--max-tokens", "5", "--quant-detail", "fake-detail",
         "--out", str(out), *extra],
        RUNNER,
    )
    assert rc == 0
    return json.loads(out.read_text())


def write_golden() -> None:
    import tempfile

    from _pytest.monkeypatch import MonkeyPatch

    with tempfile.TemporaryDirectory() as tmp, MonkeyPatch.context() as mp:
        data = normalised(fake_report(Path(tmp), mp))
    GOLDEN.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def test_a_fake_run_matches_the_golden_file(tmp_path, monkeypatch):
    got = normalised(fake_report(tmp_path, monkeypatch))
    want = json.loads(GOLDEN.read_text())
    assert got == want


def test_golden_and_code_and_schema_md_agree_on_the_version():
    want = json.loads(GOLDEN.read_text())["schema_version"]
    assert want == Report.__dataclass_fields__["schema_version"].default
    assert f'"schema_version": "{want}"' in SCHEMA_MD


def test_the_golden_is_not_a_real_result():
    data = json.loads(GOLDEN.read_text())
    assert data["env"]["runtime"] == "fake" and data["env"]["runtime_version"] == "fake-1.0"
    assert "results" not in GOLDEN.relative_to(ROOT).parts[:1]  # never among the evidence files


# The key sets at every level of the schema. Adding or removing a field fails here, so the
# change has to be made deliberately together with the golden and SCHEMA.md.
TOP = {"schema_version", "written_at", "env", "runs", "derived", "observed", "protocol", "labels"}
ENV = {"chip", "runtime", "runtime_version", "unified_memory_gb", "memory_bandwidth_gb_s",
       "os", "python", "power_source"}
RUN = {"model", "repo_id", "quant", "quant_detail", "runtime", "context_len", "metric", "value",
       "stdev", "n_iters", "raw_timings", "iterations", "label"}
PROTOCOL = {"prompt_sha256", "max_tokens", "iters", "warmup_generations", "warmup_max_tokens",
            "tpot_drop_leading_tokens", "context_len", "generated_tokens"}
ROOFLINE = {"tokens_per_sec_ceiling", "ms_per_token_floor", "bytes_read_per_token",
            "memory_bandwidth_gb_s", "label", "basis"}
LABELS = {"published", "measure", "derived"}
POWER = {"status", "detail", "avg_watts", "samples", "interval_ms", "window_s",
         "expected_samples", "min_watts", "max_watts", "scope"}  # + "label" only when measured
CONDITIONS = {"ac_power", "low_power_mode", "pressure_level", "swap_used_gb", "load_average_1m",
              "other_llama_servers", "free_disk_gb"}


@pytest.fixture
def data(tmp_path, monkeypatch):
    return fake_report(tmp_path, monkeypatch)


def test_the_key_sets_match_the_snapshot(data):
    from harness.memory import MemoryReading

    assert set(data) == TOP
    assert set(data["env"]) == ENV
    assert all(set(r) == RUN for r in data["runs"])
    assert set(data["protocol"]) == PROTOCOL
    assert set(data["derived"]["roofline"]) == ROOFLINE
    assert set(data["labels"]) == LABELS
    assert set(data["observed"]) == {"label", "memory", "conditions", "power"}
    assert set(data["observed"]["power"]) == POWER
    assert set(data["observed"]["conditions"]) == CONDITIONS
    assert set(data["observed"]["memory"]) == set(MemoryReading.__dataclass_fields__)


def _documented(key: str) -> bool:
    """As a backticked name, or inside a documented `{a, b, c}` key list."""
    if f"`{key}`" in SCHEMA_MD:
        return True
    return any(re.search(rf"\b{re.escape(key)}\b", m) for m in re.findall(r"\{[^}]*\}", SCHEMA_MD))


def test_every_key_is_documented_in_the_schema(data):
    for key in (*TOP, *ENV, *RUN, *PROTOCOL, *ROOFLINE, "weight_memory_gb", "cost_crossover"):
        assert _documented(key), f"{key} is not documented in results/SCHEMA.md"


CONCURRENCY = {"budget_ms_per_token", "max_users_within_budget", "limited_by", "parallel_slots",
               "skipped_levels", "percentile_method", "p95_definition", "prompt", "levels", "label"}
LEVEL = {"concurrency", "completed", "errors", "short", "error_types", "p50_tpot_ms",
         "p95_tpot_ms", "request_p95_tpot_ms", "ttft_p50_ms", "ttft_p95_ms", "wall_s",
         "aggregate_tokens_per_sec", "within_budget"}


def test_the_concurrency_key_sets_match_the_snapshot_and_the_schema_section(
    tmp_path, monkeypatch
):
    data = fake_report(tmp_path, monkeypatch, "--concurrency", "--levels", "1,2")
    conc = data["derived"]["concurrency"]
    assert set(conc) == CONCURRENCY
    assert all(set(level) == LEVEL for level in conc["levels"])
    start = SCHEMA_MD.index("### `derived.concurrency`")
    section = SCHEMA_MD[start:SCHEMA_MD.index("## `observed.server`")]
    for key in CONCURRENCY | LEVEL:  # documented HERE, not just somewhere in the file
        assert f"`{key}`" in section, f"derived.concurrency: {key} is not documented"
