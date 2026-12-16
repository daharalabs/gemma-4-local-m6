"""results/SCHEMA.md documents the same schema version the code writes."""

from __future__ import annotations

import re
from pathlib import Path

from harness.report import Report

SCHEMA_MD = (Path(__file__).resolve().parents[2] / "results" / "SCHEMA.md").read_text()


def test_schema_md_example_matches_code_version():
    m = re.search(r'"schema_version":\s*"([^"]+)"', SCHEMA_MD)
    assert m
    assert m.group(1) == Report.__dataclass_fields__["schema_version"].default == "1.5"


def test_schema_md_has_a_changelog_for_every_bump():
    assert "1.0 → 1.1" in SCHEMA_MD
    assert "1.1 → 1.2" in SCHEMA_MD
    assert "1.2 → 1.3" in SCHEMA_MD
    assert "1.3 → 1.4" in SCHEMA_MD
    assert "1.4 → 1.5" in SCHEMA_MD


def test_the_reader_knows_every_version_the_changelog_names():
    from analysis.when_local_wins import KNOWN_SCHEMAS

    # Committed files are never edited, so the reader keeps every version it has been given.
    assert {"1.2", "1.3", "1.4", "1.5"} <= KNOWN_SCHEMAS
    assert Report.__dataclass_fields__["schema_version"].default in KNOWN_SCHEMAS


def test_schema_documents_every_concurrency_and_server_field():
    import dataclasses

    from harness.concurrency import LevelResult

    start = SCHEMA_MD.index("### `derived.concurrency`")
    section = SCHEMA_MD[start:SCHEMA_MD.index("## `observed.server`")]
    for f in dataclasses.fields(LevelResult):  # in its own section: bare words match anywhere
        assert f"`{f.name}`" in section, f"derived.concurrency.levels[].{f.name} is undocumented"
    for key in ("limited_by", "skipped_levels", "parallel_slots", "percentile_method",
                "p95_definition", "parallel_slots_source", "cache_check", "bypassed",
                "second_cache_n", "observed.server"):
        assert f"`{key}`" in SCHEMA_MD, f"{key} is undocumented"


def test_schema_documents_every_observed_memory_field():
    import dataclasses

    from harness.memory import MemoryReading

    for f in dataclasses.fields(MemoryReading):
        assert f"`{f.name}`" in SCHEMA_MD, f"observed.memory.{f.name} is not documented"


def test_schema_documents_every_observed_power_field_in_its_own_section():
    start = SCHEMA_MD.index("## `observed.power`")
    section = SCHEMA_MD[start:SCHEMA_MD.index("## `protocol`")]
    for key in ("status", "detail", "avg_watts", "samples", "interval_ms", "window_s",
                "expected_samples", "min_watts", "max_watts", "scope", "label", "measured",
                "not-installed", "not-root", "sudo-unavailable", "no-samples",
                "too-few-samples", "off"):
        assert f"`{key}`" in section, f"observed.power: {key} is not documented"
    assert "not wall power" in section


def test_schema_documents_every_cost_crossover_field_in_its_own_section():
    start = SCHEMA_MD.index("### `derived.cost_crossover`")
    section = SCHEMA_MD[start:SCHEMA_MD.index("## `observed.server`")]
    for key in ("inputs", "provenance", "machine_cost", "electricity_rate", "currency",
                "units_per_usd", "units_per_usd_source", "machine_cost_source",
                "electricity_rate_source", "power_source", "machine_cost_usd",
                "electricity_rate_per_kwh", "tokens_per_sec", "power_watts", "notes", "api_note",
                "vs_api", "api_name", "api_output_usd_per_1m", "api_citation", "read_date",
                "local_usd_per_1m", "breakeven_output_tokens", "label",
                "local_usd_per_1m_output_tokens"):
        assert f"`{key}`" in section, f"derived.cost_crossover: {key} is not documented"
    assert "payback volume" in section and "mandatory" in section
    assert "not wall power" in section or "on-die" in section
