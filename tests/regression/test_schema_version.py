"""results/SCHEMA.md documents the same schema version the code writes."""

from __future__ import annotations

import re
from pathlib import Path

from harness.report import Report

SCHEMA_MD = (Path(__file__).resolve().parents[2] / "results" / "SCHEMA.md").read_text()


def test_schema_md_example_matches_code_version():
    m = re.search(r'"schema_version":\s*"([^"]+)"', SCHEMA_MD)
    assert m
    assert m.group(1) == Report.__dataclass_fields__["schema_version"].default == "1.3"


def test_schema_md_has_a_changelog_for_every_bump():
    assert "1.0 → 1.1" in SCHEMA_MD
    assert "1.1 → 1.2" in SCHEMA_MD
    assert "1.2 → 1.3" in SCHEMA_MD


def test_the_reader_knows_every_version_the_changelog_names():
    from analysis.when_local_wins import KNOWN_SCHEMAS

    # Committed files are never edited, so the reader keeps every version it has been given.
    assert {"1.2", "1.3"} <= KNOWN_SCHEMAS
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
