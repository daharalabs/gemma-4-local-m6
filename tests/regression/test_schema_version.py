"""results/SCHEMA.md documents the same schema version the code writes."""

from __future__ import annotations

import re
from pathlib import Path

from harness.report import Report

SCHEMA_MD = (Path(__file__).resolve().parents[2] / "results" / "SCHEMA.md").read_text()


def test_schema_md_example_matches_code_version():
    m = re.search(r'"schema_version":\s*"([^"]+)"', SCHEMA_MD)
    assert m
    assert m.group(1) == Report.__dataclass_fields__["schema_version"].default == "1.2"


def test_schema_md_has_a_changelog_for_1_1_and_1_2():
    assert "1.0 → 1.1" in SCHEMA_MD
    assert "1.1 → 1.2" in SCHEMA_MD


def test_schema_documents_every_observed_memory_field():
    import dataclasses

    from harness.memory import MemoryReading

    for f in dataclasses.fields(MemoryReading):
        assert f"`{f.name}`" in SCHEMA_MD, f"observed.memory.{f.name} is not documented"
