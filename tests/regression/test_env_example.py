"""`.env.example` documents every environment name the code reads, and never a value.

Optional names that have a code default are listed commented out (`# NAME=`): an empty
`NAME=` in a real `.env` would be set-but-empty and override the default."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIRS = ("harness", "models", "quantize", "analysis")

ASSIGNMENT = re.compile(r"^[A-Z][A-Z0-9_]*=$")
OPTIONAL = re.compile(r"^# ([A-Z][A-Z0-9_]*)=$")
VALUE_IN_COMMENT = re.compile(r"^#\s*[A-Z][A-Z0-9_]*=\S")
ENV_READ = re.compile(
    r"""os\.(?:environ\.get|getenv)\(\s*["']([A-Z][A-Z0-9_]*)["']"""
    r"""|os\.environ\[\s*["']([A-Z][A-Z0-9_]*)["']\s*\]"""
)


def _lines() -> list[str]:
    path = ROOT / ".env.example"
    assert path.exists(), ".env.example is missing"
    return path.read_text(encoding="utf-8").splitlines()


def _documented() -> tuple[list[str], list[str]]:
    """(required names, optional names), asserting the file carries no values."""
    required, optional, bad = [], [], []
    for number, line in enumerate(_lines(), 1):
        if not line.strip():
            continue
        if line.startswith("#"):
            if VALUE_IN_COMMENT.match(line):
                bad.append(number)
            elif m := OPTIONAL.match(line):
                optional.append(m.group(1))
        elif ASSIGNMENT.match(line):
            required.append(line[:-1])
        else:
            bad.append(number)
    # Line numbers only: a rejected line may be a pasted secret and must not reach CI logs.
    assert bad == [], f".env.example has lines with a value or malformed (line numbers): {bad}"
    return required, optional


def _names_read_by_source() -> set[str]:
    names: set[str] = set()
    for directory in SOURCE_DIRS:
        for path in (ROOT / directory).rglob("*.py"):
            for m in ENV_READ.finditer(path.read_text(encoding="utf-8")):
                names.add(m.group(1) or m.group(2))
    return names


def test_env_example_has_names_only():
    required, optional = _documented()
    assert "HF_TOKEN" in required
    everything = required + optional
    assert len(everything) == len(set(everything)), "duplicate names in .env.example"


def test_env_example_covers_every_name_the_code_reads():
    required, optional = _documented()
    missing = _names_read_by_source() - set(required) - set(optional)
    assert missing == set(), f"add these to .env.example: {sorted(missing)}"
