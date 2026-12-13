"""`.env.example` documents the environment names the repo reads, never any value."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME_ONLY = re.compile(r"^[A-Z][A-Z0-9_]*=$")


def test_env_example_has_names_only():
    path = ROOT / ".env.example"
    assert path.exists(), ".env.example is missing"
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    assignments = [ln for ln in lines if not ln.lstrip().startswith("#")]
    assert assignments, ".env.example lists no names"
    bad = [ln.split("=")[0] for ln in assignments if not NAME_ONLY.match(ln)]
    assert bad == [], f"these lines carry a value or are malformed: {bad}"
    assert "HF_TOKEN=" in assignments
