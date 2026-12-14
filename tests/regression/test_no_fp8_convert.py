"""FP8 stays a documented NVIDIA-only note: there is no Apple Silicon path and no converter."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_fp8_is_a_note_not_a_converter():
    note = ROOT / "quantize" / "fp8_note.md"
    assert note.is_file()
    assert "fp8_convert.py" in note.read_text(encoding="utf-8")
    code = [p for p in ROOT.glob("quantize/**/*.py") if "fp8" in p.name.lower()]
    assert code == [], f"FP8 must stay a note, found converter code: {code}"
