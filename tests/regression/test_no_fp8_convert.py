"""FP8 stays a documented NVIDIA-only note: there is no Apple Silicon path and no converter."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_fp8_is_a_note_not_a_converter():
    assert (ROOT / "quantize" / "fp8_note.md").is_file()
    assert not (ROOT / "quantize" / "fp8_convert.py").exists()
    assert "fp8_convert.py" in (ROOT / "quantize" / "fp8_note.md").read_text()
