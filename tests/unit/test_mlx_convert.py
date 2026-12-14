"""quantize.mlx_convert argument handling (no MLX needed)."""

from __future__ import annotations

import sys

import pytest

from quantize import mlx_convert


def test_unsupported_bits_raise_before_mlx_is_imported(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_lm", None)  # an import attempt would raise ImportError
    monkeypatch.setitem(sys.modules, "mlx_lm.convert", None)
    with pytest.raises(ValueError, match="INT4"):
        mlx_convert.convert("h", "o", bits=3)


def test_help_text_has_no_stale_flag_reference(capsys):
    with pytest.raises(SystemExit):
        mlx_convert.main(["--help"])
    text = capsys.readouterr().out
    assert "--quantize-off" not in text
    assert "fp16" not in text
