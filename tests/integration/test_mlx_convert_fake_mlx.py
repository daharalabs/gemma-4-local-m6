"""quantize.mlx_convert against a fake ``mlx_lm.convert`` (runs on CI, no MLX needed)."""

from __future__ import annotations

import sys
import types

import pytest

from quantize import mlx_convert

pytestmark = pytest.mark.integration


@pytest.fixture
def fake_convert(monkeypatch):
    calls: list[tuple[tuple, dict]] = []
    pkg = types.ModuleType("mlx_lm")
    mod = types.ModuleType("mlx_lm.convert")

    def convert(*args, **kwargs):
        calls.append((args, kwargs))

    mod.convert = convert
    pkg.convert = mod
    monkeypatch.setitem(sys.modules, "mlx_lm", pkg)
    monkeypatch.setitem(sys.modules, "mlx_lm.convert", mod)
    return calls


@pytest.mark.parametrize("bits", [4, 8])
def test_quantized_rung_arguments(fake_convert, tmp_path, bits):
    out = tmp_path / "build" / f"m-int{bits}"
    assert mlx_convert.convert("hf", str(out), bits=bits) == str(out)
    assert fake_convert == [
        (("hf",), {"mlx_path": str(out), "quantize": True, "q_bits": bits, "q_group_size": 64})
    ]
    assert out.parent.is_dir()  # the parent directory is created


def test_group_size_is_passed(fake_convert, tmp_path):
    mlx_convert.convert("hf", str(tmp_path / "o"), bits=4, group_size=32)
    assert fake_convert[0][1]["q_group_size"] == 32


def test_full_rung_keeps_the_source_dtype_bfloat16(fake_convert, tmp_path):
    mlx_convert.convert("hf", str(tmp_path / "o"), bits=None)
    assert fake_convert == [
        (("hf",), {"mlx_path": str(tmp_path / "o"), "quantize": False, "dtype": "bfloat16"})
    ]


def test_cli_int8(fake_convert, tmp_path, capsys):
    out = str(tmp_path / "o")
    assert mlx_convert.main(["--hf-path", "hf", "--bits", "8", "--out", out]) == 0
    assert fake_convert[0][1]["q_bits"] == 8
    assert "INT8" in capsys.readouterr().out


def test_cli_full(fake_convert, tmp_path, capsys):
    out = str(tmp_path / "o")
    assert mlx_convert.main(["--hf-path", "hf", "--full", "--out", out]) == 0
    assert fake_convert[0][1]["quantize"] is False
    assert "bf16" in capsys.readouterr().out


def test_cli_rejects_unsupported_bits(fake_convert, tmp_path, capsys):
    with pytest.raises(SystemExit):
        mlx_convert.main(["--hf-path", "hf", "--bits", "3", "--out", str(tmp_path / "o")])
    assert fake_convert == []


def test_cli_full_wins_over_bits(fake_convert, tmp_path):
    mlx_convert.main(["--hf-path", "hf", "--full", "--bits", "8", "--out", str(tmp_path / "o")])
    assert fake_convert[0][1]["quantize"] is False


@pytest.mark.hardware
def test_real_mlx_lm_accepts_the_keyword_arguments_we_pass():
    """Local only: the fakes accept any kwargs, so pin the names against the installed mlx-lm."""
    import importlib
    import inspect

    real = importlib.import_module("mlx_lm.convert").convert
    params = inspect.signature(real).parameters
    for name in ("mlx_path", "quantize", "q_bits", "q_group_size", "dtype"):
        assert name in params, name
