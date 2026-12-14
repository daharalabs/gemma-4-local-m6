"""Rung names and output paths must agree across the ladder, the registry and the shell script."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.references import BYTES_PER_PARAM
from quantize import RUNGS
from quantize.ladder import GGUF_TYPE, MLX_BITS, rung_path

ROOT = Path(__file__).resolve().parents[2]


def test_rungs_match_the_bytes_per_param_keys():
    from models import load_registry

    assert RUNGS == tuple(BYTES_PER_PARAM)
    assert RUNGS == tuple(load_registry()["bytes_per_param"])  # what the ladder really reads
    assert set(MLX_BITS) == set(GGUF_TYPE) == set(RUNGS)


@pytest.mark.parametrize(
    ("target", "rung", "name"),
    [
        ("mlx", "full", "E4B-mlx-bf16"),
        ("mlx", "eight_bit", "E4B-mlx-int8"),
        ("mlx", "four_bit", "E4B-mlx-int4"),
        ("gguf", "full", "E4B-F16.gguf"),
        ("gguf", "eight_bit", "E4B-Q8_0.gguf"),
        ("gguf", "four_bit", "E4B-Q4_K_M.gguf"),
    ],
)
def test_rung_path_names(target, rung, name):
    assert rung_path("E4B", target, rung, "build") == str(Path("build") / name)


def test_rung_path_rejects_unknown_input():
    with pytest.raises(ValueError, match="rung"):
        rung_path("E4B", "mlx", "two_bit", "build")
    with pytest.raises(ValueError, match="target"):
        rung_path("E4B", "onnx", "full", "build")


def test_run_full_ladder_script_uses_the_same_directory_names():
    script = (ROOT / "scripts" / "run_full_ladder.sh").read_text(encoding="utf-8")
    assert "fp16" not in script
    for target in ("mlx", "gguf"):
        for rung in RUNGS:
            name = Path(rung_path("${VARIANT}", target, rung, "")).name
            assert name in script, name


def test_the_script_fails_loudly_instead_of_skipping_a_missing_rung():
    script = (ROOT / "scripts" / "run_full_ladder.sh").read_text(encoding="utf-8")
    assert "skipping" not in script
