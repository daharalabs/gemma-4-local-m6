"""One real MLX run on the local E4B weights. Local only; CI never runs hardware tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.runtimes.mlx_runtime import MLXRuntime

pytestmark = [pytest.mark.hardware, pytest.mark.integration]

WEIGHTS = Path(__file__).resolve().parents[2] / "models" / "weights" / "E4B"


def test_real_load_and_generate_on_e4b():
    pytest.importorskip("mlx_lm")
    if not (WEIGHTS / "config.json").is_file():
        pytest.skip(f"no local weights at {WEIGHTS}")
    rt = MLXRuntime()
    try:
        rt.load(str(WEIGHTS))
        res = rt.generate("Say hi.", max_tokens=8)
    finally:
        rt.close()
    assert res.generated_tokens > 0
    assert res.text.strip()
    assert len(res.per_token_ms) == res.generated_tokens
