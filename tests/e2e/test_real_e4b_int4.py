"""A tiny real E4B INT4 run on this Mac (hardware, local only; CI never runs it)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness import bench
from harness.report import Env

pytestmark = [pytest.mark.hardware, pytest.mark.e2e]

MODEL = Path(__file__).resolve().parents[2] / "models" / "build" / "E4B-mlx-int4"


def test_a_tiny_real_run_validates_and_records_the_machine(tmp_path, monkeypatch):
    from harness import conditions

    # The suite patches the observation by default; this test wants the machine's real one.
    monkeypatch.setattr("harness.bench.observe_conditions", conditions.observe)
    pytest.importorskip("mlx_lm")
    if not (MODEL / "config.json").is_file():
        pytest.skip(f"no local rung at {MODEL}")
    out = tmp_path / "real.json"
    rc = bench.main(
        ["--model", str(MODEL), "--variant", "E4B", "--runtime", "mlx", "--quant", "four_bit",
         "--quant-detail", "int4", "--iters", "2", "--max-tokens", "16", "--out", str(out)]
    )
    assert rc == 0
    data = json.loads(out.read_text())
    Env(**data["env"]).validate(require_bandwidth=True)
    assert data["env"]["runtime"] == "mlx-lm" and data["env"]["chip"].startswith("Apple")
    assert data["observed"]["memory"]["metal_peak_gb"] is not None
    assert data["protocol"]["generated_tokens"] == [16, 16]
    cond = data["observed"]["conditions"]
    assert set(cond) == set(conditions.observe()) and cond["ac_power"] in (True, False, None)
