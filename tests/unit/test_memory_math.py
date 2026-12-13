"""The weight-memory arithmetic must match FACTS §6, and the KV formula must be the
one FACTS §6 states. These are the numbers a reader checks first, so they are pinned."""

from __future__ import annotations

import pytest

from harness.roofline import kv_cache_bytes, weight_memory_gb

# FACTS §6 table: variant -> (params_B, full_GB, eight_GB, four_GB), approximate.
FACTS_MEMORY = {
    "E4B": (8.0, 16.0, 8.0, 4.0),
    "12B": (11.95, 23.9, 11.95, 5.975),
    "26B-A4B": (25.2, 50.4, 25.2, 12.6),
    "31B": (30.7, 61.4, 30.7, 15.35),
}


@pytest.mark.parametrize("name", list(FACTS_MEMORY))
def test_weight_memory_matches_facts(name):
    params, full_gb, eight_gb, four_gb = FACTS_MEMORY[name]
    assert weight_memory_gb(params, "full") == pytest.approx(full_gb, abs=0.05)
    assert weight_memory_gb(params, "eight_bit") == pytest.approx(eight_gb, abs=0.05)
    assert weight_memory_gb(params, "four_bit") == pytest.approx(four_gb, abs=0.05)


def test_rungs_halve_each_step():
    # full is 2 bytes, 8-bit is 1, 4-bit is 0.5: each rung halves the weight memory.
    full = weight_memory_gb(11.95, "full")
    eight = weight_memory_gb(11.95, "eight_bit")
    four = weight_memory_gb(11.95, "four_bit")
    assert full == pytest.approx(2 * eight)
    assert eight == pytest.approx(2 * four)


def test_unknown_rung_raises():
    with pytest.raises(ValueError):
        weight_memory_gb(8.0, "three_bit")


def test_kv_cache_formula():
    # FACTS §6: kv = 2 x n_layers x n_kv_heads x head_dim x seq_len x bytes x batch.
    # A concrete check with round numbers: 2*30*8*256*1024*2*1 bytes.
    got = kv_cache_bytes(
        n_layers=30, n_kv_heads=8, head_dim=256, seq_len=1024, bytes_per_elem=2, batch=1
    )
    assert got == 2 * 30 * 8 * 256 * 1024 * 2 * 1


def test_kv_cache_scales_linearly_with_context():
    a = kv_cache_bytes(30, 8, 256, seq_len=1024)
    b = kv_cache_bytes(30, 8, 256, seq_len=2048)
    assert b == pytest.approx(2 * a)
