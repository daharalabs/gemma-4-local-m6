"""The derived ceilings and the crossover math. These are pure arithmetic on published
numbers, so they are testable here without any hardware, and worth pinning because the
whole honesty story rests on them being right."""

from __future__ import annotations

import pytest

from harness.cost import breakeven_output_tokens, compute_crossover, energy_per_token_wh
from harness.references import API_PRICES
from harness.roofline import roofline


def test_roofline_worked_example_from_facts_8():
    # FACTS §8 [DERIVED]: Gemma 4 12B at 4-bit ~ 6.0 GB; on the M6 at 170 GB/s the ceiling is
    # 170 / 5.975 = ~28.5 tokens/sec and the ms/token floor is ~35 ms.
    rl = roofline(params_billions=11.95, rung="four_bit", memory_bandwidth_gb_s=170)
    assert rl.tokens_per_sec_ceiling == pytest.approx(170 / 5.975, rel=0.01)
    assert rl.ms_per_token_floor == pytest.approx(35.1, abs=0.5)
    assert "ceiling" in rl.label.lower()


def test_kv_lowers_the_ceiling():
    weights_only = roofline(11.95, "four_bit", 170).tokens_per_sec_ceiling
    with_kv = roofline(11.95, "four_bit", 170, kv_bytes_per_token=1_000_000).tokens_per_sec_ceiling
    assert with_kv < weights_only


def test_energy_per_token_units():
    # 25 W at 40 tok/s: energy per token in Wh = 25 / (3600 * 40).
    wh = energy_per_token_wh(power_watts=25, tokens_per_sec=40)
    assert wh == pytest.approx(25 / (3600 * 40))


def test_breakeven_none_when_api_cheaper_than_local_marginal():
    # If the API's per-token price is below the local marginal cost, local never wins
    # on cost alone and the function returns None.
    assert breakeven_output_tokens(
        machine_cost_usd=1999, api_output_price_per_token=1e-9, local_marginal_per_token=1e-6
    ) is None


def test_breakeven_decreases_as_api_gets_pricier():
    cheap = breakeven_output_tokens(1999, 0.4 / 1e6, 0.05 / 1e6)
    dear = breakeven_output_tokens(1999, 1.5 / 1e6, 0.05 / 1e6)
    assert dear < cheap  # a pricier API is beaten sooner


def test_crossover_covers_every_api_row():
    # 40 tok/s, 25 W, 0.30 and 1999 are synthetic arithmetic inputs: no measurement, rate or price.
    x = compute_crossover(
        tokens_per_sec=40, power_watts=25, electricity_rate_per_kwh=0.30, machine_cost_usd=1999
    )
    assert len(x.results) == len(API_PRICES)
    assert x.local_usd_per_1m > 0
    for row in x.results:
        assert row.api_citation.startswith("FACTS")
