"""The cost crossover takes user-supplied, sourced inputs (issue #26).

Every number below is a round TEST INPUT chosen so the arithmetic can be checked by hand.
None of them is a measurement, a price or a tariff.
"""

from __future__ import annotations

import math

import pytest

from harness import cost
from harness.cost import compute_crossover, to_usd
from harness.references import ApiPrice

# TEST INPUTS: 50 tok/s at 36 W is 36 / (3600 * 50) = 0.0002 Wh per token = 2e-7 kWh.
# At 0.10 USD/kWh that is 2e-8 USD per token = 0.02 USD per million tokens.
TPS, WATTS, RATE = 50.0, 36.0, 0.10
# A made-up API at 10 USD per million output tokens: the per-token gap is 1e-5 - 2e-8.
FAKE_API = {"x": ApiPrice("Test API", 1.0, 10.0, "test input, not a price", "2026-01-01", note="n")}
PROVENANCE = {
    "machine_cost_source": "test input",
    "electricity_rate_source": "test input",
    "power_source": "assumed via --power-watts (not measured)",
    "currency": "USD",
}


def test_energy_and_marginal_cost_numbers():
    x = compute_crossover(TPS, WATTS, RATE, 998.0, api_prices=FAKE_API)
    assert x.local_usd_per_1m == pytest.approx(0.02)
    assert cost.energy_per_token_wh(WATTS, TPS) == pytest.approx(0.0002)


def test_payback_equals_price_over_price_gap():
    x = compute_crossover(TPS, WATTS, RATE, 998.0, api_prices=FAKE_API)
    # 998 / (1e-5 - 2e-8) = 1e8 output tokens
    assert x.results[0].breakeven_output_tokens == pytest.approx(1e8)
    assert x.as_dict()["vs_api"][0]["breakeven_output_tokens"] == 100_000_000


def test_api_cheaper_than_electricity_gives_none():
    cheap = {"y": ApiPrice("Cheap API", 0.0, 0.01, "test input", "2026-01-01")}
    x = compute_crossover(TPS, WATTS, RATE, 998.0, api_prices=cheap)  # 0.01 < 0.02 per 1M
    assert x.results[0].breakeven_output_tokens is None
    assert x.as_dict()["vs_api"][0]["breakeven_output_tokens"] is None


@pytest.mark.parametrize("field", ["tps", "watts", "rate", "price"])
@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_non_positive_or_nan_inputs_raise(field, bad):
    args = {"tps": TPS, "watts": WATTS, "rate": RATE, "price": 998.0}
    args[field] = bad
    with pytest.raises(ValueError, match=r"positive|finite"):
        compute_crossover(args["tps"], args["watts"], args["rate"], args["price"])


def test_watts_zero_is_an_error_not_a_missing_value():
    with pytest.raises(ValueError):
        compute_crossover(TPS, 0, RATE, 998.0)


def test_non_usd_needs_fx_and_converts():
    assert to_usd(100.0, "USD", None) == 100.0
    assert to_usd(100.0, "usd", None) == 100.0
    # TEST INPUT: 50 units of the test currency per USD.
    assert to_usd(100.0, "XTS", 50.0) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="units-per-usd|exchange"):
        to_usd(100.0, "XTS", None)
    for bad in (0.0, -2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            to_usd(100.0, "XTS", bad)
    with pytest.raises(ValueError):
        to_usd(float("nan"), "USD", None)
    with pytest.raises(ValueError, match="currency"):
        to_usd(100.0, "", None)


def test_the_fx_multiplication_reaches_the_crossover():
    price = to_usd(49_900.0, "XTS", 50.0)  # 998 USD
    rate = to_usd(5.0, "XTS", 50.0)  # 0.10 USD/kWh
    x = compute_crossover(TPS, WATTS, rate, price, api_prices=FAKE_API)
    assert x.results[0].breakeven_output_tokens == pytest.approx(1e8)


def test_as_dict_rounding_and_sources():
    prov = {**PROVENANCE, "machine_cost": 49_900.0, "currency": "XTS", "units_per_usd": 50.0,
            "units_per_usd_source": "test input"}
    d = compute_crossover(TPS, WATTS, RATE, 998.0, api_prices=FAKE_API, provenance=prov).as_dict()
    assert d["inputs"]["machine_cost_usd"] == 998.0
    assert d["inputs"]["electricity_rate_per_kwh"] == RATE
    assert d["inputs"]["provenance"] == prov
    assert d["local_usd_per_1m_output_tokens"] == 0.02
    assert d["vs_api"][0]["api_note"] == "n"
    assert all(math.isfinite(v) for v in (d["inputs"]["tokens_per_sec"],))


def test_the_basis_says_what_the_payback_ignores():
    text = " ".join(compute_crossover(TPS, WATTS, RATE, 998.0).as_dict()["notes"])
    for phrase in ("payback volume", "resale", "idle", "decode only", "prefill", "understated"):
        assert phrase in text


def test_no_provenance_means_the_key_is_absent():
    assert "provenance" not in compute_crossover(TPS, WATTS, RATE, 998.0).as_dict()["inputs"]


def test_custom_api_prices_override():
    x = compute_crossover(TPS, WATTS, RATE, 998.0, api_prices=FAKE_API)
    assert [r.api_name for r in x.results] == ["Test API"]


def _cli(*extra):
    return ["--tokens-per-sec", "50", "--power-watts", "36", *extra]


GOOD = ("--electricity-rate", "0.10", "--machine-cost", "998", "--currency", "USD",
        "--electricity-rate-source", "test input", "--machine-cost-source", "test input")


def test_cli_labels_power_assumed(capsys):
    assert cost._main(_cli(*GOOD)) == 0
    out = capsys.readouterr().out
    assert "assumed, not measured" in out
    assert "test input" in out  # the sources are printed next to the numbers
    assert "decode only" in out


def test_cli_prints_the_api_note(capsys, monkeypatch):
    monkeypatch.setattr(cost, "API_PRICES", FAKE_API)  # a known note, not live reference text
    assert cost._main(_cli(*GOOD)) == 0
    assert "note: n" in capsys.readouterr().out


def test_cli_without_price_or_rate_exits_with_the_missing_input(capsys):
    with pytest.raises(SystemExit) as e:
        cost._main(_cli("--currency", "USD"))
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "--electricity-rate" in err and "--machine-cost" in err


def test_cli_non_usd_converts_and_prints_the_fx_source(capsys):
    argv = _cli("--electricity-rate", "5", "--machine-cost", "49900", "--currency", "XTS",
                "--units-per-usd", "50", "--units-per-usd-source", "fx test input",
                "--electricity-rate-source", "r", "--machine-cost-source", "m")
    assert cost._main(argv) == 0
    out = capsys.readouterr().out
    assert "fx test input" in out and "XTS" in out


def test_cli_rejects_zero_watts(capsys):
    with pytest.raises(SystemExit):
        cost._main(["--tokens-per-sec", "50", "--power-watts", "0", *GOOD])


def test_cli_rejects_a_missing_source(capsys):
    argv = _cli("--electricity-rate", "0.10", "--machine-cost", "998", "--currency", "USD")
    with pytest.raises(SystemExit):
        cost._main(argv)
    assert "source" in capsys.readouterr().err


def test_the_as_dict_key_sets_are_a_snapshot():
    d = compute_crossover(TPS, WATTS, RATE, 998.0, api_prices=FAKE_API,
                          provenance=PROVENANCE).as_dict()
    assert set(d) == {"inputs", "local_usd_per_1m_output_tokens", "vs_api", "notes"}
    assert set(d["inputs"]) == {"tokens_per_sec", "power_watts", "electricity_rate_per_kwh",
                                "machine_cost_usd", "provenance"}
    assert set(d["vs_api"][0]) == {"api_name", "api_output_usd_per_1m", "api_citation",
                                   "api_note", "read_date", "local_usd_per_1m",
                                   "breakeven_output_tokens", "label"}


def _complete(**over):
    args = dict(power_watts=36.0, electricity_rate=0.10, machine_cost=998.0, currency="USD",
                electricity_rate_source="test input", machine_cost_source="test input",
                units_per_usd=None, units_per_usd_source=None)
    args.update(over)
    return args


def test_zero_watts_is_an_error_not_a_missing_input():
    # 0 W must not read as "no power figure": it is a named problem, and the arithmetic refuses.
    assert cost.cost_input_gaps(**_complete(power_watts=0.0)) == []
    assert any("power" in m for m in cost.cost_input_problems(**_complete(power_watts=0.0)))
    with pytest.raises(ValueError, match="power_watts"):
        cost.crossover_from_inputs(
            tokens_per_sec=TPS, power_watts=0.0, power_source="x",
            **{k: v for k, v in _complete().items() if k != "power_watts"},
        )


def test_a_complete_set_has_no_gaps_and_a_blank_source_is_one():
    assert cost.cost_input_gaps(**_complete()) == []
    assert cost.cost_input_gaps(**_complete(machine_cost_source="  ")) == ["--machine-cost-source"]


@pytest.mark.parametrize("currency", ["USD", "usd", " usd ", "Usd"])
def test_usd_with_an_exchange_rate_is_a_problem_not_silently_ignored(currency):
    # Almost certainly the wrong --currency for a price in another currency (about 85x off).
    problems = cost.cost_input_problems(**_complete(currency=currency, units_per_usd=85.0))
    assert any("USD" in m and "--units-per-usd" in m for m in problems)
    problems = cost.cost_input_problems(**_complete(currency=currency, units_per_usd_source="fx"))
    assert any("--units-per-usd-source" in m for m in problems)


def test_the_cli_refuses_usd_with_an_exchange_rate(capsys):
    with pytest.raises(SystemExit) as e:
        cost._main(_cli(*GOOD, "--units-per-usd", "85", "--units-per-usd-source", "fx"))
    assert e.value.code == 2 and "USD" in capsys.readouterr().err


def test_a_conversion_that_overflows_is_a_problem():
    bad = _complete(currency="XTS", units_per_usd=1e-320, units_per_usd_source="fx")
    assert any("finite" in m or "positive" in m for m in cost.cost_input_problems(**bad))


def test_a_clean_set_has_no_problems():
    assert cost.cost_input_problems(**_complete()) == []
    xts = _complete(currency="XTS", units_per_usd=50.0, units_per_usd_source="fx")
    assert cost.cost_input_problems(**xts) == []


def test_currency_case_and_whitespace_survive_the_pipeline():
    assert cost.cost_input_gaps(**_complete(currency=" usd ")) == []
    kw = {k: v for k, v in _complete(currency=" usd ").items() if k != "power_watts"}
    x = cost.crossover_from_inputs(tokens_per_sec=TPS, power_watts=36.0, power_source="x", **kw)
    assert x.provenance["currency"] == "USD" and "units_per_usd" not in x.provenance
    kw = {k: v for k, v in _complete(currency=" xts ", units_per_usd=50.0,
                                     units_per_usd_source="fx").items() if k != "power_watts"}
    x = cost.crossover_from_inputs(tokens_per_sec=TPS, power_watts=36.0, power_source="x", **kw)
    assert x.provenance["currency"] == "XTS" and x.provenance["units_per_usd"] == 50.0


def test_the_provenance_rate_key_is_not_the_usd_rate_key():
    kw = {k: v for k, v in _complete().items() if k != "power_watts"}
    d = cost.crossover_from_inputs(tokens_per_sec=TPS, power_watts=36.0, power_source="x",
                                   **kw).as_dict()
    assert "electricity_rate" in d["inputs"]["provenance"]
    assert "electricity_rate_per_kwh" not in d["inputs"]["provenance"]


def test_the_row_label_follows_the_power_source():
    measured = compute_crossover(TPS, WATTS, RATE, 998.0, api_prices=FAKE_API,
                                 provenance={"power_source": "measured (powermetrics)"})
    assumed = compute_crossover(TPS, WATTS, RATE, 998.0, api_prices=FAKE_API,
                                provenance={"power_source": "assumed via --power-watts"})
    bare = compute_crossover(TPS, WATTS, RATE, 998.0, api_prices=FAKE_API)
    guess = compute_crossover(TPS, WATTS, RATE, 998.0, api_prices=FAKE_API,
                              provenance={"power_source": "my own guess"})
    assert "power assumed" in guess.results[0].label  # only a "measured..." source counts
    assert "power measured" in measured.results[0].label
    for x in (assumed, bare):
        assert "assumed" in x.results[0].label and "measured" not in x.results[0].label.replace(
            "not measured", "")
