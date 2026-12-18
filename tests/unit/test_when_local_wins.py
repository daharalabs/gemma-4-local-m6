"""analysis.when_local_wins.verdict: guards, banner, schema check, memory line (no matplotlib)."""

from __future__ import annotations

import copy
import json

import pytest

from analysis.when_local_wins import KNOWN_SCHEMAS, caveats, main, reaches_ceiling, verdict


def _data() -> dict:
    """A result shaped like harness output (made-up numbers: this is a test input, not a result)."""
    return {
        "schema_version": "1.2",
        "env": {"chip": "Apple M6", "runtime": "mlx-lm", "runtime_version": "9.9.9"},
        "runs": [
            {"metric": "ttft_ms", "value": 100.0},
            {"metric": "tpot_ms", "value": 20.0},
            {"metric": "tokens_per_sec", "value": 50.0},
        ],
        "derived": {"roofline": {"tokens_per_sec_ceiling": 100.0, "basis": "weights only"}},
        "observed": {
            "label": "MEASURE",
            "memory": {
                "peak_rss_gb": 4.2, "rss_scope": "process-tree", "metal_peak_gb": 5.0,
                "swap_increase_gb": 0.0, "swap_tolerance_gb": 0.1, "spilled": False,
                "pressure_start": 1, "pressure_peak": 1,
            },
            "conditions": {
                "ac_power": True, "low_power_mode": False, "pressure_level": 1,
                "swap_used_gb": 1.5, "load_average_1m": 0.8, "other_llama_servers": 0,
            },
        },
    }


def test_a_normal_file_has_the_five_sections_as_header_lines_and_no_banner():
    text = verdict(_data())
    lines = text.splitlines()
    for section in ("Latency", "Privacy", "Cost", "Memory", "Efficiency"):
        assert section in lines
    assert not text.startswith("SYNTHETIC")
    assert "(50.0% of the ceiling" in text


def test_a_fake_runtime_file_is_flagged_as_synthetic_first():
    d = _data()
    d["env"]["runtime"] = "fake"
    first = verdict(d).splitlines()[0]
    assert first == "SYNTHETIC RESULT (runtime 'fake'): not a measurement."


@pytest.mark.parametrize("version", ["0.9", "1.1", None])
def test_an_unknown_or_missing_schema_version_is_refused(version):
    d = _data()
    if version is None:
        del d["schema_version"]
    else:
        d["schema_version"] = version
    with pytest.raises(ValueError, match="schema_version"):
        verdict(d)


def test_a_missing_tokens_per_sec_does_not_crash():
    d = _data()
    d["runs"] = [r for r in d["runs"] if r["metric"] != "tokens_per_sec"]
    text = verdict(d)
    assert "n/a" in text and "Latency" in text


@pytest.mark.parametrize("ceiling", [None, 0, 0.0])
def test_a_missing_or_zero_ceiling_skips_efficiency_without_crashing(ceiling):
    d = _data()
    d["derived"]["roofline"]["tokens_per_sec_ceiling"] = ceiling
    assert "Efficiency" not in verdict(d)


def test_the_memory_section_reports_the_observed_spill():
    d = _data()
    d["observed"]["memory"].update(spilled=True, swap_increase_gb=1.5)
    text = verdict(d)
    assert "spilled: yes" in text and "1.5" in text and "Metal peak 5.0" in text


def test_a_client_only_rss_is_not_presented_as_the_models_footprint():
    d = _data()
    d["observed"]["memory"].update(rss_scope="client-only")
    text = verdict(d)
    assert "not the model's footprint" in text


def test_an_unreadable_rss_prints_a_dash():
    d = _data()
    d["observed"]["memory"].update(peak_rss_gb=None, rss_scope="unreadable")
    text = verdict(d)
    assert "peak RSS -" in text and "None" not in text.split("Memory")[1].split("Efficiency")[0]


def test_a_file_without_observed_memory_says_so():
    d = _data()
    del d["observed"]
    assert "no memory reading" in verdict(d)


def test_a_sampler_error_is_called_out():
    d = _data()
    d["observed"]["memory"]["sampler_error"] = "RuntimeError: boom"
    assert "stopped early" in verdict(d)


def test_cost_and_concurrency_sections_still_render():
    d = _data()
    d["runs"].append({"metric": "max_concurrent_users", "value": 4})
    d["derived"]["concurrency"] = {"budget_ms_per_token": 50.0}
    d["derived"]["cost_crossover"] = {
        "local_usd_per_1m_output_tokens": 0.1234, "power_source": "assumed via --power-watts",
        "vs_api": [{"api_name": "X", "api_output_usd_per_1m": 0.4, "read_date": "d",
                    "breakeven_output_tokens": 1234567}],
    }
    text = verdict(d)
    assert "Held 4 concurrent users" in text and "local wins above 1,234,567" in text


def test_main_prints_the_verdict(tmp_path, capsys):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(copy.deepcopy(_data())))
    assert main(["--results", str(path)]) == 0
    assert "When does local win" in capsys.readouterr().out


def test_main_prints_a_message_and_returns_2_for_an_unknown_schema(tmp_path, capsys):
    d = _data()
    d["schema_version"] = "0.1"
    path = tmp_path / "old.json"
    path.write_text(json.dumps(d))
    assert main(["--results", str(path)]) == 2
    cap = capsys.readouterr()
    assert "schema_version" in cap.err and cap.out == ""


def test_missing_or_null_memory_fields_do_not_fail_open():
    d = _data()
    mem = d["observed"]["memory"]
    del mem["spilled"]
    mem["swap_increase_gb"] = None
    mem["swap_tolerance_gb"] = None
    text = verdict(d)
    assert "spilled: unknown" in text and "None" not in text.split("Memory")[1].split("Privacy")[0]


def test_pressure_readings_and_their_limits_are_shown():
    d = _data()
    d["observed"]["memory"].update(pressure_start=1, pressure_peak=2, spilled=True,
                                   swap_increase_gb=0.0)
    text = verdict(d)
    assert "Pressure level 1 at the start, 2 at the peak." in text
    d["observed"]["memory"].update(pressure_start=2, pressure_peak=4)
    assert "started above normal" in verdict(d)
    d["observed"]["memory"].update(pressure_start=None, pressure_peak=None)
    assert "not readable, so only the swap signal applies" in verdict(d)


def test_the_tolerance_is_called_provisional():
    assert "provisional" in verdict(_data())


@pytest.mark.parametrize("version", sorted(KNOWN_SCHEMAS))
def test_the_reader_accepts_every_known_schema_version(version):
    data = _data()
    data["schema_version"] = version
    assert "Latency" in verdict(data)


def _with_ramp(limited_by, maximum=8):
    d = _data()
    d["runs"].append({"metric": "max_concurrent_users", "value": float(maximum)})
    ramp = {"budget_ms_per_token": 50.0, "max_users_within_budget": maximum}
    if limited_by:
        ramp.update(limited_by=limited_by, parallel_slots=8 if limited_by == "slots" else None)
    d["derived"]["concurrency"] = ramp
    return d


def test_a_ramp_that_broke_the_budget_says_where_the_api_wins():
    text = verdict(_with_ramp("budget"))
    assert "Held 8 concurrent users under the 50.0 ms/token budget" in text
    assert "batched API serving is where throughput wins" in text


@pytest.mark.parametrize("limited_by, why", [("slots", "8 slots"), ("levels", "requested levels")])
def test_a_ramp_that_never_broke_the_budget_is_a_lower_bound_not_a_ceiling(limited_by, why):
    text = verdict(_with_ramp(limited_by))
    assert "at least 8 concurrent users" in text and why in text
    assert "where throughput wins" not in text  # nothing was measured above the ramp
    assert "Held 8 concurrent users" not in text


def _with_crossover(**over) -> dict:
    d = _data()
    cc = {
        "inputs": {"provenance": {
            "machine_cost": 999.0, "electricity_rate": 7.5, "currency": "XTS",
            "machine_cost_source": "test price source",
            "electricity_rate_source": "test rate source",
            "units_per_usd": 50.0, "units_per_usd_source": "test fx source",
            "power_source": "assumed via --power-watts (not measured)",
        }},
        "local_usd_per_1m_output_tokens": 0.1234, "power_source": "assumed via --power-watts",
        "vs_api": [{"api_name": "X", "api_output_usd_per_1m": 0.4, "read_date": "d",
                    "api_note": "a dated warning about X", "breakeven_output_tokens": 1234567}],
        "notes": ["payback volume: a test note", "decode only: another test note"],
    }
    cc.update(over)
    d["derived"]["cost_crossover"] = cc
    return d


def test_the_cost_section_prints_where_each_input_came_from():
    text = verdict(_with_crossover())
    for phrase in ("test price source", "test rate source", "test fx source", "XTS",
                   "Electricity: 7.5 XTS/kWh"):
        assert phrase in text


def test_the_cost_section_prints_the_api_note_and_the_basis_notes():
    text = verdict(_with_crossover())
    assert "a dated warning about X" in text
    assert "payback volume: a test note" in text and "decode only: another test note" in text


def test_the_cost_section_says_payback_not_a_universal_verdict():
    text = verdict(_with_crossover())
    assert "local wins above 1,234,567 output tokens (payback volume)" in text


def test_an_old_file_without_provenance_still_renders():
    d = _with_crossover()
    del d["derived"]["cost_crossover"]["inputs"]
    del d["derived"]["cost_crossover"]["notes"]
    assert "local wins above 1,234,567" in verdict(d)


def test_a_file_without_a_crossover_says_which_inputs_it_needs():
    text = verdict(_data())
    assert "--electricity-rate" in text and "--machine-cost" in text and "source" in text


def _read_first(d) -> list[str]:
    lines = verdict(d).splitlines()
    if "Read first" not in lines:
        return []
    block = lines[lines.index("Read first") + 1:]
    return block[: block.index("")]


def test_a_clean_run_has_no_read_first_block():
    assert "Read first" not in verdict(_data()).splitlines()
    assert caveats(_data()) == []


def test_a_spilled_run_starts_with_a_read_first_block():
    d = _data()
    d["observed"]["memory"].update(spilled=True, pressure_peak=2)
    text = verdict(d)
    lines = text.splitlines()
    assert lines.index("Read first") < lines.index("Latency")
    assert any("spilled" in c and "not a headline" in c for c in _read_first(d))


def test_the_conditions_at_the_start_are_always_printed_and_other_jobs_are_not_detected():
    text = verdict(_data())
    assert "Conditions at the start" in text and "other jobs" in text and "not detected" in text
    d = _data()
    del d["observed"]["conditions"]
    assert "not recorded" in verdict(d)


def test_unreadable_conditions_are_caveats_not_silence():
    d = _data()
    d["observed"]["conditions"].update(ac_power=None, other_llama_servers=None,
                                       low_power_mode=None)
    d["observed"]["memory"].update(spilled=None, pressure_start=None, pressure_peak=None)
    block = " ".join(_read_first(d))
    for word in ("AC power", "other llama-server", "Low Power Mode", "spilled", "pressure"):
        assert word in block, word
    del d["observed"]["conditions"]
    assert any("start conditions" in c for c in _read_first(d))
    del d["observed"]["memory"]
    assert any("memory reading" in c for c in _read_first(d))


def test_started_above_normal_pressure_is_a_caveat_even_without_a_rise():
    d = _data()
    d["observed"]["memory"].update(pressure_start=2, pressure_peak=2)
    assert any("started above normal" in c for c in _read_first(d))


def test_a_client_only_rss_a_sampler_error_and_a_failed_cache_bypass_are_caveats():
    d = _data()
    d["observed"]["memory"].update(rss_scope="client-only", sampler_error="boom")
    d["observed"]["server"] = {"cache_check": {"bypassed": False}}
    block = " ".join(_read_first(d))
    assert "client's" in block and "stopped early" in block and "prompt cache" in block
    d["observed"]["server"] = {"cache_check": {"bypassed": None}}
    assert "prompt cache" in " ".join(_read_first(d))
    d["observed"]["server"] = {"cache_check": {"bypassed": True}}
    assert "prompt cache" not in " ".join(_read_first(d))


def test_a_lower_bound_ramp_and_a_level_with_errors_are_caveats():
    d = _with_ramp("levels")
    d["derived"]["concurrency"]["levels"] = [
        {"concurrency": 2, "completed": 1, "errors": 1, "short": 0},
        {"concurrency": 4, "completed": 4, "errors": 0, "short": 1},
    ]
    block = " ".join(_read_first(d))
    assert "lower bound" in block
    assert "2 users" in block and "4 users" in block


@pytest.mark.parametrize("measured, stdev, ceiling, expect", [
    (42.58, 0.30, 42.5, True), (42.3, 0.30, 42.5, True), (42.0, 0.30, 42.5, False),
    (50.0, None, 42.5, True), (42.4, None, 42.5, False), (10.0, 0.1, None, False),
    (10.0, 0.1, 0, False),
])
def test_reaches_ceiling_boundaries(measured, stdev, ceiling, expect):
    assert reaches_ceiling(measured, stdev, ceiling) is expect


def _set_tps(d, value, stdev):
    run = next(r for r in d["runs"] if r["metric"] == "tokens_per_sec")
    run.update(value=value, stdev=stdev)


def _set_spilled(d):
    d["observed"]["memory"]["spilled"] = True
    return d


def test_a_rate_above_the_ceiling_says_the_inputs_do_not_describe_the_run_and_no_cause():
    d = _data()
    _set_tps(d, 120.0, 0.5)
    text = verdict(d)
    assert "is above the 100.0 tok/s derived ceiling" in text
    assert "inputs do not describe this run, and the cause is not established" in text
    assert "within its stdev" not in text and "real overhead" not in text
    assert any("above the derived ceiling" in c for c in _read_first(d))


def test_a_rate_just_below_the_ceiling_is_at_it_within_noise_and_claims_no_inputs_error():
    d = _data()
    _set_tps(d, 99.8, 0.5)
    text = verdict(d)
    assert "is at the 100.0 tok/s derived ceiling within its stdev" in text
    assert "inputs do not describe" not in text and "real overhead" not in text
    assert any("at the derived ceiling within its stdev" in c for c in _read_first(d))


def test_a_clearly_slower_run_never_has_its_gap_attributed_to_a_cause():
    for d in (_data(), _set_spilled(_data())):
        text = verdict(d)
        assert "(50.0% of the ceiling)" in text and "not attributed to a cause" in text
        assert "real overhead" not in text


def test_a_ramp_without_a_concurrency_block_prints_no_none_and_no_api_claim():
    d = _data()
    d["runs"].append({"metric": "max_concurrent_users", "value": 4})
    text = verdict(d)
    assert "None" not in text and "Held 4 concurrent users" in text
    assert "budget is not recorded" in text and "where throughput wins" not in text
    d["derived"]["concurrency"] = {"budget_ms_per_token": 50.0}
    assert "where throughput wins" not in verdict(d)  # limited_by unknown: no claim


def test_a_crossover_missing_fields_is_a_message_not_a_crash():
    d = _data()
    d["derived"]["cost_crossover"] = {"power_source": "assumed via --power-watts (not measured)",
                                      "inputs": {"provenance": {"currency": "XTS"}},
                                      "vs_api": [{"breakeven_output_tokens": 5}]}
    text = verdict(d)
    assert "crossover incomplete" in text and "local_usd_per_1m_output_tokens" in text
    assert "machine_cost" in text and "api_name" in text


def test_every_crossover_says_the_power_is_on_die():
    for source in ("assumed via --power-watts (not measured)", "measured (powermetrics)"):
        d = _with_crossover(power_source=source)
        text = verdict(d)
        assert "on-die CPU+GPU+ANE power" in text and "understated" in text


def test_assumed_power_is_a_caveat_and_measured_power_is_not():
    assumed = _with_crossover(power_source="assumed via --power-watts (not measured)")
    measured = _with_crossover(power_source="measured (powermetrics)")
    measured["observed"]["power"] = {"status": "measured", "avg_watts": 20.0}
    assert any("assumed" in c for c in _read_first(assumed))
    assert "Read first" not in verdict(measured).splitlines()


def test_a_pressure_rise_without_a_spill_is_still_a_caveat_and_is_not_said_twice_when_spilled():
    d = _data()
    d["observed"]["memory"].update(pressure_start=1, pressure_peak=2, spilled=False)
    assert any("reached level 2" in c for c in _read_first(d))
    d["observed"]["memory"]["spilled"] = True
    block = " ".join(_read_first(d))
    assert "spilled" in block and "reached level" not in block


def test_exactly_one_other_server_and_a_non_normal_start_level_are_caveats():
    d = _data()
    d["observed"]["conditions"]["other_llama_servers"] = 1
    assert any("llama-server" in c for c in _read_first(d))
    d = _data()
    d["observed"]["conditions"]["pressure_level"] = 4
    assert any("not normal" in c for c in _read_first(d))


@pytest.mark.parametrize("limited_by", ["levels", "slots"])
def test_each_lower_bound_kind_is_a_caveat(limited_by):
    assert any("lower bound" in c for c in _read_first(_with_ramp(limited_by)))


@pytest.mark.parametrize("level", [
    {"concurrency": 4, "completed": 3, "errors": 0, "short": 0},
    {"concurrency": 4, "completed": 4, "errors": 2, "short": 0},
    {"concurrency": 4, "completed": 4, "errors": 0, "short": 1},
    {"concurrency": None, "completed": 4, "errors": 0, "short": 0},
])
def test_each_way_a_level_can_be_unclean_is_a_caveat(level):
    d = _with_ramp("budget")
    d["derived"]["concurrency"]["levels"] = [level]
    assert any("not clean" in c for c in _read_first(d))


@pytest.mark.parametrize("start, peak", [(1, None), (None, 1)])
def test_one_unreadable_pressure_value_is_enough_for_a_caveat(start, peak):
    d = _data()
    d["observed"]["memory"].update(pressure_start=start, pressure_peak=peak)
    assert any("not readable" in c for c in _read_first(d))


@pytest.mark.parametrize("measured, stdev, ceiling, where", [
    (42.5, 0, 42.5, "within"), (42.6, 0, 42.5, "above"), (42.4999, 0, 42.5, "below"),
    (42.58, 0.30, 42.5, "within"), (43.0, 0.30, 42.5, "above"), (42.3, 0.30, 42.5, "within"),
    (42.0, 0.30, 42.5, "below"), (5.0, 40.0, 40.0, None), (10.0, 0.1, -1, None),
    (10.0, 0.1, 0, None), (-5.0, 0.1, 10.0, None), (None, 0.1, 10.0, None),
    (float("nan"), 0.1, 10.0, None), (10.0, 0.1, float("inf"), None),
])
def test_where_a_rate_sits_against_its_ceiling(measured, stdev, ceiling, where):
    from analysis.when_local_wins import ceiling_position

    assert ceiling_position(measured, stdev, ceiling) == where


def test_a_llama_cpp_file_with_no_server_block_has_an_unproven_cache_bypass():
    d = _data()
    d["env"]["runtime"] = "llama.cpp"
    assert any("prompt cache" in c for c in _read_first(d))


def test_an_unknown_limited_by_makes_no_api_claim():
    d = _with_ramp("something-new")
    text = verdict(d)
    assert "where throughput wins" not in text and "not recorded" in text


@pytest.mark.parametrize("mangle", [
    lambda d: d.update(observed=None),
    lambda d: d.update(derived=None),
    lambda d: d["observed"].update(memory="x", conditions=[1], server=5),
    lambda d: d["observed"]["memory"].update(pressure_start="1", pressure_peak="2"),
    lambda d: d["observed"]["conditions"].update(other_llama_servers="0", pressure_level="1"),
    lambda d: d["derived"]["roofline"].update(tokens_per_sec_ceiling="100"),
    lambda d: d["derived"].update(concurrency=[1], cost_crossover="x"),
    lambda d: d["derived"].update(concurrency={"levels": "x", "limited_by": "levels"}),
    lambda d: d["derived"].update(concurrency={"levels": [None, {"completed": "x"}]}),
    lambda d: next(r for r in d["runs"] if r["metric"] == "tokens_per_sec").update(stdev="x"),
    lambda d: next(r for r in d["runs"] if r["metric"] == "ttft_ms").update(value=float("nan")),
])
def test_a_hand_edited_file_with_wrong_typed_blocks_gives_text_not_a_traceback(mangle):
    d = _data()
    d["runs"].append({"metric": "max_concurrent_users", "value": 3})
    mangle(d)
    assert "When does local win" in verdict(d)


def test_the_real_shaped_margin_smaller_than_the_stdev_is_within_noise_not_an_inputs_claim():
    d = _data()
    _set_tps(d, 42.58, 0.30)
    d["derived"]["roofline"]["tokens_per_sec_ceiling"] = 42.5
    text = verdict(d)
    assert "within its stdev" in text and "inputs do not describe" not in text


def test_a_negative_ceiling_or_a_noisy_rate_prints_no_efficiency_section():
    for tps, sd, ceiling in ((10.0, 0.1, -1.0), (5.0, 40.0, 40.0), (-5.0, 0.1, 40.0)):
        d = _data()
        _set_tps(d, tps, sd)
        d["derived"]["roofline"]["tokens_per_sec_ceiling"] = ceiling
        assert "Efficiency" not in verdict(d).splitlines()


@pytest.mark.parametrize("limited_by", ["levels", "slots"])
def test_a_lower_bound_ramp_with_no_budget_says_so_instead_of_none(limited_by):
    d = _with_ramp(limited_by)
    del d["derived"]["concurrency"]["budget_ms_per_token"]
    d["derived"]["concurrency"]["parallel_slots"] = None
    text = verdict(d)
    assert "None" not in text and "budget is not recorded" in text


def test_a_slots_ramp_with_unrecorded_slots_prints_no_none():
    d = _with_ramp("slots")
    d["derived"]["concurrency"]["parallel_slots"] = None
    assert "None" not in verdict(d)


def test_a_ramp_that_broke_on_failed_requests_makes_no_api_claim():
    d = _with_ramp("budget", maximum=2)
    d["derived"]["concurrency"]["levels"] = [
        {"concurrency": 2, "completed": 2, "errors": 0, "short": 0, "p95_tpot_ms": 30.0},
        {"concurrency": 4, "completed": 2, "errors": 2, "short": 0, "p95_tpot_ms": None},
    ]
    text = verdict(d)
    assert "where throughput wins" not in text and "the next level had failed" in text


def test_a_ramp_with_no_level_inside_the_budget_says_so():
    d = _with_ramp("budget", maximum=0)
    text = verdict(d)
    assert "No tested level held the 50.0 ms/token budget" in text
    assert "where throughput wins" not in text


def test_pressure_that_started_high_and_stayed_is_said_once():
    d = _data()
    d["observed"]["memory"].update(pressure_start=2, pressure_peak=2)
    d["observed"]["conditions"]["pressure_level"] = 2
    block = _read_first(d)
    assert len([c for c in block if "ressure" in c]) == 1


def test_a_crossover_that_says_measured_needs_a_measured_power_block():
    d = _with_crossover(power_source="measured (powermetrics)")
    assert any("observed.power" in c for c in _read_first(d))
    d["observed"]["power"] = {"status": "off"}
    assert any("observed.power" in c for c in _read_first(d))
    d["observed"]["power"] = {"status": "measured"}
    assert not any("observed.power" in c for c in _read_first(d))


def test_a_level_with_no_completed_count_is_a_caveat():
    d = _with_ramp("budget")
    d["derived"]["concurrency"]["levels"] = [{"concurrency": 4}]
    assert any("not clean" in c for c in _read_first(d))


@pytest.mark.parametrize("level", [2, 3])
def test_every_non_normal_start_level_is_a_caveat(level):
    d = _data()
    d["observed"]["conditions"]["pressure_level"] = level
    assert any("not normal" in c for c in _read_first(d))


@pytest.mark.parametrize("mangle", [
    lambda d: d.update(env=None), lambda d: d.update(env="x"), lambda d: d.update(runs=None),
    lambda d: d.update(runs=[1, None, {"value": 1}, {"metric": ["x"]}]),
    lambda d: d.update(schema_version=[]), lambda d: d.update(schema_version={}),
    lambda d: d["observed"]["memory"].update(spilled=[]),
    lambda d: d["observed"]["memory"].update(spilled=1, pressure_start="1"),
    lambda d: next(r for r in d["runs"] if r["metric"] == "ttft_ms").update(value="20"),
    lambda d: next(r for r in d["runs"] if r["metric"] == "tpot_ms").update(value=[1]),
    lambda d: next(r for r in d["runs"] if r["metric"] == "tokens_per_sec").update(value="50"),
    lambda d: next(r for r in d["runs"] if r["metric"] == "tokens_per_sec").update(value=-5),
    lambda d: next(r for r in d["runs"] if r["metric"] == "tokens_per_sec").update(
        value=float("nan")),
    lambda d: next(r for r in d["runs"] if r["metric"] == "max_concurrent_users").update(
        value=float("inf")),
    lambda d: next(r for r in d["runs"] if r["metric"] == "max_concurrent_users").update(value="x"),
])
def test_wrong_typed_runs_env_and_schema_give_text_or_a_message_not_a_traceback(mangle):
    d = _data()
    d["runs"].append({"metric": "max_concurrent_users", "value": 3})
    mangle(d)
    try:
        text = verdict(d)
    except ValueError as exc:  # only the schema message is allowed
        assert "schema_version" in str(exc)
    else:
        assert "When does local win" in text


def test_a_top_level_json_that_is_not_an_object_is_refused_with_a_message(tmp_path, capsys):
    path = tmp_path / "list.json"
    path.write_text("[1, 2]")
    assert main(["--results", str(path)]) == 2
    assert "schema_version" in capsys.readouterr().err
