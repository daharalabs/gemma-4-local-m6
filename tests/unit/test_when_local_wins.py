"""analysis.when_local_wins.verdict: guards, banner, schema check, memory line (no matplotlib)."""

from __future__ import annotations

import copy
import json

import pytest

from analysis.when_local_wins import KNOWN_SCHEMAS, main, verdict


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
            },
        },
    }


def test_a_normal_file_has_the_five_sections_as_header_lines_and_no_banner():
    text = verdict(_data())
    lines = text.splitlines()
    for section in ("Latency", "Privacy", "Cost", "Memory", "Efficiency"):
        assert section in lines
    assert not text.startswith("SYNTHETIC")
    assert "(50% of the ceiling" in text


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
