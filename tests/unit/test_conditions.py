"""harness.conditions: what the machine looked like at the start of a run (canned commands)."""

from __future__ import annotations

import os

import pytest

from harness.conditions import observe, quiet_problems

AC = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged; 0:00 remaining\n"
BATTERY = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t88%; discharging\n"
PMSET_LPM0 = "System-wide power settings:\n lowpowermode         0\n sleep                1\n"
PMSET_LPM1 = "System-wide power settings:\n lowpowermode         1\n"


def runner(batt=AC, pmset=PMSET_LPM0, pgrep=(1, "")):
    def run(argv):
        if argv[:3] == ["pmset", "-g", "batt"]:
            return (0, batt) if batt is not None else None
        if argv[:2] == ["pmset", "-g"]:
            return (0, pmset) if pmset is not None else None
        if argv[0] == "pgrep":
            return pgrep
        raise AssertionError(argv)

    return run


def go(**kw):
    ignore = kw.pop("ignore_pids", ())
    return observe(
        run=runner(**kw), ignore_pids=ignore,
        swap_probe=lambda: type("S", (), {"used": 2_000_000_000})(),
        pressure_probe=lambda: 1, loadavg=lambda: (0.5, 0.4, 0.3),
        disk_probe=lambda path: type("D", (), {"free": 50_000_000_000})(),
    )


def test_a_quiet_ac_powered_machine():
    c = go()
    assert c["ac_power"] is True and c["low_power_mode"] is False
    assert c["other_llama_servers"] == 0 and c["pressure_level"] == 1
    assert c["swap_used_gb"] == 2.0 and c["free_disk_gb"] == 50.0 and c["load_average_1m"] == 0.5
    assert quiet_problems(c) == []


def test_battery_power_and_low_power_mode_are_detected():
    c = go(batt=BATTERY, pmset=PMSET_LPM1)
    assert c["ac_power"] is False and c["low_power_mode"] is True
    problems = quiet_problems(c)
    assert any("plugged in" in p for p in problems) and any("Low Power" in p for p in problems)


def test_unreadable_commands_give_none_and_fail_closed():
    c = go(batt=None, pmset=None, pgrep=None)
    assert c["ac_power"] is None and c["low_power_mode"] is None
    assert c["other_llama_servers"] is None
    assert len(quiet_problems(c)) == 3  # unknown is not quiet


def test_an_unrecognised_pmset_output_is_none_not_a_guess():
    c = go(batt="something else\n", pmset="nothing here\n")
    assert c["ac_power"] is None and c["low_power_mode"] is None


def test_llama_servers_are_counted_and_the_named_one_is_ignored():
    out = "111 llama-server -m a.gguf\n222 llama-server -m b.gguf\n"
    assert go(pgrep=(0, out))["other_llama_servers"] == 2
    assert go(pgrep=(0, out), ignore_pids=[222])["other_llama_servers"] == 1
    assert go(pgrep=(0, f"{os.getpid()} llama-server\n"))["other_llama_servers"] == 0
    assert go(pgrep=(1, ""))["other_llama_servers"] == 0  # pgrep exit 1 means no match
    assert go(pgrep=(2, "error"))["other_llama_servers"] is None  # a real failure is unknown


def test_elevated_pressure_is_not_quiet():
    c = go()
    c["pressure_level"] = 2
    assert any("pressure" in p for p in quiet_problems(c))
    c["pressure_level"] = None
    assert any("pressure" in p for p in quiet_problems(c))


def test_other_llama_servers_are_not_quiet():
    c = go(pgrep=(0, "111 llama-server\n"))
    assert any("llama-server" in p for p in quiet_problems(c))


@pytest.mark.parametrize("key", ["swap_used_gb", "free_disk_gb", "load_average_1m"])
def test_unreadable_numeric_probes_are_none(key):
    def boom(*a, **k):
        raise OSError("no")

    c = observe(run=runner(), swap_probe=boom, pressure_probe=lambda: None, loadavg=boom,
                disk_probe=boom)
    assert c[key] is None


def test_the_llama_server_message_names_the_server_pid_remedy():
    c = go(pgrep=(0, "111 llama-server\n"))
    assert any("--server-pid" in p for p in quiet_problems(c))
