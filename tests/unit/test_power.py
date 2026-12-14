"""PowerSampler and the powermetrics parser (issue #25), with no powermetrics and no sudo.

The sample text below is a SYNTHETIC TEST INPUT: its line formats come from the regexes already
in harness/power.py, not from a recorded powermetrics run, and its numbers are made up. A real
sample is only captured if Sourav approves the sudo measurement (plan Task 4).
"""

from __future__ import annotations

import io
import subprocess

import pytest

from harness import power
from harness.power import PowerReading, PowerSampler, parse_powermetrics, sudo_ready

HEADER = "*** Sampled system activity (synthetic header) (500.00ms elapsed) ***"


def _sample(combined_mw=None, package_mw=None):
    lines = [HEADER, "CPU Power: 1000 mW"]
    if package_mw is not None:
        lines.append(f"Package Power: {package_mw} mW")
    if combined_mw is not None:
        lines.append(f"Combined Power (CPU + GPU + ANE): {combined_mw} mW")
    return "\n".join(lines) + "\n"


# -- the parser -------------------------------------------------------------------------------


def test_parse_combined_power_mw_to_watts():
    text = _sample(4200) + _sample(5000) + _sample(4600)
    assert parse_powermetrics(text) == [4.2, 5.0, 4.6]


def test_combined_wins_over_package_in_one_sample_and_package_is_the_fallback():
    assert parse_powermetrics(_sample(combined_mw=4200, package_mw=9000)) == [4.2]
    assert parse_powermetrics(_sample(package_mw=9000)) == [9.0]
    # a Package line before the Combined line of the same sample must not become its own sample
    assert parse_powermetrics(_sample(package_mw=9000) + _sample(4200)) == [9.0, 4.2]


def test_without_headers_a_repeated_combined_line_starts_a_new_sample():
    line = "Combined Power (CPU + GPU + ANE): 4200 mW\n"
    assert parse_powermetrics(line + line) == [4.2, 4.2]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Combined Power: lots\n",
        "Combined Power (CPU + GPU + ANE):  mW\n",
        "garbage \x00\x01 Package Power: -- mW\n",
        HEADER + "\nCPU Power: 1000 mW\n",
    ],
)
def test_garbled_and_empty_text_give_no_samples(text):
    assert parse_powermetrics(text) == []


# -- a fake powermetrics process --------------------------------------------------------------


class _Proc:
    def __init__(self, lines=(), stderr="", exit_code=None, never_exits=False):
        self.stdout = iter(lines)
        self.stderr = io.StringIO(stderr)
        self._code = exit_code  # None means still running
        self.never_exits = never_exits
        self.terminated = self.killed = 0

    def poll(self):
        return self._code

    def wait(self, timeout=None):
        if self._code is None or self.never_exits and not self.killed:
            raise subprocess.TimeoutExpired("powermetrics", timeout)
        return self._code

    def terminate(self):
        self.terminated += 1
        if not self.never_exits:
            self._code = -15

    def kill(self):
        self.killed += 1
        self._code = -9


class _Popen:
    def __init__(self, proc):
        self.proc, self.calls = proc, []

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        return self.proc


def _sampler(proc=None, *, mode="auto", euid=0, found=True, window=20.0, **kw):
    popen = _Popen(proc)
    ticks = iter([0.0, window])
    sampler = PowerSampler(
        mode=mode,
        which=lambda name: "/usr/bin/powermetrics" if found else None,
        popen=popen,
        geteuid=lambda: euid,
        clock=lambda: next(ticks),
        **kw,
    )
    return sampler, popen


def _run(sampler):
    with sampler:
        pass
    return sampler.reading()


# -- availability: each reason is its own status, none gives a number --------------------------


def test_not_installed_never_calls_popen():
    sampler, popen = _sampler(found=False)
    r = _run(sampler)
    assert (r.status, r.avg_watts, r.source) == ("not-installed", None, "unavailable")
    assert popen.calls == []


def test_off_mode_does_nothing():
    sampler, popen = _sampler(mode="off")
    r = _run(sampler)
    assert (r.status, r.avg_watts) == ("off", None) and popen.calls == []


def test_not_root_in_auto_mode_never_calls_popen():
    sampler, popen = _sampler(euid=501)
    r = _run(sampler)
    assert (r.status, r.avg_watts) == ("not-root", None) and popen.calls == []


def test_root_in_auto_mode_runs_powermetrics_with_a_sample_bound():
    sampler, popen = _sampler(_Proc(), euid=0, interval_ms=500, max_s=600)
    _run(sampler)
    assert popen.calls == [
        ["powermetrics", "--samplers", "cpu_power,gpu_power", "-i", "500", "-n", "1200"]
    ]


def test_sudo_mode_argv_is_exact():
    sampler, popen = _sampler(_Proc(), mode="sudo", euid=501, interval_ms=250, max_s=60)
    _run(sampler)
    assert popen.calls == [
        ["sudo", "-n", "powermetrics", "--samplers", "cpu_power,gpu_power", "-i", "250",
         "-n", "240"]
    ]


def test_sudo_wanting_a_password_is_sudo_unavailable_with_detail():
    proc = _Proc(stderr="sudo: a password is required\n", exit_code=1)
    r = _run(_sampler(proc, mode="sudo", euid=501)[0])
    assert (r.status, r.avg_watts) == ("sudo-unavailable", None)
    assert r.detail == "sudo: a password is required"


def test_no_samples_is_not_a_number():
    r = _run(_sampler(_Proc())[0])
    assert (r.status, r.avg_watts, r.samples) == ("no-samples", None, 0)


def test_too_few_samples_is_not_measured():
    # 20 s at 500 ms should give 40 samples; 3 arrived (say, a buffered pipe lost its tail).
    lines = (_sample(4200) * 3).splitlines(keepends=True)
    r = _run(_sampler(_Proc(lines), window=20.0)[0])
    assert (r.status, r.avg_watts, r.samples, r.expected_samples) == (
        "too-few-samples", None, 3, 40,
    )


# -- a measurement ----------------------------------------------------------------------------


def test_reading_averages_and_records_min_max_interval_and_window():
    lines = []
    for i in range(40):
        lines += _sample(4000 if i % 2 == 0 else 5000).splitlines(keepends=True)
    r = _run(_sampler(_Proc(lines), window=20.0)[0])
    assert r.status == "measured" and r.source == "powermetrics"
    assert (r.avg_watts, r.min_watts, r.max_watts) == (4.5, 4.0, 5.0)
    assert (r.samples, r.expected_samples, r.interval_ms, r.window_s) == (40, 40, 500, 20.0)
    assert "not wall power" in r.scope
    d = r.as_dict()
    assert d["label"] == "MEASURE" and d["status"] == "measured"


def test_only_a_measurement_carries_the_measure_label():
    d = _run(_sampler(found=False)[0]).as_dict()
    assert "label" not in d and d["avg_watts"] is None and d["status"] == "not-installed"
    assert set(d) >= {
        "status", "detail", "avg_watts", "samples", "interval_ms", "window_s",
        "expected_samples", "min_watts", "max_watts", "scope",
    }


# -- teardown ---------------------------------------------------------------------------------


def test_exit_terminates_a_running_process_and_kills_one_that_ignores_it():
    quiet = _Proc()
    _run(_sampler(quiet)[0])
    assert quiet.terminated == 1 and quiet.killed == 0

    stubborn = _Proc(never_exits=True)
    _run(_sampler(stubborn)[0])
    assert stubborn.terminated == 1 and stubborn.killed == 1


# -- the sudo preflight -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "outcome, expected",
    [
        (subprocess.CompletedProcess([], 0), True),
        (subprocess.CompletedProcess([], 1), False),
        (subprocess.TimeoutExpired("sudo", 5), False),
        (FileNotFoundError(), False),
    ],
)
def test_sudo_ready_is_true_only_for_a_clean_non_interactive_sudo(monkeypatch, outcome, expected):
    seen = []

    def fake_run(argv, **kw):
        seen.append((argv, kw))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(power.subprocess, "run", fake_run)
    assert sudo_ready() is expected
    assert seen[0][0] == ["sudo", "-n", "true"] and seen[0][1]["timeout"] == 5


def test_the_reading_type_is_exported():
    assert PowerReading.__dataclass_fields__["status"]
