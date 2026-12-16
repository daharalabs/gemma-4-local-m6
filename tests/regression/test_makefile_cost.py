"""`make cost` passes a source string through to the harness exactly as typed (issue #26).

A source ends up in the committed result file as evidence, so make must not eat a `$` in it
or let an apostrophe end the shell quote early.
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(shutil.which("make") is None, reason="needs make")


def _argv(**variables: str) -> list[str]:
    cmd = ["make", "-n", "cost", "TPS=1", "WATTS=2", "RATE=3", "COST=4", "CURRENCY=XTS",
           "UNITS_PER_USD=5", *[f"{k}={v}" for k, v in variables.items()]]
    out = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=True).stdout
    return shlex.split(out.replace("\\\n", " "))


def _value_after(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_a_dollar_sign_in_a_source_survives():
    argv = _argv(COST_SOURCE="Invoice $1,999 on 2026-12-01", RATE_SOURCE="bill $$", 
                 UNITS_PER_USD_SOURCE="rate $HOME")
    assert _value_after(argv, "--machine-cost-source") == "Invoice $1,999 on 2026-12-01"
    assert _value_after(argv, "--electricity-rate-source") == "bill $$"
    assert _value_after(argv, "--units-per-usd-source") == "rate $HOME"


def test_an_apostrophe_and_spaces_in_a_source_survive():
    argv = _argv(COST_SOURCE="Bob's store page, 2026-12-01", RATE_SOURCE="two  spaces")
    assert _value_after(argv, "--machine-cost-source") == "Bob's store page, 2026-12-01"
    assert _value_after(argv, "--electricity-rate-source") == "two  spaces"


def test_a_value_with_a_space_stays_one_argument():
    argv = _argv(CURRENCY="X Y")
    assert _value_after(argv, "--currency") == "X Y"


def test_cost_inputs_are_not_taken_from_the_environment(monkeypatch):
    monkeypatch.setenv("RATE", "99")
    monkeypatch.setenv("COST", "99")
    monkeypatch.setenv("CURRENCY", "ZZZ")
    out = subprocess.run(["make", "-n", "cost", "TPS=1", "WATTS=2"], cwd=ROOT, text=True,
                         capture_output=True, check=True).stdout
    for flag in ("--electricity-rate ", "--machine-cost ", "--currency"):
        assert flag not in out
