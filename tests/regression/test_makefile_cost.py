"""`make cost` passes a source string through to the harness exactly as typed (issue #26).

A source ends up in the committed result file as evidence, so make must not eat a `$` in it,
the shell must not expand it, and an apostrophe must not end the quote early. These tests run
the real recipe through the real shell, with a stub `python` that records its arguments:
parsing `make -n` output would never expand a `$`, and would pass against a broken quote.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(shutil.which("make") is None, reason="needs make")

STUB = """#!/bin/sh
# records each argument it was given, NUL-separated, to $ARGV_OUT
: > "$ARGV_OUT"
for a in "$@"; do printf '%s\\0' "$a" >> "$ARGV_OUT"; done
"""


@pytest.fixture
def run_make(tmp_path):
    stub = tmp_path / "bin" / "python"
    stub.parent.mkdir()
    stub.write_text(STUB)
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    out = tmp_path / "argv"

    def run(extra_env: dict | None = None, **variables: str) -> list[str]:
        env = {**os.environ, "PATH": f"{stub.parent}{os.pathsep}{os.environ['PATH']}",
               "ARGV_OUT": str(out), **(extra_env or {})}
        base = {"TPS": "1", "WATTS": "2", "RATE": "3", "COST": "4", "CURRENCY": "XTS",
                "UNITS_PER_USD": "5"}
        cmd = ["make", "cost", *[f"{k}={v}" for k, v in {**base, **variables}.items()]]
        subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True, check=True)
        return out.read_bytes().decode().split("\0")[:-1]

    return run


def _value_after(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


@pytest.mark.parametrize(
    "source",
    [
        "Invoice $1,999 on 2026-12-01",
        "bill $$",
        "rate $HOME",
        "Bob's store page, 2026-12-01",
        'a "quoted" word',
        "back`tick`",
        "$(shell echo INJECTED)",
        "x; echo INJECTED",
        "two  spaces",
        "#hash \\ backslash",
    ],
)
def test_a_source_reaches_the_harness_exactly_as_typed(run_make, source):
    argv = run_make(COST_SOURCE=source, RATE_SOURCE=source, UNITS_PER_USD_SOURCE=source)
    assert _value_after(argv, "--machine-cost-source") == source
    assert _value_after(argv, "--electricity-rate-source") == source
    assert _value_after(argv, "--units-per-usd-source") == source


def test_the_numbers_and_currency_arrive_as_single_arguments(run_make):
    argv = run_make(CURRENCY="X Y")
    assert _value_after(argv, "--currency") == "X Y"
    assert _value_after(argv, "--electricity-rate") == "3"
    assert _value_after(argv, "--machine-cost") == "4"
    assert _value_after(argv, "--tokens-per-sec") == "1"


def test_cost_inputs_are_not_taken_from_the_environment(run_make):
    argv = run_make(extra_env={"RATE": "99", "COST": "99", "CURRENCY": "ZZZ"}, RATE="", COST="",
                    CURRENCY="")
    for flag in ("--electricity-rate", "--machine-cost", "--currency"):
        assert flag not in argv
