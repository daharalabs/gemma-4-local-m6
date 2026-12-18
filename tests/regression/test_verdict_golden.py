"""The verdict text for four hand-written fixtures is pinned to golden files (issue #28).

The fixtures in ``golden/inputs/`` are TEST INPUTS: they carry "TEST INPUT" in the chip and runtime
version so the golden text itself says it is not a measurement. They are not copies of the
committed results, so S9 replacing those files cannot break these goldens.

Regenerate after an intended wording change, then read the diff:
    python -c "from tests.regression.test_verdict_golden import write_goldens; write_goldens()"
(run from the repository root; ``write_goldens`` is plain Python, not a test).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis.when_local_wins import verdict

GOLDEN = Path(__file__).parent / "golden"
NAMES = ("spilled_mlx", "concurrency_levels", "synthetic_cost_assumed", "synthetic_cost_measured")


def _input(name: str) -> dict:
    return json.loads((GOLDEN / "inputs" / f"{name}.json").read_text())


def write_goldens() -> None:
    for name in NAMES:
        (GOLDEN / f"verdict_{name}.txt").write_text(verdict(_input(name)) + "\n")


@pytest.mark.parametrize("name", NAMES)
def test_verdict_matches_golden(name):
    expected = (GOLDEN / f"verdict_{name}.txt").read_text()
    assert verdict(_input(name)) + "\n" == expected


@pytest.mark.parametrize("name", NAMES)
def test_every_golden_says_it_is_a_test_input(name):
    assert "TEST INPUT" in (GOLDEN / f"verdict_{name}.txt").read_text()
    assert "TEST INPUT" in _input(name)["_fixture"]


def test_the_fixtures_are_not_the_committed_results():
    root = Path(__file__).resolve().parents[2] / "results" / "m6-32gb"
    committed = {p.read_text() for p in root.glob("*.json")}
    assert all(json.dumps(_input(n)) not in committed for n in NAMES)
    assert all(_input(n)["env"]["chip"] == "TEST INPUT machine" for n in NAMES)
