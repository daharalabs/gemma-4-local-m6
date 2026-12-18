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
NAMES = (
    "spilled_mlx", "concurrency_levels", "synthetic_cost_assumed", "synthetic_cost_measured",
    "unknown_failed_ramp",
)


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


def _labels(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "label":
                yield value
            else:
                yield from _labels(value)
    elif isinstance(node, list):
        for value in node:
            yield from _labels(value)


@pytest.mark.parametrize("name", NAMES)
def test_no_fixture_label_says_it_was_measured(name):
    """A fixture is read by tools that trust labels; none may say MEASURE."""
    data = _input(name)
    assert data["env"]["chip"] == "TEST INPUT machine"
    assert all("TEST INPUT" in label for label in _labels(data) if "DERIVED" not in label)
    assert "MEASURE" not in set(_labels(data))
