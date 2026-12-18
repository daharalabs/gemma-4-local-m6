"""The data behind each chart, for the four TEST INPUT fixtures, is pinned to golden files (#29).

A chart is checked by its series (plain data), never by pixels: PNG bytes change with the
matplotlib version. The fixtures are the ones the verdict goldens use
(``golden/inputs/``); they are read through ``analysis.plots._load`` so the file tag is the stem.

Regenerate after an intended change, then read the diff:
    python -c "from tests.regression.test_plot_series_golden import write_goldens; write_goldens()"
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from analysis import plots  # noqa: E402

GOLDEN = Path(__file__).parent / "golden"
NAMES = (
    "spilled_mlx", "concurrency_levels", "synthetic_cost_assumed", "synthetic_cost_measured",
    "unknown_failed_ramp",
)


def _series(name: str) -> dict:
    data = plots._load([str(GOLDEN / "inputs" / f"{name}.json")])
    assert len(data) == 1
    return json.loads(json.dumps({
        "tpot": plots.tpot_series(data),
        "tps_ceiling": plots.tps_ceiling_series(data),
        "concurrency": plots.concurrency_series(data),
        "cost": plots.cost_series(data),
    }))


def write_goldens() -> None:
    for name in NAMES:
        (GOLDEN / f"series_{name}.json").write_text(
            json.dumps({"_fixture": "TEST INPUT series, not a measurement", **_series(name)},
                       indent=2) + "\n"
        )


@pytest.mark.parametrize("name", NAMES)
def test_series_match_golden(name):
    golden = json.loads((GOLDEN / f"series_{name}.json").read_text())
    golden.pop("_fixture")
    assert _series(name) == golden


@pytest.mark.parametrize("name", NAMES)
def test_every_series_golden_is_marked_as_test_input_and_synthetic(name):
    golden = json.loads((GOLDEN / f"series_{name}.json").read_text())
    assert "TEST INPUT" in golden["_fixture"]
    rows = [*golden["tpot"], *golden["tps_ceiling"], *golden["concurrency"]]
    if golden["cost"]:
        rows.append(golden["cost"])
    assert rows and all(r["synthetic"] is True for r in rows)


def test_the_goldens_cover_every_spill_state_every_ceiling_position_a_ramp_and_a_failed_level():
    rows = [r for n in NAMES for r in _series(n)["tpot"]]
    assert {r["spilled"] for r in rows} == {True, False, None}
    positions = {r["position"] for n in NAMES for r in _series(n)["tps_ceiling"]}
    assert positions >= {"above", "within", "below"}
    ramps = [lv for n in NAMES for row in _series(n)["concurrency"] for lv in row["levels"]]
    assert any(lv["errors"] and lv["p95_tpot_ms"] is None for lv in ramps)
    assert any(_series(n)["cost"] for n in NAMES)


def test_the_series_goldens_carry_no_machine_specific_path():
    for name in NAMES:
        text = (GOLDEN / f"series_{name}.json").read_text()
        assert "/Users" not in text and "regression" not in text and "golden" not in text.replace(
            "TEST INPUT series", "")
