"""Shared fixtures for every test layer.

bench records the machine's conditions (pmset, pgrep, ...) at the start of every run. Tests must
not depend on whether this machine is plugged in or has a llama-server running, so by default
the observation is a fixed, quiet-looking dictionary. Tests of the real thing call
``harness.conditions.observe`` directly with canned command output.
"""

from __future__ import annotations

import pytest

QUIET = {
    "ac_power": True, "low_power_mode": False, "pressure_level": 1, "swap_used_gb": 1.0,
    "load_average_1m": 0.5, "other_llama_servers": 0, "free_disk_gb": 100.0,
}


@pytest.fixture(autouse=True)
def _canned_conditions(monkeypatch):
    monkeypatch.setattr("harness.bench.observe_conditions", lambda ignore_pids=(): dict(QUIET))
