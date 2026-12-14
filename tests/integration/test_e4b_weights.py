"""The real E4B download matches the hub's file list. Needs network and ~16 GB on disk.

Run after ``python -m models.download --variant E4B``:
    pytest -m hardware tests/integration/test_e4b_weights.py
"""

from __future__ import annotations

import os

import pytest

from models import download as dl

pytestmark = [pytest.mark.hardware, pytest.mark.integration]


def test_local_e4b_matches_hub_listing():
    target = os.path.join(os.environ.get("MODEL_DIR", "./models/weights"), "E4B")
    if not os.path.isdir(target):
        pytest.skip(f"no local E4B weights at {target}; run python -m models.download first")
    r = dl.verify_local("E4B")
    assert r.ok, f"missing={r.missing_files} mismatched={r.mismatched_files}"
