"""Repo-hygiene regressions: secrets stay out of git, and pytest/coverage config keeps
hardware-only tests off CI and off a plain ``pytest``."""

from __future__ import annotations

import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_env_not_tracked():
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout (or git unavailable)")
    tracked_envs = [p for p in out.splitlines() if Path(p).name == ".env"]
    assert tracked_envs == [], f".env must never be tracked, found: {tracked_envs}"


def test_pytest_defaults_deselect_hardware():
    pytest_cfg = _pyproject()["tool"]["pytest"]["ini_options"]
    addopts = pytest_cfg["addopts"]
    assert "--strict-markers" in addopts
    assert "not hardware" in addopts
    registered = {m.split(":")[0].strip() for m in pytest_cfg["markers"]}
    assert {"hardware", "integration", "e2e"} <= registered


def test_coverage_floor_configured():
    floor = _pyproject()["tool"]["coverage"]["report"]["fail_under"]
    assert isinstance(floor, int) and not isinstance(floor, bool)
    assert floor > 0
