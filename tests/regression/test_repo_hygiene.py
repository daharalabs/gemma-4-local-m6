"""Repo-hygiene regressions: secrets stay out of git, and pytest/coverage config keeps
hardware-only tests off CI and off a plain ``pytest``."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = ROOT / "pyproject.toml"

# The coverage floor only ever ratchets up. Raise this constant in the same PR that raises
# `fail_under`; lowering either one fails this test.
BASELINE_COVERAGE_FLOOR = 14


def _pyproject() -> dict:
    return tomllib.loads(PYPROJECT.read_text())


def _run_pytest(target: Path) -> subprocess.CompletedProcess[str]:
    """Run pytest on ``target`` under this repo's own pytest config."""
    return subprocess.run(
        [
            sys.executable, "-m", "pytest", str(target),
            "-c", str(PYPROJECT), "--rootdir", str(target), "-p", "no:cacheprovider",
        ],
        cwd=target,
        capture_output=True,
        text=True,
    )  # fmt: skip


def _is_secret_env_file(path: str) -> bool:
    name = Path(path).name
    return name == ".env" or (name.startswith(".env.") and name != ".env.example")


def test_env_not_tracked():
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout (or git unavailable)")
    tracked = [p for p in out.splitlines() if _is_secret_env_file(p)]
    assert tracked == [], f"env files must never be tracked, found: {tracked}"


def test_pytest_defaults_deselect_hardware(tmp_path: Path):
    """Behavior, not config text: under the repo config a hardware-marked test is
    deselected, the other registered markers still run, and --strict-markers is on."""
    (tmp_path / "test_markers.py").write_text(
        "import pytest\n"
        "def test_plain(): pass\n"
        "@pytest.mark.integration\ndef test_integration(): pass\n"
        "@pytest.mark.e2e\ndef test_e2e(): pass\n"
        "@pytest.mark.hardware\ndef test_hardware(): raise SystemExit('hardware test ran')\n"
    )
    result = _run_pytest(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "3 passed, 1 deselected" in result.stdout, result.stdout

    (tmp_path / "test_markers.py").write_text(
        "import pytest\n@pytest.mark.not_registered\ndef test_x(): pass\n"
    )
    strict = _run_pytest(tmp_path)
    assert strict.returncode != 0, "an unregistered marker must be an error (--strict-markers)"


def test_same_basename_in_different_layers_collects(tmp_path: Path):
    """tests/unit/test_x.py and tests/integration/test_x.py must not collide."""
    for layer in ("unit", "integration"):
        (tmp_path / layer).mkdir()
        (tmp_path / layer / "test_same_name.py").write_text("def test_ok(): pass\n")
    result = _run_pytest(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout, result.stdout


def test_coverage_floor_configured():
    floor = _pyproject()["tool"]["coverage"]["report"]["fail_under"]
    assert isinstance(floor, int | float) and not isinstance(floor, bool)
    assert floor >= BASELINE_COVERAGE_FLOOR, "the coverage floor must never be lowered"


def test_env_variants_are_ignored_but_the_example_is_not():
    """`.env.local` and friends (e.g. what `vercel env pull` writes) must not be stageable,
    while the example file stays trackable. Rules come from the repo's own `.gitignore` only
    (no global excludes, no .git/info/exclude), and `--no-index` makes tracked paths count."""
    try:
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout (or git unavailable)")
    if Path(top).resolve() != ROOT:
        pytest.skip("repo is nested inside another git checkout")

    def ignored(path: str) -> bool:
        result = subprocess.run(
            ["git", "-c", "core.excludesFile=", "check-ignore", "--no-index", "-q", path],
            cwd=ROOT,
        )  # fmt: skip
        assert result.returncode in (0, 1), f"git check-ignore failed ({result.returncode})"
        return result.returncode == 0

    for secret in (".env", ".env.local", ".env.production", "website/.env.local"):
        assert ignored(secret), f"{secret} must be git-ignored"
    for example in (".env.example", "website/.env.example"):
        assert not ignored(example), f"{example} must stay trackable"
