"""The CI test job installs the `analysis` extra, so the fake-runtime e2e runs there for real."""

from __future__ import annotations

import re
from pathlib import Path

CI = (Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml").read_text()


def _test_job() -> str:
    start = CI.index("\n  test:")
    nxt = re.search(r"\n  [a-z-]+:\n", CI[start + 1:])
    return CI[start: start + 1 + nxt.start()] if nxt else CI[start:]


def test_the_test_job_installs_the_analysis_extra():
    installs = re.findall(r"pip install -e '([^']+)'", _test_job())
    assert installs == [".[analysis,dev]"], installs


def test_nothing_filters_the_e2e_out_of_the_ci_run():
    runs = re.findall(r"- run: (pytest[^\n]*)", _test_job())
    assert runs == ["pytest --cov --cov-report=term-missing"], runs  # no -m, --ignore or -k
