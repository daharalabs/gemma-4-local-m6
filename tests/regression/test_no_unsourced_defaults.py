"""No unsourced electricity rate or machine price ships as a default (issue #26).

0.30 USD/kWh and 1999 USD were code defaults nobody had sourced. Removing them means a
reader who forgets a flag gets an error or no crossover, not a plausible-looking wrong one.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from harness import bench, cost

ROOT = Path(__file__).resolve().parents[2]
FLAGS = ("electricity_rate", "machine_cost", "currency", "units_per_usd",
         "electricity_rate_source", "machine_cost_source", "units_per_usd_source")


@pytest.mark.parametrize("build", [bench.build_parser, cost.build_parser])
@pytest.mark.parametrize("dest", FLAGS)
def test_cost_flags_have_no_default(build, dest):
    assert build().get_default(dest) is None


def _tracked(*patterns):
    out = subprocess.run(["git", "ls-files", *patterns], cwd=ROOT, text=True, capture_output=True)
    return [ROOT / p for p in out.stdout.split()]


def test_no_0_30_or_1999_default_in_the_harness_makefile_readme_or_scripts():
    files = _tracked("harness/*.py", "Makefile", "README.md", "scripts/*", "website/index.html")
    assert len(files) >= 10, "the scan found almost no files: is git available?"
    hits = []
    for path in files:
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"(?<![\d.])(0\.30|1999)(?![\d])", line):
                hits.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not hits, "unsourced cost defaults found:\n" + "\n".join(hits)


def test_on_die_power_is_never_called_wall_power():
    """The figure is on-die CPU+GPU+ANE power; "wall power" may appear only to deny it."""
    files = _tracked("harness/*.py", "analysis/*.py", "README.md", "FACTS.md", "SPEC.md",
                     "website/index.html", "results/SCHEMA.md", "Makefile", "scripts/*",
                     "docs/HANDOFF.md", "docs/ROADMAP.md")
    assert len(files) >= 10
    denial = re.compile(r"\b(?:not|no|nor|never|without)\b[^.]{0,30}wall[- ]power", re.IGNORECASE)
    hits = []
    for path in files:
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"wall[- ]power", line, re.IGNORECASE) and not denial.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()[:120]}")
    assert not hits, "on-die power described as wall power:\n" + "\n".join(hits)
