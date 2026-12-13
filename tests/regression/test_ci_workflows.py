"""Branch protection (S1 Task 5) requires checks by *name*. If a job is renamed, the
required check never reports and main is silently unprotected. Pin the names here."""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"

REQUIRED_CHECKS = {
    "lint",
    "test (ubuntu-latest, 3.11)",
    "test (ubuntu-latest, 3.12)",
    "test (macos-latest, 3.11)",
    "test (macos-latest, 3.12)",
    "secrets",
    "links",
    "pr-title",
}


def _workflows() -> dict[str, dict]:
    return {p.name: yaml.safe_load(p.read_text()) for p in sorted(WORKFLOWS.glob("*.yml"))}


def _check_names(workflow: dict) -> set[str]:
    """The status-check names GitHub reports for a workflow's jobs."""
    names: set[str] = set()
    for job_id, job in workflow["jobs"].items():
        matrix = job.get("strategy", {}).get("matrix")
        base = job.get("name", job_id)
        if matrix:
            keys = list(matrix)
            for combo in itertools.product(*(matrix[k] for k in keys)):
                names.add(f"{base} ({', '.join(str(v) for v in combo)})")
        else:
            names.add(base)
    return names


def test_check_names_match_branch_protection():
    reported: set[str] = set()
    for workflow in _workflows().values():
        reported |= _check_names(workflow)
    assert reported == REQUIRED_CHECKS


def _triggers(workflow: dict) -> dict:
    return workflow.get("on") or workflow[True]  # PyYAML reads the bare key `on` as True


def _steps(workflow: dict):
    for job_id, job in workflow["jobs"].items():
        for step in job.get("steps", []):
            yield job_id, step


@pytest.mark.parametrize("name", ["ci.yml", "secrets.yml"])
def test_runs_on_pull_requests_and_main_pushes(name: str):
    triggers = _triggers(_workflows()[name])
    assert "pull_request" in triggers
    assert triggers["push"]["branches"] == ["main"]


def test_required_checks_always_report():
    """A required check that is filtered out or skipped stays pending forever and blocks
    the PR: no path/branch filters, `edited` re-runs pr-title, only pr-title has an `if`."""
    workflows = _workflows()
    for name, workflow in workflows.items():
        pr_trigger = _triggers(workflow)["pull_request"] or {}
        for filt in ("paths", "paths-ignore", "branches", "branches-ignore"):
            assert filt not in pr_trigger, f"{name}: pull_request must not filter on {filt}"
        for job_id, job in workflow["jobs"].items():
            if "if" in job:
                assert job_id == "pr-title", f"{name}: job {job_id} must not be conditional"
    assert "edited" in _triggers(workflows["ci.yml"])["pull_request"]["types"]


def test_actions_are_pinned_to_commit_shas_and_do_not_persist_credentials():
    for name, workflow in _workflows().items():
        for job_id, step in _steps(workflow):
            if "uses" in step:
                assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", step["uses"]), (
                    f"{name}/{job_id}: pin {step['uses']} to a commit SHA"
                )
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False, f"{name}/{job_id}"


def test_secret_scan_covers_full_history():
    """gitleaks-action only scans the event's commit range; the CLI step covers everything."""
    workflow = _workflows()["secrets.yml"]
    steps = list(_steps(workflow))
    checkout = next(s for _, s in steps if s.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"]["fetch-depth"] == 0
    assert any("gitleaks git" in s.get("run", "") for _, s in steps)
    assert any("sha256sum" in s.get("run", "") for _, s in steps), "verify the downloaded binary"


def test_links_job_checks_fragments_and_hidden_files():
    args = next(
        s["with"]["args"]
        for _, s in _steps(_workflows()["ci.yml"])
        if s.get("uses", "").startswith("lycheeverse/lychee-action@")
    )
    assert "--offline" in args and "--include-fragments" in args and "--hidden" in args


def test_main_pushes_are_never_cancelled():
    cancel = _workflows()["ci.yml"]["concurrency"]["cancel-in-progress"]
    assert "pull_request" in str(cancel), "only superseded PR runs may be cancelled"


def test_ci_never_installs_mlx_and_passes_no_secrets():
    for name, workflow in _workflows().items():
        text = yaml.safe_dump(workflow)
        assert not re.search(r"\bmlx", text, re.I), f"{name} must not install MLX"
        # Only inspect ${{ ... }} expressions (a job may legitimately be called `secrets`).
        refs = [
            m
            for expr in re.findall(r"\$\{\{(.*?)\}\}", text)
            for m in re.findall(r"secrets\b\S*", expr)
        ]
        assert set(refs) <= {"secrets.GITHUB_TOKEN"}, f"{name} uses secrets: {refs}"
