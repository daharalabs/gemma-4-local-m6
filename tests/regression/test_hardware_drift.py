"""The reference machine is Apple M6 / 32 GB / 170 GB/s. "M4", "273" and "24GB" may appear only
inside a blank-line-separated paragraph that carries a historical marker (``<!-- historical -->``
in Markdown/HTML, ``# historical`` in Python/YAML/shell). Matching is paragraph-aware, not
line-based, because lint reflow splits sentences across lines. Meta files that name the banned
strings in order to forbid them are skipped (``META``)."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from harness.roofline import roofline
from models import get_variant

ROOT = Path(__file__).resolve().parents[2]

# "273" must not match inside a hex SHA or a longer number, but "273GB/s" still counts.
BANNED = re.compile(r"\bM4\b|(?<![0-9A-Za-z])273(?![0-9])|24GB")
HISTORICAL = re.compile(r"<!--\s*historical\s*-->|#\s*historical", re.IGNORECASE)

SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache",
    ".superpowers", "htmlcov", "gemma4_local.egg-info",
}
# Files and trees that mention the banned strings as meta-text (rules, plans, reviews).
META = (
    "CLAUDE.md",
    "docs/HANDOFF.md",
    "docs/ROADMAP.md",
    "docs/review-prompt.md",
    "docs/superpowers/",
    "tests/regression/test_hardware_drift.py",
)


def _is_private_or_generated(name: str) -> bool:
    # Never open .env or its variants (live keys); `.env.example` names only.
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return True
    return name.startswith(".coverage")


def find_drift(root: Path) -> list[str]:
    """Return ``"path:line: text"`` for every banned hit outside a historical paragraph."""
    hits: list[str] = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if (
            not path.is_file()
            or set(path.relative_to(root).parts[:-1]) & SKIP_DIRS
            or _is_private_or_generated(path.name)
            or rel.startswith(META)
        ):
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue  # binary or unreadable: not prose
        offset = 0
        for para in re.split(r"(\n[ \t]*\n)", text):
            if not HISTORICAL.search(para):
                for m in BANNED.finditer(para):
                    line = text.count("\n", 0, offset + m.start()) + 1
                    hits.append(f"{rel}:{line}: {m.group(0)}")
            offset += len(para)
    return hits


# ---- the detector itself, on synthetic trees ------------------------------------------


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


@pytest.mark.parametrize("text", ["an M4 Pro", "runs at 273 GB/s", "at 273GB/s", "a 24GB Mac"])
def test_banned_strings_are_found(tmp_path, text):
    _write(tmp_path, "a.md", f"intro\n\n{text} here\n")
    assert len(find_drift(tmp_path)) == 1


def test_hit_line_number_is_reported(tmp_path):
    _write(tmp_path, "a.md", "one\ntwo\n\nthree M4\n")
    assert find_drift(tmp_path) == ["a.md:4: M4"]


@pytest.mark.parametrize(
    "text",
    [
        "uses 0123456789abcdef273bcdef0123456789abcdef0 as the pin",  # inside a SHA
        "the M40 chip, M4x, xM4, M4_pro",
        "2735 and 12730 and 1273",
        "a 24 GB weight size and 24 or 32 GB configs",
        "M6 at 170 GB/s",
    ],
)
def test_lookalikes_are_not_flagged(tmp_path, text):
    _write(tmp_path, "a.md", text + "\n")
    assert find_drift(tmp_path) == []


def test_workflow_sha_containing_273_is_fine_but_a_real_273_is_not(tmp_path):
    sha = "a" * 10 + "273" + "b" * 27
    _write(tmp_path, ".github/workflows/ci.yml", f"uses: actions/checkout@{sha}\n")
    assert find_drift(tmp_path) == []
    _write(tmp_path, ".github/workflows/ci.yml", "env:\n  BW: 273 # not historical\n")
    assert len(find_drift(tmp_path)) == 1


def test_historical_marker_covers_its_whole_paragraph_even_when_reflowed(tmp_path):
    reflowed = "The older reference was a 24GB\nApple M4 Pro at\n273 GB/s. <!-- historical -->\n"
    _write(tmp_path, "a.md", reflowed)
    _write(tmp_path, "b.py", "# historical comparison only\nA = 'M4 Pro'\nB = 273\n")
    assert find_drift(tmp_path) == []


def test_marker_does_not_leak_into_the_next_paragraph(tmp_path):
    _write(tmp_path, "a.md", "old M4 <!-- historical -->\n\nnew M4 text\n")
    assert find_drift(tmp_path) == ["a.md:3: M4"]


def test_meta_files_and_trees_are_skipped(tmp_path):
    for rel in ("CLAUDE.md", "docs/HANDOFF.md", "docs/superpowers/plans/x.md"):
        _write(tmp_path, rel, "M4 273 24GB\n")
    _write(tmp_path, "docs/other.md", "M4\n")
    assert find_drift(tmp_path) == ["docs/other.md:1: M4"]


def test_env_files_are_never_opened(tmp_path):
    _write(tmp_path, ".env", "M4 273 24GB\n")
    _write(tmp_path, ".env.local", "M4\n")
    _write(tmp_path, ".env.example", "HF_TOKEN=\n")
    assert find_drift(tmp_path) == []


def test_binary_and_vendored_dirs_are_skipped(tmp_path):
    (tmp_path / "x.bin").write_bytes(b"\xff\xfe M4 \x00")
    _write(tmp_path, ".venv/lib/a.py", "M4\n")
    assert find_drift(tmp_path) == []


# ---- the repository ---------------------------------------------------------------------


def test_repo_has_no_unlabelled_hardware_drift():
    assert find_drift(ROOT) == []


# ---- README and FACTS agree on the numeric table cells ----------------------------------


def _readme() -> str:
    return (ROOT / "README.md").read_text()


def _facts_section(start: str, end: str) -> str:
    text = (ROOT / "FACTS.md").read_text()
    return text[text.index(start) : text.index(end)]


def test_readme_bandwidths_are_published_in_facts():
    published = {int(n) for n in re.findall(r"(\d+) GB/s", _facts_section("## 4.", "## 5."))}
    stated = {int(n) for n in re.findall(r"(\d+) GB/s", _readme())}
    assert 170 in stated, "README must state the M6's 170 GB/s"
    assert stated <= published, f"README states bandwidths FACTS §4 does not: {stated - published}"


def test_readme_roofline_cells_match_the_roofline_at_170():
    rows = re.findall(
        r"^\| (E4B|12B|26B A4B|31B) \| (4-bit|8-bit) \| ~([\d.]+) GB[^|]*\| ~(\d+) tok/s ceiling",
        _readme(),
        re.MULTILINE,
    )
    assert len(rows) == 6
    for variant, rung, _weight_gb, cell in rows:
        spec = get_variant(variant.replace(" ", "-"))
        read_params = spec.get("active_params_b") or spec["params_total_b"]
        quant = {"4-bit": "four_bit", "8-bit": "eight_bit"}[rung]
        ceiling = roofline(read_params, quant, 170).tokens_per_sec_ceiling
        assert math.floor(ceiling) == int(cell), f"{variant} {rung}: README ~{cell}, got {ceiling}"
