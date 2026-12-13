"""The reference machine is Apple M6 / 32 GB / 170 GB/s. "M4", "273" and "24GB" may appear only
where a historical marker covers them. In Markdown a marker (``<!-- historical -->``) covers its
own *unit*: a list item or table row (with indented continuation lines), or else the whole
blank-line-separated paragraph (lint reflow splits prose across lines, so prose cannot be
line-based). In every other file (Python, YAML, HTML, ...) a marker covers only its own physical
line: ``# historical`` after whitespace (not in HTML/Markdown) or ``<!-- historical -->``. A marker
never leaks into a sibling unit or line.

Only git-tracked files are scanned (so a local run sees what CI sees, and never opens downloaded
weights, results or caches), which also means a brand-new file is invisible until ``git add``.
A directory walk is used only outside a git checkout. Meta files that name the banned strings in
order to forbid them are skipped (``META_FILES``/``META_DIRS``)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from harness.roofline import roofline, weight_memory_gb
from models import get_variant, reference_bandwidth_gb_s

ROOT = Path(__file__).resolve().parents[2]

# M4 (not the SVG path command `d="M4 4h16"`, not inside /M4/ or an identifier); 273 only when it
# stands alone or is followed by GB/s (not 0.273, $1,273, 273,000, 273.4, 273us, a hash segment);
# 24GB with a left boundary (not 224GB / 1024GB).
BANNED = re.compile(
    r"(?<![\w/+])(?<!d=\")(?<!d=')M4\b"
    r"|(?<![\w$-])(?<!\d[.,])273(?:\s*GB/?s|(?![\w-]|[.,]\d))"
    r"|(?<!\w)24GB"
)
HTML_MARKER = re.compile(r"<!--\s*historical\s*-->")
HASH_MARKER = re.compile(r"(?:^|\s)#[ \t]+historical\b")
MARKDOWN = {".md", ".markdown"}
NO_HASH_MARKER = MARKDOWN | {".html", ".htm"}  # '#' starts headings/URL fragments there
TEXT_SUFFIXES = {
    ".md", ".py", ".yml", ".yaml", ".toml", ".html", ".txt", ".json", ".cfg", ".sh", ".ini",
}
# A list item, numbered item, or any line holding a table cell separator is its own unit.
BULLET = re.compile(r"\s*(?:[-*+]\s|\d+[.)]\s)|.*\|")  # used with .match

SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache",
    ".superpowers", ".impeccable", "htmlcov", "build", "dist", "gemma4_local.egg-info",
}
MAX_BYTES = 2_000_000  # a prose/code file this large is data, not text we police

# Meta-text that names the banned strings in order to forbid them (rules, plans, reviews).
META_FILES = {
    "CLAUDE.md",
    "docs/HANDOFF.md",
    "docs/ROADMAP.md",
    "docs/review-prompt.md",
    "tests/regression/test_hardware_drift.py",
}
META_DIRS = ("docs/superpowers/",)


def _is_private(name: str) -> bool:
    # Never open env files or key material (live secrets); `.env.example` is skipped too.
    return (
        name.startswith(".env")
        or name.endswith((".env", ".pem", ".key"))
        or name.startswith(".coverage")
    )


def _candidates(root: Path) -> list[Path]:
    """Git-tracked files when ``root`` is a checkout, else a pruned directory walk."""
    if (root / ".git").exists():
        try:
            out = subprocess.run(
                ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True
            ).stdout.decode()
            return [root / n for n in out.split("\0") if n]
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"{root} has a .git but `git ls-files` failed: {exc}") from exc
    return [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and not set(p.relative_to(root).parts[:-1]) & SKIP_DIRS
    ]


def scan_files(root: Path) -> list[Path]:
    """The files the drift check reads: never meta-text, env/key files, or oversized files."""
    keep = []
    for path in _candidates(root):
        rel = path.relative_to(root).as_posix()
        try:
            small = path.is_file() and path.stat().st_size <= MAX_BYTES
        except OSError:
            continue
        if (
            small
            and not path.is_symlink()
            and not _is_private(path.name)
            and rel not in META_FILES
            and not rel.startswith(META_DIRS)
        ):
            keep.append(path)
    return keep


def _units(lines: list[str]) -> list[tuple[int, list[str]]]:
    """Split text lines into (first line index, lines) units: bullet/table rows or paragraphs."""
    units: list[list] = []  # [start, lines, is_bullet]
    prev_blank = True
    for i, line in enumerate(lines):
        if not line.strip():  # blank, including NBSP-only lines
            prev_blank = True
            continue
        last_is_bullet = bool(units) and units[-1][2]
        if BULLET.match(line):
            units.append([i, [line], True])
        elif not prev_blank and units and last_is_bullet and line[:1].isspace():
            units[-1][1].append(line)  # indented continuation of the current list item
        elif not prev_blank and units and not last_is_bullet:
            units[-1][1].append(line)  # more of the same prose paragraph
        else:
            units.append([i, [line], False])
        prev_blank = False
    return [(start, unit) for start, unit, _ in units]


def _covered(text: str, suffix: str) -> bool:
    return bool(HTML_MARKER.search(text)) or (
        suffix not in NO_HASH_MARKER and bool(HASH_MARKER.search(text))
    )


def find_drift(root: Path) -> list[str]:
    """Return ``"path:line: text"`` for every banned hit not covered by a historical marker.

    A text file that is not valid UTF-8 is itself reported (it would silently disable the check).
    """
    hits: list[str] = []
    for path in scan_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            if path.suffix in TEXT_SUFFIXES:
                hits.append(f"{rel}:1: not valid UTF-8, so it cannot be checked")
            continue  # anything else is binary, not prose
        except OSError:
            continue
        lines = text.split("\n")
        if path.suffix in MARKDOWN:
            units = _units(lines)
        else:
            units = [(i, [line]) for i, line in enumerate(lines)]
        for start, unit in units:
            if _covered("\n".join(unit), path.suffix):
                continue
            for offset, line in enumerate(unit):
                for m in BANNED.finditer(line):
                    hits.append(f"{rel}:{start + offset + 1}: {m.group(0)}")
    return hits


# ---- the detector itself, on synthetic trees ------------------------------------------


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


@pytest.mark.parametrize(
    "text",
    ["an M4 Pro", '"M4 Pro": 1', "runs at 273 GB/s", "at 273GB/s", "BW = 273.", "a 24GB Mac"],
)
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
        # realistic measured values and markup that must not need a false 'historical' label
        "ttft 273.4 ms, 0.273 s, $1,273, 273,000 tokens, 273µs, 273x, id 3f2a-273a-4b",
        "a 224GB or 1024GB disk",
        '<path d="M4 4h16"/> and base64 ab/M4/cd+M4+ef',
    ],
)
def test_lookalikes_are_not_flagged(tmp_path, text):
    _write(tmp_path, "a.md", text + "\n")
    assert find_drift(tmp_path) == []


def test_workflow_sha_containing_273_is_fine_but_a_real_273_is_not(tmp_path):
    sha = "a" * 10 + "273" + "b" * 27
    _write(tmp_path, ".github/workflows/ci.yml", f"uses: actions/checkout@{sha}\n")
    assert find_drift(tmp_path) == []
    _write(tmp_path, ".github/workflows/ci.yml", "env:\n  BW: 273 # not marked\n")
    assert len(find_drift(tmp_path)) == 1


def test_markdown_marker_covers_its_reflowed_paragraph(tmp_path):
    reflowed = "The older reference was a 24GB\nApple M4 Pro at\n273 GB/s. <!-- historical -->\n"
    _write(tmp_path, "a.md", reflowed)
    assert find_drift(tmp_path) == []


def test_python_marker_covers_only_its_own_line(tmp_path):
    src = (
        "CHIPS = {\n"
        '    "M4 Pro": Chip("x", 64, 273, "c"),  # historical\n'
        '    "M6 Pro": Chip("x", 1, 273, "z"),\n'
        "}\n"
        'REF = "M4 Pro"\n'
    )
    _write(tmp_path, "references.py", src)
    assert find_drift(tmp_path) == [
        "references.py:3: 273",
        "references.py:5: M4",
    ]


def test_yaml_mapping_sibling_is_not_covered(tmp_path):
    _write(tmp_path, "c.yml", "env:\n  OLD: 1 # historical\n  BW: 273 GB/s\n  CHIP: M4 Pro\n")
    assert find_drift(tmp_path) == ["c.yml:3: 273 GB/s", "c.yml:4: M4"]


def test_html_marker_covers_only_its_own_line(tmp_path):
    html = (
        "<ul>\n"
        "  <li>M4 Pro <!-- historical --></li>\n"
        "  <li>a new M4 Max source</li>\n"
        "</ul>\n"
        "<h2>M4 Pro at 273 GB/s</h2>\n"
    )
    _write(tmp_path, "index.html", html)
    assert [h.split(": ")[0] for h in find_drift(tmp_path)] == [
        "index.html:3", "index.html:5", "index.html:5",
    ]


def test_hash_marker_is_not_an_html_marker_and_vice_versa(tmp_path):
    _write(tmp_path, "a.html", "<p>M4 # historical</p>\n")
    _write(tmp_path, "a.py", "X = 'M4'  # <!-- not-it -->\n")
    assert len(find_drift(tmp_path)) == 2


def test_table_without_leading_pipes_is_split_per_row(tmp_path):
    table = "Chip | BW\n--- | ---\nM4 Pro <!-- historical --> | 273 GB/s\nM4 Max | 546 GB/s\n"
    _write(tmp_path, "a.md", table)
    assert find_drift(tmp_path) == ["a.md:4: M4"]


@pytest.mark.parametrize(
    "text",
    ["Chip('Apple X', 64, 273, 'src')", "{'bw': 273, 'mem': 64}", "bw: [273, 546]", "x,273\ny,3"],
)
def test_a_273_next_to_a_comma_is_still_flagged(tmp_path, text):
    _write(tmp_path, "a.txt", text + "\n")
    assert len(find_drift(tmp_path)) == 1


def test_digit_adjacent_commas_and_periods_still_protect(tmp_path):
    _write(tmp_path, "a.txt", "1,273 and 0.273 and 273,5 and 273.4 and 27,3\n")
    assert find_drift(tmp_path) == []


def test_markdown_h1_named_historical_does_not_exempt(tmp_path):
    _write(tmp_path, "a.md", "# historical notes\nM4 here\n")
    assert len(find_drift(tmp_path)) == 1


def test_a_text_file_that_is_not_utf8_is_reported_not_skipped(tmp_path):
    (tmp_path / "FACTS.md").write_bytes(b"an em\x97dash\nM4\n")
    assert find_drift(tmp_path) == ["FACTS.md:1: not valid UTF-8, so it cannot be checked"]


def test_symlinks_are_not_followed(tmp_path):
    _write(tmp_path, "target.txt", "M4\n")
    (tmp_path / "link.md").symlink_to(tmp_path / "target.txt")
    assert [h.split(":")[0] for h in find_drift(tmp_path)] == ["target.txt"]


def test_line_numbers_ignore_unicode_line_separators(tmp_path):
    _write(tmp_path, "a.md", "a\x0cb\u2028c\n\nM4\n")
    assert find_drift(tmp_path) == ["a.md:3: M4"]


def test_a_git_checkout_whose_ls_files_fails_raises(tmp_path):
    (tmp_path / ".git").write_text("not a repository\n")
    with pytest.raises(RuntimeError, match="ls-files"):
        find_drift(tmp_path)


@pytest.mark.parametrize("blank", ["\n\n", "\n \t\n", "\n\xa0\n", "\n\x0c\n"])
def test_marker_does_not_leak_into_the_next_paragraph(tmp_path, blank):
    _write(tmp_path, "a.md", f"old M4 <!-- historical -->{blank}new M4 text\n")
    assert len(find_drift(tmp_path)) == 1


def test_marker_covers_only_its_own_table_row(tmp_path):
    table = (
        "| chip | bw |\n|---|---|\n"
        "| M4 Pro <!-- historical --> | 273 GB/s |\n| M4 Max | 546 |\n"
    )
    _write(tmp_path, "a.md", table)
    assert find_drift(tmp_path) == ["a.md:4: M4"]


def test_marker_covers_only_its_own_list_item(tmp_path):
    items = "- [C4] M4 Pro <!-- historical -->\n- [C22] a new M4 Max source\n- [C23] fine\n"
    _write(tmp_path, "a.md", items)
    assert find_drift(tmp_path) == ["a.md:2: M4"]


def test_marker_covers_a_list_items_indented_continuation(tmp_path):
    _write(tmp_path, "a.md", "- the old M4\n  Pro text <!-- historical -->\n- next\n")
    assert find_drift(tmp_path) == []


def test_yaml_sibling_step_is_not_covered_by_a_marker(tmp_path):
    steps = "- run: echo M4 # historical\n- run: echo 273 GB/s\n"
    _write(tmp_path, "ci.yml", steps)
    assert find_drift(tmp_path) == ["ci.yml:2: 273 GB/s"]


@pytest.mark.parametrize(
    "text",
    ["see page#historical-notes for M4", "## Historical\nM4 here", "wrongly # historically M4"],
)
def test_lookalike_markers_do_not_exempt(tmp_path, text):
    _write(tmp_path, "a.md", text + "\n")
    assert len(find_drift(tmp_path)) == 1


def test_meta_files_are_skipped_exactly_not_by_prefix(tmp_path):
    for rel in ("CLAUDE.md", "docs/HANDOFF.md", "docs/superpowers/plans/x.md"):
        _write(tmp_path, rel, "M4 273 24GB\n")
    for rel in ("docs/other.md", "CLAUDE.md.orig", "docs/HANDOFF.md.bak"):
        _write(tmp_path, rel, "M4\n")
    assert sorted(h.split(":")[0] for h in find_drift(tmp_path)) == [
        "CLAUDE.md.orig", "docs/HANDOFF.md.bak", "docs/other.md",
    ]


@pytest.mark.parametrize("name", [".env", ".env.local", ".env.example", ".envrc", "prod.env",
                                  "a.pem", "id.key"])
def test_env_and_key_files_are_never_opened(tmp_path, name):
    _write(tmp_path, name, "M4 273 24GB\n")
    assert [p.name for p in scan_files(tmp_path)] == []
    assert find_drift(tmp_path) == []


def test_binary_vendored_and_oversized_files_are_skipped(tmp_path):
    (tmp_path / "x.bin").write_bytes(b"\xff\xfe M4 \x00")
    _write(tmp_path, ".venv/lib/a.py", "M4\n")
    _write(tmp_path, "huge.txt", "M4 " + "x" * 2_100_000)
    assert find_drift(tmp_path) == []


def test_in_a_git_checkout_only_tracked_files_are_scanned(tmp_path):
    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=tmp_path, check=True, capture_output=True,
        )

    git("init", "-q")
    _write(tmp_path, "tracked.md", "an M4 here\n")
    _write(tmp_path, "results/run.json", '{"ttft_ms": 273 }\n')  # untracked, like a local run
    _write(tmp_path, "models/weights/note.txt", "M4\n")
    git("add", "tracked.md")
    assert find_drift(tmp_path) == ["tracked.md:1: M4"]


# ---- the repository ---------------------------------------------------------------------


def test_scan_covers_the_files_that_matter():
    # A vacuous pass (wrong ROOT, empty `git ls-files`) must not look like a clean repo.
    scanned = {p.relative_to(ROOT).as_posix() for p in scan_files(ROOT)}
    for must in ("FACTS.md", "README.md", "SPEC.md", "harness/references.py",
                 "models/registry.yaml", "website/index.html", "pyproject.toml"):
        assert must in scanned, f"{must} is not being scanned"
    for never in ("CLAUDE.md", ".env", ".env.example", "docs/HANDOFF.md"):
        assert never not in scanned


def test_repo_has_no_unlabelled_hardware_drift():
    assert find_drift(ROOT) == []


# ---- README and FACTS agree on the numeric table cells ----------------------------------


def _readme() -> str:
    return (ROOT / "README.md").read_text()


def _facts_section(start: str, end: str) -> str:
    text = (ROOT / "FACTS.md").read_text()
    return text[text.index(start) : text.index(end)]


BANDWIDTH = re.compile(r"(\d+(?:\.\d+)?)\s*GB/s")


def test_readme_bandwidths_are_the_published_m6_figures():
    m6_table = _facts_section("**Apple M6", "**Apple M4")
    published = {float(n) for n in BANDWIDTH.findall(m6_table)}
    assert published == {153.0, 170.0}, "FACTS §4 M6 table changed; update this test"
    stated = {float(n) for n in BANDWIDTH.findall(_readme())}
    assert float(reference_bandwidth_gb_s()) in stated, "README must state the reference bandwidth"
    assert stated <= published, f"README states bandwidths FACTS §4 does not: {stated - published}"


ROW = re.compile(
    r"^\| (E4B|12B|26B A4B|31B) \| (4-bit|8-bit) \| [~≈]([\d.]+) GB[^|]*\| [~≈](\d+) tok(?:ens)?/s",
    re.MULTILINE,
)
EXPECTED_ROWS = {
    ("E4B", "4-bit"), ("E4B", "8-bit"), ("12B", "4-bit"), ("12B", "8-bit"),
    ("26B A4B", "4-bit"), ("31B", "4-bit"),
}


def test_readme_table_cells_match_the_registry_and_roofline():
    rows = ROW.findall(_readme())
    assert {(v, r) for v, r, _, _ in rows} >= EXPECTED_ROWS, (
        "README 'Roofline ceiling' table changed shape: rows must read "
        "'| E4B | 4-bit | ~4.0 GB ... | ~42 tok/s ceiling ... |' (update this regex if reworded)"
    )
    bandwidth = reference_bandwidth_gb_s()
    for variant, rung, weight_gb, cell in rows:
        spec = get_variant(variant.replace(" ", "-"))
        quant = {"4-bit": "four_bit", "8-bit": "eight_bit"}[rung]
        # Weight memory uses total parameters (the MoE trap); the read-bound ceiling uses active.
        assert abs(weight_memory_gb(spec["params_total_b"], quant) - float(weight_gb)) < 0.1, (
            f"{variant} {rung}: README ~{weight_gb} GB"
        )
        read_params = spec.get("active_params_b") or spec["params_total_b"]
        ceiling = roofline(read_params, quant, bandwidth).tokens_per_sec_ceiling
        assert abs(ceiling - int(cell)) < 1, (
            f"{variant} {rung}: README ~{cell}, derived {ceiling:.2f}"
        )
