# Handoff

Read this first in every session, then the issues of your milestone (`docs/ROADMAP.md`), then `CLAUDE.md`.
Update this file in your session's last PR.

## State
**S2 complete; next: S3** (Registry + download), first issue **#8** "Verify HF repo ids and license access".
Issues #8-#10 are S3; the full list is in `docs/ROADMAP.md`.

Merged in S2: PR #50 (issue #4: M6 bandwidth cited as FACTS [C21], prices re-read, `READ_DATE` 2026-12-14),
PR #51 (issue #5: `harness/hardware.py`, M6 `CHIPS` rows, schema 1.1), PR #52 (issue #6: registry, references, FACTS,
README, SPEC, website now say M6 / 32 GB / 170 GB/s), and the drift test (issue #7, the PR that carries this file).

Prerequisite for S3 (issues #8-#10): `HF_TOKEN` must be in the process environment (nothing loads `.env`;
sessions never source it), e.g. Sourav exports it or runs `hf auth login`, and has accepted the Gemma license.

Open for Sourav (design §10): machine price, currency and electricity rate for the cost verdict (blocks
S7); where, if anywhere, the deck is published (needed at S11).

What exists after S2: public repo `sourav-dhar/gemma-4-local-m6`; protected `main` (8 required checks,
strict, admins enforced, linear history, squash only); ruff clean; coverage floor 32 (measured 32.4%; both
`fail_under` and `BASELINE_COVERAGE_FLOOR` are 32); CI (lint, 2x2 test matrix, secrets, links, PR title); all 44 milestone
issues (#1-#44) plus #48; the M6 reference machine everywhere, with M4 only as labelled historical comparison.

## Gotchas
- **CI regression tests assume exactly two workflows** (`ci.yml`, `secrets.yml`) and eight required checks. A new workflow
  (S11 deck, S12 book, S16 release) must update `tests/regression/test_ci_workflows.py`, and must not add required checks that
  can never report. CI installs `.[dev]` only: plot tests (S8, issue #29) need `.[analysis,dev]` in `ci.yml` first.
- **Hardware contract (S2, done).** `harness.hardware.detect_hardware(runner=...)` returns chip, memory in GiB
  (`hw.memsize / 2**30`: a 32 GB Mac is 32, not 34) and the published bandwidth for the plain "Apple M6"
  (16 GB = 153, 24/32 GB = 170, FACTS §4 [C21]); "M6 Pro/Max", an unlisted size or a failed `sysctl` give `None` plus a warning.
  `bench --bandwidth-gb-s` overrides it (a differing override warns); with neither, `bench` exits before measuring.
  `results/SCHEMA.md` is 1.1 (changelog inside). `--memory-limit-gb` defaults to the detected memory; a number is a what-if.
- **Drift test** (`tests/regression/test_hardware_drift.py`): scans **git-tracked** files only (a local run sees what CI sees and never
  opens downloaded weights or results; a brand-new file is invisible until `git add`, so `git add` before running pytest). It bans
  `M4` (not SVG `d="M4 ..."`), `273` (alone, before `GB/s`, or next to a non-digit comma, e.g. `Chip(..., 273, ...)`; not `0.273`,
  `1,273`, `273.4`, hash segments) and `24GB` (not `224GB`). A marker covers: in Markdown, its own list item / table row or its
  whole blank-line-separated paragraph (so put a historical sentence in its own paragraph and mark each M4 row/citation);
  in every other file (Python, YAML, HTML) **only its own physical line** (`# historical` after whitespace, or `<!-- historical -->`),
  so every M4 row in `harness/references.py` carries its own `# historical`. Skipped meta files (exact): `CLAUDE.md`,
  `docs/HANDOFF.md`, `docs/ROADMAP.md`, `docs/review-prompt.md`, `docs/superpowers/**`, the test itself. `.env*`, `*.env`, `*.pem`,
  `*.key` and symlinks are never opened; a text file that is not UTF-8 is reported. Write model weight sizes as "24 GB" (with a space).
  Known limits (accepted): `M4` after `/` or `+` and inside CJK text is not seen, a bare `273 ms` is flagged, `d = "M4 .."` with
  spaces is flagged. The README bandwidth and roofline table cells (weights, tok/s ceilings) are checked against FACTS §4 (M6 table),
  the registry and `harness.roofline`; if S10 rewords that README table, update the row regex (its failure message says so).
- **S2 re-reads (2026-12-14).** DeepInfra moved (Gemma 3 12B out $0.15; 27B $0.08/$0.16). Gemini 2.5 Flash-Lite's
  2026-10-16 retirement is **unconfirmed** (not seen on the pricing page). ai.google.dev redirects the Gemma 4 model card to a
  non-Google host; the Gemma 4 facts were checked against the Hugging Face card only. Apple's M6 specs page lists only the
  14-inch and shows no publication date.
- **For S6 (#20) spill definition:** `_memory_limit_gb` silently falls back to 32 when `hw.memsize` is unreadable, the limit is
  GiB-based while `MemorySampler` compares decimal GB, and the line is total RAM, not usable RAM. Fix these there.
- **Left minor from S2 reviews:** a `bandwidth_source` field (detected vs override) would be a schema change; the
  `platform.processor()` chip fallback accepts "arm"/"x86_64" when `sysctl` fails; `bench` has no full happy-path test (S6 #21/#22).
- **website/index.html** still carries the starter's design findings (contrast, hero eyebrow chip); S10 (#36) owns the page.
- **`HF_TOKEN` hints are stale.** `models/download.py` (~line 98) and `website/index.html` (~lines 255, 369) tell users to put the
  token in `.env`, but nothing loads `.env`; fix the message in S3 (#8-#10) / S10. There are no goldens until S8 (issue #5 said "regenerated goldens"; none existed).
- **Ignore rules:** `.env.*` is ignored except the literal `.env.example`; a template named `.env.sample` would be ignored.
- **gitleaks must be installed locally** (`brew install gitleaks`); the PR loop uses it before commits and pushes.
- **Settings the repo relies on:** GitHub secret-scanning push protection is enabled on the repo (it covers only provider
  patterns GitHub partners with; run gitleaks locally before pushing). Credit link to the upstream starter:
  `VizuaraAI/capstone-gemma-4-local`; when retargeting `website/index.html`, keep one working credit link.
- **Python 3.12 only locally** (`uv`), system Python 3.15 is not used. No `mlx` extra on CI.
- **`powermetrics` needs sudo**; whether to run one measurement is decided in S7.
- The four `quantize/*` CLIs' `--help` usage lines now wrap over two lines (docstring edit, no behavior change).
- **Coverage:** CI runs `pytest --cov`; plain `pytest` does not enforce the floor. `-m` on the command
  line replaces the default `not hardware`, so never run `pytest -m e2e` in CI (use `-m "e2e and not hardware"`).
- **Links:** CI runs lychee `--offline --include-fragments --hidden` (macOS is case-insensitive, ubuntu is not,
  so a wrong-case link passes locally and fails in CI). **Secrets:** gitleaks-action scans only the event's
  commit range; a separate CLI step scans the full history.
- Actions are pinned to commit SHAs (bump by hand; no Dependabot, it would open issue-less PRs).
- Tests use `--import-mode=importlib`, so unit and integration tests may share a basename.
- `ruff` is not version-pinned; if a new release breaks `lint` on an untouched PR, pin it in a `chore` PR.
- `.env` is never read in sessions (the harness blocks it). `.env.example` was written from the names in source and a
  regression test keeps it in step with every `os.environ` read; optional names with code defaults are commented out.
