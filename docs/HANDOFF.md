# Handoff

Read this first in every session, then the issues of your milestone (`docs/ROADMAP.md`), then `CLAUDE.md`.
Update this file in your session's last PR.

## State
**S1 complete; next: S2** (M6 retarget), first issue **#4** "Verify and cite M6 bandwidth, re-read prices
and Gemma facts, bump READ_DATE". Issues #4-#7 are S2; the full list is in `docs/ROADMAP.md`.

Merged in S1: baseline import (direct to `main`), PR #45 lint/test layout/coverage floor (issue #1),
PR #46 GitHub Actions CI (issue #2), PR #47 scaffolding (issue #3), then branch protection switched on.

Open for Sourav (design §10): machine price, currency and electricity rate for the cost verdict (blocks
S7); where, if anywhere, the deck is published (needed at S11).

What exists after S1: public repo `sourav-dhar/gemma-4-local-m6`; protected `main` (8 required checks,
strict, admins enforced, linear history, squash only); ruff clean; test layout and markers; coverage
floor 14 (measured baseline 14.63%); CI (lint, 2x2 test matrix, secrets, links, PR title); PR and issue
templates; all 44 milestone issues filed; `.env.example`.

## Gotchas
- **Python 3.12 only locally** (`uv`), system Python 3.15 is not used. No `mlx` extra on CI.
- **`powermetrics` needs sudo**; whether to run one measurement is decided in S7.
- **Apple's 170 GB/s for M6 is unverified.** S2 must re-read it on apple.com and cite it in FACTS before pinning.
  The claim to check: 170 GB/s for the 24 GB and 32 GB configs, 153 GB/s for the 16 GB config (this Mac has 32 GB).
- **Lint reflow split text across lines:** the `--memory-limit-gb` "24GB" help text in `harness/bench.py`
  and the M4 Max row in `harness/references.py` now span several lines. The S2 drift test must not be line-based.
- Files that name the banned strings (M4 / 273 / 24GB) as meta-text and must be allow-listed by the S2 drift test:
  `CLAUDE.md`, `docs/HANDOFF.md`, `docs/ROADMAP.md`, `docs/review-prompt.md` and everything under `docs/superpowers/`.
- `SPEC.md` line 25 still says `.env.example` names `GEMINI_API_KEY`; no code reads it, so `.env.example` omits it
  (design §3). Fix SPEC.md when retargeting it in S2. `website/index.html` still links to the upstream
  `VizuaraAI/capstone-gemma-4-local` repo for "View on GitHub" (S2 or S10).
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
