# CLAUDE.md: rules for every session in this repo

**Project.** Sourav's public capstone: a Gemma 4 quantization ladder plus benchmark harness
(MLX and llama.cpp), measured on his own Mac, ending in a latency / privacy / cost verdict, a
Slidev deck and a book. Imported from the Vizuara AI Labs starter (Apache-2.0). Design:
`docs/superpowers/specs/2026-12-14-m6-capstone-design.md`. Plan history: `docs/superpowers/plans/`.

**Reference machine.** Apple M6, 32 GB unified memory, 170 GB/s bandwidth. The 170 GB/s figure is
[PUBLISHED]: Apple's 14-inch MacBook Pro tech-specs page, cited as FACTS §4 [C21], read 2026-12-14
(16 GB config is 153 GB/s). The page shows no publication date; cite it with the read date.

## Start and stop of a session
Read `docs/HANDOFF.md`, then your milestone's issues (`docs/ROADMAP.md` lists them). Do **one**
milestone through the PR loop, update `docs/HANDOFF.md` in your last PR, then stop.

## The PR loop (every change, no exceptions after the baseline commit)
1. An issue exists; the PR body has `Closes #<n>`.
2. Branch `<type>/<n>-<slug>` from `main`; test-first (TDD: watch the test fail); run `ruff check .`
   and `pytest --cov` locally. Secret scan (`brew install gitleaks`): before each commit run
   `gitleaks git --pre-commit --staged --redact --no-banner`; before pushing run
   `gitleaks git --redact --no-banner --log-opts="origin/main..HEAD"`. Conventional Commits; the PR title must match
   `feat|fix|chore|docs|test|ci|refactor(scope)?: ...` (CI `pr-title` enforces it).
3. Open the PR from `.github/pull_request_template.md`.
4. Wait for CI: `gh pr checks <n> --watch`. Required checks: `lint`, `test (ubuntu-latest|macos-latest, 3.11|3.12)`,
   `secrets`, `links`, `pr-title`. `main` is protected: no direct pushes, squash merges only.
5. A fresh **Sonnet, high effort** subagent reviews cold (`docs/review-prompt.md` + PR number) and
   returns findings in full; post them verbatim with `gh pr review <n> --comment`, headed "AI review (Sonnet)".
6. Fix material findings (correctness, test gap, honesty rule, secret); answer the rest in-thread.
   At most two review rounds; re-review only if a fix changed behavior.
7. `gh pr merge <n> --squash --delete-branch` once CI is green, then `git switch main && git pull`.

## Model rule (overrides any global "reviews use Opus xhigh" default for this repo)
Per-PR review: Sonnet, high effort. The whole-project review in S16: Opus, high effort.
Execution subagents: Sonnet, high effort. Reviewer call: `model: "sonnet"`, `effort: "high"`.

## Git identity and trailers
Commit as `sourav-dhar` with the noreply email `<numeric id>+sourav-dhar@users.noreply.github.com`
(`gh api user --jq .id`); never put a personal email in history. Commits end with
`Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`; PR bodies end with
`🤖 Generated with [Claude Code](https://claude.com/claude-code)`.

## Secrets
Never read, print, cat, source or grep `.env`; it holds live keys and is git-ignored. Use the
`gh` keyring login for Git, not tokens. `.env.example` lists names only. Do not log or echo
environment values. gitleaks gates CI over full history.

## Honesty rule (FACTS.md section 0)
Every number is [PUBLISHED] (with a citation), [MEASURE] (with a reproduce command and a committed
results file) or [DERIVED] (marked as a ceiling). Never invent tokens/sec, ms/token or memory figures.
"M4", "273" and "24GB" may appear only as labelled historical comparison.

## Practicalities
- Python 3.12 via `uv` (`uv venv --python 3.12 .venv`, then `uv pip install -e '.[analysis,dev]'`);
  package minimum is 3.11. CI installs `.[analysis,dev]` (matplotlib for the e2e), never the `mlx` extra, so importing must work without MLX.
- Plain `pytest` skips `hardware` tests; run CI's exact command with `pytest --cov` (the floor is
  `fail_under` in `pyproject.toml`). Ratchet: a PR that adds tests sets `fail_under = floor(total %)` and
  raises `BASELINE_COVERAGE_FLOOR` in `tests/regression/test_repo_hygiene.py` to match; never lower either.
  Design §9 (floor = measured baseline) overrides the "85%" in §5 and §7. Test layers: `tests/{unit,integration,e2e,regression}`.
- Real runs are local only (no Metal on CI) and their results are the evidence.
