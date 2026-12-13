# S1 Bootstrap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task (one session, native). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the unversioned starter directory into a public GitHub repo with a green, protected `main`, a test layout, CI gates, issue/PR scaffolding, and every later milestone already filed as issues, so S2–S16 can each start cold.

**Architecture:** The starter is imported once as a direct baseline commit (exempt from the issue rule). Everything after it goes issue → branch → PR → CI → Sonnet review → squash-merge, in this order: lint/test-layout PR, CI PR, branch protection switched on, scaffolding PR (the first PR to run under protection).

**Tech Stack:** git, `gh` (logged in as `sourav-dhar`), `uv` + Python 3.12, pytest, pytest-cov, ruff, GitHub Actions, gitleaks.

**Spec:** `docs/superpowers/specs/2026-12-14-m6-capstone-design.md` (read §3, §5, §6, §9 first).

## Global Constraints

- Repo: `sourav-dhar/gemma-4-local-m6`, **public**, default branch `main`, squash merges only, delete branch on merge, Apache-2.0 LICENSE kept.
- Python 3.12 pinned via `.python-version` and `uv`; package minimum stays `>=3.11`; CI matrix = {ubuntu-latest, macos-latest} × {3.11, 3.12}, installing `.[dev]` only (never the `mlx` extra).
- Never read, print, cat, source or grep **values** out of `.env`. `.env` must never be tracked. Use the `gh` keyring login, not tokens in `.env`.
- Git identity for commits: user `sourav-dhar`, email `<numeric id>+sourav-dhar@users.noreply.github.com` (id from `gh api user --jq .id`). Do not put any personal email in git history.
- Commit trailer: `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`. PR bodies end with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`. Conventional Commits.
- Model rule (overrides Sourav's global default for this repo): per-PR review = fresh **Sonnet, high effort** (`model: "sonnet"`, `effort: "high"`); the whole-project review (S16) = Opus high. Execution subagents = Sonnet high.
- Honesty rule from FACTS §0 applies to every file: no fabricated tokens/sec, ms/token or memory numbers.

### The PR loop (every task below that says "run the PR loop")

1. Issue exists (created in Task 2) and the PR body has `Closes #<n>`.
2. Branch `<type>/<n>-<slug>`; test-first; local `ruff check .` and `pytest` green before pushing.
3. Open PR with the template (after Task 6) or a body of: what / why / test evidence / reproduce command.
4. Wait for CI (`gh pr checks <n> --watch`), once Task 4 has merged.
5. Spawn a **fresh Sonnet-high subagent** with `docs/review-prompt.md` plus the PR number; it returns findings in full. Post them verbatim as `gh pr review <n> --comment --body "<heading: AI review (Sonnet)> …"`.
6. Fix material findings (correctness, test gap, honesty-rule, secret) and answer the rest in-thread. Maximum **two** review rounds; a re-review is only needed if a fix changed behavior.
7. `gh pr merge <n> --squash --delete-branch` when CI is green; then `git switch main && git pull`.

## Review Focus

1. A secret or `.env` entering history or CI logs, via the baseline commit, a PR, or a debug print. Tests: `test_env_not_tracked`, CI gitleaks job, pre-push pattern grep (Task 1).
2. A machine with no MLX / no Metal (every CI runner) failing at import or collection. Test: `test_imports_without_mlx` (Task 3).
3. `hardware` tests running on CI or on a plain `pytest`. Test: `test_pytest_defaults_deselect_hardware` (Task 3).
4. Coverage floor missing, or set above what the baseline achieves so the first PR fails. Test: `test_coverage_floor_configured` (Task 3); CI step enforces it (Task 4).
5. Required-check names in branch protection not matching the job names, leaving `main` effectively unprotected. Verified by `gh pr view --json mergeStateStatus` showing `BLOCKED` on a red/pending PR (Task 5).

---

### Task 1: Baseline import and public repo

**Files:**
- Create: `docs/review-prompt.md`
- Modify: none in the starter (import as-is)

**Interfaces:**
- Produces: `main` on GitHub with the starter + design + plan + `docs/review-prompt.md`; remote `origin`; git identity configured in this clone.

- [ ] **Step 1: Resolve identity.** `ID=$(gh api user --jq .id)`; `git init -b main`; set local `user.name sourav-dhar` and `user.email "${ID}+sourav-dhar@users.noreply.github.com"`.
- [ ] **Step 2: Verify `.env` is ignored and nothing sensitive is staged.** Run `git add -A && git status --short`; `.env` must not appear. Run `git ls-files | grep -E '(^|/)\.env$'` → no output. Run `git grep -nIE '(github_pat_|ghp_|gho_|sk-ant-|sk-proj-|sk-or-|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|gsk_|lsv2_|tvly-|KGAT_|AIza[0-9A-Za-z_-]{30,}|AQ\.Ab8)' -- . ':!.env'` on the **staged** tree (`git grep --cached`) → no output. If `gitleaks` is installed also run `gitleaks detect --no-git --source .` Expected: no findings. Stop and report if anything matches; never print the match value.
- [ ] **Step 3: Write `docs/review-prompt.md`** — the standing prompt for a per-PR reviewer: "You are reviewing PR #N cold. Read the linked issue, `docs/superpowers/specs/2026-12-14-m6-capstone-design.md` §5 and §9, then `gh pr diff N`. Check, in order: correctness bugs; missing or weak tests (including the layer: unit/integration/e2e/regression); honesty-rule violations (any invented number, any M4/273/24GB outside allowed historical text); secrets or `.env` handling; scope creep beyond the issue. Never read `.env`. Return every finding in full with file:line, severity (material / minor), and the concrete failing scenario. No praise padding."
- [ ] **Step 4: Commit in two commits.** `chore: import Gemma 4 local starter as baseline` (everything except `docs/`), then `docs: add M6 capstone design, S1 plan and review prompt`. Both end with the Co-Authored-By trailer.
- [ ] **Step 5: Create and push.** `gh repo create sourav-dhar/gemma-4-local-m6 --public --description "Gemma 4 on Apple M6: quantization ladder + benchmark harness, measured not asserted" --source=. --remote=origin --push`. Expected: `gh repo view sourav-dhar/gemma-4-local-m6 --json visibility,defaultBranchRef` shows `PUBLIC` and `main`.

### Task 2: Repo settings, labels, milestones, all issues

**Files:**
- Create: `docs/issues.tsv` (scratch input, columns: `milestone<TAB>labels<TAB>title<TAB>acceptance`), later folded into `docs/ROADMAP.md` by Task 6.

**Interfaces:**
- Produces: milestones `S1`…`S16`; labels `type:feat type:fix type:chore type:docs type:test review:final hardware`; one issue per row below, numbered in creation order. **S1 issues are created first** so PR-A/B/C can close them.

- [ ] **Step 1: Settings.** `gh repo edit sourav-dhar/gemma-4-local-m6 --enable-squash-merge --disable-merge-commit --disable-rebase-merge --delete-branch-on-merge --enable-issues --add-topic gemma --add-topic mlx --add-topic llama-cpp --add-topic apple-silicon --add-topic quantization --add-topic benchmark`.
- [ ] **Step 2: Labels and milestones.** Create the labels above and one milestone per session `S1 Bootstrap … S16 Final review` using `gh label create` and `gh api repos/{owner}/{repo}/milestones -f title=…`.
- [ ] **Step 3: Write `docs/issues.tsv`** with these rows (acceptance = one sentence plus "Test plan: <layers>"; bodies must also say "Part of milestone Sn; see design §6/§9"):

| Milestone | Issues (one each) |
|---|---|
| S1 | lint + test layout + coverage floor; GitHub Actions CI; scaffolding (templates, `.env.example`, CLAUDE.md, HANDOFF, ROADMAP, authorship) |
| S2 | verify and cite M6 bandwidth, re-read prices and Gemma facts, bump `READ_DATE`; injectable hardware detection + `CHIPS` M6 + schema 1.1; retarget registry/references/README/SPEC/website to M6; drift regression test |
| S3 | verify HF repo ids and license access; downloader size check with mocked-hub tests; download E4B |
| S4 | runtime base + fake runtime; MLX runtime (lazy import) with fake-mlx tests; llama.cpp runtime with stub-server tests |
| S5 | E4B multimodal conversion spike + ADR; MLX converter; GGUF converter; ladder orchestrator; AWQ/GPTQ exports with faked deps; build real E4B rungs |
| S6 | memory sampler + spill definition; bench orchestration integration test; fake-runtime e2e in CI; first real E4B INT4 result |
| S7 | concurrency ramp; power sampler and sudo decision; cost crossover with real inputs; real concurrency run |
| S8 | `when_local_wins` verdict with golden files; plots with golden checks |
| S9 | full MLX ladder runs; full GGUF ladder runs; commit curated `results/m6-32gb/`; stretch variants (12B, 26B-A4B, 31B) |
| S10 | README with real M6 numbers; Docker path checked; website updated |
| S11 | Slidev deck (12-slide arc, SPEC §3) |
| S12–S15 | book Part I (ch. 1–4); Part II (5–12); Part III (13–17); Part IV (18–22) |
| S16 | Opus-high whole-repo review; fixes; `v1.0.0` |

- [ ] **Step 4: Create the issues** by looping over the TSV with `gh issue create --title … --body … --label … --milestone …`. Expected: `gh issue list --limit 100 --json number | jq length` equals the row count; S1 rows hold issues #1–#3.

### Task 3: PR-A — lint, test layout, markers, coverage floor (closes S1 issue "lint + test layout + coverage floor")

**Files:**
- Create: `.python-version` (`3.12`), `tests/unit/`, `tests/integration/`, `tests/e2e/`, `tests/regression/` (each with a `.gitkeep` until used), `tests/regression/test_repo_hygiene.py`, `tests/unit/test_import_without_mlx.py`
- Modify: `pyproject.toml`, `requirements.txt` (keep in sync), baseline source files only as far as `ruff check` requires; move the four existing tests into `tests/unit/`

**Interfaces:**
- Produces: `pytest` default run = everything except `hardware`; markers `hardware`, `integration`, `e2e`; `[tool.coverage.report] fail_under = <floor of measured baseline>`; `ruff check .` clean.

- [ ] **Step 1: Create env and baseline numbers.** `uv venv --python 3.12 .venv && uv pip install -e '.[analysis,dev]' pytest-cov`; run `pytest --cov=harness --cov=models --cov=quantize --cov=analysis -q` and record the total; expected 24 passed.
- [ ] **Step 2: Write failing tests.**
  - `test_env_not_tracked` (regression): `git ls-files` contains no path whose basename is `.env`; skips outside a git repo.
  - `test_imports_without_mlx` (unit): with `sys.modules["mlx"] = None` and `"mlx_lm"` likewise, `import harness.runtimes, harness.bench` succeeds.
  - `test_pytest_defaults_deselect_hardware` (regression): parse `pyproject.toml` with `tomllib`; `addopts` contains `--strict-markers` and `not hardware`; markers `hardware`, `integration`, `e2e` registered.
  - `test_coverage_floor_configured` (regression): `[tool.coverage.report].fail_under` is an int `> 0`.
- [ ] **Step 3: Run them to verify they fail** (`pytest tests/regression tests/unit/test_import_without_mlx.py`): the three config tests fail; the import test fails only if `mlx_runtime` imports `mlx` at module top.
- [ ] **Step 4: Implement.** Add `pytest-cov` to the `dev` extra; set `addopts = "-q --strict-markers -m 'not hardware'"`, `testpaths = ["tests"]`, the three markers; `[tool.ruff.lint] select = ["E","F","I","UP","B"]` (line length stays 100; lint only, no `ruff format`); `[tool.coverage.run] source = ["harness","models","quantize","analysis"]` and `[tool.coverage.report] fail_under = <floor of Step 1 total>`, `exclude_also = ["pragma: no cover"]`. Make `mlx` imports lazy in `harness/runtimes/mlx_runtime.py` if Step 3 shows they are not. Fix `ruff check .` findings with `--fix` where safe and by hand otherwise; no behavior changes.
- [ ] **Step 5: Verify.** `ruff check .` clean; `pytest --cov` passes and meets the floor; `pytest -m hardware` collects zero errors.
- [ ] **Step 6: Run the PR loop.** Branch `chore/<n>-lint-test-layout`, commit `chore: ruff clean, test layout, markers, coverage floor`. (No CI exists yet; the Sonnet review is the gate for this PR.)

### Task 4: PR-B — GitHub Actions CI (closes S1 issue "GitHub Actions CI")

**Files:**
- Create: `.github/workflows/ci.yml`, `.github/workflows/secrets.yml`, `.gitleaks.toml` (only if the baseline needs an allowlist; prefer none)
- Modify: none

**Interfaces:**
- Produces: required-check names **exactly** `lint`, `test (ubuntu-latest, 3.11)`, `test (ubuntu-latest, 3.12)`, `test (macos-latest, 3.11)`, `test (macos-latest, 3.12)`, `secrets`, `links`, `pr-title`. Task 5 depends on these strings.

- [ ] **Step 1: Resolve action versions.** For `actions/checkout`, `actions/setup-python`, `gitleaks/gitleaks-action` (and the link checker chosen in Step 2) get the latest release tag with `gh api repos/<owner>/<repo>/releases/latest --jq .tag_name` and pin to it; list the resolved versions in the PR body.
- [ ] **Step 2: Write the workflows.** `lint`: `pip install -e '.[dev]'`, `ruff check .`. `test`: matrix as in Global Constraints, `pip install -e '.[dev]'`, `pytest --cov --cov-fail-under` taken from `pyproject.toml` (use `--cov-report=term-missing`; do not hard-code the number). `secrets`: gitleaks over full history (`fetch-depth: 0`). `links`: internal Markdown links only (e.g. lychee with `--offline`). `pr-title`: shell regex `^(feat|fix|chore|docs|test|ci|refactor)(\(.+\))?: .+` on `github.event.pull_request.title`, PR events only. Triggers: `pull_request` and `push` to `main`. No secrets are passed to any job.
- [ ] **Step 3: Verify locally** with `gh workflow list` after push, and by opening the PR: all eight checks must appear and pass (`gh pr checks <n> --watch`). Expected: matrix runs on macOS without Metal and still passes (proves Review Focus 2 in CI).
- [ ] **Step 4: Run the PR loop.** Branch `ci/<n>-github-actions`, commit `ci: add lint, test matrix, secrets, link and title checks`.

### Task 5: Turn on branch protection

**Files:** none (GitHub setting).

**Interfaces:** Consumes the eight check names from Task 4.

- [ ] **Step 1: Apply.** `gh api -X PUT repos/sourav-dhar/gemma-4-local-m6/branches/main/protection` with `required_status_checks: {strict: true, contexts: [<the eight names>]}`, `enforce_admins: true`, `required_pull_request_reviews: null`, `restrictions: null`, `required_linear_history: true`, `allow_force_pushes: false`, `allow_deletions: false`.
- [ ] **Step 2: Verify names match.** `gh api repos/sourav-dhar/gemma-4-local-m6/branches/main/protection/required_status_checks --jq .contexts` equals the eight names, and each name appears in `gh run list --json name` output from Task 4's runs. A direct `git push origin main` must now be rejected; confirm with an empty-diff attempt and record the rejection.

### Task 6: PR-C — scaffolding, handoff and authorship (closes S1 issue "scaffolding")

**Files:**
- Create: `.env.example`, `.github/pull_request_template.md`, `.github/ISSUE_TEMPLATE/feature.yml`, `.github/ISSUE_TEMPLATE/bug.yml`, `CLAUDE.md`, `docs/HANDOFF.md`, `docs/ROADMAP.md`, `tests/regression/test_env_example.py`
- Modify: `pyproject.toml` (authors, Homepage), `README.md` (credit line + CI badge only; M6 text is S2)

**Interfaces:**
- Produces: the cold-start contract every later session uses: `CLAUDE.md` (rules below) and `docs/HANDOFF.md` (current state, next issue, gotchas).

- [ ] **Step 1: Write failing test** `test_env_example_has_names_only`: `.env.example` exists, every non-comment line matches `^[A-Z][A-Z0-9_]*=$` (empty value), and it contains `HF_TOKEN`. Run → fails (file missing).
- [ ] **Step 2: Generate `.env.example` safely.** Extract names only: `grep -oE '^[A-Z][A-Z0-9_]*=' .env | sort -u` into the file (values never shown), then **keep only** `HF_TOKEN=`, `GEMINI_API_KEY=` and `LLAMA_SERVER_URL=` (the names this repo reads); add one comment line per name saying what it is for. Test → passes.
- [ ] **Step 3: Write `CLAUDE.md`** (≤60 lines): project in one paragraph; reference machine = Apple M6, 32 GB, 170 GB/s (pending S2 citation); the PR loop (copy from this plan); model rule (Sonnet-high per-PR reviews, Opus-high at S16, execution Sonnet-high; this overrides any global Opus-xhigh review default); `.env` rule; honesty rule; "start every session by reading `docs/HANDOFF.md` and your milestone's issues; do one milestone; update HANDOFF in your last PR; stop".
- [ ] **Step 4: Write `docs/ROADMAP.md`** from `docs/issues.tsv` (milestone → issue numbers → status) and `docs/HANDOFF.md` (state: S1 done; next: S2, first issue number; gotchas: Python 3.12 only, no `mlx` extra on CI, `powermetrics` needs sudo, Apple 170 GB/s unverified). Delete nothing else.
- [ ] **Step 5: Templates.** PR template sections: Closes #, What/Why, Test evidence (layers run), FACTS/honesty impact, Reproduce command, Review checklist (CI green, Sonnet review posted). Issue templates collect: acceptance criteria, test plan (layers), milestone.
- [ ] **Step 6: Authorship.** `pyproject.toml` authors → `[{ name = "Sourav" }, { name = "Vizuara AI Labs (original starter)" }]`, `Homepage` → the new repo; README gets a one-line credit to the upstream starter and a CI badge. LICENSE unchanged.
- [ ] **Step 7: Run the PR loop** (first PR under protection). Branch `docs/<n>-scaffolding`. Before merging, assert protection works: `gh pr view <n> --json mergeStateStatus` is `BLOCKED` while checks are pending/red and `CLEAN` when green.
- [ ] **Step 8: Close the session.** After merge, confirm: `git status` clean, `main` equals `origin/main`, `gh issue list --milestone "S1 Bootstrap" --state open` empty, `docs/HANDOFF.md` says "S1 complete; next: S2". Then stop; S2 runs in a fresh session.

---

## Self-review (done)

- **Spec coverage:** §6/S1 (init, baseline, public repo, `.env.example`, uv+3.12, ruff, CI, protection, templates, labels, all issues) → Tasks 1–6; §9 gates (coverage baseline floor, lazy mlx import, internal links, secrets, S1 ordering, HANDOFF in last PR, names-only `.env.example`, authorship) → Tasks 3–6. Deck/book issues S11–S15 included in Task 2.
- **Step scan / types:** check names in Task 4 are the exact strings consumed by Task 5; `fail_under` is the single source for the floor (Tasks 3 and 4).
- **Proportion:** the plan is about 1.2× the spec's S1 content because the PR loop is stated once and tasks refer to it.
