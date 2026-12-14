# Handoff

Read this first in every session, then the issues of your milestone (`docs/ROADMAP.md`), then `CLAUDE.md`.
Update this file in your session's last PR.

## State
**S3 complete; next: S4** (Runtime layer), first issue **#11** "Runtime base interface and fake runtime".
Issues #11-#13 are S4; the full list is in `docs/ROADMAP.md`.

Merged in S3: PR #59 (issue #8: `models/download.py` probes every registry id with `HfApi.auth_check`, `--check`,
fallback ids, gated wrap; FACTS [C22]), PR #60 (issue #9: free-disk check from the hub's file sizes), PR #62 (issue
#61, the code for #10: `verify_local` and `--verify`), and the PR that carries this file (issue #10: the real E4B
download, evidence in `results/s3-e4b-download.txt`). Also merged this session: PR #55 (CLAUDE.md now says 170 GB/s is
[PUBLISHED], FACTS [C21]) and PR #57 (the S3 plan).

The E4B weights are on Sourav's disk at `models/weights/E4B` (16.0 GB, verified against the hub's file list,
git-ignored). Nothing else is downloaded: 12B, 26B-A4B and 31B are stretch goals (design §3) for after E4B is fully merged.

Open for Sourav (design §10): machine price, currency and electricity rate for the cost verdict (blocks
S7); where, if anywhere, the deck is published (needed at S11).

What exists after S3: public repo `sourav-dhar/gemma-4-local-m6`; protected `main` (8 required checks,
strict, admins enforced, linear history, squash only); ruff clean; coverage floor 43 (measured 43.5%; both
`fail_under` and `BASELINE_COVERAGE_FLOOR` are 43); CI (lint, 2x2 test matrix, secrets, links, PR title); all 44 milestone
issues (#1-#44) plus #48 and the S3 extras (#54, #56, #61); the M6 reference machine everywhere, with M4 only as labelled
historical comparison.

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
- **Hugging Face access (S3, done).** The five Gemma 4 repos are public and Apache-2.0 (FACTS [C22], read 2026-12-14), so a
  token is optional. `huggingface_hub` reads `HF_TOKEN`, else the login from `hf auth login`; nothing loads `.env`.
  `huggingface_hub>=0.34` is the pin (`auth_check` and the `hf` CLI exist from 0.34, and `transformers<5.0` caps the hub
  below 1.0, so never pin `>=1.0` while the `export` extra has that cap). Still stale: `website/index.html` (~lines 254-255,
  369) says gated/`.env`; S10 (#36) owns it. `SPEC.md:25` says the code reads `HF_TOKEN` itself (it is `huggingface_hub`).
- **Downloader contract.** `python -m models.download`: `--variant`, `--check` (exit 1 only if E4B is unreachable), `--verify`
  (compares each file's exact size with the hub's list; extra local files ignored; no hash). Exit codes: 0 ok; 1 `--check`
  E4B unreachable; 2 not enough free disk (also argparse usage errors); 3 no reachable repo id; 4 gated repo; 5 `--verify`
  found missing or truncated files; 6 hub unreachable during `--verify`. `ALLOW_PATTERNS` includes `*.jinja` (the chat
  template, which S4-S6 need). Free-disk rule: refuse when `free < (expected - already) * 1.10`; the 10% margin is a ruling
  (the design has no free-disk rule). `already` is every byte under the target, including `.cache/huggingface/**` (partials and hub
  metadata, a few KB); the post-download check ignores `.cache`. A plain download that hits a non-gated hub or network error
  still ends in a traceback (Python exit 1); only `--verify` maps those (exit 6). If any matching hub file lacks a size, the expected size falls back (all or nothing) to the BF16
  estimate and prints `size source: bf16-estimate`. `--verify` without `--revision` compares against hub HEAD.
- **Deferred from S3:** the pre-quantized `mlx-community` cross-check (design §9, allowed only as a labelled cross-check) belongs to S5.
- **Tests for the hub** build exceptions with `cls.__new__` because `GatedRepoError(...)` needs a live HTTP response; a gated
  repo is `GatedRepoError`, a subclass of `RepositoryNotFoundError`, so catch it first. `model_info` succeeds for gated repos
  (use `auth_check`). The `hardware` test needs network and the 16 GB local copy (`pytest -m hardware tests/integration/test_e4b_weights.py`).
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
