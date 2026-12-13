# Gemma 4, fully local — M6 capstone: design

Status: APPROVED by Sourav 2026-12-14, including §7 calls and "go ahead with S1"; deck and book added to scope at his instruction (S11–S15). Autonomy and the public repo are therefore approved for S1; machine price / electricity rate for the cost verdict is still open (S7). Owner: Sourav. Builder: Claude Code, in fresh sessions.

## 1. Intent

Turn the Vizuara "Gemma 4, fully local" starter into Sourav's own, publicly reviewable GitHub
capstone. It must be built **sequentially, one feature per PR**, each with an issue, tests, CI
gates, an independent review and a merge, so the git history itself shows disciplined engineering.
The deliverable stays the one in the README: measured `results/*.json` files (full reproducibility
envelope) and the latency / privacy / cost verdict, **on Sourav's real machine**.

The reference machine changes. Everything that said "24GB Apple M4 Pro, 273 GB/s" becomes:

| Field | Value | Status |
|---|---|---|
| Machine | MacBook Pro (Mac18,1), **Apple M6**, 12 CPU cores (2 Super / 4 Performance / 6 Efficiency), 12 GPU cores | measured by `sysctl` / `system_profiler`, 2026-12-14 |
| Unified memory | **32 GB** | measured |
| Memory bandwidth | **170 GB/s** (M6 with 24/32 GB; the 16 GB config is 153 GB/s) | [PUBLISHED] Apple MacBook Pro tech specs, via search. **Must be re-read on apple.com and cited in FACTS before it is pinned (issue S2).** |
| OS / Python | macOS 27.2.1, Python 3.12 pinned through `uv` (system default 3.15 is not used; MLX wheels for it are unverified) | measured |

## 2. Goals, non-goals, anti-goals

**Goals**
- Every hardware constant is M6 / 32 GB. No M4, 273 GB/s or 24GB left in code, tests, docs or the
  website, except FACTS' labelled historical comparison rows.
- Hardware is **detected at run time** (chip, memory, bandwidth via a cited lookup keyed on chip and
  memory size). The spill line defaults to the detected memory; `--memory-limit-gb` stays as an
  optional what-if (e.g. 24 to emulate the original reference).
- A real E4B ladder (BF16 → INT8 → INT4 on MLX, plus F16 / Q8_0 / Q4_K_M on llama.cpp) measured on
  this Mac, with curated results committed.
- A test pyramid (unit, integration, e2e, regression) and CI that blocks merge on failure.
- The honesty rule is untouched: PUBLISHED with citation, MEASURE with reproduce command, DERIVED
  marked as a ceiling. No fabricated tokens/sec anywhere.

**Non-goals**
- CUDA / NVIDIA runs, AWQ / GPTQ execution (their export scripts stay, tested with faked
  dependencies only; FP8 stays a documented NVIDIA-only note).
- Human reviewers. Reviews are AI reviews and are labelled as such (see §5).

**Anti-goals** (a failure even if the tests pass)
- A merged PR with no linked issue, no CI run, or no review comment.
- Any measured number that cannot be traced to a committed results file plus its reproduce command.
- Any secret in git history (`.env` holds many live keys; it is ignored and a secret scan gates CI).

## 3. Constraints

- Disk: ~262 GB free. Variants: **E4B is mandatory** (all rungs). 12B (8/4-bit), 26B-A4B (4-bit)
  and 31B (4-bit) are stretch goals, run only after E4B is fully merged. Derived fit on 32 GB,
  weights only: E4B all rungs; 12B BF16 ≈ 24 GB (tight, expect spill); 26B-A4B 4-bit ≈ 12.6 GB,
  8-bit ≈ 25 GB (tight); 31B 4-bit ≈ 15.4 GB, 8-bit ≈ 31 GB (does not fit).
- GitHub-hosted runners have no usable Metal GPU, so CI cannot run real MLX or llama.cpp inference.
  Real-hardware tests are marked `hardware` and run locally only; their results are the evidence.
- `powermetrics` needs `sudo`. Measured watts are optional; without them the cost crossover uses an
  explicit `--power-watts` flagged "assumed, not measured" (already how `bench.py` behaves). Sourav
  decides in session S7 whether to run one `sudo` measurement.
- `.env` is private and is never read into a transcript; code reads only the names it needs
  (`HF_TOKEN`). Git operations use the existing `gh` login (`sourav-dhar`), not the PAT in `.env`.
- Licence stays Apache-2.0; the README credits the upstream starter (Vizuara AI Labs).

## 4. Approaches considered

1. **Retarget in place, one PR per feature (chosen).** Import the starter as a baseline commit, then
   change it through reviewed PRs. Keeps authorship honest and the history readable; each retarget
   step is a visible, reviewed diff.
2. Rewrite from scratch against the SPEC. Cleaner code but throws away working, tested modules and
   makes the history look like a dump. Rejected.
3. One big "retarget + tests" PR, then polish. Fastest, but defeats the stated purpose (sequential,
   reviewed, gated). Rejected.

Decided by Sourav: everything targets M6; per-PR reviews by Sonnet only; one Opus (high effort)
review of the whole project at the end; work split into small fresh sessions.

## 5. Engineering workflow (every feature)

1. **Issue** (one per feature, in a milestone, with acceptance criteria and test plan).
2. **Branch** `feat/<issue>-<slug>` from `main`; Conventional Commits; test-first
   (`superpowers:test-driven-development`).
3. **PR** `Closes #<issue>`; template: what/why, test evidence, FACTS impact, reproduce command.
4. **CI gates** (all required by branch protection): `ruff`, unit + integration + fake-runtime e2e on
   Python 3.11 and 3.12 (ubuntu and macos-latest), coverage floor (start 85% on non-`hardware`
   code, ratcheted up), secret scan, markdown link check, FACTS↔registry↔README drift tests.
5. **Review:** a fresh Sonnet (high effort) subagent reviews the diff cold, with no author context
   beyond the issue, and posts a PR review comment headed "AI review (Sonnet)". Findings are fixed or
   answered in-thread, re-reviewed if material, then the PR is **squash-merged**. GitHub does not let
   an author approve their own PR, so reviews are comments and merge requires green CI, not an approval.
6. **Final:** when every milestone is merged, one **Opus (high effort)** review of the whole repo,
   its findings filed as issues and fixed through the same PR loop, then tag `v1.0.0`.

**Test layers**
- *Unit:* pure logic (roofline, memory, cost, registry, report envelope, hardware lookup, arg parsing).
- *Integration:* modules together with fakes: a fake runtime, a stub llama-server over local HTTP,
  faked `subprocess` for converters, mocked Hugging Face hub, temp dirs.
- *E2E:* (a) CI-safe: `bench → results.json → verdict → plots` driven by the fake runtime;
  (b) `hardware`-marked, local only: a tiny real E4B run.
- *Regression:* golden `results.json` fixtures and schema snapshot; roofline golden values for the
  M6; a drift test that fails if "M4", "273" or "24GB" reappear outside allowed historical text.

## 6. Sessions (each starts fresh; GitHub issues are the memory)

Every session: read `docs/HANDOFF.md` plus its own issue, do **one** milestone through the full PR
loop, then update `docs/HANDOFF.md` (what merged, what is next, gotchas) and stop. No session
depends on this conversation.

| # | Milestone | Outcome |
|---|---|---|
| S1 | Bootstrap | `git init`, baseline import commit, GitHub repo (public, `sourav-dhar`), `.env.example`, `uv` + Python 3.12, ruff, CI skeleton, branch protection, PR/issue templates, labels, **all milestone issues created** |
| S2 | M6 retarget | Verify bandwidth on apple.com; FACTS, registry, references, README, website say M6; hardware detection module; drift regression test |
| S3 | Registry + download | Verify HF repo ids (gated, uses `HF_TOKEN`), size check, mocked-hub tests; download E4B |
| S4 | Runtime layer | Base interface, fake runtime, MLX and llama.cpp runtimes tested with fakes and a stub server |
| S5 | Quantization ladder | MLX and GGUF converters tested with faked subprocess; real E4B rungs built on this Mac |
| S6 | Bench + report + memory | Fake-runtime e2e in CI; first real E4B INT4 `results.json` that passes `Env.validate()` |
| S7 | Concurrency, power, cost | Ramp tested against stub server, then run for real; decision on `sudo` powermetrics |
| S8 | Analysis + plots | Verdict and charts with golden-file regression tests |
| S9 | Full measured ladder | E4B all rungs, MLX and GGUF; curated results committed; stretch variants if time allows |
| S10 | Docs, Docker, website | README with real M6 numbers, Docker path checked, website (SPEC §2) updated with measured M6 results |
| S11 | Slide deck | Slidev deck, 12-slide arc from SPEC §3, numbers only from committed M6 results; builds to a static dist |
| S12 | Book, Part I | Chapters 1–4 (SPEC §4), every figure and number traced to FACTS or a results file |
| S13 | Book, Part II | Chapters 5–12 (quantization ladder) |
| S14 | Book, Part III | Chapters 13–17 (harness) |
| S15 | Book, Part IV | Chapters 18–22 (when local wins), book build and reader check |
| S16 | Final review + release | Opus-high whole-repo review (code, website, deck, book), fixes, `v1.0.0` |

The deck and book come after S9 on purpose: they quote measured M6 numbers and must not contain any
invented cell. Each is built through the same issue → PR → CI → Sonnet review loop. Tooling follows SPEC
(Slidev for the deck; a static two-surface reader for the book, the exact generator chosen in the S11/S12
plan). The external "decks hub" card in SPEC §3 is delivered as a hub-ready folder; publishing to a hub
Sourav controls is a separate go from him.

## 7. My calls (not yet agreed — please check)

- Repo name `gemma-4-local-m6`, **public**, under `sourav-dhar`.
- Curated M6 results are **committed** under `results/m6-32gb/` (an exception to the starter's
  `results/*.json` ignore), because they are the graded artifact. Scratch runs stay ignored.
- Coverage floor starts at 85% and ratchets; squash merges only; no required approvals (CI only).
- Python 3.12 via `uv`; CI also runs 3.11 (the package's declared minimum).
- Spill line = detected memory (32 GB); 24 GB survives only as a what-if flag.

## 8. Left to the builder

Exact CI YAML, test file layout, fake-runtime design, coverage tooling, issue wording, and the
Apple spec citation text (to be taken from apple.com when read).

## 9. Builder-check resolutions (my calls, marked; Sourav's two answers are in §10)

**Rules that win.** Sourav's per-project instruction beats his global "reviews use Opus xhigh":
per-PR review = Sonnet high, final review = Opus high. The repo's `CLAUDE.md` (written in S1) states this,
so every fresh session sees it. Execution subagents stay Sonnet high.

**Gates and granularity**
- S1 order: baseline import is pushed straight to `main` (exempt from the issue rule), then a
  lint-cleanup PR, then CI + branch protection, then every later change is issue → PR.
- Coverage floor = the **measured baseline**, written to `pyproject.toml` as `fail_under`, ratcheted up
  in each PR that adds tests. "Hardware code" is excluded by a `# pragma: no cover  # hardware` marker on
  the narrowest branch, never a whole file, plus the `hardware` pytest marker for local-only tests.
- CI installs core + dev only (no `mlx` extra); `mlx_runtime` imports `mlx` lazily so collection
  works on ubuntu. Link check covers internal links only; external citations are checked by hand in S2 and S10.
- Each deliverable is its own issue and PR (S2 is several PRs). `docs/HANDOFF.md` is updated in the
  session's last PR. `docker build` is checked locally in S10 only; no deploy (Vercel/Pages) in scope, HTML edits only.

**Hardware contract (S2)**
- Detection is injectable (`detect_hardware(runner=...)`) so ubuntu CI can test it with canned `sysctl`
  output. Unknown chip or unlisted memory size → bandwidth `None`, a warning, and `--bandwidth-gb-s`
  override; `Env.validate()` refuses a roofline without one. `references.CHIPS` keeps M4 rows as labelled
  historical comparison and adds M6 by memory size (16 GB = 153, 24/32 GB = 170). `results/SCHEMA.md`
  version bumps 1.0 → 1.1; goldens regenerated in the same PR.
- Drift rule: "M4 / 273 / 24GB" is allowed only inside lines carrying a `<!-- historical -->` marker
  or the `references.CHIPS` historical rows; the `--memory-limit-gb` what-if text is allow-listed by name.
  SPEC.md is retargeted, not frozen. A README↔FACTS drift test compares the numeric table cells only.
- S2 also re-reads the API prices and Gemma facts and updates `READ_DATE` (Dec 2026).

**Spill** is defined as *observed swap increase or memory-pressure rise during the run*, reported next to
peak RSS and the Metal recommended working set (when MLX exposes it). Physical memory alone is not the line.
The "tight, expect spill" claims are hypotheses the harness confirms, never asserted.

**Toolchain.** llama.cpp stays the Homebrew install already present (build 12977), its version recorded in
`results.json`; no source builds. MLX lives in the `uv` venv. If `mlx_lm.convert` cannot take multimodal
E4B, S5 starts with a one-hour spike (text-only path or `mlx-vlm`) and records the outcome in an ADR.
If `google/gemma-4-E4B-it` is wrong or gated, S3 falls back to the registry's other id and says so;
all rungs are built locally from the HF weights, with a pre-quantized `mlx-community` build allowed only
as a labelled cross-check.

**Measurement protocol (fixed before S6).** One fixed prompt, 128 new tokens, 5 iterations after 1 warm-up,
context 4096, plugged in, Low Power Mode off, other apps closed, 60 s cooldown between rungs. All runs are
kept in the file; the headline is the median with stdev. Layout: `results/m6-32gb/<variant>-<runtime>-<detail>.json`
(README updated to match). S6 is done when a real E4B INT4 file validates, its reproduce command re-runs,
and a second run lands within the file's own stdev.

**Housekeeping.** `.env.example` names come from a names-only extraction (`grep -o '^[A-Z_]*='`), never values;
gitleaks runs in CI over full history. Authorship: Sourav added as author; Vizuara attribution and Apache-2.0
LICENSE kept, Homepage points to the new repo. Reviewer limits: at most two review rounds per PR; a finding is
"material" if it is a correctness, test-gap or honesty-rule issue.

## 10. Needs Sourav before S1 / S7

1. ~~Autonomy and the public repo~~ — approved 2026-12-14 ("approved, go ahead with S1"). Sessions may create the repo, push, and squash-merge their own PRs once CI is green and the Sonnet review is answered.
2. Machine price, currency and electricity rate for the cost verdict (blocks S7; defaults are assumed otherwise).
3. Where, if anywhere, the deck is published (SPEC's "decks hub") — not needed until S11.
