# Handoff

Read this first in every session, then the issues of your milestone (`docs/ROADMAP.md`), then `CLAUDE.md`.
Update this file in your session's last PR.

## State
**S8 complete; next: S9** (Full measured ladder), first issue **#30** "Full MLX ladder runs".
Issues #30-#33 are S9; the full list is in `docs/ROADMAP.md`.

Merged in S8: PR #93 (the S8 plan, issue #92), PR #95 (#28: the verdict starts with what limits the evidence and is pinned by golden
files) and the PR that carries this file (#29: plots draw from tested series, check the schema and mark spilled runs). No schema bump.

Merged in S7: PR #87 (the S7 plan), PR #88 (#24: concurrency ramp, schema 1.3), PR #89 (#25: powermetrics parser and sampler, `--power`,
schema 1.4), PR #90 (#26: cost crossover with user-supplied, sourced inputs, schema 1.5) and the PR that carries this file (#27: the first
real llama.cpp concurrency run, `results/m6-32gb/E4B-llamacpp-Q4_K_M-concurrency.json`, and the `reasoning_content` fix).

Merged in S6: PR #81 (the S6 plan, issue #80), PR #82 (#20: memory sampler, spill definition, schema 1.2), PR #83 (#21: bench
orchestration test, golden, schema snapshot), PR #84 (#22: fake-runtime e2e in CI, `.[analysis,dev]` in `ci.yml`), and the PR
that carries this file (#23: conditions, `--require-quiet`, `harness.compare`, the first real INT4 result and its repeat).
Earlier: S5 merged PRs #71-#79 (the ladder and the six real E4B rungs).

The E4B weights are on Sourav's disk at `models/weights/E4B` (16.0 GB, verified against the hub's file list,
git-ignored). Besides the E4B weights, the only other download is the labelled mlx-community cross-check in `models/build/crosscheck-gemma-4-e4b-it-4bit` (5.2 GB, not a rung). 12B, 26B-A4B and 31B are stretch goals (design §3) for after E4B is fully merged.

Cost inputs (Sourav, 2026-12-18; he said they may be public): machine 272000 INR; electricity 7.70 to 9.29 INR/kWh from TERC Tariff
Order FY 2026-27 page 189 (slab 2 or slab 4, plus FPPPAS 0.77; https://terc.tripura.gov.in/sites/default/files/documents/TERC%20Tariff%20Order%20for%20FY%202026-27.pdf); 91.9857 INR per USD (RBI/FBIL, 1 pm 16 Dec 2026, read from the RBI home page https://www.rbi.org.in/, which is not a permalink: a later `--units-per-usd-source` needs a dated reference-rate page or a screenshot). S9 #32 curates `results/m6-32gb/`: replace or drop the spilled concurrency file there. They are not in any
results file yet, because no measured or sourced wattage exists (see Gotchas). Open for Sourav (design §10): where, if anywhere, the
deck is published (needed at S11).

What exists after S8: public repo `sourav-dhar/gemma-4-local-m6`; protected `main` (8 required checks,
strict, admins enforced, linear history, squash only); ruff clean; coverage floor 97 (both
`fail_under` and `BASELINE_COVERAGE_FLOOR` are 97; 97.08% measured); CI (lint, 2x2 test matrix, secrets, links, PR title); all 44 milestone
issues (#1-#44) plus #48 and the extras (#54, #56, #61, #64, #68, #70, #78, #80); the M6 reference machine everywhere, with M4 only as labelled
historical comparison.

## Gotchas
- **The first real result is under memory pressure (read before quoting it).** `results/m6-32gb/E4B-mlx-int4.json` and
  `...-repeat.json` follow the protocol (5 x 128 tokens after 1 warm-up, repeat within the first file's stdev) but both report
  `spilled: yes`: memory pressure rose 1 -> 2 in each, the repeat saw a 1.9 GB swap increase, with about 17 GB of swap already
  in use and other local jobs resident (an operator observation; the repeat also started at load average 5, and the 60 s idle swap reading in the evidence file is an unrecorded observation). The within-stdev
  criterion is met on the numbers only. Throughput (about 18 tok/s as a median-gap rate, about 15 tok/s as a mean-gap rate, against a 42.5 tok/s derived ceiling) may be depressed by that, and the gaps within the first iteration range 4x to 5x from fastest to slowest.
  `results/s6-e4b-int4-run.txt` has the conditions. **S9 must re-run the ladder on a machine with the other jobs stopped and swap
  quiet before any number is published as a headline.** Never ask Sourav to kill jobs silently: ask.
- **Schema 1.2 and the six rulings (S6).** `value` is the median (stdev is the sample stdev), every iteration is in `iterations`; memory
  readings are decimal GB (`env.unified_memory_gb` stays the GiB-rounded label); a missing `hw.memsize` gives `null`, never 32 GB;
  files are `results/m6-32gb/<variant>-<runtime>-<detail>.json` with `<detail>` the format only (`int4`, `Q4_K_M`); the warm-up
  uses the measured prompt and `max_tokens`; observations live under top-level `observed` (memory, conditions) and
  `protocol`, not `derived`. `report.write` refuses NaN/infinity (`NonFiniteError`), writes atomically, keeps the file mode.
- **The spill rule and its limits** (`harness/memory.py`, `results/SCHEMA.md`): spill = swap rise above the running minimum beyond
  `swap_tolerance_gb` (0.1, provisional: one 60 s idle window showed 0.000 GB wobble, recorded in `results/s6-e4b-int4-run.txt`, which is no basis to change it) or pressure
  rising from level 1. Swap and pressure are system-wide (cannot tell whose pages moved); a dip-and-return counts as a rise;
  loading is inside the window; macOS compresses before it swaps, so a compressor-bound run can show neither signal (compressor
  segments and `kern.memorystatus_level` are recorded, never decide); RSS usually excludes Metal buffers, so the Metal peak is
  recorded and headroom is an upper bound; a client-only or unreadable RSS gives no headroom and no `peak_rss_gb` run.
- **Running a measurement:** `python -m harness.bench ... --require-quiet` refuses unless AC power, Low Power Mode off, pressure 1
  and no other llama-server (unknown counts as not quiet); `observed.conditions` records them for every run; other jobs (eval
  Pythons, VMs) are NOT detected. `python -m harness.compare a.json b.json` checks a repeat against the first file's stdev (files of different rung/runtime/version are refused). `bench` refuses to overwrite an existing result without `--force`; with an attached llama-server pass `--server-pid` or `--require-quiet` will count it as another server.
  `scripts/run_full_ladder.sh` now uses `results/m6-32gb/`, `--require-quiet` and a 60 s cooldown between rungs.
- **llama.cpp TTFT:** requests set `cache_prompt: false` and the S7 run proved it for llama-server 1.1.1: the second identical request
  reported `cache_n` 0 (`observed.server.cache_check` in the concurrency file). Re-check it if the llama.cpp build changes.
- **S8 (verdict and plots), read before S9.**
  - **Goldens are fixtures, not results.** `tests/regression/golden/inputs/{spilled_mlx,concurrency_levels,synthetic_cost_assumed,
    synthetic_cost_measured,unknown_failed_ramp}.json` are hand-written (`env.chip` "TEST INPUT machine", labels "TEST INPUT"); `verdict_<name>.txt` and
    `series_<name>.json` are generated from them (`write_goldens()` in `test_verdict_golden.py` and `test_plot_series_golden.py`;
    read the diff). S9 replacing the three committed results cannot break them; only the structural tests
    (`test_committed_results.py`) look at the committed files and must keep passing.
  - **The verdict leads with its limits.** `analysis.when_local_wins.caveats()` prints a `Read first` block (spilled or unknown spill,
    pressure, unreadable or bad start conditions, partial sampler, cache bypass not proven, lower-bound or failed ramp, assumed power,
    a rate at or above its derived ceiling). Unreadable readings are caveats. No block means only that no recorded condition tripped:
    swap and load at the start are printed in the `Conditions at the start` line but not judged (no sourced threshold), and jobs other
    than llama-server are not detected.
  - **The ceiling wording.** `ceiling_position()`: `above` needs `measured - stdev > ceiling` ("the ceiling's inputs do not describe this
    run, cause not established"); within one stdev either side is `within` (no cause); a rate as noisy as itself prints nothing. The
    real Q4_K_M file (42.58 +- 0.30 against 42.5) reads `within`. No sentence attributes a gap to a cause.
  - **Cost lines** always say the power is on-die CPU+GPU+ANE, not wall power, so the electricity cost is understated; a measured-power
    crossover is checked against `observed.power.status`. With no committed power or cost figure, the real-data verdict says "no cost
    crossover" and prints no dollar figure.
  - **Plots** draw from `tpot_series`, `tps_ceiling_series`, `concurrency_series`, `cost_series` (plain data, tested and pinned; PNG
    pixels never are). Every row carries the file tag (the stem; a second file with the same stem is `#2`, and one file reached by two
    globs is read once), runtime, `spilled` (true, false or null), slot count and a synthetic mark. A bar is hatched when the run
    spilled or its spill is unknown and labelled with runtime, file and slots; the cost and concurrency charts carry the same
    "not a headline" caution, and the cost chart says the power is on-die, not wall power. A file with an unknown schema or unreadable
    JSON is skipped with a message and the rest still plot. A fourth chart, `concurrency.png`, shows aggregate tok/s and pooled p95
    against the budget (a lower-bound ramp is titled "at least the largest level run"; a failed level is a red band in both panels, even with no data point). The cost chart prints the API read dates and notes (the Flash-Lite retirement note travels with its price) and says machine price and electricity rate are user-supplied.
    `make plots` (output in the git-ignored `analysis/`) over the three committed files draws three bars, one per file: the original
    int4 run, its repeat and the llama.cpp Q4_K_M ramp file, all `spilled: true`; do not quote them as a headline.
  - **Not done in S8, left standing:** the real-data cost verdict needs a measured (`--power sudo` through the `!` prefix) or user-stated
    wattage; nothing was run on hardware in S8. The roofline's 4.0 GB basis is unchanged.
- **S7 (concurrency, power, cost), read before S8 and S9.**
  - **The real concurrency result was not taken on a quiet machine.** `E4B-llamacpp-Q4_K_M-concurrency.json`: swap 22.8 GB in use, a VM
    job running, pressure peaked at 2, `spilled: true`; `--require-quiet` passed because it checks pressure only at the start and checks neither swap, load nor other jobs. Single stream 23.5 ms
    TPOT (42.6 tok/s; from an `-np 8` server on a spilled machine, NOT the E4B Q4_K_M headline); 1, 2, 4, 8 users all within the 50 ms budget, aggregate 41 to 239 tok/s; `max_users_within_budget` 8 is
    `limited_by: levels`, a lower bound. `results/s7-concurrency-run.txt` has the table and the caveats. S9 re-runs it quiet.
  - **llama-server 1.1.1 streams Gemma 4 as `reasoning_content` deltas**, not `content`; the runtime counts both (fixed in #27). A
    reader that counts only `content` sees zero tokens. The model spends all 128 tokens reasoning for the default prompt.
  - **No power reading and no cost crossover exist in any committed file.** Sourav chose no sudo, and no wattage is sourced, so none
    was assumed. A crossover needs `--power sudo` (measured) or a user-stated `--power-watts` (labelled assumed). The real powermetrics
    output format, sudo-child signalling and pipe buffering are still untested.
  - **sudo tickets are per terminal.** `! sudo -v` in the Claude Code prompt did not give the assistant's shell a ticket (`sudo -n true`
    asked for a password). `--power sudo` would need the whole bench command run through `!` right after `sudo -v`, in one line.
  - **Cost has no defaults** (#26): `--electricity-rate`, `--machine-cost`, `--currency` and a source for each are required; a non-USD
    currency also needs `--units-per-usd` and its source; the `0.30` and `1999` defaults are gone, and a regression test bans them.
    `harness.cost` and `make cost` take the same flags. A cost row is labelled "power measured" only when `power_source` starts with
    "measured". On-die power is never called wall power (a regression test scans for it).
  - **Schema 1.5** (1.3 ramp, 1.4 power, 1.5 cost provenance); committed files are never edited; `KNOWN_SCHEMAS` lists all four.
  - **CI's macOS runners** sometimes cancel `test (macos-latest, ...)` after about 15 minutes with 0 steps run; re-run only the failed
    jobs, never bypass the check.
- **Left standing from the S6 reviews:** the roofline's KV term uses one token and ignores E4B's sliding window and shared-KV
  layers; `context_len` is the configured value; the concurrency ramp's rounding and thread-safety; `spill_context_length` is dead code; a probe hanging past the
  sampler's 2 s join could block exit.
- **The ladder (S5).** All six E4B rungs exist in `models/build/` (git-ignored): `E4B-mlx-bf16` 14.96 GB, `E4B-mlx-int8` 7.96 GB,
  `E4B-mlx-int4` 4.23 GB, `E4B-F16.gguf` 15.05 GB, `E4B-Q8_0.gguf` 8.00 GB, `E4B-Q4_K_M.gguf` 5.33 GB (measured, `results/s5-e4b-rungs.txt`).
  They are text-only (ADR 0001: mlx_lm drops the vision/audio towers; no mmproj). Use `quantize.ladder.rung_path()` for names;
  the full MLX rung is **bf16** (not fp16). `python -m quantize.ladder --variant E4B --target mlx|gguf --rungs all|four_bit,...`
  skips finished rungs, builds MLX into `<rung>.partial` and moves it in, GGUF files are atomic inside `gguf_convert`, `--force`
  rebuilds (old rung moved aside, never deleted before the new one is in place), `--disk-margin` (default 1.20) adjusts the
  free-disk check, a failure raises `LadderError` carrying the finished rungs. The estimate is [DERIVED] and is a floor for 4-bit
  rungs only (Q4_K_M measured 5.33 GB against 4.0).
- **GGUF tooling lives in `tools/` (git-ignored).** The convert script is a sparse fetch of llama.cpp commit
  `1579b02545274244eb159d204218d8dfab37baf0` (the Homebrew build 12977) in `tools/llama.cpp`, run by the isolated
  `tools/venv-gguf` (transformers 5.27.1; the script's pinned 4.57.6 cannot read this model's tokenizer config). Run the GGUF
  ladder with `LLAMA_CPP_DIR=tools/llama.cpp LLAMA_CONVERT_PYTHON=tools/venv-gguf/bin/python` (setup commands in
  `results/s5-spike-evidence.txt`). Nothing loads `.env`.
- **Shared, resource-hungry machine.** During S5 the M6 also ran other local jobs (a large `llama-server` and an eval Python):
  swap grew to tens of GB and filled most of the disk, and one `mlx_lm.convert` hit a Metal GPU timeout (a re-run passed). These
  were observed during the session, not recorded in a results file; the committed evidence only shows the free-disk figures the
  ladder printed (58.5 GB, 27.5 GB, 75.6 GB in `results/s5-e4b-rungs.txt`). Before any build or benchmark check `df -h .`,
  `sysctl vm.swapusage`, `pgrep -fl llama-server`. **S6 and later benchmarks must run with those other jobs stopped** (design §9:
  other apps closed), or the numbers are not clean.
- **Fakes encode API beliefs.** The AWQ/GPTQ tests (`awq`, `gptqmodel`, `datasets` fakes) and the MLX converter fake accept any
  keyword arguments; the real signatures were not verified for AWQ/GPTQ (a design §2 non-goal). The `mlx_lm.convert` keyword names
  are pinned by a `hardware`-marked test. Evidence files under `results/*.txt` and `docs/adr/*.md` are drift-scanned: never paste
  raw tool output (llama-quantize's per-tensor `[ n/ N]` progress trips the banned-number regex).
- **Not done in S5, left standing:** the 720-vs-719 GGUF/source tensor count difference was not investigated; tower absence was
  counted on the INT4 output only (other rungs inferred from sizes); `.env.example` gained only the optional `LLAMA_CONVERT_PYTHON`.
- **Runtime layer (S4).** `FakeRuntime` (`harness/runtimes/fake.py`) is deterministic with synthetic timings
  (40, 10, 10, 10, 10 ms): test inputs, never evidence. `bench.main` refuses `--runtime fake` with any `--out` under
  `results/` (casefolded; APFS is case-insensitive). The stub llama-server is `StubLlamaServer` in
  `tests/integration/conftest.py`, exposed as the `stub_llama_server` fixture (conftest is the only import-free way to share
  it: importlib mode, no `__init__.py`); S7's concurrency ramp should reuse it (`tokens`, `send_usage`, `chat_status`,
  `.requests`). CI-safe MLX tests inject a fake `mlx_lm` through `sys.modules`.
- **Attached llama-server has no cold start.** `bench._measure` now reads `runtime.cold_start_seconds` and omits the
  `cold_start_s` run when it is `None` (documented in `results/SCHEMA.md`, no schema bump, no `NaN`). A measured `0.0` is kept.
  `LlamaCppRuntime.close()` now clears `_proc` first, so it is idempotent and reaps a child after a kill.
- **Local venv has the `mlx` extra** (`uv pip install -e '.[mlx]'`: mlx-lm 0.32.2, transformers 5.27.1; resolves with the
  `huggingface_hub>=0.34` pin). CI still installs `.[dev]` only. The real MLX smoke test (`pytest -m hardware
  tests/integration/test_mlx_runtime_real.py`) loaded the raw E4B checkpoint and generated 8 tokens
  (a pass/fail check; no speed figure recorded); S5 #14 decided how the rungs are produced (ADR 0001).
- **Makefile variable is `GGUF`** (`make serve-gguf GGUF=<file.gguf>`); the runtime's error hint now says so.
- **Not covered, left for later:** the full llama.cpp ladder on a quiet machine (S9; S7 ran one rung, Q4_K_M); unknown `--runtime` names
  still fall through to MLX.
- **CI regression tests assume exactly two workflows** (`ci.yml`, `secrets.yml`) and eight required checks. A new workflow
  (S11 deck, S12 book, S16 release) must update `tests/regression/test_ci_workflows.py`, and must not add required checks that
  can never report. CI now installs `.[analysis,dev]` (S6 #22), so plot tests can run there.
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
- **mlx-community cross-check:** done in S5 (`results/s5-mlx-community-cross-check.txt`, labelled cross-check only, not a rung).
- **Tests for the hub** build exceptions with `cls.__new__` because `GatedRepoError(...)` needs a live HTTP response; a gated
  repo is `GatedRepoError`, a subclass of `RepositoryNotFoundError`, so catch it first. `model_info` succeeds for gated repos
  (use `auth_check`). The `hardware` test needs network and the 16 GB local copy (`pytest -m hardware tests/integration/test_e4b_weights.py`).
- **Ignore rules:** `.env.*` is ignored except the literal `.env.example`; a template named `.env.sample` would be ignored.
- **gitleaks must be installed locally** (`brew install gitleaks`); the PR loop uses it before commits and pushes.
- **Settings the repo relies on:** GitHub secret-scanning push protection is enabled on the repo (it covers only provider
  patterns GitHub partners with; run gitleaks locally before pushing). Credit link to the upstream starter:
  `VizuaraAI/capstone-gemma-4-local`; when retargeting `website/index.html`, keep one working credit link.
- **Python 3.12 only locally** (`uv`), system Python 3.15 is not used. No `mlx` extra on CI.
- **`powermetrics` needs sudo.** S7 decided it is opt-in (`--power sudo` runs `sudo -n powermetrics`; Python and the results file stay
  non-root) and ASK Sourav before using it. It has not been run on real hardware yet.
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
