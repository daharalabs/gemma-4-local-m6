# S6 Bench + Report + Memory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the bench trustworthy and prove it end to end: a memory sampler whose "spill" means what the design says (#20), a bench integration test and results envelope that exercise the real code path (#21), a fake-runtime `bench -> results.json -> verdict -> plots` e2e in CI (#22), and the first real E4B INT4 result that validates and reproduces (#23).

**Architecture:** `harness/memory.py` grows swap, memory-pressure and Metal signals behind injectable probes (so ubuntu CI can test them); `harness/bench.py` validates the envelope before the long run, wraps load, warm-up, iterations and the concurrency ramp in the memory sampler, writes the median with stdev, and takes an injectable hardware runner; `results/SCHEMA.md` goes to 1.2 with a golden fixture; the analysis readers get the guards the e2e exposes; the real run writes `results/m6-32gb/`.

**Tech Stack:** Python 3.12 (uv), psutil, mlx-lm 0.32.2 (local only), pytest, matplotlib (CI gains the `analysis` extra).

**Spec:** `docs/superpowers/specs/2026-12-14-m6-capstone-design.md` §5, §6, §9 (Spill, Measurement protocol, results layout); issues #20-#23 (one-line bodies, no comments); HANDOFF "For S6 (#20) spill definition".

## Global Constraints

- CI installs core + dev only, no Metal, no mlx: `harness/*` must import without `mlx`/`mlx_lm` (lazy imports). Real runs are local only and their results are the evidence. Fake-runtime output goes to tmp paths, never `results/` (`bench.main` refuses).
- Honesty rule: every number is [PUBLISHED], [MEASURE] (committed results file + reproduce command) or [DERIVED]. No invented tokens/sec, ms/token or memory figures. The fake's timings are synthetic test inputs. Evidence files under `results/*.txt` are drift-scanned: never paste raw tool output; run `pytest tests/regression` on them.
- Coverage ratchet: each PR that adds tests sets `fail_under` and `BASELINE_COVERAGE_FLOOR` to `floor(total %)`. Now 77. Never lower. `git add` new files before running pytest (drift test scans tracked files). Write sizes as "24 GB"; no `M4`, bare `273`, `24GB`.
- Spill (design §9, verbatim): "observed swap increase or memory-pressure rise during the run, reported next to peak RSS and the Metal recommended working set (when MLX exposes it). Physical memory alone is not the line."
- Measurement protocol (design §9, verbatim): "One fixed prompt, 128 new tokens, 5 iterations after 1 warm-up, context 4096, plugged in, Low Power Mode off, other apps closed, 60 s cooldown between rungs. All runs are kept in the file; the headline is the median with stdev." S6 is done when "a real E4B INT4 file validates, its reproduce command re-runs, and a second run lands within the file's own stdev."
- Never run `pytest -m e2e` in CI (the `-m` replaces the default `not hardware`): CI runs plain `pytest --cov`; e2e tests here are CI-safe and `hardware` ones are marked.
- Any new `os.environ` read is mirrored in `.env.example`. None is planned. Never read `.env`.
- Rulings made in this plan (all recorded in HANDOFF): (1) all GB are decimal (bytes / 1e9) in code and files; the 32 GB Mac is 34.4 GB decimal and the file says so; (2) the headline `value` of a latency/throughput run is the **median** over iterations, `stdev` the sample standard deviation (design says median; code wrote the mean); (3) schema 1.1 -> **1.2** (memory fields, median, `derived` documentation); (4) results files are `results/m6-32gb/<variant>-<runtime>-<detail>.json` with `<runtime>` = the `--runtime` value (`mlx`, `llamacpp`) and `<detail>` = the format only (`int4`, `int8`, `bf16`, `Q4_K_M`...), so `E4B-mlx-int4.json`, not `E4B-mlx-mlx-int4.json`; MLX `--quant-detail` values lose their `mlx-` prefix; (5) no silent 32 GB fallback: an unreadable memory size gives `null` and a warning.
- Real-run preconditions (Task 4): other local jobs stopped, plugged in, Low Power Mode off, swap not already heavy (it is about 18 GB used at planning time, so this is likely to need Sourav). The run records the conditions it observed in the file. The agent never kills processes it did not start.

## Review Focus

1. Swap is already high at the start (about 18 GB used at planning time): spill must use the increase over the run's own start, from the peak, so a baseline of used swap, or the OS freeing swap mid-run, neither fakes nor hides a spill (Task 1).
2. psutil swap counters wobble: the tolerance for "increase" is a recorded constant in the reading (`swap_tolerance_gb`), not a hidden threshold (Task 1).
3. `hw.memsize` or the pressure sysctl unreadable (non-macOS, CI): no 32 GB fallback; `limit_gb` and `pressure_*` are `null`, a warning is emitted, and `spilled` still comes from swap alone (Task 1).
4. The model lives in another process (attached llama-server): RSS would be the client only; the reading must say `rss_scope` so nobody reads 0.3 GB as the model's footprint (Task 1).
5. A run whose generations produce no tokens gives NaN: `report.write` must refuse it rather than write `NaN` (invalid JSON), and the verdict/plots must not crash on a missing `tokens_per_sec` or ceiling (Tasks 2, 3).
6. A `fake` run's JSON handed to `when_local_wins` or `plots` must be flagged as synthetic, not read as a result (Task 3).

---

### Task 0: Plan PR (docs)

**Files:** Create `docs/superpowers/plans/2026-12-14-s6-bench-report-memory.md` (this file).

- [ ] **Step 1:** Issue `docs: S6 bench, report and memory plan` (milestone "S6 Bench + report + memory", label `type:docs`), branch `docs/<n>-s6-plan`, commit, `ruff check .`, gitleaks, push, PR `docs(plans): S6 bench, report and memory plan` with `Closes #<n>`, CI, Sonnet-high cold review, merge.

---

### Task 1: Issue #20, memory sampler and spill definition

**Branch:** `feat/20-memory-sampler-spill`. **PR title:** `feat(memory): spill is observed swap increase or pressure rise`.

**Files:** Modify `harness/memory.py`, `harness/bench.py` (limit helper, sampler wiring, early envelope, window), `harness/runtimes/base.py` (`memory_pids`), `harness/runtimes/llamacpp_runtime.py`, `results/SCHEMA.md` + `harness/report.py` (version 1.2, `derived.memory` documented, median wording), `tests/regression/test_schema_version.py`; Test `tests/unit/test_memory_sampler.py`, `tests/unit/test_bench_memory_limit.py` (rewrite), `tests/integration/test_memory_sampler_live.py`.

**Interfaces:**
- Produces in `harness/memory.py`:
  - `MemoryReading(peak_rss_gb: float, rss_scope: str, metal_peak_gb: float | None, metal_recommended_working_set_gb: float | None, memory_total_gb: float | None, limit_gb: float | None, limit_source: str, headroom_gb: float | None, swap_start_gb: float, swap_peak_gb: float, swap_increase_gb: float, swap_tolerance_gb: float, pressure_start: int | None, pressure_peak: int | None, spilled: bool, samples: int)`. `rss_scope` is `"process-tree"` or `"client-only"`; `limit_source` is `"detected"`, `"what-if"` or `"unavailable"`.
  - `MemorySampler(pids: Sequence[int] | None = None, interval_s: float = 0.1, limit_gb: float | None = None, limit_source: str = "unavailable", memory_total_gb: float | None = None, rss_scope: str = "process-tree", swap_tolerance_gb: float = 0.1, swap_probe=psutil.swap_memory, pressure_runner=sysctl, metal_probe=metal_stats)`; a context manager that takes a sample on enter, a final sample on exit, and `reading()`.
  - `metal_stats() -> tuple[float | None, float | None]`: (peak GB since start, recommended working set GB) via a lazy `import mlx.core`; `(None, None)` when mlx is absent. It resets the Metal peak counter on enter.
  - `spilled = swap_increase_gb > swap_tolerance_gb or (pressure_peak is not None and pressure_start is not None and pressure_peak > pressure_start)`; `swap_increase_gb = max(0, swap_peak - swap_start)`; `headroom_gb = limit_gb - (peak RSS or Metal peak, whichever is larger)` when `limit_gb` is known, else `None`. Pressure is `sysctl kern.memorystatus_vm_pressure_level` (1 normal, 2 warn, 4 critical), `None` when unreadable.
  - `memory_limit(arg: float | None, runner=sysctl) -> tuple[float | None, float | None, str]` returning `(limit_gb, memory_total_gb, source)`: an explicit what-if wins (`"what-if"`; must be `> 0`, else `ValueError`); else `hw.memsize / 1e9` (`"detected"`); else `(None, None, "unavailable")` plus a `UserWarning`. Replaces `bench._memory_limit_gb`.
- Produces `Runtime.memory_pids() -> list[int]` (default `[]`); `LlamaCppRuntime` returns the spawned process pid, else `[]` (an attached server is not ours); bench adds `--server-pid` (int, optional) for the attached case and sets `rss_scope="client-only"` when a llama.cpp run has no server pid.
- Consumes the existing `psutil` dependency; unchanged: `spill_context_length` (kept, still a [DERIVED] helper, units now documented decimal).

- [ ] **Step 1: Failing unit tests** (`test_memory_sampler.py`, fake probes, no real sleeping beyond a few ms): swap increase is `peak - start` (start 18 GB, peak 18.05 GB with tolerance 0.1 is not a spill; peak 18.5 GB is); swap falling mid-run gives increase 0 and no spill; a pressure rise from 1 to 2 is a spill, 2 to 2 is not, `None` pressure never decides; spill from swap works with pressure unreadable; `limit_gb is None` gives `headroom_gb is None` and `limit_source == "unavailable"`; `memory_limit(None, runner)` returns `memsize/1e9` (34.359738368 for 32 GiB) and `"detected"`, an explicit 24.0 returns `"what-if"`, unreadable memsize returns `None` and warns (no 32.0), `0` and negative raise; Metal probe `(None, None)` leaves the fields `None`, a probe returning `(20.0, 26.8)` fills them and raises headroom's peak; the final sample on exit catches a peak that rose after the last interval; `rss_scope` passes through; the reading's `samples >= 2`.
- [ ] **Step 2:** `git add`; run; expected FAIL (new API missing). Rewrite `test_bench_memory_limit.py` for `memory_limit` (the old test pinned the 32 fallback; it is replaced, not extended).
- [ ] **Step 3:** Implement `memory.py` as specified; add `Runtime.memory_pids`, `LlamaCppRuntime.memory_pids`.
- [ ] **Step 4:** Rerun PASS. **Mutation check:** compare `peak > start` as absolute `peak > tolerance`; drop the final sample; use `end - start`; fall back to 32; ignore pressure; each red; revert.
- [ ] **Step 5: Bench wiring + schema.** Wrap `runtime.load`, the warm-up, the iterations and the concurrency ramp in the memory sampler (power stays around the iterations only); build the sampler with `runtime.memory_pids()` plus `--server-pid`; validate the envelope (`capture_env`, `env.validate(require_bandwidth=True)`) **before** loading the model and set `power_source` afterwards; write `derived.memory` from the reading; `report.py` schema_version `"1.2"`; `results/SCHEMA.md`: changelog 1.1 -> 1.2, document `derived.memory`, `derived.roofline`, `derived.concurrency`, `derived.cost_crossover` as written, `peak_rss_gb` meaning, decimal GB, and that `value` is the median; update `tests/unit/test_report_schema.py` and `test_schema_version.py` (1.2). Integration test `test_memory_sampler_live.py`: a real `MemorySampler` around allocating about 200 MB in a bytearray in this process reads a peak at least that large, `rss_scope == "process-tree"`, and `spilled` is a bool (do not assert False: the machine's swap is its own business).
- [ ] **Step 6:** `ruff check .`, `pytest --cov`, ratchet both floors, commit, gitleaks, PR `Closes #20`, loop.

---

### Task 2: Issue #21, bench orchestration integration test

**Branch:** `test/21-bench-orchestration`. **PR title:** `test(bench): end-to-end orchestration with the fake runtime and the real envelope`.

**Files:** Modify `harness/bench.py` (median headline, injectable hardware runner, NaN guard use), `harness/report.py` (`Report.write` refuses non-finite values); Create `tests/regression/golden/results_fake_e4b.json`, `tests/regression/test_results_golden.py`; Test `tests/integration/test_bench_orchestration.py`.

**Interfaces:**
- Produces: `run_bench(args, runner=sysctl) -> Report` and `main(argv=None, runner=sysctl) -> int` (the runner reaches `capture_env`, `detect_hardware`, `memory_limit`, `resolve_bandwidth`); `_agg` returns `Aggregate(value=median, stdev, n)` ignoring NaN; `Report.write` raises `IncompleteEnvelopeError`-family `ValueError("non-finite value in run <metric>")` for NaN/inf in any run (the JSON is written with `allow_nan=False`).
- Consumes: Task 1's `MemorySampler`, `memory_limit`, `Runtime.memory_pids`.

- [ ] **Step 1: Failing tests** (`test_bench_orchestration.py`, `integration`): with `FakeRuntime`, a canned `runner` (chip "Apple M6", 32 GiB), `PowerSampler` made inert by patching `shutil.which`, and the REAL `MemorySampler`/`capture_env`/`Env.validate`/`Report.write`: the file written by `main` parses as JSON; `env` carries chip, runtime `"fake"`, `runtime_version "fake-1.0"`, bandwidth 170 and `unified_memory_gb 32`; the fake saw exactly `1 + iters` generate calls (one warm-up, then iterations) and the warm-up used `max_tokens=8`; `n_iters == iters`; `tpot_ms` value is the median (a runtime with timings making median != mean proves it) and `stdev` the sample stdev; `peak_rss_gb` present; `derived.memory` has every Task 1 key; the envelope is validated before `load` (a runtime whose `version()` is `"unknown"` fails with `load` never called); `--iters 0` and a runtime that yields zero tokens do not write NaN: `main` exits non-zero and writes no file; `--out` parent dir is created.
- [ ] **Step 2:** `git add`; run; expected FAIL (mean, no runner, NaN written).
- [ ] **Step 3:** Implement.
- [ ] **Step 4: Golden and schema snapshot.** `test_results_golden.py` generates a report with the fake (volatile fields normalised: `written_at`, `python`, `os`, memory numbers, swap) and compares with `golden/results_fake_e4b.json`; a second test snapshots the key set at each level (`env`, `runs[]`, `derived.memory`, `derived.roofline`) so a schema change must touch the golden and `SCHEMA.md` together (the test reads `schema_version` from both).
- [ ] **Step 5:** Rerun PASS. **Mutation check:** mean instead of median; no warm-up call; validate after the run; `allow_nan=True`; drop `derived.memory`; each red; revert.
- [ ] **Step 6:** `ruff check .`, `pytest --cov`, ratchet, commit, gitleaks, PR `Closes #21`, loop.

---

### Task 3: Issue #22, fake-runtime e2e in CI

**Branch:** `test/22-fake-e2e`. **PR title:** `test(e2e): bench to results.json to verdict to plots with the fake runtime`.

**Files:** Modify `.github/workflows/ci.yml` (install `.[analysis,dev]`; every action stays SHA-pinned), `tests/regression/test_ci_workflows.py` (if it pins the install line), `analysis/when_local_wins.py` (guards), `analysis/plots.py` (guards, lazy matplotlib is NOT needed once CI installs it); Test `tests/e2e/test_fake_pipeline.py` (`pytestmark = pytest.mark.e2e`), `tests/unit/test_when_local_wins.py`, `tests/unit/test_plots.py`, `tests/regression/test_ci_installs_analysis.py`.

**Interfaces:**
- Consumes: `bench.main(argv, runner)` (Task 2), `analysis.when_local_wins.main/verdict`, `analysis.plots.main`.
- Produces: `verdict(data)` prefixes `"SYNTHETIC RESULT (runtime 'fake'): not a measurement."` when `env.runtime == "fake"`, raises `ValueError` for a `schema_version` it does not know, and prints "n/a" instead of crashing when `tokens_per_sec`, `ceiling` or `peak_rss_gb` is missing; `plots` skips a missing ceiling and labels fake files "(synthetic)" in the figure title.

- [ ] **Step 1: Failing tests.** e2e: `bench.main([... --runtime fake --out <tmp>/fake.json], runner=canned)` -> read the JSON -> `when_local_wins.main(["--results", path])` returns 0 and its text starts with the synthetic banner and contains Latency, Privacy, Cost and Efficiency sections -> `plots.main([path, "--out-dir", tmp])` returns 0 and writes the three PNGs (non-empty, PNG magic bytes). Unit: `verdict` with `tokens_per_sec` missing does not raise; unknown `schema_version` raises; fake banner present; a memory-spill reading is mentioned in the verdict (new line under Efficiency: peak, swap increase, spilled yes/no, from `derived.memory`); plots with no ceiling still writes the tpot figure. Regression: `ci.yml` installs `.[analysis,dev]` (so the e2e cannot be silently skipped in CI), and no workflow step mentions `mlx`.
- [ ] **Step 2:** `git add`; run; expected FAIL.
- [ ] **Step 3:** Implement the guards; edit `ci.yml` (one line) and update `test_ci_workflows.py` if needed. Plot output goes to `--out-dir` only (never into the `analysis/` package).
- [ ] **Step 4:** Rerun PASS locally with matplotlib; use `pytest.importorskip("matplotlib")` only in the unit test of plots helpers, never in the e2e. **Mutation check:** drop the banner; drop the tps guard; accept any schema_version; each red; revert.
- [ ] **Step 5:** `ruff check .`, `pytest --cov`, ratchet (analysis goes from 0% to covered), commit, gitleaks, PR `Closes #22`, loop. Confirm the CI jobs actually ran the e2e (look for the test name in the job log).

---

### Task 4: Issue #23, first real E4B INT4 result (hardware, local) and close S6

**Branch:** `feat/23-first-real-int4-result`. **PR title:** `feat(results): first real E4B INT4 result on the M6`.

**Files:** Create `harness/conditions.py`, `results/m6-32gb/E4B-mlx-int4.json`, `results/m6-32gb/E4B-mlx-int4-repeat.json`, `results/s6-e4b-int4-run.txt`, `tests/unit/test_conditions.py`, `tests/unit/test_compare.py`, `tests/regression/test_committed_results.py`, `tests/e2e/test_real_e4b_int4.py` (`hardware`); Modify `harness/bench.py` (default `--out`, `--quant-detail` names, conditions into `derived.conditions`), `harness/compare.py` (create: `within_stdev`), `Makefile`, `scripts/run_full_ladder.sh`, `README.md`, `.gitignore` (confirm `results/m6-32gb/*.json` is not ignored; add `!results/m6-32gb/*.json` if needed), `docs/HANDOFF.md`, `docs/ROADMAP.md`.

**Interfaces:**
- Produces: `conditions.observe(runner=...) -> dict` with `ac_power: bool | None`, `low_power_mode: bool | None`, `swap_used_gb: float`, `other_llama_servers: int`, `free_disk_gb: float` (from `pmset -g batt`, `pmset -g`, psutil, `pgrep`; every key `None` when unreadable, never guessed), recorded as `derived.conditions`; `bench --require-quiet` exits non-zero before measuring when `ac_power is False`, `low_power_mode is True` or `other_llama_servers > 0`. `compare.within_stdev(a: dict, b: dict, metric: str) -> bool` is `abs(a.value - b.value) <= a.stdev`; CLI `python -m harness.compare <a.json> <b.json>`.
- Default `--out` becomes `results/m6-32gb/<variant>-<runtime>-<detail>.json`; `--runtime fake` still refuses `results/`.

- [ ] **Step 1: Failing tests** (CI-safe): `conditions.observe` with canned `pmset`/`pgrep` output (AC power, LPM off, one llama-server; unreadable cases give `None`); `--require-quiet` refusals; `within_stdev` boundaries; the default `--out` naming (`E4B-mlx-int4.json`, `E4B-llamacpp-Q4_K_M.json`); `test_committed_results.py` (regression): every `results/m6-32gb/*.json` has the current `schema_version`, passes `Env.validate()`, has no run with `runtime == "fake"`, only `MEASURE` labels, all values finite, `derived.memory` and `derived.conditions` present, and the repeat file is within the first file's own `tpot_ms` stdev. Hardware e2e (`hardware`, skipped without `models/build/E4B-mlx-int4`): a tiny real run (`--iters 2 --max-tokens 16`) into tmp validates.
- [ ] **Step 2:** `git add`; run; expected FAIL.
- [ ] **Step 3:** Implement; update Makefile (`DETAIL ?= int4`, `OUT` default under `results/m6-32gb/`), `run_full_ladder.sh` details (`int4`/`int8`/`bf16`), README snippets and layout text.
- [ ] **Step 4 (needs Sourav):** Before the run, show Sourav the preconditions and wait for "go": other jobs stopped (check `pgrep -fl llama-server`, `sysctl vm.swapusage`, `df -h .`), plugged in, Low Power Mode off, other apps closed. Do not kill anything. Run with `--require-quiet`:
  `python -m harness.bench --model ./models/build/E4B-mlx-int4 --variant E4B --runtime mlx --quant four_bit --quant-detail int4 --iters 5 --max-tokens 128 --require-quiet` (the fixed prompt is the default). Then wait 60 s and run it again with `--out results/m6-32gb/E4B-mlx-int4-repeat.json`. No sudo: `power_source` stays `null`, no cost crossover (S7 decides powermetrics).
- [ ] **Step 5:** `python -m harness.compare results/m6-32gb/E4B-mlx-int4.json results/m6-32gb/E4B-mlx-int4-repeat.json` must report both `tpot_ms` and `tokens_per_sec` within the first file's stdev. If not, do not edit anything to make it pass: report the numbers, the observed conditions and the swap/pressure readings to Sourav and decide together (a re-run on a quieter machine, or an honest note). `results/s6-e4b-int4-run.txt`: `[MEASURE]` header, machine, versions, the exact commands, the conditions observed, the two files' headline values copied from them, the compare result; no raw logs.
- [ ] **Step 6:** HANDOFF: State "S6 complete, next S7 issue #24", merged list, gotchas (the five rulings, the `memory` fields, `--require-quiet`, results naming, what the memory sampler does and does not see, the roofline/KV caveats left for S7+, stale items). ROADMAP rows #20-#23 `done, PR #<n>`. `ruff check .`, `pytest --cov`, ratchet, commit, gitleaks, PR `Closes #23`, loop, then stop. Do not start S7.

---

## Self-review

- Spec coverage: spill definition and Metal working set -> Task 1; "tested end to end against the fake runtime including warm-up, iterations and the results envelope" -> Task 2; "bench to results.json to verdict to plots runs in CI" -> Task 3; "validates, re-runs, second run within stdev", regression and hardware e2e -> Task 4; measurement-protocol gaps (median, warm-up, conditions, layout) -> Tasks 2 and 4; schema snapshot/golden (design §5 Regression) -> Task 2.
- Left standing on purpose (named in HANDOFF, not S6 scope): the roofline's KV term and E4B's sliding-window/shared-KV geometry, `context_len` meaning, the concurrency ramp's rounding and thread-safety questions, `PowerSampler` without sudo, the unsourced cost defaults (S7), `spill_context_length`'s flat overhead allowance.
- Names are used identically across tasks (`MemorySampler`, `MemoryReading`, `memory_limit`, `Runtime.memory_pids`, `run_bench(args, runner)`, `conditions.observe`, `compare.within_stdev`).
- Proportion: four code tasks; tests are named by behaviour, bodies left to the implementer.
