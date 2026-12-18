# S8 Analysis and Plots Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the latency / privacy / cost verdict (#28) and the charts (#29) honest about the data they are given, and pin both with golden checks that survive S9 replacing the committed results.

**Architecture:** `analysis/when_local_wins.py` keeps `verdict(data) -> str` and gains a leading "Read first" caveat block (only when it applies) and a corrected efficiency line. `analysis/plots.py` gains pure series functions (`tpot_series`, `tps_ceiling_series`, `concurrency_series`, `cost_series`) that return plain data; each plot draws from its series, so a golden compares data, never PNG pixels. Goldens live in `tests/regression/golden/` and are built from small hand-written fixtures in `tests/regression/golden/inputs/` (labelled test inputs, not evidence). The three committed results get structural tests only. Readers change, so there is **no schema bump**.

**Tech Stack:** Python 3.12 (uv), pytest, matplotlib (Agg). CI installs `.[analysis,dev]`.

**Spec:** `docs/superpowers/specs/2026-12-14-m6-capstone-design.md` §5 (regression: golden fixtures), §6 (S8 row), §9; FACTS §0, §7, §8, §10; issues #28 and #29 (one-line bodies, no comments, no acceptance criteria beyond "computed from results files and checked against golden fixtures" and "data series are checked against goldens"); HANDOFF "Left standing: `analysis.plots` has no schema check".

## Global Constraints

- CI has no Metal, no llama.cpp, no powermetrics; every S8 test runs on fixtures or the fake runtime. Real results are local only.
- Honesty rule: every number is [PUBLISHED], [MEASURE] or [DERIVED]. No invented tok/s, ms/token, watts or dollars. Fixture values are TEST INPUTS and say so in the file (`"label": "TEST INPUT, not a measurement"` or the fake runtime), never evidence. A verdict never asserts a cost conclusion without the number under it. On-die power is never called wall power (a regression test scans for it).
- No committed result has a power reading or a cost crossover (all three are spilled, none quiet; `observed.power.status` is "off" in the one 1.5 file). The real-data verdict therefore says "no cost crossover". Do not assume a wattage.
- Committed result files are never edited. `KNOWN_SCHEMAS` is `{"1.2","1.3","1.4","1.5"}`; every reader accepts that set and refuses the rest with a message.
- Coverage ratchet: `fail_under` and `BASELINE_COVERAGE_FLOOR` (`tests/regression/test_repo_hygiene.py`) are both 96. A PR that adds tests sets both to `floor(lowest CI total)`; never lower. `git add` new files before running pytest (the drift test scans tracked files).
- Drift test: no `M4`, bare `273` or `24GB` in tracked files outside a marker; goldens under `tests/` are scanned. Write "24 GB". `tests/regression/test_no_unsourced_defaults.py` scans `analysis/*.py` for `0.30` and `1999`.
- Never read `.env`. Never kill a process the agent did not start. CI's macOS runners sometimes cancel after about 15 minutes with 0 steps: re-run the failed jobs, never bypass.
- PR loop per CLAUDE.md: issue, branch `<type>/<n>-<slug>`, test-first (watch it fail), mutation-check, `ruff check .`, `pytest --cov`, gitleaks before commit and before push, PR from the template with `Closes #<n>`, cold Sonnet-high review posted verbatim as "AI review (Sonnet)", at most two rounds, `gh pr merge <n> --squash --delete-branch`, then `git switch main && git pull`. Update `docs/HANDOFF.md` and `docs/ROADMAP.md` in the last PR (#29's), then stop. Do not start S9.

## Review Focus

1. A spilled or not-quiet run must never read as a clean headline: the verdict's first lines say so, and a plot marks the bar (Tasks 1, 2).
2. Measured tok/s at or above the derived ceiling (Q4_K_M: 42.6 against 42.5) must not be called "a gap of real overhead" (Task 1).
3. A file with a crossover but no `inputs.machine_cost_usd`, a concurrency run with no `derived.concurrency`, or an unknown schema must give a message, not a KeyError or "under the None ms/token budget" (Tasks 1, 2).
4. The repeat of one run must not look like a second rung, and an MLX bar must not look like a llama.cpp bar (Task 2: labels carry the runtime and a file tag).
5. Goldens must not break when S9 replaces the committed results, and must not turn fixture numbers into evidence (Tasks 1, 2: inputs are hand-written fixtures).

### Task 0: Plan PR (docs)

**Files:** Create `docs/superpowers/plans/2026-12-18-s8-analysis-plots.md`.

- [ ] Issue #92 `docs: S8 analysis and plots plan`, branch `docs/92-s8-plan`, PR `docs(plans): S8 analysis and plots plan` with `Closes #92`, cold review, merge.

### Task 1: Issue #28, verdict with golden files

**Files:** Modify `analysis/when_local_wins.py`; create `tests/regression/golden/inputs/{spilled_mlx,concurrency_levels,synthetic_cost}.json`, `tests/regression/golden/verdict_{spilled_mlx,concurrency_levels,synthetic_cost}.txt`, `tests/regression/test_verdict_golden.py`; modify `tests/unit/test_when_local_wins.py`, `tests/regression/test_committed_results.py`.

**Interfaces:**
- Produces: `verdict(data: dict) -> str` unchanged in signature. A new `caveats(data: dict) -> list[str]` returns the "Read first" lines (empty when none apply); `verdict` prints them first, under a `Read first` header, after the synthetic banner and before the title's sections.
- A caveat is emitted for: `observed.memory.spilled` true; `observed.conditions` showing pressure peak above 1, AC power false, Low Power Mode true or other llama-servers above 0; `derived.concurrency.limited_by` "levels" or "slots" (a lower bound); a cost crossover whose `power_source` does not start with "measured"; a measured rate at or above the derived ceiling.

- [ ] **Step 1: Write failing tests** in `tests/unit/test_when_local_wins.py`: `test_a_spilled_run_starts_with_a_read_first_block`; `test_a_clean_run_has_no_read_first_block` (the existing five-section test keeps passing); `test_a_measured_rate_at_or_above_the_ceiling_does_not_say_there_is_a_gap` (asserts no "gap is real overhead" and a line saying the ceiling's byte estimate is too low); `test_a_ramp_without_a_concurrency_block_does_not_print_none`; `test_assumed_power_is_a_caveat_and_measured_power_is_not`.
- [ ] **Step 2:** Run them; expected FAIL on the missing block and the "gap" sentence.
- [ ] **Step 3: Implement** `caveats()` and the efficiency wording in `analysis/when_local_wins.py`; guard the budget line when `derived.concurrency` is missing (print the count with "(budget not recorded in this file)").
- [ ] **Step 4:** Write the three fixture inputs (hand-written, schema 1.5 and 1.2, `runtime` real names but a `"_fixture": "TEST INPUT, not a measurement"` top-level key; `synthetic_cost` has a crossover with `power_source` "assumed ..." and a second variant measured) and a `write_goldens()` helper plus `test_verdict_matches_golden[name]`, `test_goldens_are_not_evidence` (each fixture carries the fixture key; no golden is read from `results/`), and `test_verdict_refuses_an_unknown_schema`.
- [ ] **Step 5:** In `tests/regression/test_committed_results.py` add `test_the_verdict_runs_on_every_committed_result` (no crash; a spilled file's verdict starts with the Read first block; no file's verdict mentions a dollar figure or a wattage because none is committed).
- [ ] **Step 6:** Mutation-check: drop each caveat condition and the wording fix; each must fail a test. Set the coverage floor, `ruff check .`, `pytest --cov`, gitleaks, PR `feat(analysis): verdict starts with what limits the evidence, pinned by golden files`, `Closes #28`, review, merge.

### Task 2: Issue #29, plots with golden checks, then close S8

**Files:** Modify `analysis/plots.py`, `Makefile` only if the target list changes, `docs/HANDOFF.md`, `docs/ROADMAP.md`; create `tests/regression/golden/series_{spilled_mlx,concurrency_levels,synthetic_cost}.json`, `tests/regression/test_plot_series_golden.py`; modify `tests/unit/test_plots.py`.

**Interfaces:**
- Produces, each returning plain lists and dicts with no matplotlib objects: `tpot_series(data: list[dict]) -> list[dict]` (label `model quant runtime`, `file` tag, `tpot_ms`, `stdev`, `spilled`, `synthetic`); `tps_ceiling_series(data) -> list[dict]` (measured, ceiling, `above_ceiling` flag); `concurrency_series(data) -> list[dict]` (per file: users, `p95_tpot_ms`, `aggregate_tokens_per_sec`, `budget_ms`, `limited_by`); `cost_series(data) -> dict | None` (first file with a crossover; refuses a crossover with no `inputs.machine_cost_usd` with a clear message instead of a KeyError). `plot_concurrency(data, out_path) -> str | None` is new and writes `concurrency.png`. Every plot function and `main` refuse a file whose `schema_version` is not in `KNOWN_SCHEMAS` (message to stderr, exit 2).

- [ ] **Step 1: Write failing tests** in `tests/unit/test_plots.py`: `test_an_unknown_schema_is_refused_with_a_message`; `test_the_bar_label_carries_the_runtime_and_spilled_marks_it`; `test_two_files_of_the_same_rung_stay_two_bars_with_distinct_tags`; `test_a_crossover_without_machine_cost_is_a_message_not_a_keyerror`; `test_concurrency_plot_is_skipped_without_a_ramp_and_written_with_one`; `test_an_above_ceiling_bar_is_flagged_not_called_a_fraction_of_the_ceiling`.
- [ ] **Step 2:** Run them; expected FAIL (no series functions, no schema check).
- [ ] **Step 3: Implement** the series functions and make each plot draw from its series; add the schema check to `_load`/`main`; add the spilled hatch and the "(spilled)" label; add `plot_concurrency` (aggregate tok/s bars and a p95 line against the budget line) and its `main` output.
- [ ] **Step 4:** Golden series: `test_series_match_golden[name]` builds each series from the same fixture inputs as Task 1 and compares to `tests/regression/golden/series_<name>.json` (floats compared with `pytest.approx`); `test_goldens_are_not_evidence`; a PNG is only checked for existence and the PNG magic bytes (existing tests), never its pixels.
- [ ] **Step 5:** Extend `tests/e2e/test_fake_pipeline.py` only if the fake run gains a concurrency block (it does not, so the e2e keeps three PNGs).
- [ ] **Step 6:** Mutation-check each series field and the schema check. Set the coverage floor, `ruff`, `pytest --cov`.
- [ ] **Step 7: Close S8.** `docs/HANDOFF.md`: State "S8 complete; next S9 (#30)"; add the S8 gotchas (goldens are fixtures; no schema bump; real-data verdict says no cost crossover until a power figure exists; the ceiling-below-observation wording; the S9 re-run replaces the three spilled files and the structural tests, not the goldens, must keep passing); remove "`analysis.plots` has no schema check" from the left-standing list. `docs/ROADMAP.md`: #28 and #29 done with their PR numbers. PR `feat(analysis): plots draw from tested series, check the schema and mark spilled runs`, `Closes #29`, review, merge, then STOP.

## Self-review

- **Spec coverage:** the S8 row ("Verdict and charts with golden-file regression tests") is Tasks 1 and 2; §5 regression goldens, the FACTS §10 three-way verdict and §0 rule 2 (ceiling is not an observation) are covered; #28 and #29 have no further criteria.
- **Names:** `caveats`, `verdict`, `tpot_series`, `tps_ceiling_series`, `concurrency_series`, `cost_series`, `plot_concurrency`, `KNOWN_SCHEMAS`, `write_goldens` are used identically in both tasks; both tasks build goldens from the same `tests/regression/golden/inputs/` fixtures.
- **Left standing (not S8):** the cost verdict on real data needs a measured or stated wattage (S9 or later); the quiet-machine re-run of all rungs is S9; the roofline's 4.0 GB basis is not changed here (no harness or schema change), only how the verdict words it.
- **Proportion:** two feature PRs plus the plan PR; no schema bump; no new dependency.
