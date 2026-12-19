# S9 Full Measured Ladder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure every E4B rung (MLX bf16, int8, int4; llama.cpp F16, Q8_0, Q4_K_M) under the fixed protocol on a quiet M6, with a repeat for each, replace the three spilled results, and commit the curated set with a reproduce command for every file (#30, #31, #32); run the stretch variants only if Sourav says so (#33).

**Architecture:** No harness change is needed to take the runs: `python -m harness.bench` already names its output `<variant>-<runtime>-<detail>.json`, records `observed.conditions` and `spilled`, and refuses to overwrite. The work is (a) a readiness gate before any run, (b) the run commands, fixed here so every file is taken the same way, (c) one evidence text per PR that maps each committed file to its exact command, its conditions and every take (kept or discarded), and (d) the regression tests that today hard-code the three spilled files, rewritten to hold for any quiet re-run.

**Tech Stack:** Python 3.12 (uv), `mlx-lm 0.32.2`, Homebrew llama-server 1.1.1 (build 12977), pytest. Runs are local only; CI has no Metal.

**Spec:** `docs/superpowers/specs/2026-12-14-m6-capstone-design.md` §1, §3, §6 (S9 row), §7, §9 (measurement protocol, layout, spill); issues #30-#33 (one-line bodies, no comments, no acceptance criteria beyond "measured under the fixed protocol with all runs kept in the file", "committed with the layout in the design, each tied to a reproduce command", and "stretch variants run only after E4B is fully merged, any that do not fit reported as not run"); HANDOFF "S9 must re-run the ladder on a machine with the other jobs stopped and swap quiet".

## Global Constraints

- Real runs are local only; their results are the evidence. CI installs `.[analysis,dev]` and has no Metal, llama.cpp or powermetrics; no S9 test needs hardware.
- Honesty rule: every number is [PUBLISHED], [MEASURE] (committed file plus its reproduce command) or [DERIVED]. No invented tok/s, ms/token, watts or dollars. The memory-fit figures in this plan are [DERIVED] (weights-only, file sizes) and are confirmed or refuted only by a file's own `observed.memory`; a "tight, expect spill" claim is a hypothesis, never asserted.
- Protocol (design §9): one fixed prompt, 128 new tokens, 5 iterations after 1 warm-up, context 4096, plugged in, Low Power Mode off, other apps closed, 60 s cooldown between rungs, `--require-quiet`. All iterations stay in the file; the headline is the median with stdev. Output names `results/m6-32gb/<variant>-<runtime>-<detail>.json`; a committed result is never edited; `bench` refuses to overwrite without `--force`.
- Never kill a process the agent did not start; ask Sourav to stop his jobs (a VM, a 35B model server, Python workers, browsers). Never read `.env`. Nothing is run with `sudo` without Sourav's explicit go; `sudo -v` in the `!` prefix gives the assistant's shell no ticket, so a measured-power run is a command Sourav runs himself through `!` in one line (`sudo -v && python -m harness.bench ... --power sudo`).
- Coverage ratchet: `fail_under` and `BASELINE_COVERAGE_FLOOR` are both 97; a PR that adds tests sets both to `floor(lowest CI total)`; never lower. `git add` new files before `pytest` (drift test scans tracked files only; a bare integer `273` in a committed JSON or evidence text fails it; never paste raw tool output into an evidence text, llama-quantize's `[ n/ N]` progress trips the drift regex).
- Scratch and discarded takes go to `results/scratch-<name>.json` (git-ignored: `.gitignore` ignores `results/*.json`), never into `results/m6-32gb/`. `results/m6-32gb/` is committed, so a failed or interrupted run written there must be deleted before any `git add`.
- PR loop per CLAUDE.md: issue, branch `<type>/<n>-<slug>`, TDD where code or tests change (watch it fail), mutation-check new tests, `ruff check .`, `pytest --cov`, gitleaks before commit and push, PR from the template with `Closes #<n>`, cold Sonnet-high review posted verbatim as "AI review (Sonnet)", at most two rounds, squash merge, `git switch main && git pull`. Update `docs/HANDOFF.md` and `docs/ROADMAP.md` in the last PR, then stop. Do not start S10. CI's macOS runners sometimes cancel with 0 steps: re-run the failed jobs, never bypass.

## Review Focus

1. A spilled or not-quiet take must never be committed as a headline: every curated file's `observed.memory.spilled` and `observed.conditions` are listed next to it in the evidence text, and a file that spilled even after the re-takes below is committed as measured with `spilled: true` and said so (never dropped quietly, never edited).
2. Selection bias: re-taking a spilled rung until it is clean hides the spill. Every take of every rung, kept or discarded, is counted in the evidence text with its `spilled` flag and headline tok/s; discarded takes stay in scratch.
3. A repeat that misses the first file's own stdev (`harness.compare`) is reported, never edited away; the criterion blocks the merge on purpose and the numbers go to Sourav (as in S6). `compare` is two reciprocal metrics checked against the first file's stdev only, so the evidence text also lists the p50 gap and cold start of both takes.
4. The F16 GGUF (15.05 GB) and bf16 MLX (14.96 GB) rungs are the likeliest to spill on a 32 GB Mac that other jobs use; if they spill on a quiet machine the file says so and the plan does not retry more than twice.
5. llama.cpp single-stream numbers must come from one convention: the server for a single-stream file is spawned with `--parallel 1` (one slot, `-c 4096`); the S7 file's `-np 8 -c 32768` server was for the ramp only. A ramp file is a separate file.
6. `--power sudo` perturbs nothing in the timed window but is untested on real hardware (powermetrics output format, sudo-child signalling, pipe buffering): if it is used, the first use is one short run whose output is checked before the ladder relies on it, and a lingering `powermetrics` is something Sourav stops, never the agent.
7. Replacing the spilled files changes facts that tests hard-code (`CANONICAL`, `REPEAT`, `spilled is True`, power off, no crossover): these tests are rewritten in the same PR that replaces the file, never loosened without a stated reason.

### Task 0: Plan PR (docs)

**Files:** Create `docs/superpowers/plans/2026-12-19-s9-full-measured-ladder.md`.

- [ ] Issue #97 `docs: S9 full measured ladder plan`, branch `docs/97-s9-plan`, PR `docs(plans): S9 full measured ladder plan` with `Closes #97`, cold review, merge.

### Task 1: Hardware readiness gate (before every hardware task; no PR)

Not a code task. Run it before Task 2, before Task 3 and before every rung inside them. It stops the plan and asks Sourav when it fails.

- [ ] **Step 1: Read-only checks**: `pmset -g batt | head -2` (must say AC Power), `pmset -g | grep -i lowpowermode` (0), `sysctl kern.memorystatus_vm_pressure_level` (1), `sysctl vm.swapusage`, `uptime`, `pgrep -fl 'llama-server|powermetrics'` (none), `df -h .`, `ps -axo rss=,comm= | sort -rn | head`.
- [ ] **Step 2: If any is off, stop and ask Sourav**: plug in; stop the VM, the model server and the Python workers; quit the browsers and VS Code; restart if swap stays near full (swap does not drain until the owning processes exit; unverified, so ask). The bar is operational, not a sourced threshold: `--require-quiet` passes, the swap in use at the start is recorded, and the pass criterion is the file's own result, `spilled: false` and a pressure peak of 1. Record what Sourav says he stopped.
- [ ] **Step 3: Record** the start conditions in the evidence text (`observed.conditions` is in each file; add what the harness cannot see: which jobs were stopped, load average, free disk).

### Task 2: Issue #30, MLX ladder runs

**Files:** Create `results/m6-32gb/E4B-mlx-bf16.json`, `E4B-mlx-bf16-repeat.json`, `E4B-mlx-int8.json`, `E4B-mlx-int8-repeat.json`; replace `E4B-mlx-int4.json` and `E4B-mlx-int4-repeat.json`; create `results/s9-mlx-ladder-run.txt`. Modify `tests/regression/test_committed_results.py`.

**Interfaces:** Each take is one command, in this order (bf16, int8, int4), 60 s apart, repeat 60 s after its first file:

`python -m harness.bench --model ./models/build/E4B-mlx-<tag> --variant E4B --runtime mlx --quant <full|eight_bit|four_bit> --quant-detail <bf16|int8|int4> --iters 5 --max-tokens 128 --require-quiet [--force] --out results/scratch-<take>.json` then, once a take is accepted, it is the same command with `--out results/m6-32gb/<name>.json` (an accepted take is re-run into its final name, never copied, so the committed file is a real bench output). Output names: `E4B-mlx-<tag>.json` and `E4B-mlx-<tag>-repeat.json`.

- [ ] **Step 1:** Task 1 readiness gate.
- [ ] **Step 2: Probe** one short take (`--iters 2 --max-tokens 16 --out results/scratch-probe.json`) to confirm bench, the venv and the machine work; discard it.
- [ ] **Step 3: Take** each rung and its repeat. A take whose `observed.memory.spilled` is true or whose pressure peaked above 1 is kept in scratch, counted, and re-taken after the readiness gate, at most twice more; the third take is committed whatever it says. Stop and ask Sourav if a generation ends before 128 tokens (never loosen the test) or a take refuses `--require-quiet`.
- [ ] **Step 4: Compare** each pair: `python -m harness.compare <first> <repeat>`; exit 1 means the repeat is outside the first file's stdev: report it, do not edit.
- [ ] **Step 5: Evidence text** `results/s9-mlx-ladder-run.txt` (no raw tool output): date, tools and versions, the readiness-gate readings and what was stopped, one line per committed file with its exact command, the number of takes and each take's `spilled` flag, TPOT, tok/s, TTFT, cold start, peak RSS and Metal peak, the compare results, and the caveats (cold start is not cold-cache; MLX ignores the 4096 context; the roofline basis is nominal weights).
- [ ] **Step 6: Tests.** Rewrite in `tests/regression/test_committed_results.py`: generalise `CANONICAL`/`REPEAT` to "every `*-repeat.json` has a first file and lands within its stdev" (parametrised over the pairs, so a pair S9 cannot satisfy fails visibly); keep the protocol and MLX-Metal checks; add `test_every_mlx_rung_is_committed_with_a_repeat` for bf16, int8, int4.
- [ ] **Step 7:** Mutation-check the rewritten tests, `ruff check .`, `pytest --cov`, gitleaks, PR `chore(results): E4B MLX bf16, int8 and int4 on a quiet M6, each with a repeat`, `Closes #30`, review, merge.

### Task 3: Issue #31, GGUF ladder runs and the quiet ramp

**Files:** Create `results/m6-32gb/E4B-llamacpp-F16.json`, `-F16-repeat.json`, `E4B-llamacpp-Q8_0.json`, `-Q8_0-repeat.json`, `E4B-llamacpp-Q4_K_M.json`, `-Q4_K_M-repeat.json`; replace `E4B-llamacpp-Q4_K_M-concurrency.json`; create `results/s9-gguf-ladder-run.txt`. Modify `tests/regression/test_committed_results.py`.

**Interfaces:** Single-stream takes: `python -m harness.bench --model ./models/build/E4B-<F16|Q8_0|Q4_K_M>.gguf --variant E4B --runtime llamacpp --quant <full|eight_bit|four_bit> --quant-detail <F16|Q8_0|Q4_K_M> --spawn-server --parallel 1 --iters 5 --max-tokens 128 --require-quiet --out ...`; the ramp: `... --quant-detail Q4_K_M --spawn-server --parallel 8 --concurrency --levels 1,2,4,8 --full-ramp --budget-ms 50 --iters 5 --max-tokens 128 --require-quiet --force --out results/m6-32gb/E4B-llamacpp-Q4_K_M-concurrency.json`. The ramp is run for Q4_K_M only (the rung S7 covered and the one the verdict quotes); the other rungs' ramps are not run and the evidence text says so.

- [ ] **Step 1:** Task 1 readiness gate; confirm no llama-server is running (`bench` counts one as another server).
- [ ] **Step 2: Probe** that `--parallel 1` is accepted without `--concurrency` and records `parallel_slots` 1 (scratch run, 16 tokens); if bench refuses it, stop and rule (a one-line harness fix with a test, or the default `-np` documented), and ledger the ruling.
- [ ] **Step 3: Takes**, as Task 2 Step 3, F16 first (largest), then Q8_0, then Q4_K_M, then the ramp. Each file's `observed.server.cache_check.bypassed` must be true (the first F16 and Q8_0 runs re-prove it for those builds); a file where it is not is reported, not hidden.
- [ ] **Step 4: Compare** each pair; the ramp has no repeat.
- [ ] **Step 5: Evidence text** `results/s9-gguf-ladder-run.txt`, as Task 2 Step 5, plus the server configuration of each file (one slot for single-stream, eight for the ramp, `-c` per slot 4096) and the note that Q4_K_M single-stream now comes from a one-slot server, so it is not comparable to the S7 file's `-np 8` figures.
- [ ] **Step 6: Tests.** Rewrite `test_the_real_llamacpp_concurrency_ramp_is_committed_and_complete`: keep levels exactly 1, 2, 4, 8 with 0 errors and 0 short, 8 slots, cache bypass true, `limited_by`; drop `spilled is True` (assert instead that `spilled` equals what the evidence text says, by reading the flag, so the caveat cannot drift), and make the power and cost asserts conditional on `observed.power.status`; add `test_every_gguf_rung_is_committed_with_a_repeat` and `test_every_single_stream_llamacpp_file_used_one_slot`.
- [ ] **Step 7:** Mutation-check, lint, coverage, gitleaks, PR `chore(results): E4B GGUF F16, Q8_0 and Q4_K_M on a quiet M6, each with a repeat, and a quiet ramp`, `Closes #31`, review, merge.

### Task 4: Issue #32, the curated index and a test that holds it

**Files:** Create `results/s9-curated-results.txt`, `tests/regression/test_curated_index.py`; modify `docs/HANDOFF.md`, `docs/ROADMAP.md`; modify `tests/regression/test_committed_results.py` only if Task 2/3 left a hard-coded name.

- [ ] **Step 1: Write failing tests**: `test_every_committed_result_is_listed_in_the_index_and_every_listed_file_exists` (the index lists each `results/m6-32gb/*.json` once with a line `file | reproduce command | spilled | take count`), `test_every_listed_command_names_its_own_output_and_a_known_rung`, `test_the_index_says_which_files_spilled_and_the_flag_agrees_with_the_file`, `test_the_index_contains_no_raw_tool_output`.
- [ ] **Step 2:** Run them; expected FAIL (no index).
- [ ] **Step 3:** Write `results/s9-curated-results.txt` from the two evidence texts: one row per committed file; the replaced S6 and S7 files' history in one sentence each; the schema version of each file (1.2 for none left, or note any left).
- [ ] **Step 4:** Mutation-check, lint, coverage; `docs/HANDOFF.md` (State "S9 complete; next S10 (#34)", the curated set, what spilled and why, power and cost status, the single-slot convention, the script and Makefile shortcomings left standing for S10: `run_full_ladder.sh` passes no `--parallel`, `--power` or cost flags, the README `make bench QUANT=eight_bit DETAIL=int8` rows leave `MODEL` at the int4 default, `make verdict` default `RESULT` is wrong for llamacpp); `docs/ROADMAP.md` rows #30-#32 with PR numbers. If #33 is not run, say so in HANDOFF and leave #33 open with a comment (do not close it as done).
- [ ] **Step 5:** PR `docs(results): curated E4B results index with a reproduce command per file`, `Closes #32`, review, merge. Then STOP unless Sourav has said to run Task 5.

### Task 5: Issue #33, stretch variants (only on Sourav's explicit go)

Conditional: design §3 stretch, issue #33 "only after E4B is fully merged, and any that do not fit are reported as not run". Disk is 130 GiB free (about 139.6 GB decimal); [DERIVED] downloads: 12B about 23.9 GB, 26B-A4B about 50.4 GB, 31B about 61.4 GB, and the conversion paths for the Unified 12B, the 26B-A4B mixture-of-experts and the 31B are unproven (ADR 0001 covers E4B only). One variant at a time, MLX first.

- [ ] **Step 1:** Ask Sourav which variants and rungs (design §3: 12B 8/4-bit, 26B-A4B 4-bit, 31B 4-bit) and confirm the disk budget; never delete `models/build/` rungs.
- [ ] **Step 2:** Per variant: `python -m models.download --variant <v> --check`, then `python -m quantize.ladder --variant <v> --target mlx --rungs <rungs>` (never `--rungs all`: BF16 of 26B-A4B and 31B does not fit), then Task 1 gate and the Task 2 take procedure into `results/m6-32gb/<v>-mlx-<detail>.json`; a variant or rung that fails to convert, load or fit is recorded as not run, with the error, in `results/s9-stretch-run.txt`.
- [ ] **Step 3:** PR `chore(results): stretch variants ...` with its own review; HANDOFF and ROADMAP updated; then STOP.

## Self-review

- **Spec coverage:** §1 goal (all six E4B rungs, curated results committed) is Tasks 2-4; §9 protocol, layout and spill are Global Constraints and Task 1; §3 stretch is Task 5; issue #32's "each tied to a reproduce command" is the index and its test; anti-goal §1 (no number without a committed file and its command) is Review Focus 1-2.
- **Names:** file names follow `<variant>-<runtime>-<detail>[-repeat].json`; `-concurrency` stays for the ramp (as S7 named it); `results/s9-*.txt` are the evidence texts; every task uses the same readiness gate (Task 1) and the same take procedure (Task 2 Step 3).
- **Left standing (not S9):** the cost verdict on real data (needs a measured or stated wattage and Sourav's go); README and website numbers (S10); the `run_full_ladder.sh` and Makefile shortcomings (recorded in HANDOFF, S10 or a chore); stale design text (§3 "262 GB free", §10 "defaults are assumed"); a cold-cache cold start (no procedure exists; `purge` needs sudo).
- **Proportion:** three hardware PRs (two with real files, one index) and one conditional; no harness code or schema change unless Step 2 of Task 3 finds one.
