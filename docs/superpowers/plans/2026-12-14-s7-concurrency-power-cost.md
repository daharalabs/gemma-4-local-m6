# S7 Concurrency, Power, Cost Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the concurrency ramp, the power sampler and the cost crossover honest and tested (#24, #25, #26), then take one real llama.cpp concurrency run on a quiet M6 and commit it as evidence (#27).

**Architecture:** `harness/concurrency.py` is rewritten around a correct nearest-rank percentile, a pooled per-token p95, per-level throughput and TTFT, and a rule that a level passes only if every request completed. `LlamaCppRuntime` gains parallel slots (`-np`), reads the server's `timings`, and gets a `cache_check` that proves or fails to prove `cache_prompt: false`. `harness/power.py` gets a pure parser, explicit status values and an opt-in `sudo -n` mode. `harness/cost.py` loses its unsourced defaults: every input is user-supplied and carries a source string. `StubLlamaServer` gains a timing model so the ramp is tested in CI. Schema goes 1.2 -> 1.3 (#24) -> 1.4 (#25) -> 1.5 (#26).

**Tech Stack:** Python 3.12 (uv), requests, psutil, pytest. Real run: Homebrew llama-server (build 12977), local only.

**Spec:** `docs/superpowers/specs/2026-12-14-m6-capstone-design.md` §3 (powermetrics, CI has no Metal), §5, §6 (S7 row), §9 (measurement protocol), §10 item 2; issues #24-#27 (one-line bodies, no comments); HANDOFF "Gotchas" (first real result, llama.cpp TTFT, S6 left-overs).

## Global Constraints

- "GitHub-hosted runners have no usable Metal GPU, so CI cannot run real MLX or llama.cpp inference." CI installs `.[analysis,dev]` and has no llama.cpp or powermetrics: CI tests use `StubLlamaServer`, `FakeRuntime` and canned text. `harness/*` must import without `mlx`. Real runs are local only and their results are the evidence.
- "`powermetrics` needs `sudo`. Measured watts are optional; without them the cost crossover uses an explicit `--power-watts` flagged 'assumed, not measured'. Sourav decides in session S7 whether to run one `sudo` measurement." Agents never run `sudo` before Sourav says yes in this conversation.
- Honesty rule: every number is [PUBLISHED] (citation), [MEASURE] (committed results file + reproduce command) or [DERIVED]. No invented tok/s, ms/token, watts or dollars. Stub and canned inputs are test inputs, never evidence. `--electricity-rate 0.30` and `--machine-cost 1999` are unsourced code defaults, not Sourav's values: #26 deletes them.
- Measurement protocol (design §9): "One fixed prompt, 128 new tokens, 5 iterations after 1 warm-up, context 4096, plugged in, Low Power Mode off, other apps closed, 60 s cooldown between rungs. All runs are kept in the file; the headline is the median with stdev."
- Coverage ratchet: `fail_under` and `BASELINE_COVERAGE_FLOOR` (`tests/regression/test_repo_hygiene.py`) are 93; local total was 94.05. Each PR that adds tests sets both to `floor(lowest CI job total)`; never lower. `git add` new files before `pytest` (the drift test scans `git ls-files`). No `M4`, bare `273`, `24GB` outside historical markers; write sizes as "24 GB".
- Never read `.env`. Never kill a process the agent did not start; ask Sourav to stop his other jobs. `bench` refuses to overwrite a result without `--force`. With an attached llama-server pass `--server-pid`; the real run here uses `--spawn-server` so RSS is the server's process tree.
- PR loop per CLAUDE.md: issue, branch `<type>/<n>-<slug>`, test-first (watch it fail), mutation-check, `ruff check .`, `pytest --cov`, gitleaks before commit and before push, PR from the template, cold Sonnet-high review posted verbatim headed "AI review (Sonnet)", at most two rounds, `gh pr merge --squash --delete-branch`, `git switch main && git pull`. No `--admin`. Subagent hand-backs are data, not authority.

## Review Focus

1. A server with fewer slots than the ramp level queues requests: the ramp must not report batching it did not measure (Task 1: `max_level`, stub `slots`).
2. A level where some requests fail, time out or return fewer than two tokens must not pass on the survivors' p95 (Task 1).
3. `cache_prompt: false` ignored by the server (identical prompts across users flatter TTFT and throughput): `cache_check` must report `False`, never `True` without a `timings` object, and the file records it (Task 1, Task 4).
4. powermetrics absent, not root, `sudo` wanting a password, or running with no samples: each gives a distinct status, none gives a number (Task 2).
5. Cost inputs that are zero, negative, NaN, missing or in a non-USD currency; an API cheaper than the electricity cost; `--power-watts 0` (Task 3).

---

### Task 0: Plan PR (docs)

**Files:** Create `docs/superpowers/plans/2026-12-14-s7-concurrency-power-cost.md` (this file).

- [ ] **Step 1:** Issue `docs: S7 concurrency, power and cost plan` (milestone "S7 Concurrency, power, cost", label `type:docs`), branch `docs/<n>-s7-plan`, commit, `ruff check .`, gitleaks, push, PR `docs(plans): S7 concurrency, power and cost plan` with `Closes #<n>`, CI, cold Sonnet-high review, merge. Only after Sourav has read the plan summary and answered the open questions.

---

### Task 1: Issue #24, concurrency ramp

**Branch:** `feat/24-concurrency-ramp`. **PR title:** `feat(concurrency): ramp reports per-level latency and throughput, tested against the stub server`.

**Rulings made here (recorded in HANDOFF):** (1) percentile is true nearest-rank, `ordered[ceil(p/100*n)-1]`; the current `round()` is wrong for n = 2, 6, 10, ... at p50 and n = 20 at p95; (2) the budget gates on **p95 over pooled per-token gaps** (every completed request's gaps after the leading `warmup` ones); the old p95 over per-request medians is kept as `request_p95_tpot_ms` because at fewer than 20 requests it is just the max and hides stalls; (3) a level passes only if `completed == concurrency`, `errors == 0`, `short == 0` and p95 <= budget; (4) `--concurrency` refuses the in-process MLX runtime (one shared model, no lock: it would measure queueing); (5) levels above the server's slot count are skipped, not measured; (6) `max_users_within_budget` is the largest *tested* level that passed, a lower bound on a doubling grid; (7) one identical prompt for every user (protocol), so `cache_check` must back the TTFT claim.

**Files:**
- Modify: `harness/concurrency.py`, `harness/runtimes/base.py` (`GenerationResult.server_timings`), `harness/runtimes/llamacpp_runtime.py`, `harness/bench.py`, `results/SCHEMA.md` (1.3), `tests/integration/conftest.py` (stub), `tests/regression/test_schema_version.py`, `tests/regression/golden/results_fake_e4b.json` (only if the snapshot moves), `tests/integration/test_fake_runtime_bench.py`.
- Create: `tests/unit/test_concurrency.py`, `tests/integration/test_concurrency_stub.py`, `tests/integration/test_llamacpp_parallel.py`.

**Interfaces:**
- Produces in `concurrency.py`:
  - `percentile(values: Sequence[float], pct: float) -> float`: nearest-rank; NaN on empty; `ValueError` if `pct` outside [0, 100].
  - `LevelResult(concurrency, completed, errors, short, error_types: dict[str, int], p50_tpot_ms, p95_tpot_ms, request_p95_tpot_ms, ttft_p50_ms, ttft_p95_ms, wall_s, aggregate_tokens_per_sec, within_budget)`; `short` = requests with no TPOT (fewer than `warmup + 1` timings).
  - `run_level(request: Callable[[], GenerationResult], concurrency: int, warmup: int = 1, barrier_timeout_s: float = 30.0) -> LevelResult`: a `threading.Barrier(concurrency)` releases all workers together; `wall_s` runs from release to the last completion; `aggregate_tokens_per_sec = sum(generated_tokens) / wall_s`; exception types counted by class name.
  - `find_max_users(request, budget_ms: float = 50.0, levels: list[int] | None = None, warmup: int = 1, max_level: int | None = None, stop_at_first_fail: bool = True, parallel_slots: int | None = None) -> ConcurrencyResult`; `ConcurrencyResult.as_dict()` adds `percentile_method: "nearest-rank"`, `p95_definition: "pooled per-token gaps"`, `parallel_slots`, `skipped_levels`, `prompt: "identical for every user"`, `label: "MEASURE"`.
- Produces `GenerationResult.server_timings: dict | None = None` (last `timings` object seen in the stream); `LlamaCppRuntime(..., n_parallel: int | None = None)` (spawn adds `-np N` and `-c n_ctx * N`, so `n_ctx` stays per slot; `None` leaves the command unchanged); `LlamaCppRuntime.total_slots() -> int | None` (`GET /props`, `total_slots`, `None` on any failure); `LlamaCppRuntime.cache_check(prompt: str) -> dict` sends the same non-streaming request twice with `cache_prompt: false` and returns `{"first_cache_n", "second_cache_n", "second_prompt_n", "bypassed"}` where `bypassed` is `True` only if both `timings` exist and `second_cache_n == 0`, `False` if `second_cache_n > 0`, else `None`.
- Produces bench flags `--levels 1,2,4,...` (default `1,2,4,8,16,32,64`), `--parallel N` (spawn: passed as `-np`; attached: the declared slot count when `/props` is silent), `--full-ramp` (keep going after the first failing level; `max_users_within_budget` still stops at the first fail). Slots source order: spawn argument, `/props`, declared. `observed.server = {"label": "MEASURE", "cache_check": {...}, "parallel_slots": int | None, "parallel_slots_source": "spawned" | "server-props" | "declared" | None}` for every llama.cpp run.
- Produces in the stub (`StubLlamaServer`, defaults keep every existing test unchanged): `delay_s: float = 0.0` per token, `slowdown: bool = False` (delay multiplied by requests in flight), `slots: int | None = None` (a semaphore: extra requests queue), `timings: dict | None = None` (sent in the final chunk), `cache_ignored: bool = False` (second identical request reports `cache_n == prompt_n`), `props: bool = False` (`/props` returns `total_slots`), `active`/`peak_active` counters and a lock around `requests`.

- [ ] **Step 1: Failing unit tests** (`tests/unit/test_concurrency.py`): `test_percentile_is_nearest_rank` (every n in 1..40 at p50 and p95 equals `sorted[ceil(p/100*n)-1]`; `[1, 2]` p50 is 1; twenty values p95 is the 19th); `test_percentile_empty_is_nan_and_bad_pct_raises`; `test_level_fails_when_any_request_errors` (errors counted by type name, `within_budget` False although the survivors are fast); `test_short_generation_is_counted_not_dropped`; `test_p95_is_pooled_over_token_gaps` (every request has median 10 ms but 10% of gaps are 90 ms: pooled p95 is 90 and fails a 50 ms budget, `request_p95_tpot_ms` is 10); `test_ramp_stops_at_first_failing_level_and_full_ramp_continues`; `test_first_level_failing_gives_zero`; `test_levels_above_max_level_are_skipped_and_listed`; `test_level_reports_aggregate_throughput_and_ttft`; `test_all_workers_are_in_flight_together` (an in-flight counter reaches `concurrency`).
- [ ] **Step 2:** `git add`; `pytest tests/unit/test_concurrency.py -v`; expect FAIL.
- [ ] **Step 3: Failing integration tests** (`test_concurrency_stub.py`, `test_llamacpp_parallel.py`, real `LlamaCppRuntime` against the stub, attached): `test_ramp_against_stub_with_a_timing_profile` (`delay_s` set, `slowdown=True`; per level `stub.peak_active == level`, p95 at level 4 > p95 at level 1, aggregate tokens/s reported; assert ordering and overlap, not absolute milliseconds); `test_stub_with_two_slots_skips_level_four` (`props=True`, `slots=2`, levels 1,2,4); `test_spawn_command_has_np_and_scaled_context` (faked `Popen`, `-np 8` and `-c 32768` for `n_ctx=4096`; with `n_parallel=None` the exact old command); `test_server_timings_surface_on_the_result`; `test_cache_check_is_true_false_or_unknown` (stub with timings and `cache_n` 0, with `cache_ignored=True`, and with no timings: `True`, `False`, `None`); `test_total_slots_none_when_props_missing`; bench-level: `--concurrency` with `--runtime mlx` exits with a message, `--levels 1,2` is honoured against the fake, `observed.server` is written for llama.cpp only.
- [ ] **Step 4:** Run; expect FAIL. Implement per the Interfaces. Percentile: `ceil`, clamped. Pooled gaps: `res.per_token_ms[warmup:]`, NaN dropped. Update `SCHEMA.md` (1.3 changelog, the new fields, the definitions above, the lower-bound wording, the slot rule) and the schema snapshot test; regenerate the golden only if the snapshot moves.
- [ ] **Step 5:** Rerun PASS. **Mutation check** (each must turn a test red, then revert): `round` instead of `ceil`; per-request medians instead of pooled gaps; a level passes with `errors > 0`; drop `short`; drop `max_level`; `cache_check` returns `True` when `timings` is missing; `-c n_ctx` not scaled. The barrier is not mutation-checked: it fixes `wall_s`'s start and does not change which requests overlap in a multi-second generation.
- [ ] **Step 6:** `ruff check .`, `pytest --cov`, ratchet both floors, commit, gitleaks, PR `Closes #24`, loop.

---

### Task 2: Issue #25, power sampler and the sudo decision

**Branch:** `feat/25-power-sampler`. **PR title:** `feat(power): powermetrics parser and sampler with explicit status, opt-in sudo -n`.

**Rulings made here:** (1) the parser is tested with canned text that is labelled a synthetic test input (the line formats come from the existing regexes; no recorded real sample is in the repo and none is invented); (2) a power figure is "on-die CPU+GPU+ANE power from powermetrics: not wall power, and it includes whatever else runs on the SoC"; (3) `--power auto` (default) only samples if the process is already root; `--power sudo` runs `sudo -n powermetrics ...` so Python and the results file stay non-root and the privileged command is the read-only sampler; `-n` means sudo never prompts, so Sourav primes the credential himself (`! sudo -v`); powermetrics gets a sample-count bound so a lost child still ends by itself; (4) the sampler keeps wrapping only the batch-1 iterations (the energy per token that pairs with the batch-1 tokens/s the crossover uses); power during the ramp is left standing.

**Files:**
- Modify: `harness/power.py`, `harness/bench.py` (`--power {auto,sudo,off}`, `observed.power`, `env.power_source` only when measured), `results/SCHEMA.md` (1.4), `README.md` and `Makefile` (drop "wall/package"), `tests/regression/test_schema_version.py`, goldens if the snapshot moves.
- Create: `tests/unit/test_power.py`.

**Interfaces:**
- Produces: `parse_powermetrics(text: str) -> list[float]` (watts per sample; "Combined Power (CPU + GPU + ANE): N mW" wins over "Package Power: N mW" within a sample; unrelated or garbled lines ignored); `PowerReading(avg_watts, samples, source, status, detail, interval_ms, min_watts, max_watts, scope)` with `status` in `"measured" | "not-installed" | "not-root" | "sudo-unavailable" | "no-samples" | "off"` and `source == "powermetrics"` only when measured; `PowerSampler(interval_ms=500, mode="auto", max_s=600, which=shutil.which, popen=subprocess.Popen, geteuid=os.geteuid)`; sudo argv is exactly `["sudo", "-n", "powermetrics", "--samplers", "cpu_power,gpu_power", "-i", str(interval_ms), "-n", str(max_s * 1000 // interval_ms)]`; stderr is captured (first line into `detail`) instead of sent to DEVNULL.
- `observed.power = {"status", "detail", "avg_watts", "samples", "interval_ms", "min_watts", "max_watts", "scope", "label": "MEASURE" only when measured}`.

- [ ] **Step 1: Failing unit tests** (`test_power.py`, injected `which`/`popen`/`geteuid`, a fake process): `test_parse_combined_power_mw_to_watts`; `test_combined_wins_over_package_in_one_sample`; `test_garbled_and_empty_text_give_no_samples`; `test_not_installed_never_calls_popen`; `test_not_root_in_auto_mode_never_calls_popen` (status `not-root`); `test_sudo_mode_argv_is_exact`; `test_sudo_wanting_a_password_is_sudo_unavailable_with_detail` (process exits non-zero within a second, stderr first line kept); `test_no_samples_is_not_a_number`; `test_reading_averages_and_records_min_max_interval`; `test_exit_terminates_then_kills`; bench-level: `--power off` skips the sampler, `observed.power.status` is written for every run, `env.power_source` is `None` unless measured, `--power-watts` still marks "assumed".
- [ ] **Step 2:** `git add`; run; expect FAIL. Implement. Mutation check: mW/W factor, Package before Combined, `not-root` falls through to `popen`, drop the `-n` bound, `status` hard-coded `measured`; each red; revert.
- [x] **Step 3: the decision (Sourav, 2026-12-14: option B).** One sudo measurement, taken inside the Task 4 run with `--power sudo`; he primes the credential with `! sudo -v` and the agent still asks for his go before that run. It was put to him as: *what one sudo run measures*: average on-die CPU+GPU+ANE watts during the five batch-1 generations, sampled every 500 ms. *What it does not*: wall-socket power, display, SSD, charging losses, and it cannot separate the model from other jobs on the SoC, so it needs the same quiet machine as #27. *Options*: (A) no sudo: power stays unmeasured, the crossover needs an explicit assumed `--power-watts` (flagged) or is absent; (B) run once inside the #27 llama.cpp run with `--power sudo`, after he runs `! sudo -v`. Record his answer in the PR body and HANDOFF. No hardware run in this PR: option B executes in Task 4.
- [ ] **Step 4:** `ruff check .`, `pytest --cov`, ratchet, commit, gitleaks, PR `Closes #25`, loop.

---

### Task 3: Issue #26, cost crossover with real inputs

**Branch:** `feat/26-cost-crossover-inputs`. **PR title:** `feat(cost): crossover takes user-supplied price and rate and labels every input`.

**Blocked on Sourav:** machine price, currency and electricity rate, and where each comes from (design §10 item 2). Do not start Step 1 until he has answered; do not write any of his figures into the repo until he has said it may be public.

**Rulings made here:** (1) no defaults for `--electricity-rate` or `--machine-cost` in `bench`, `harness.cost`, the Makefile or the README; without them there is no crossover and the verdict says so; (2) each input carries a source string (`--machine-cost-source`, `--electricity-rate-source`) recorded in `derived.cost_crossover.inputs`; (3) API prices are USD [PUBLISHED], so a non-USD machine price or rate needs `--currency` plus `--usd-per-unit` (an FX rate) with `--usd-per-unit-source`; USD needs only `--currency USD`; (4) the machine price stays the full purchase price and the output says "payback volume: output tokens at which buying the machine beats paying the API; ignores resale value, lifetime, idle draw and other use of the machine"; (5) decode only: the comparison uses output prices, so input and prefill costs are excluded and stated; (6) `--power-watts 0`, negative or NaN is an error (`is not None`, never truthiness); (7) `harness.cost` prints "assumed, not measured" for the power it is given.

**Files:**
- Modify: `harness/cost.py`, `harness/bench.py`, `Makefile` (`make cost` requires `TPS WATTS RATE COST CURRENCY`), `README.md`, `analysis/when_local_wins.py` (print sources and the decode-only note, print `ApiPrice.note`), `analysis/plots.py` (title from inputs), `results/SCHEMA.md` (1.5), `tests/e2e/test_fake_pipeline.py` (pass the inputs explicitly as synthetic test inputs), `tests/regression/golden/*`, `tests/regression/test_schema_version.py`.
- Create: `tests/unit/test_cost.py`, `tests/regression/test_no_unsourced_defaults.py`.

**Interfaces:**
- Produces: `compute_crossover(tokens_per_sec, power_watts, electricity_rate_per_kwh, machine_cost, *, currency="USD", usd_per_unit=1.0, api_prices=None) -> Crossover`, raising `ValueError` on non-positive or non-finite inputs; `Crossover.as_dict()["inputs"]` holds the original-currency values, `currency`, `usd_per_unit`, and the three source strings, plus `power_source`; break-even `None` when the API is not dearer than local electricity (printed "local never wins on cost alone").
- `bench`: crossover only if power, rate, price, currency and both sources are all present; otherwise `derived.cost_crossover` is absent and one line on stderr says which input is missing.

- [ ] **Step 1: Failing tests.** Unit (`test_cost.py`): `test_energy_and_marginal_cost_numbers` (a worked example computed by hand in the test, with round numbers marked as test inputs); `test_payback_equals_price_over_price_gap`; `test_api_cheaper_than_electricity_gives_none`; `test_non_positive_or_nan_inputs_raise` (tps, watts, rate, price, FX); `test_non_usd_needs_fx_and_converts`; `test_as_dict_rounding_and_sources`; `test_cli_labels_power_assumed`; `test_custom_api_prices_override`. Bench: `test_missing_input_means_no_crossover`, `test_power_watts_zero_is_an_error`, `test_sources_are_recorded`. Regression (`test_no_unsourced_defaults.py`): `build_parser().get_default("electricity_rate")` and `("machine_cost")` are `None`; `harness.cost`'s parser the same; `Makefile`, `README.md` and `harness/*.py` contain no `0.30` or `1999` default.
- [ ] **Step 2:** `git add`; run; expect FAIL. Implement. Mutation check: truthiness test on watts; USD assumed when `currency` is missing; drop the FX multiplication; remove the decode-only note; restore a default; each red; revert.
- [ ] **Step 3:** `ruff check .`, `pytest --cov`, ratchet, commit, gitleaks, PR `Closes #26`, loop. The worked crossover on real data is produced by the #27 run (it needs the measured tokens/s and, if Sourav chose option B, the measured watts).

---

### Task 4: Issue #27, real concurrency run (hardware, local) and close S7

**Branch:** `chore/27-real-concurrency-run`. **PR title:** `chore(results): real E4B Q4_K_M concurrency run on the M6`.

**Rulings made here:** (1) rung is `models/build/E4B-Q4_K_M.gguf` (5.33 GB, leaves room for eight KV caches); (2) the issue's "scratch area" is read against design §7 (curated results are committed under `results/m6-32gb/`, scratch stays ignored): the file is committed as `results/m6-32gb/E4B-llamacpp-Q4_K_M-concurrency.json`, a name S9's headline file `E4B-llamacpp-Q4_K_M.json` will not collide with, and S9 still re-runs the ladder; (3) the 50 ms/token budget is fixed before the run (FACTS §10) and not changed afterwards; `--full-ramp` keeps the whole curve so a level-1 failure still yields data; (4) if `cache_check.bypassed` is not `True` the file says so and the TTFT and throughput are not quoted as clean; (5) if the run reports `spilled`, say so and do not quote it as a headline (the S6 gotcha applies).

**Files:**
- Create: `results/m6-32gb/E4B-llamacpp-Q4_K_M-concurrency.json`, `results/s7-concurrency-run.txt` (`[MEASURE]` header, machine, versions, exact commands, observed conditions, cache check, per-level table, honesty notes; no raw logs; drift-scanned).
- Modify: `tests/regression/test_committed_results.py` (accept the `-concurrency` file: schema, envelope, finite, MEASURE labels, `derived.concurrency` present with `percentile_method`, `observed.server.cache_check` present, no MLX-only rules), `docs/HANDOFF.md`, `docs/ROADMAP.md`, `.env.example` untouched.

- [ ] **Step 1: Failing test** for the committed-results rules above (red until the file exists). `git add`.
- [ ] **Step 2 (ASK Sourav, wait for "go"):** show the preconditions and the commands; he stops his other jobs (never killed by the agent); plugged in, Low Power Mode off, other apps closed. Agent checks `pgrep -fl llama-server`, `sysctl vm.swapusage`, `sysctl kern.memorystatus_vm_pressure_level`, `df -h .`. If option B was chosen in Task 2, he runs `! sudo -v` first. If conditions are not quiet, stop and report; do not run.
- [ ] **Step 3:** Run (spawn mode, so `--require-quiet` and RSS see the server it started):
  `python -m harness.bench --model ./models/build/E4B-Q4_K_M.gguf --variant E4B --runtime llamacpp --quant four_bit --quant-detail Q4_K_M --spawn-server --parallel 8 --concurrency --levels 1,2,4,8 --full-ramp --budget-ms 50 --iters 5 --max-tokens 128 --require-quiet --power <auto|sudo per Task 2> --machine-cost <his> --currency <his> --machine-cost-source "<his>" --electricity-rate <his> --electricity-rate-source "<his>" --out results/m6-32gb/E4B-llamacpp-Q4_K_M-concurrency.json`
  (price and rate flags only if he allows them in the public repo; otherwise omit them and no crossover is written). Verify the model exists first; `/props.total_slots` and whether the streaming response carries `timings` are confirmed here for the first time: if not, `cache_check` records `None` and the evidence file says so.
- [ ] **Step 4:** Write `results/s7-concurrency-run.txt` from the file's own values (headline per level, cache check, conditions, power status, the cost crossover line if inputs exist, reproduce command). Run `pytest tests/regression`.
- [ ] **Step 5:** HANDOFF: State "S7 complete; next S8 issue #28", the merged PRs, new gotchas and the rulings from Tasks 1-4, what the ramp does not measure (power during the ramp, prompt diversity, a bisected maximum), the first real GGUF measurement and what `cache_check` showed. ROADMAP rows #24-#27 `done, PR #<n>`; the number for this PR is added in a follow-up commit once it is opened. `ruff check .`, `pytest --cov`, ratchet, commit, gitleaks, PR `Closes #27`, loop, then stop. Do not start S8.

---

## Self-review

- Spec coverage: §6 S7 "Ramp tested against stub server, then run for real; decision on sudo powermetrics" -> Tasks 1, 4, 2; §3 assumed-power flag and sudo decision -> Task 2; §10 item 2 -> Task 3; HANDOFF left-overs (percentile rounding, MLX thread-safety, p95 over per-request medians, unsourced defaults, `PowerSampler` without sudo, llama.cpp `cache_n`, no `-np`) -> Tasks 1-3; issue wording "per-level throughput and latency" -> `aggregate_tokens_per_sec`, TTFT, p50/p95.
- Names used identically across tasks: `find_max_users`, `run_level`, `LevelResult`, `PowerSampler`, `PowerReading`, `compute_crossover`, `observed.server`, `observed.power`, `--parallel`, `--levels`, `--full-ramp`, `--power`.
- Left standing on purpose: power during the ramp; a bisected maximum; distinct prompts per user; amortised machine price; input-token cost; the roofline KV term; `spill_context_length`.
- Proportion: four code tasks; tests are named by behaviour with the spec's values; bodies are left to the implementer.
