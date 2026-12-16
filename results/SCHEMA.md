# results.json — the schema

Every harness run writes one `results.json`. The file is only useful if a reader can tell exactly what produced each number, so `harness/report.py` refuses to write a row that is missing the reproducibility envelope (the runtime version and the chip). A number without that envelope is not reproducible and does not ship. It also refuses to write any file that contains `NaN` or infinity: a run that produced no tokens has no measurement.

Curated results live in `results/m6-32gb/<variant>-<runtime>-<detail>.json` (for example `E4B-mlx-int4.json`); scratch runs stay out of git.

## Top-level shape

```json
{
  "schema_version": "1.5",
  "written_at": "2026-07-24T12:00:00Z",
  "env":      { "...": "the reproducibility envelope" },
  "runs":     [ { "...": "one entry per (model, quant, runtime, metric) measurement" } ],
  "derived":  { "...": "roofline ceiling and cost crossover computed from the runs" },
  "observed": { "...": "readings taken during the run: memory, and the conditions at its start" },
  "protocol": { "...": "what was run, so the measurement protocol is checkable from the file" },
  "labels":   { "...": "which fields are [PUBLISHED], [MEASURE], [DERIVED]" }
}
```

## `env` — the reproducibility envelope (required)

`report.py` rejects the write if any **required** field is missing.

| Field | Required | Meaning |
|---|---|---|
| `chip` | yes | e.g. "Apple M6". The device the run happened on. |
| `runtime` | yes | "mlx-lm" or "llama.cpp" (a test run of the fake runtime says "fake"). |
| `runtime_version` | yes | The resolved version or git commit of that runtime. |
| `unified_memory_gb` | recommended | The GiB-rounded size that keys the bandwidth table, e.g. 32. It is the marketing label; the decimal byte count is `observed.memory.memory_total_gb` (34.36 for a 32 GiB Mac). |
| `memory_bandwidth_gb_s` | recommended | e.g. 170 for the M6 with 24 or 32 GB (FACTS §4 [C21]). `null` when the chip and memory size are not in FACTS §4 and no `--bandwidth-gb-s` was given; a roofline then refuses to run. |
| `os` | recommended | e.g. "macOS 15.5". |
| `python` | recommended | Interpreter version. |
| `power_source` | optional | "powermetrics" if power was read, else null. |

## `runs[]` — one measurement each

All sizes are decimal GB (bytes / 1e9).

| Field | Meaning |
|---|---|
| `model` | Variant name from the registry, e.g. "E4B". |
| `repo_id` | HF id loaded. |
| `quant` | "full", "eight_bit", "four_bit". |
| `quant_detail` | The concrete format only, e.g. `"int4"`, `"int8"`, `"bf16"` (MLX), `"Q4_K_M"`, `"Q8_0"`, `"F16"` (GGUF); it is also the last part of the file name. |
| `runtime` | "mlx-lm" or "llama.cpp". |
| `context_len` | The configured context (`--context`). The MLX path does not use it and the fixed prompt is short, so it is not the sequence length of the run. |
| `metric` | `"tpot_ms"`, `"ttft_ms"`, `"cold_start_s"`, `"tokens_per_sec"`, `"peak_rss_gb"`, `"max_concurrent_users"`. |
| `value` | The measured value. For `tpot_ms`, `ttft_ms` and `tokens_per_sec` it is the **median** over the iterations (design §9: the headline is the median with stdev). |
| `stdev` | Sample standard deviation across iterations (latency/throughput metrics). |
| `n_iters` | How many iterations produced `value` and `stdev`. |
| `iterations` | Every iteration's value (latency/throughput metrics), so the median can be audited. |
| `label` | Always `"MEASURE"` for a `runs[]` entry. Nothing here is fabricated or hardcoded. |
| `raw_timings` | Optional per-token millisecond array of the first iteration, for auditing. |

`cold_start_s` is only present when the harness itself loaded the model (mlx-lm, or a spawned llama-server). A run attached to an already running llama-server has no `cold_start_s` run: the server was already warm, so there is nothing to measure. No `NaN` is ever written.

`peak_rss_gb` is the peak resident set of the process tree that holds the model (see `observed.memory.rss_scope`). It is only written when that scope is `"process-tree"`: a client-only or unreadable RSS is not a measurement of the model and is left out of `runs[]`. On Apple Silicon the resident set usually excludes Metal buffers, so the Metal peak is reported next to it in `observed.memory`.

## `observed` — readings taken during the run `[MEASURE]`

`observed.label` is `"MEASURE"`. These are observations of this machine during this run, not arithmetic.

`observed.memory` (design §9: **spill is an observed swap increase or memory-pressure rise during the run**, reported next to peak RSS and the Metal recommended working set; physical memory alone is not the line):

| Field | Meaning |
|---|---|
| `peak_rss_gb` | Peak resident set of the sampled processes (decimal GB); `null` when no sampled process could be read. |
| `rss_scope` | `"process-tree"`; `"client-only"` when the model lives in a llama-server the sampler could not see (pass `--server-pid`); `"unreadable"` when the requested pids could not be read. For the last two, `headroom_gb`, `headroom_basis` and `over_limit` are `null`, since a client's RSS says nothing about the model's footprint. |
| `metal_peak_gb`, `metal_recommended_working_set_gb` | MLX's peak Metal allocation during the run and the device's recommended working set; `null` when not MLX or MLX does not expose them. |
| `memory_total_gb` | `hw.memsize` in decimal GB; `null` if unreadable (no assumed size). |
| `limit_gb`, `limit_source` | The limit used for headroom: `"detected"` (= total), `"what-if"` (`--memory-limit-gb`), or `"unavailable"` (null). |
| `headroom_gb`, `headroom_basis` | Arithmetic on the readings (listed here for context, not an observation itself): limit or working set minus the larger of peak RSS and Metal peak. Basis is `"what-if-limit"`, `"metal-recommended-working-set"`, `"memory-total"` or null. The larger-of rule can understate the footprint (RSS usually excludes Metal buffers), so headroom is an upper bound; a llama.cpp run has no Metal reading, so its RSS may also exclude GPU buffers. |
| `over_limit` | Arithmetic on the readings: whether the footprint exceeded `limit_gb` (null without a limit or a trustworthy RSS). A what-if of 24 sets this, never `spilled`. |
| `swap_start_gb`, `swap_min_gb`, `swap_peak_gb` | System swap in use at the start, its running minimum and its peak during the run. |
| `swap_increase_gb` | The largest rise above the running minimum. Swap is system-wide, so another job freeing swap does not hide this run's growth, but the reading cannot tell whose pages were swapped; it also means a dip and a return (another job exits, then swap climbs back) counts as a rise, and loading the model, which is inside the window, can push other processes' pages out. Both are false-positive directions. |
| `swap_tolerance_gb` | The noise allowance used by the spill rule, recorded so the threshold is never hidden. **Provisional and unmeasured** until the first committed result records this machine's idle swap wobble. |
| `pressure_start`, `pressure_peak` | `kern.memorystatus_vm_pressure_level` (1 normal, 2 warn, 4 critical), read once at the start and then about once a second (a single probe at the start; if it is unreadable the pressure rule is off for the run); `null` when unreadable. A rise only counts from level 1, so a run that starts in warn can only show swap, and a transient rise caused by another job counts. |
| `memorystatus_level_start`, `memorystatus_level_end`, `compressor_segments_start`, `compressor_segments_end` | Raw `kern.memorystatus_level` and `vm.compressor.segment.total`. Recorded, never used to decide: macOS compresses memory before it swaps, so a compressor-bound run can show neither spill signal. |
| `spilled` | `swap_increase_gb > swap_tolerance_gb`, or pressure rose from level 1. |
| `sampler_error` | `null`, or the error that stopped the sampling thread or the final sample (the readings then cover only part of the run). |

`observed.conditions` (design §9: "plugged in, Low Power Mode off, other apps closed"): what the machine looked like when the run started. Every key is `null` when it could not be read; nothing is guessed. `bench --require-quiet` refuses to start unless `ac_power` is true, `low_power_mode` is false, `pressure_level` is 1 and `other_llama_servers` is 0 (unknown counts as not quiet).

| Field | Meaning |
|---|---|
| `ac_power` | From `pmset -g batt`: true on AC power, false on battery. |
| `low_power_mode` | From `pmset -g` (`lowpowermode`). |
| `pressure_level` | `kern.memorystatus_vm_pressure_level` at the start. |
| `swap_used_gb` | System swap in use at the start. The spill rule measures a rise above the running minimum seen during the run (`observed.memory.swap_min_gb`), not above this value. |
| `load_average_1m` | One-minute load average at the start. |
| `other_llama_servers` | Processes whose command line contains `llama-server` (found with `pgrep -fl`, so a wrapper such as `make` or a shell also counts, which errs towards refusing), other than the one named by `--server-pid`. Other jobs are not detected: closing them is the operator's job, this records only what is checkable. |
| `free_disk_gb` | Free space on the volume the run started from. |

## `observed.power` — on-die power during the timed generations `[MEASURE]`

Written for every run, so a missing number always has a reason. `bench --power auto|sudo|off` (default `auto`) chooses how powermetrics is run: `auto` only if the process is already root, `sudo` as `sudo -n powermetrics ...` (the operator primes the credential with `sudo -v`; Python and the results file stay non-root; bench checks `sudo -n true` before the model loads and again before sampling, so a lapsed credential never costs a finished run), `off` not at all. The sampler wraps the batch-1 iterations only (the energy per token that pairs with the batch-1 tokens/s the cost crossover uses), not the load, the warm-up or the concurrency ramp. `window_s` starts once powermetrics is known to be running (the `sudo -n` startup check lasts under one sample), so no idle lead-in is sampled before the first generation.

**It is on-die CPU + GPU + ANE power from powermetrics, not wall power** (no display, SSD, RAM rails, charging or PSU loss), and it includes whatever else is running on the chip, so it needs the same quiet machine as the timings. `scope` says so in the file.

Keys: `status`, `detail`, `avg_watts`, `samples`, `interval_ms`, `window_s`, `expected_samples`, `min_watts`, `max_watts`, `scope` and, only for a measurement, `label` (`"MEASURE"`).

| `status` | Meaning |
|---|---|
| `measured` | Enough samples arrived: `avg_watts`, `min_watts` and `max_watts` are set and `env.power_source` is `"powermetrics"`. |
| `not-installed` | No `powermetrics` binary, or it could not be started in `auto` mode (`detail` names the exception). |
| `not-root` | `auto` mode and this process is not root; powermetrics was not started. |
| `sudo-unavailable` | `sudo` mode and the `sudo -n powermetrics` child exited at once (usually a password was needed) or could not be started; `detail` is the first line of its stderr or the exception. |
| `no-samples` | powermetrics ran but no sample line was read. |
| `too-few-samples` | Fewer samples than half of `expected_samples` (`window_s * 1000 / interval_ms`), or fewer than 5, or powermetrics ended at its own sample bound before the run did: a pipe that drops its tail cannot pass as measured. |
| `off` | `--power off`. |

`detail` is set whenever a reason is known: the child's stderr line, the exception that stopped it starting, a note that a root-owned child could not be signalled (it then ends at its own sample bound), the sample bound being reached, or, on a measurement, that fewer than 90% of the expected samples arrived (the tail may have been lost to pipe buffering; the figure is still reported, with `samples` and `expected_samples` beside it). `bench` checks `sudo -n true`, not the powermetrics command itself, so a sudoers rule limited to powermetrics would be refused.

Every status except `measured` has `avg_watts` `null`: no number is ever produced without a reading. `samples` is how many arrived, `expected_samples` how many the window should have held. A figure passed with `--power-watts` is not in this block: it is an assumption and is marked "assumed" in `derived.cost_crossover.power_source`.

## `protocol` — what was run

`prompt_sha256`, `max_tokens`, `iters`, `warmup_generations` (1: one warm-up generation with the measured prompt and `max_tokens`), `warmup_max_tokens`, `tpot_drop_leading_tokens` (the `--warmup` flag: leading tokens dropped from the TPOT median), `context_len`, and `generated_tokens` (one entry per iteration, so a run that hit end-of-text before `max_tokens` is visible).

## `derived` — computed, not measured

| Field | Label | Meaning |
|---|---|---|
| `roofline` | `DERIVED` | `{tokens_per_sec_ceiling, ms_per_token_floor, bytes_read_per_token, memory_bandwidth_gb_s, label, basis}`: bandwidth ÷ bytes read per token (FACTS §8). A ceiling, never an observed rate; `basis` says whether the KV term came from `config.json`. |
| `weight_memory_gb` | `DERIVED` | params × bytes/param (FACTS §6). A nominal figure; real 4-bit files run above it. |
| `cost_crossover` | `DERIVED` from `MEASURE` (power measured) or `DERIVED` with assumed power | Present only when every input is given and sourced; see **`derived.cost_crossover`** below. |
| `concurrency` | `MEASURE` | Present only with `--concurrency`; see **`derived.concurrency`** below. Measured, but kept here with the ramp that produced it. |

### `derived.concurrency`

Keys: `budget_ms_per_token`, `max_users_within_budget`, `limited_by`, `parallel_slots`, `skipped_levels`, `percentile_method`, `p95_definition`, `prompt`, `levels` and `label`. Only a llama.cpp server is a valid target: `bench` refuses `--concurrency` for the in-process MLX runtime (it serializes generations, so a ramp would measure queueing).

- `levels` holds one entry per level that ran (below), and `label` is `"MEASURE"`.
- `percentile_method` is `"nearest-rank"` (`sorted(values)[ceil(p * n / 100) - 1]`); `p95_definition` is `"pooled per-token gaps"`: the p95 over the inter-token gaps of every completed request at the level (each request's leading `--warmup` gaps dropped). `prompt` is `"identical for every user"`, so read it together with `observed.server.cache_check`.
- `max_users_within_budget` is the largest **tested** level that passed before the first failing level: a lower bound on the grid that was run (a doubling grid says "at least 8", not "exactly 11"), not a bisected maximum. `limited_by` says what ended it: `"budget"` (a level failed; with `--full-ramp` later levels may still be on file), `"slots"` (every tested level passed and `skipped_levels` above `parallel_slots` were not run: the number is the server's slot count, not a budget limit) or `"levels"` (every requested level passed).
- `parallel_slots` is the server's slot count; levels above it are never run, because a server with fewer slots queues the extra requests and would pass as batching it never did.
- Each `levels[]` entry: `concurrency`, `completed` (requests with a steady-state gap), `errors` and `error_types` (exception class names), `short` (finished but no steady-state gap), `p50_tpot_ms` and `p95_tpot_ms` (pooled gaps), `request_p95_tpot_ms` (p95 over per-request medians, the pre-1.3 definition, kept for reference), `ttft_p50_ms` and `ttft_p95_ms`, `wall_s` (all requests released together to the last completion), `aggregate_tokens_per_sec` (generated tokens of every request over `wall_s`), `within_budget`. A level **passes** only if `completed == concurrency` and the p95 is within the budget: an errored or short request is a failure, never ignored. A value that cannot be computed (every request failed) is `null`, not `NaN`, so one bad level does not stop the file being written.

### `derived.cost_crossover`

Present only when `bench` has a power figure (a powermetrics measurement, or `--power-watts`, flagged "assumed") **and** `--electricity-rate`, `--machine-cost`, `--currency` and a source for each; there are no defaults, and a missing input leaves the block out with one line on stderr naming it. Keys: `inputs`, `local_usd_per_1m_output_tokens`, `vs_api`, `notes` and `power_source`.

- `inputs`: `tokens_per_sec`, `power_watts` (on-die CPU+GPU+ANE, not wall power), `electricity_rate_per_kwh` and `machine_cost_usd` (both in USD, as the arithmetic used them) and `provenance`.
- `provenance` holds the values as the user gave them and where each came from: `machine_cost`, `electricity_rate` (per kWh, in `currency`; the USD figure the arithmetic used is `inputs.electricity_rate_per_kwh`), `currency`, `machine_cost_source`, `electricity_rate_source`, `power_source`, and, only for a non-USD currency, `units_per_usd` (units of that currency per 1 USD) and `units_per_usd_source`. For a non-USD currency both are mandatory: without them the block is absent. Giving them with USD is refused before the run (it is almost certainly the wrong `--currency`). Sources are free text the user wrote; the harness does not check them.
- `vs_api[]`: `api_name`, `api_output_usd_per_1m`, `api_citation`, `api_note` (a dated caveat on that price, possibly empty), `read_date`, `local_usd_per_1m`, `breakeven_output_tokens` (the payback volume; `null` when the API is not dearer than local electricity) and `label` ("DERIVED from MEASURE" only when the power was measured; otherwise "DERIVED (power assumed, not measured; ...)").
- `notes`: what the payback volume is and is not. It is the output-token volume at which buying the machine beats paying the API; it ignores resale value, lifetime, idle draw and other use of the machine. It is decode only: input and prefill costs are excluded. Energy per token pairs the average power over the whole timed window (prefill included) with the median decode rate, so where the two rates differ the electricity cost per token is understated.

## `observed.server` — llama.cpp runs only `[MEASURE]`

`{label, cache_check, parallel_slots, parallel_slots_source}`, written for every llama.cpp run (not only with `--concurrency`). `parallel_slots_source` is `"spawned"` (bench started the server with `-np`), `"server-props"` (the server's own `/props` `total_slots`) or `"declared"` (the operator's `--parallel`); `null` when nothing says (a ramp then refuses to run).

`cache_check` answers whether the server honours `cache_prompt: false` (requests set it, but that is not proof): the same one-token, non-streaming request is sent twice after load and before the warm-up, and the second reply's `timings.cache_n` is read (`second_cache_n`, next to `first_cache_n` and `second_prompt_n`): `{first_cache_n, second_cache_n, second_prompt_n, bypassed}`. `bypassed` is `true` only if the server returned `timings` and the second `cache_n` is 0, `false` if it reports a cache hit, and `null` (unknown) if it returned no `timings` or the request failed (then an `error` key names the exception). A `null` or `false` means TTFT and throughput are not clean prefill figures.

## `labels` — the honesty map

```json
{
  "published": ["quality benchmark scores are from the model card, cited in FACTS.md §3"],
  "measure":   ["every field in runs[] and observed{} was measured on this machine by this harness"],
  "derived":   ["everything in derived[] is arithmetic on a published or measured value; a ceiling or an estimate, not an observation"]
}
```

## Changelog

- **1.1 → 1.2:** `value` of the latency and throughput runs is the median (it was the mean), and `iterations` keeps every iteration's value. New top-level `observed` (memory: peak RSS, Metal peak, swap and pressure readings, the spill verdict, headroom and the what-if flag) replaces the undocumented `derived.memory`; new top-level `protocol`. Spill is now an observed swap increase or pressure rise, not "peak RSS above RAM". Memory readings are decimal GB and a missing `hw.memsize` gives `null`, not an assumed 32 GB. `quant_detail` is the format only (`int4`, not `mlx-int4`), and results are named `<variant>-<runtime>-<detail>.json`. New `observed.conditions`. `report.py` refuses to write `NaN`/infinity. `derived` is documented as the code writes it. No curated result files existed under 1.1, so nothing was migrated.
- **1.0 → 1.1:** `memory_bandwidth_gb_s` is detected from the chip and memory size (M6: 16 GB = 153, 24/32 GB = 170, FACTS §4 [C21]) or taken from `--bandwidth-gb-s`, and may be `null`; the run refuses a roofline without it. `unified_memory_gb` is now GiB-based (a 32 GB Mac reads 32, not 34). No result files existed under 1.0, so nothing was migrated.
- **1.2 → 1.3:** `derived.concurrency` is redefined and extended: the p95 is over pooled per-token gaps (the per-request-median p95 stays as `request_p95_tpot_ms`), percentiles are true nearest-rank (the old rounding returned the wrong rank for some sample sizes), a level passes only if every request completed, levels carry `errors`/`error_types`/`short`, TTFT percentiles, `wall_s` and `aggregate_tokens_per_sec`, and the result carries `limited_by`, `parallel_slots`, `skipped_levels`, `percentile_method`, `p95_definition` and `prompt`; levels the server has no slots for are skipped; an empty value is `null` instead of `NaN`. New `observed.server` for llama.cpp runs (`cache_check`, `parallel_slots`, `parallel_slots_source`). `--concurrency` is refused for the in-process MLX runtime. The two committed 1.2 files are unchanged and still read.
- **1.3 → 1.4:** new `observed.power` (status, detail, average, min and max watts, sample count, interval, window and expected samples, scope), written for every run. Before 1.4 a run without root recorded only `env.power_source: null`, and a non-root `powermetrics` that exited at once looked like a started sampler with no samples. `env.power_source` is still `"powermetrics"` only for a measurement. `bench --power` is new. The committed 1.2 files are unchanged and still read.
- **1.4 → 1.5:** `derived.cost_crossover` changes. `inputs.provenance` is new (the price, rate and currency as given, each with its source, and the exchange rate and its source for a non-USD currency); `vs_api[]` gains `api_note`; new `notes`. The electricity rate and machine price have no defaults any more (the old 0.30 and 1999 were unsourced): without every input and source the block is absent. `--power-watts` must be positive. `provenance.electricity_rate` replaces a key that shared its name with the USD one. `bench` checks the cost flags before the run (a wrong combination exits 2; missing inputs are announced) and a crossover that cannot be computed after it leaves the block out while the measurements are still written. `bench` flags `--currency`, `--machine-cost-source`, `--electricity-rate-source`, `--units-per-usd` and `--units-per-usd-source` are new. The two committed 1.2 files are unchanged and still read.
