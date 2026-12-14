# results.json — the schema

Every harness run writes one `results.json` into this directory. The file is only
useful if a reader can tell exactly what produced each number, so `harness/report.py`
refuses to write a row that is missing the reproducibility envelope (the runtime
version and the chip). A number without that envelope is not reproducible and does
not ship.

## Top-level shape

```json
{
  "schema_version": "1.1",
  "written_at": "2026-07-24T12:00:00Z",
  "env": { ... },        // the reproducibility envelope, see below
  "runs": [ { ... } ],   // one entry per (model, quant, runtime, metric) measurement
  "derived": { ... },    // roofline ceiling and cost crossover computed from the runs
  "labels": { ... }      // which fields are [PUBLISHED], [MEASURE], [DERIVED]
}
```

## `env` — the reproducibility envelope (required)

`report.py` rejects the write if any **required** field is missing.

| Field | Required | Meaning |
|---|---|---|
| `chip` | yes | e.g. `"Apple M6"`. The device the run happened on. |
| `runtime` | yes | `"mlx-lm"` or `"llama.cpp"`. |
| `runtime_version` | yes | The resolved version or git commit of that runtime. |
| `unified_memory_gb` | recommended | e.g. `32`. |
| `memory_bandwidth_gb_s` | recommended | e.g. `170` for the M6 with 24 or 32 GB (FACTS §4 [C21]). `null` when the chip and memory size are not in FACTS §4 and no `--bandwidth-gb-s` was given; a roofline then refuses to run. |
| `os` | recommended | e.g. `"macOS 15.5"`. |
| `python` | recommended | Interpreter version. |
| `power_source` | optional | `"powermetrics"` if wall/GPU power was read, else `null`. |

## `runs[]` — one measurement each

| Field | Meaning |
|---|---|
| `model` | Variant name from the registry, e.g. `"E4B"`. |
| `repo_id` | The Hugging Face id that was loaded. |
| `quant` | `"full"`, `"eight_bit"`, or `"four_bit"`. |
| `quant_detail` | The concrete format, e.g. `"Q4_K_M"`, `"mlx-int4"`, `"Q8_0"`. |
| `runtime` | `"mlx-lm"` or `"llama.cpp"`. |
| `context_len` | Sequence length used. |
| `metric` | `"tpot_ms"`, `"ttft_ms"`, `"cold_start_s"`, `"tokens_per_sec"`, `"peak_rss_gb"`, `"max_concurrent_users"`. |
| `value` | The measured value. |
| `stdev` | Variance across iterations (for latency/throughput metrics). |
| `n_iters` | How many iterations produced `value` and `stdev`. |
| `label` | Always `"MEASURE"` for a `runs[]` entry. Nothing here is fabricated or hardcoded. |
| `raw_timings` | Optional per-token millisecond array, for auditing. |

`cold_start_s` is only present when the harness itself loaded the model (mlx-lm, or a spawned
llama-server). A run attached to an already running llama-server has no `cold_start_s` run: the
server was already warm, so there is nothing to measure. No schema change; no `NaN` is written.

## `derived` — computed, not measured

| Field | Label | Meaning |
|---|---|---|
| `roofline_tps_ceiling` | `DERIVED` | bandwidth ÷ bytes-read-per-token (FACTS §8). A ceiling, never an observed rate. |
| `roofline_ms_per_token_floor` | `DERIVED` | `1000 / roofline_tps_ceiling`. |
| `weight_memory_gb` | `DERIVED` | params × bytes/param (FACTS §6). |
| `local_usd_per_1m_tokens` | `DERIVED from MEASURE` | Computed from the measured `tokens_per_sec` and measured wall power (FACTS §7). |
| `breakeven_tokens_vs_<api>` | `DERIVED from MEASURE` | The token volume where local and that API row cost the same. |

## `labels` — the honesty map

A small block that names, for the reader, which numbers came from where:

```json
{
  "published": ["quality benchmark scores are from the model card, cited in FACTS.md §3"],
  "measure":   ["every field in runs[] was measured on this machine by this harness"],
  "derived":   ["everything in derived[] is arithmetic on a published or measured value; a ceiling or an estimate, not an observation"]
}
```

## Changelog

- **1.0 → 1.1:** `memory_bandwidth_gb_s` is detected from the chip and memory size (M6: 16 GB = 153,
  24/32 GB = 170, FACTS §4 [C21]) or taken from `--bandwidth-gb-s`, and may be `null`; the run
  refuses a roofline without it. `unified_memory_gb` is now GiB-based (a 32 GB Mac reads 32, not 34).
  No result files existed under 1.0, so nothing was migrated.
