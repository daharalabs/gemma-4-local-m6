# Gemma 4, fully local

[![CI](https://github.com/sourav-dhar/gemma-4-local-m6/actions/workflows/ci.yml/badge.svg)](https://github.com/sourav-dhar/gemma-4-local-m6/actions/workflows/ci.yml)

Built on the [Gemma 4, fully local starter](https://github.com/VizuaraAI/capstone-gemma-4-local) by Vizuara AI Labs (Apache-2.0); retargeted to an Apple M6 / 32 GB reference machine.

## What you'll build

You build a small, runnable system for one Gemma 4 variant: a model registry and
downloader, a quantization ladder that shrinks the weights one rung at a time (BF16 to
8-bit to 4-bit), a benchmark harness that loads each rung and times real token
generation, and an analysis layer that reads the results and states the latency /
privacy / cost verdict. The deliverable is measured, not asserted: you run the harness on
your own 32GB machine and read what actually happens.

## How to finish this capstone

The graded artifact is a `results/m6-32gb/<variant>-<runtime>-<detail>.json` (for example `E4B-mlx-int4.json`) file written by the
harness, carrying the full reproducibility envelope (model, quant rung, runtime version,
chip, unified-memory size, macOS version, raw per-token timings). `harness/report.py`
refuses to write a file missing the chip or runtime version, so an un-reproducible number
cannot ship. You are done when:

- You have built at least one variant down all three rungs (full, 8-bit, 4-bit).
- The harness has written a `results.json` that passes `Env.validate()`.
- From that file you can state sustained tokens/sec with its variance, the peak memory and
  spill point, and the max concurrent users under your p95 ms/token budget.
- You have run `analysis/when_local_wins.py` and can give the latency, privacy, and cost read.
- `make test` passes (registry vs FACTS §1, memory math vs FACTS §6, the envelope gate).

Every number you report is `[PUBLISHED]` with its citation, `[MEASURE]` with the reproduce
command, or `[DERIVED]` arithmetic marked as a ceiling. Nothing is fabricated.

A quantization ladder and a benchmark harness that find where a 32GB Mac beats an API
for running Gemma 4 on your own hardware. You download a variant, build it down the
ladder (BF16 to 8-bit to 4-bit), and measure what actually happens: time per output
token, time to first token, cold start, the memory ceiling, how many concurrent users
fit under a latency budget, and the point where local inference costs less than the API.

This repo has one rule, and the whole design follows from it. A throughput or latency
number is either published with a citation, or you measure it with the harness and the
reproduce command sits next to the result. There is no third option, and there is no
fabricated tokens/sec anywhere in the tree. `harness/report.py` refuses to write a
result file that is missing the runtime version or the chip, so a number you cannot
reproduce cannot ship. The pinned facts, with their sources, are in
[`FACTS.md`](FACTS.md); the build plan is in [`SPEC.md`](SPEC.md).

## The whole idea

At batch 1, decoding one token means reading the model's weights out of memory once.
So single-stream speed tracks memory bandwidth far more than it tracks raw compute. A
Mac helps here because its unified memory lets the GPU read weights at full bandwidth
with no copy from host to device, which is why a Mac can hold its own against a discrete
GPU of the same VRAM for local single-stream inference. The reference machine for this
project is a 32GB Apple M6 at 170 GB/s (FACTS §1, §4).

Given that, the local question is small and concrete: which rung of the quantization
ladder fits in 32GB, and how fast does it read? The ladder shrinks the weights (2 bytes
per parameter at BF16, 1 at 8-bit, 0.5 at 4-bit), and the harness measures the speed and
the memory. The roofline tells you the ceiling; the harness tells you the floor; the gap
between them is the efficiency story you can tell without inventing a number.

## What you build

- A **model registry** ([`models/registry.yaml`](models/registry.yaml)) of the five
  Gemma 4 variants, mirroring FACTS §1, plus a downloader that checks the pulled size.
- A **quantization ladder** ([`quantize/`](quantize/)) that builds each rung two ways:
  INT8 and INT4 on Apple Silicon through MLX, and F16 / Q8_0 / Q4_K_M through llama.cpp
  for a portable GGUF or an NVIDIA target. AWQ and GPTQ are the 4-bit weight-only export
  recipes. FP8 is documented as an NVIDIA-only rung, with no Mac path
  ([`quantize/fp8_note.md`](quantize/fp8_note.md)).
- A **benchmark harness** ([`harness/`](harness/)) that loads a built model on a runtime,
  generates real tokens, records the arrival time of each one, and writes a
  `results.json` carrying the full reproducibility envelope.
- An **analysis layer** ([`analysis/`](analysis/)) that reads the results and states the
  three-way verdict from FACTS §10 (latency, privacy, cost) and draws the charts.

## Architecture

```
  FACTS.md  (pinned: models, hardware, quant, prices, the labelling rule)
     │
     ▼
  models/registry.yaml ──► models/download.py ──► quantize/ladder.py
                                                     │  mlx_convert (INT8/INT4, Metal)
                                                     │  gguf_convert (F16/Q8_0/Q4_K_M)
                                                     │  awq_export / gptq_export (4-bit)
                                                     ▼
                                              a built model (MLX dir or .gguf)
                                                     │
                                                     ▼
  harness/bench.py ── runtimes/{mlx,llamacpp} ── per-token timings
     ├─ memory.py       peak resident set, the spill point
     ├─ power.py        on-die watts (powermetrics, not wall), for energy/token
     ├─ concurrency.py  ramp users to a p95 ms/token budget
     ├─ roofline.py     the DERIVED ceiling: bandwidth ÷ bytes-per-token
     ├─ cost.py         the crossover: local $/1M-token vs the API price table
     └─ report.py       writes results.json, refusing any row missing the envelope
                                                     │
                                                     ▼
  analysis/when_local_wins.py   latency · privacy · cost verdict
  analysis/plots.py             ms/token, tokens/sec vs ceiling, cost crossover
```

Every number that leaves this system is labelled. `[PUBLISHED]` values come from a cited
source. `[MEASURE]` values come from your run and carry the reproduce command.
`[DERIVED]` values are arithmetic on a published or measured number, presented as a
ceiling or an estimate, never as an observation.

## Step by step

1. **Install.** The core package is light so the logic is readable on any machine.
   Add the Apple Silicon runtime with the `mlx` extra:

   ```bash
   pip install -e '.[analysis,dev]'
   pip install -e '.[mlx]'          # macOS arm64, for the MLX path
   ```

2. **Set your environment.** A Hugging Face token is optional: the Gemma 4 repos are public
   (Apache-2.0, FACTS [C22]). For a gated repo run `hf auth login` or export `HF_TOKEN`.
   Nothing loads `.env` automatically; nothing here reads a key from anywhere but the environment.

3. **Download a variant.** Start with E4B; it fits 32GB at every rung.

   ```bash
   python -m models.download --variant E4B
   ```

4. **Build the ladder.** Build all three rungs for the MLX target:

   ```bash
   python -m quantize.ladder --variant E4B --target mlx --rungs all
   ```

5. **Benchmark a rung.** This measures TPOT, TTFT, cold start, and tokens/sec, samples
   peak memory and power while it runs, attaches the derived roofline and cost crossover,
   and writes `results.json`:

   ```bash
   python -m harness.bench --model ./models/build/E4B-mlx-int4 \
       --variant E4B --runtime mlx --quant four_bit --quant-detail int4 \
       --iters 5 --max-tokens 128 --require-quiet
   ```

6. **Read the verdict.** Turn the result into the latency / privacy / cost read:

   ```bash
   python -m analysis.when_local_wins --results results/m6-32gb/E4B-mlx-int4.json
   ```

7. **Draw the charts** (optional): `python -m analysis.plots 'results/m6-32gb/*.json' --out-dir analysis`.

For the whole thing end to end, one variant at a time:
`scripts/run_full_ladder.sh E4B mlx`. To prove the harness works before a big download:
`make smoke`.

## Reproduce

The commands below match `scripts/` and the `Makefile` exactly, so this block and the
code cannot drift.

```bash
# 0. install (core + analysis + dev), then the Apple Silicon runtime
pip install -e '.[analysis,dev]' && pip install -e '.[mlx]'

# 1. pull a variant (a token is optional; see step 2)
python -m models.download --variant E4B

# 2. build every rung: full (bf16) -> eight_bit (INT8) -> four_bit (INT4)
python -m quantize.ladder --variant E4B --target mlx --rungs all

# 3. measure one rung; writes results/m6-32gb/E4B-mlx-int4.json with the full envelope
#    (that file is committed, so add --force or --out <path> to re-run: never overwritten silently)
python -m harness.bench --model ./models/build/E4B-mlx-int4 \
    --variant E4B --runtime mlx --quant four_bit --quant-detail int4 \
    --iters 5 --max-tokens 128 --require-quiet

# 4. the portable GGUF path (a CPU box or an NVIDIA host; off a Mac drop --require-quiet, it needs pmset)
python -m quantize.ladder --variant E4B --target gguf --rungs four_bit
# 8 slots of 4096 tokens each: -c is the total the server divides between its slots
llama-server -m ./models/build/E4B-Q4_K_M.gguf --host 127.0.0.1 --port 8080 -c 32768 -np 8 &
python -m harness.bench --model ./models/build/E4B-Q4_K_M.gguf \
    --variant E4B --runtime llamacpp --quant four_bit --quant-detail Q4_K_M \
    --concurrency --parallel 8 --budget-ms 50 --require-quiet --server-pid $!

# 5. the verdict and the charts
python -m analysis.when_local_wins --results results/m6-32gb/E4B-mlx-int4.json
python -m analysis.plots 'results/m6-32gb/*.json' --out-dir analysis

# 6. the cost crossover: your decode rate, your on-die power (not wall power), and YOUR
#    price and electricity rate, each with where it comes from (there are no defaults)
python -m harness.cost --tokens-per-sec <measured> --power-watts <measured> \
    --machine-cost <price> --electricity-rate <per kWh> --currency <USD|INR|...> \
    --machine-cost-source "<invoice or store page, date>" \
    --electricity-rate-source "<your bill, or a tariff order with its page>"
#    a non-USD currency also needs --units-per-usd <units per 1 USD> --units-per-usd-source "<rate, date>"
#    sources are free text and are committed with the result: no account numbers or personal details
```

Or through the Makefile: `make download`, `make ladder`, `make bench`, `make verdict`,
`make plots`, `make test`.

## Results

Two kinds of number appear here, and they never mix. Quality scores are `[PUBLISHED]`
from the model card, quotable with their citation. Speed and memory are `[MEASURE]`: the
table shows the reproduce command, not a number we invented. The roofline column is
`[DERIVED]`, a ceiling computed from published bandwidth and parameter counts, marked as
a ceiling and never as an observed rate.

### Published quality scores (FACTS §3 [C1])

These describe what a model knows. They say nothing about how fast it runs locally, and
the harness never uses a quality score as evidence about speed.

| Benchmark | 31B | 26B A4B | 12B Unified |
|---|---|---|---|
| MMLU-Pro | 85.2% | 82.6% | 77.2% |
| GPQA Diamond | 84.3% | 82.3% | 78.8% |
| AIME 2026 | 89.2% | 88.3% | 77.5% |
| LiveCodeBench v6 | 80.0% | 77.1% | 72.0% |

### What you measure, on your machine

Every speed and memory cell in this table is produced by running the harness. The
roofline ceiling is derived and weights-only; the KV cache lowers it, and no runtime
reaches it, so your measured rate will sit below it. That gap is the point, not a defect.

| Variant | Rung | Weight memory (DERIVED, FACTS §6) | Roofline ceiling on M6 at 170 GB/s (DERIVED, weights only) | TPOT / tokens/sec / peak RSS |
|---|---|---|---|---|
| E4B | 4-bit | ~4.0 GB | ~42 tok/s ceiling | run `make bench VARIANT=E4B DETAIL=int4` |
| E4B | 8-bit | ~8.0 GB | ~21 tok/s ceiling | run `make bench QUANT=eight_bit DETAIL=int8` |
| 12B | 4-bit | ~6.0 GB | ~28 tok/s ceiling | run `make bench VARIANT=12B DETAIL=int4` |
| 12B | 8-bit | ~12.0 GB | ~14 tok/s ceiling | run `make bench VARIANT=12B QUANT=eight_bit` |
| 26B A4B | 4-bit | ~12.6 GB total (3.8B active) | ~89 tok/s ceiling on active params | run `make bench VARIANT=26B-A4B` |
| 31B | 4-bit | ~15.4 GB | ~11 tok/s ceiling | run `make bench VARIANT=31B DETAIL=int4` |

The 26B A4B row is where the MoE trap shows up (FACTS §1). It reads like its 3.8B active
budget, so its ceiling is high, but all 25.2B parameters stay resident, so its memory
footprint is the 12.6 GB at 4-bit, not the active slice. Compute per token scales with
the active parameters; memory scales with the total. Do not read "3.8B active" as "3.8B
of memory."

### When does local win

`analysis/when_local_wins.py` reads a `results.json` and states three things from the
measured file:

- **Latency.** A Mac wins on time to first token and on short single-stream requests,
  because there is no network round trip. An API wins on sustained high-concurrency
  throughput, where its batched serving takes over. The concurrency ramp reports the
  last user count that stayed under your p95 ms/token budget.
- **Privacy.** The prompt and the output stay on the device. We state that as an
  advantage and do not convert it to a dollar figure.
- **Cost.** `harness/cost.py` computes the local marginal cost per million output tokens
  from your measured tokens/sec and measured on-die power (powermetrics, not wall power), then the break-even output
  volume against each dated API price in FACTS §7. Below the break-even the API is
  cheaper; above it, local is. We publish the formula and the command, not a single
  universal crossover number, because the answer depends on your decode rate, your power
  draw, and your electricity rate.

## The labelling rule, in code

The discipline is not a promise in prose; it is enforced by the code.

- `harness/report.py` calls `Env.validate()` before writing, and raises
  `IncompleteEnvelopeError` if the chip or the runtime version is missing or unknown.
  A result without its machine does not get written.
- `harness/references.py` holds the published constants (hardware bandwidth, API prices,
  quality scores) in one place, each with its FACTS citation and read date, so a
  reviewer checks them once.
- `harness/roofline.py` labels every ceiling `DERIVED (ceiling, not observed)` and pairs
  it with the measure command in its docstring.
- Weights, GGUFs and scratch `results/*.json` are git-ignored, so nothing heavy enters history;
  only the curated runs in `results/m6-32gb/` are committed (each with its reproduce command and
  the conditions it was taken under), and no key is ever hardcoded (everything reads from
  the environment; `.env.example` documents the names).

Run `make test` to check the registry against FACTS §1, the memory math against FACTS §6,
and the report envelope gate.

## Layout

```
gemma-4-local/
├── models/        registry.yaml (the lineup) + download.py (pull + size check)
├── quantize/      ladder.py + mlx_convert / gguf_convert / awq_export / gptq_export + fp8_note.md
├── harness/       bench.py + runtimes/{mlx,llamacpp} + memory/power/concurrency/roofline/cost/report
├── analysis/      when_local_wins.py + plots.py
├── results/       scratch runs (git-ignored) and the curated m6-32gb/ results; SCHEMA.md describes results.json
├── scripts/       run_full_ladder.sh + smoke.sh
├── tests/         registry, memory math, report envelope, roofline/cost
├── Dockerfile · docker-compose.yml   the portable GGUF path, containerized
└── Makefile       every command above, in one place
```

## Citations

Full sources and read dates are in [`FACTS.md`](FACTS.md). The ones this README leans on:

- [C1] Gemma 4 model card, Google AI for Developers — https://ai.google.dev/gemma/docs/core/model_card_4
- [C2] google/gemma-4-26B-A4B, Hugging Face — https://huggingface.co/google/gemma-4-26B-A4B
- [C21] MacBook Pro 14-inch (M6) Technical Specifications, Apple — https://www.apple.com/macbook-pro/liquid-retina-xdr-display/specs/
- [C9] NVIDIA Hopper: H100 and FP8 support, Lambda — https://lambda.ai/blog/nvidia-hopper-h100-and-fp8-support
- [C10] FP8 W8A8, vLLM docs — https://docs.vllm.ai/en/latest/quantization/fp8.html
- [C11] Explore large language models on Apple silicon with MLX, WWDC25 — https://developer.apple.com/videos/play/wwdc2025/298/
- [C13] llama.cpp quantize README, ggml-org — https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
- [C15] AWQ: Activation-aware Weight Quantization, arXiv 2306.00978 — https://arxiv.org/abs/2306.00978
- [C17] GPTQ, arXiv 2210.17323 — https://arxiv.org/abs/2210.17323
- [C19] Gemini API pricing, Google AI for Developers — https://ai.google.dev/gemini-api/docs/pricing

Prices and leaderboard scores drift. Re-check them against FACTS §7 and §3 before any
surface that quotes them goes public.

## License

Apache 2.0 (see [`LICENSE`](LICENSE)), matching the license of the Gemma 4 weights.
