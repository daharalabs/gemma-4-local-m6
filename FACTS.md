# FACTS.md — Gemma 4, Fully Local

The single source of truth for this capstone. The repo, the website, the slide deck, and
the companion book all draw their numbers, names, and claims from this file and must not
contradict it. If a fact is not pinned here, it does not go into any surface.

---

## 0. The honesty rule (read first, obey everywhere)

This project runs on a laptop, not on production GPU infrastructure. We cannot generate a
throughput or latency benchmark here, so we do not invent one.

Every number in this file is one of two kinds, and it is always labelled:

- **[PUBLISHED]** — a real figure from a named source, with a URL in the Citations section.
  A downstream surface may quote it as long as it keeps the citation.
- **[MEASURE]** — a number you will produce by running the harness on your own hardware.
  Downstream surfaces must present these as "run the harness to measure this," never as a
  settled result. The exact reproduce command goes next to the claim.

A third kind is allowed and marked **[DERIVED]**: plain arithmetic on a [PUBLISHED] number
(for example, weight memory = parameter count × bytes per parameter, or a roofline ceiling =
memory bandwidth ÷ bytes read per token). A [DERIVED] value is a ceiling or an estimate, not
a measurement. It is always paired with the [MEASURE] step that confirms the real value.

Rules for every writer, verifier, and figure agent:

1. Do not fabricate a tokens/sec, ms/token, cold-start, or memory number. If it is not
   [PUBLISHED] here, it is [MEASURE], and the text says so.
2. Do not present a [DERIVED] ceiling as an observed result. A roofline says "no faster than
   X"; the harness says "we actually saw Y."
3. Prices and benchmark scores drift. Every one carries the date it was read. Re-check before
   publishing.
4. When in doubt, describe the trend in words and point at the reproduce command. A paying
   student will re-run the harness and check.

---

## 1. The models — Gemma 4 lineup

Source: the official Gemma 4 model card and the Hugging Face model repo. [C1][C2] All figures
below are **[PUBLISHED]** unless marked otherwise.

Gemma 4 is Google DeepMind's open-weight family, Apache 2.0 licensed, with a training-data
cutoff of January 2025. [C1] Five variants:

| Variant | Params (total) | Active params | Architecture | Context | Modalities |
|---|---|---|---|---|---|
| **E2B** | 5.1B with embeddings (2.3B effective) | dense | dense + Per-Layer Embeddings | 128K | text, image, audio |
| **E4B** | 8B with embeddings (4.5B effective) | dense | dense + Per-Layer Embeddings | 128K | text, image, audio |
| **12B Unified** | 11.95B | dense | dense | 256K | text, image, audio |
| **26B A4B** | 25.2B | 3.8B active | Mixture-of-Experts | 256K | text, image |
| **31B** | 30.7B | dense | dense flagship | 256K | text, image |

26B A4B expert configuration (from the model repo): 8 active experts of 128 total plus 1
shared expert, ~550M-parameter vision encoder, 30 layers, sliding-window attention (window
1024), vocabulary 262K. [C2]

Reported release timing: launched March 31, 2026, announced April 2, 2026. This date comes
from secondary coverage, not the model card, so treat it as **reported**, not primary. [C3]

**The MoE memory trap (important, honest note).** The 26B A4B activates only 3.8B parameters
per token, but all 25.2B parameters must be resident in memory to route across experts.
Memory is set by **total** parameters, not active ones. Compute per token scales with the
active 3.8B; footprint scales with the full 25.2B. Do not tell a reader a 26B A4B "only needs
3.8B of memory."

### The 32GB reference machine

The reference device is a MacBook Pro with an **Apple M6** and 32GB of unified memory
(measured with `sysctl` / `system_profiler`; the chip's published bandwidth is in §4 [C21]).
By weight memory alone, a 32GB machine holds E2B and E4B at every rung, 12B (BF16 ≈ 24 GB is
tight, expect spill; 8-bit and 4-bit comfortably), 26B A4B at 8-bit (≈ 25 GB, tight) and
4-bit, and 31B at 4-bit; 31B at 8-bit (≈ 31 GB) does not fit. Those are **[DERIVED]**
hypotheses: the harness measures the real peak and the spill. See §6 for the arithmetic.

---

## 2. Prior generation, for context — Gemma 3

Used only where a chapter needs the predecessor for contrast. **[PUBLISHED]**, from the Gemma 3
model card and launch materials. [C5][C6]

- Sizes: 1B, 4B, 12B, 27B. Released March 12, 2025. Context up to 128K, 140+ languages,
  text + image. [C5][C6]
- Training tokens: 27B on 14T, 12B on 12T, 4B on 4T, 1B on 2T. [C6]
- Gemma 3 27B-IT scores 67.5 on MMLU-Pro. [C6]

Do not blend Gemma 3 and Gemma 4 numbers in a single claim. Label the generation every time.

---

## 3. Published benchmark scores (Gemma 4)

**[PUBLISHED]**, from the Gemma 4 model card. [C1] These are *quality* scores. They say nothing
about local throughput or latency — that is what the harness measures (§8, §10). Keep the two
apart on every surface.

| Benchmark | 31B | 26B A4B | 12B Unified |
|---|---|---|---|
| MMLU-Pro | 85.2% | 82.6% | 77.2% |
| GPQA Diamond | 84.3% | 82.3% | 78.8% |
| AIME 2026 | 89.2% | 88.3% | 77.5% |
| LiveCodeBench v6 | 80.0% | 77.1% | 72.0% |

Additional 26B A4B scores from the model repo: Codeforces ELO 1718, MMMU-Pro 73.8%,
MATH-Vision 82.4%. [C2]

Editorial constraint: quote these only for *what the model knows*, never as evidence about
*how fast it runs locally*. A sharp reader will notice if a throughput claim leans on a
quality benchmark.

---

## 4. Hardware — bandwidth is the number that matters

At batch 1, single-stream decoding is **memory-bandwidth bound**: each new token requires
reading the model's weights (plus the KV cache) out of memory once. So sustained tokens/sec
tracks memory bandwidth far more than it tracks raw compute. These bandwidth figures are the
spine of the whole analysis.

**Apple M6 — the reference chip** (**[PUBLISHED]**, Apple MacBook Pro technical specifications,
14-inch, read 2026-12-14) [C21]. Apple lists no other M6 memory configurations:

| Chip | Unified memory | Memory bandwidth |
|---|---|---|
| Apple M6 | 16GB | 153 GB/s |
| Apple M6 | 24 or 32 GB | 170 GB/s |

Apple's page words the 16GB line as "16GB unified memory (153GB/s memory bandwidth)", gives
170GB/s for the 24 and 32 GB configurations, and gives the chip as "Up to 170GB/s memory
bandwidth". [C21] The reference machine here has 32GB, so its published bandwidth is
**170 GB/s**. The bandwidth is a published figure; this repo does not measure it.

**Apple M4 family, historical comparison only** (**[PUBLISHED]**, Apple newsroom and tech
specs) [C4][C7][C8]: <!-- historical -->

| Chip | Max unified memory | Memory bandwidth |
|---|---|---|
| M4 Pro <!-- historical --> | 64GB | 273 GB/s |
| M4 Max (16-core CPU / 40-core GPU) <!-- historical --> | 128GB | 546 GB/s |
| M4 Max (14-core CPU / 32-core GPU, binned) <!-- historical --> | 128GB | 410 GB/s |

The reference machine is the 32GB M6 at **170 GB/s** [C21]. Unified memory means the GPU reads
model weights at that full bandwidth with no host-to-device copy — this is why a Mac punches
above a discrete GPU of the same VRAM for single-stream local inference.

The earlier 24GB M4 Pro reference, at 273 GB/s, is kept only as historical comparison. <!-- historical -->

**NVIDIA (the FP8 and API-cost comparison point).** FP8 is a hardware-native format on NVIDIA
GPUs of compute capability ≥ 8.9 (Ada Lovelace, Hopper); Blackwell adds FP4 and the MX
microscaling formats. [C9][C10] FP8 is **not** supported on Apple Silicon (§5). When the
analysis says "an API is faster," the API is almost always FP8/FP4 batched serving on this
class of hardware, not a laptop.

---

## 5. The quantization ladder — what each rung actually is

The brief names the ladder BF16 → FP8 → INT4. On a Mac the middle rung is not literally FP8;
be precise about this, because it is exactly the kind of detail a student checks.

| Rung | Bytes/param | On NVIDIA (vLLM/TensorRT-LLM) | On Apple Silicon (MLX) | On llama.cpp / GGUF |
|---|---|---|---|---|
| **Full** | 2 | BF16 / FP16 | BF16 / FP16 | F16 |
| **8-bit** | 1 | **FP8** (E4M3 weights/activations) | **INT8** (`-q` 8-bit) | **Q8_0** (~lossless) |
| **4-bit** | 0.5 | INT4 via **AWQ** / **GPTQ** | **INT4** (`-q` 4-bit) | **Q4_K_M** (~4.5 bpw) |

Key facts, all **[PUBLISHED]**:

- **FP8 formats.** E4M3 = 1 sign / 4 exponent / 3 mantissa bits, range up to ±448. E5M2 =
  1 / 5 / 2 bits, range up to ±57344. Recommended use: E4M3 for weights and activations, E5M2
  for gradients. [C9][C10] FP8 is hardware-accelerated only on NVIDIA cc ≥ 8.9; there is no
  FP8 path on Apple Silicon, so the Mac "8-bit" rung is INT8 (MLX) or Q8_0 (GGUF). [C9]
- **MLX quantization.** `mlx_lm.convert --hf-path <model> -q` quantizes to 4-bit; MLX supports
  mixed 3/4/6/8-bit group quantization tuned for Metal. [C11][C12]
- **GGUF / llama.cpp quant types.** Legacy: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0. K-quants:
  Q2_K … Q6_K with _S/_M/_L mixes, built on 256-weight super-blocks with per-sub-block scales.
  Q8_0 is symmetric 8-bit and near-lossless (~0.01 perplexity increase vs F16); Q4_K_M is
  ~4.5 bits per weight and the common 4-bit default. [C13][C14]
- **AWQ** (Activation-aware Weight Quantization): protects the ~1% most salient weights by
  scaling from activation statistics; 4-bit weight-only; MLSys 2024 best paper. [C15][C16]
- **GPTQ**: layer-wise, second-order (approximate Hessian) post-training quantization to 3–4
  bits. [C17] At 4-bit both AWQ and GPTQ typically hold quality loss under a few percent on
  general tasks. [C18]

The ladder we actually build and measure on the Mac is therefore:
**BF16 → INT8 (MLX) / Q8_0 (GGUF) → INT4 (MLX) / Q4_K_M (GGUF), with AWQ and GPTQ as the
4-bit weight-only recipes when exporting for a GGUF or NVIDIA target.**

---

## 6. Memory arithmetic — what fits in 32GB

**[DERIVED]** — plain arithmetic on the [PUBLISHED] parameter counts (§1). Weight memory only.
It excludes the KV cache, activations, and OS/runtime overhead, so the real ceiling is lower.
The harness measures the true resident-set peak (§8).

Weight memory ≈ parameter count × bytes per parameter (2 / 1 / 0.5 for full / 8-bit / 4-bit).

| Variant | Full (BF16) | 8-bit | 4-bit | Fits in 32GB (weights only)? |
|---|---|---|---|---|
| E4B (8B w/ emb) | ~16 GB | ~8 GB | ~4 GB | yes at every rung |
| 12B Unified (11.95B) | ~24 GB | ~12 GB | ~6 GB | 8-bit and 4-bit yes; BF16 tight, expect spill |
| 26B A4B (25.2B total) | ~50 GB | ~25 GB | ~12.6 GB | 4-bit yes; 8-bit tight; BF16 no; remember §1 (total, not active) |
| 31B (30.7B) | ~61 GB | ~31 GB | ~15.4 GB | only 4-bit; 8-bit (~31 GB) does not fit |

**KV cache** grows with context and adds to the ceiling. Per token, per layer, it stores a key
and a value vector for every KV head:

```
kv_bytes ≈ 2 × n_layers × n_kv_heads × head_dim × seq_len × bytes_per_elem × batch
```

Fill `n_layers`, `n_kv_heads`, `head_dim` from each variant's `config.json`; the harness reads
them so you do not hand-transcribe. This is why "the weights fit" is not the same as "the run
fits" — a long context or several concurrent users can push an 8-bit 26B A4B (~25 GB of weights) past 32GB. The harness
reports the real peak and the point where it spills.

---

## 7. Cost — the API price references and the crossover formula

Local inference trades a per-token API charge for the fixed cost of owning the machine plus the
electricity per token. There is a break-even token volume. Below it, the API is cheaper; above
it, local is cheaper.

**API price references**, each **[PUBLISHED]** and date-stamped **read 2026-12-14**. Prices
drift; re-check before publishing.

| Model / provider | Input $/1M tok | Output $/1M tok | Source |
|---|---|---|---|
| Gemini 2.5 Flash-Lite (Google) | $0.10 | $0.40 | [C19] |
| Gemini 3.1 Flash-Lite (Google) | $0.25 | $1.50 | [C19] |
| Gemma 3 12B (DeepInfra) | $0.05 | $0.15 | [C20] |
| Gemma 3 27B (DeepInfra) | $0.08 | $0.16 | [C20] |

Re-read 2026-12-14: the two Gemini rows are unchanged (standard tier, text/image/video; audio is
priced higher and is not used here). The DeepInfra rows moved from the 2026-07-24 read
($0.10 out for 12B; $0.09 in and $0.17 out for 27B).

Note: the 2026-07-24 read recorded that Google scheduled Gemini 2.5 Flash-Lite for retirement
on 2026-10-16 [C19]. The 2026-12-14 read of the pricing page did not confirm any retirement
callout for it (the tail of that page was read through a summary, not verbatim), so treat the
retirement date as **unconfirmed** and re-check before citing it.

**The crossover, stated as a formula (not a fabricated result).**

```
API cost for N output tokens         = N × price_per_token_api
Local cost for N output tokens       = machine_amortized_cost + N × energy_per_token × electricity_rate
                                        where energy_per_token = machine_power_watts / (3600 × measured_tokens_per_sec)
Break-even N  ⇒  the two are equal.
```

Everything on the local side except the constants comes from **[MEASURE]**: `measured_tokens_per_sec`
is the harness's sustained figure, `machine_power_watts` is the power you measured during the run: the harness reads on-die CPU+GPU+ANE power from powermetrics (not wall power, so it excludes the display, SSD and PSU losses), or you state a figure and it is labelled an assumption.
The harness prints the break-even N and the $/1M-token local figure so a reader can compare it to
the table above on their own hardware and electricity rate. Do not publish a single universal
crossover number — publish the formula and the reproduce command, and let the harness fill it in.

---

## 8. The roofline — the one derived ceiling we allow

**[DERIVED]** and always labelled as a ceiling. Because decode at batch 1 is memory-bandwidth
bound (§4), the fastest possible single-stream rate is:

```
tokens_per_sec_ceiling ≈ memory_bandwidth / bytes_read_per_token
bytes_read_per_token   ≈ model_weight_bytes + kv_bytes_per_token
ms_per_token_floor     ≈ 1000 / tokens_per_sec_ceiling
```

Worked example, weights only, for intuition — **a ceiling, not a measurement**:
Gemma 4 12B at 4-bit ≈ 11.95B × 0.5 B ≈ 6.0 GB. On the M6 reference at 170 GB/s [C21]:
ceiling ≈ 170 / 6.0 ≈ **~28 tokens/sec**, i.e. an ms/token *floor* near 35 ms. Real sustained
throughput is lower — the KV cache adds bytes, and no runtime hits 100% of peak bandwidth. The
harness reports the actual sustained ms/token; the gap between it and this ceiling is the
"efficiency" story a chapter can tell honestly.

Every roofline number a surface shows must sit next to the [MEASURE] command that produces the
real value. A roofline is a promise about the ceiling, never a claim about the floor.

---

## 9. Tooling and versions

Name the tool; pin the exact version at build time. Do not hand-write a version string you did
not verify — the harness records the real one.

- **MLX / mlx-lm** — Apple's array framework + LLM tooling for Apple Silicon (`mlx_lm.convert`,
  `mlx_lm.generate`, `mlx_lm.server`). Repos: `ml-explore/mlx`, `ml-explore/mlx-lm`. [C11][C12]
- **llama.cpp** — `ggml-org/llama.cpp`: `llama-cli`, `llama-server`, `llama-bench`,
  `llama-quantize`, and `convert_hf_to_gguf.py`. Model format **GGUF**. [C13][C14]
- **GGUF** — the on-disk quantized format llama.cpp loads (successor to GGML).
- **vLLM** — the FP8 / batched-serving comparison runtime on NVIDIA (the "API side"). [C10]
- **Hugging Face** — `transformers` for BF16 load; `AutoAWQ` / AWQ tooling for AWQ; a GPTQ
  quantizer (e.g. `gptqmodel` / `auto-gptq`) for GPTQ; `llm-compressor` for FP8 export to vLLM.
- **Consumer runtimes** — Ollama and LM Studio, both of which wrap llama.cpp/GGUF (and LM Studio
  ships an MLX backend), included so the project speaks to non-experts.
- **The harness itself** — Python 3.11+, standard library `time`/`resource` for latency and peak
  RSS, `psutil` for live memory, and each runtime's own timing hooks. It writes `results.json`
  with the exact model, quant, runtime version/commit, and machine so any row is reproducible.

Record, per run, in `results.json`: model + variant, quant rung, runtime name and version/commit,
chip and unified-memory size, macOS version, context length, and the raw per-token timings. A
number without this envelope is not reproducible and does not ship.

---

## 10. What the harness measures (the [MEASURE] contract)

These are the honest metrics of the project. Every one is produced by running the harness; none
is pinned here. Downstream surfaces present them as "measure with the harness," with the command.

- **TPOT at batch 1** — time per output token, single stream, steady state (the sustained
  ms/token). Reproduce: `python -m harness.bench --model <path> --runtime mlx --batch 1`.
- **TTFT / cold start** — time to first token, and separately the cold-start cost of loading
  weights from disk into unified memory on the first request.
- **Sustained tokens/sec** — the headline decode rate, reported with its variance across runs,
  not a single lucky number.
- **Memory ceiling** — peak resident memory during a run, and the context length / concurrency
  at which the run spills (an observed swap increase or memory-pressure rise, design §9).
- **Max concurrent users before the latency budget breaks** — ramp batch/concurrency until p95
  TPOT exceeds a stated budget (e.g. 50 ms/token); report the last count that stayed under it.
  The p95 is taken over the pooled per-token gaps of every request at that level (a level passes
  only if every request completed), and the ramp only runs against a server with at least that
  many slots; the harness records `limited_by` (budget, slots or the requested levels).
- **The crossover** — the local $/1M-token and the break-even token volume vs each API row in §7,
  computed from the measured tokens/sec and the measured on-die power (powermetrics; not wall power) or a stated assumption (§7 formula).

The "when does local win" analysis reads these three ways: **latency** (Mac wins on TTFT and on
short single-stream requests because there is no network round trip; the API wins on sustained
high-concurrency throughput), **privacy** (local keeps data on device, an unpriced advantage that
the write-up states plainly rather than dollarizing), and **cost** (the §7 crossover — local wins
above the break-even volume, the API wins below it).

---

## Citations

- [C1] Gemma 4 model card, Google AI for Developers — https://ai.google.dev/gemma/docs/core/model_card_4
- [C2] google/gemma-4-26B-A4B, Hugging Face — https://huggingface.co/google/gemma-4-26B-A4B
- [C3] Gemma (language model), Wikipedia (release-date coverage, secondary) — https://en.wikipedia.org/wiki/Gemma_(language_model)
- [C4] Apple introduces M4 Pro and M4 Max, Apple Newsroom (Oct 2024) — https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/ <!-- historical -->
- [C5] Gemma 3 model card, Google AI for Developers — https://ai.google.dev/gemma/docs/core/model_card_3
- [C6] Welcome Gemma 3, Hugging Face blog — https://huggingface.co/blog/gemma3
- [C7] MacBook Pro (14-inch, M4 Pro or M4 Max, 2024) tech specs, Apple Support — https://support.apple.com/en-us/121553 <!-- historical -->
- [C8] Apple M4, Wikipedia (bandwidth table) — https://en.wikipedia.org/wiki/Apple_M4 <!-- historical -->
- [C9] NVIDIA Hopper: H100 and FP8 support, Lambda — https://lambda.ai/blog/nvidia-hopper-h100-and-fp8-support
- [C10] FP8 W8A8, vLLM docs — https://docs.vllm.ai/en/latest/quantization/fp8.html
- [C11] Explore large language models on Apple silicon with MLX, WWDC25 — https://developer.apple.com/videos/play/wwdc2025/298/
- [C12] MLX-LM, ml-explore on GitHub — https://github.com/ml-explore/mlx-lm
- [C13] llama.cpp quantize README, ggml-org — https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
- [C14] Difference in different quantization methods, llama.cpp Discussion #2094 — https://github.com/ggml-org/llama.cpp/discussions/2094
- [C15] AWQ: Activation-aware Weight Quantization, arXiv 2306.00978 — https://arxiv.org/abs/2306.00978
- [C16] llm-awq, mit-han-lab on GitHub — https://github.com/mit-han-lab/llm-awq
- [C17] GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers, arXiv 2210.17323 — https://arxiv.org/abs/2210.17323
- [C18] AWQ vs GPTQ INT4 practical evaluation, Data Science at Microsoft — https://medium.com/data-science-at-microsoft/a-practical-guide-to-int4-quantization-for-slms-gptq-vs-awq-olive-and-real-world-results-2f63d6963d1d
- [C19] Gemini API pricing, Google AI for Developers — https://ai.google.dev/gemini-api/docs/pricing
- [C20] Gemma 3 model pricing, DeepInfra — https://deepinfra.com/google/gemma-3-27b-it and https://deepinfra.com/google/gemma-3-12b-it

- [C21] MacBook Pro 14-inch (M6) Technical Specifications, Apple — https://www.apple.com/macbook-pro/liquid-retina-xdr-display/specs/ (read 2026-12-14; the page shows no publication date)

- [C22] Hugging Face Hub model metadata (`HfApi.auth_check` and `model_info`), read 2026-12-14 with `python -m models.download --check`: `google/gemma-4-E2B-it`, `google/gemma-4-E4B-it`, `google/gemma-4-12B-it`, `google/gemma-4-26B-A4B` and `google/gemma-4-31B-it` each exist, are reachable, report `gated=False` and carry the `license:apache-2.0` tag. A token is therefore optional for these repos. Pages: https://huggingface.co/google/gemma-4-E2B-it, https://huggingface.co/google/gemma-4-E4B-it, https://huggingface.co/google/gemma-4-12B-it, https://huggingface.co/google/gemma-4-26B-A4B, https://huggingface.co/google/gemma-4-31B-it

*Read dates: M6 hardware facts, API prices and the Gemma 4 lineup re-read 2026-12-14 (the Gemma 4
figures were checked against the Hugging Face model card, because ai.google.dev now redirects the
model card to a non-Google host that was not used); model and quantization facts otherwise as
read 2026-07-24. Re-verify prices and any leaderboard score before a surface goes public.*

*The historical M4 rows and their citations [C4][C7][C8] were read 2026-07-24.* <!-- historical -->
