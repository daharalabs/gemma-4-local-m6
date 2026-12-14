# SPEC.md — Gemma 4, Fully Local (the blueprint)

This is the build plan for the four surfaces: the code repo, the website, the slide deck, and
the companion book. Every number, name, and claim comes from `FACTS.md` and nothing here may
contradict it. The one discipline that governs the whole project: a throughput or latency
number is either [PUBLISHED] with a citation or it is [MEASURE] with the reproduce command
printed next to it. There is no third option for performance claims.

---

## 1. The repo — file tree

The repo is a runnable quantization-ladder-and-benchmark harness for Gemma 4 on a 32GB Mac,
plus the two GGUF/NVIDIA export paths. It runs in principle on the reference machine; it never
ships a fabricated result.

```
gemma-4-local/
├── README.md                     One-screen start: install, pull a model, run the harness, read results.json.
├── FACTS.md                      The pinned source of truth (models, hardware, quant, prices, the honesty rule).
├── SPEC.md                       This blueprint.
├── LICENSE                       Apache 2.0, to match the Gemma 4 weights.
├── pyproject.toml                Package metadata + pinned deps (mlx-lm, transformers, psutil, autoawq, gptqmodel).
├── requirements.txt              Flat pin of the exact versions the harness was run with.
├── .env.example                  Names every env var the code reads (HF_TOKEN first) — no values.
├── .gitignore                    Excludes weights, *.gguf, results/*.json, .env — nothing heavy or secret in git.
│
├── models/
│   ├── registry.yaml             The five Gemma 4 variants: repo id, params, context, modalities (mirrors FACTS §1).
│   └── download.py               Pull a variant from Hugging Face by name; verifies size against the registry.
│
├── quantize/
│   ├── ladder.py                 One entry point to build a rung: full → 8-bit → 4-bit for a chosen variant.
│   ├── mlx_convert.py            Wraps `mlx_lm.convert -q` for INT4/INT8 MLX builds on Apple Silicon.
│   ├── gguf_convert.py           `convert_hf_to_gguf.py` + `llama-quantize` for F16 / Q8_0 / Q4_K_M.
│   ├── awq_export.py             AWQ 4-bit weight-only export (AutoAWQ) for a GGUF/NVIDIA target.
│   ├── gptq_export.py            GPTQ 4-bit export (gptqmodel) for a GGUF/NVIDIA target.
│   └── fp8_note.md               Why FP8 is an NVIDIA-only rung (FACTS §5) and how vLLM would serve it — no Mac claim.
│
├── harness/
│   ├── __init__.py
│   ├── bench.py                  CLI: run TPOT@batch1, TTFT, cold-start, tokens/sec for a (model, quant, runtime).
│   ├── runtimes/
│   │   ├── mlx_runtime.py        Load + generate via mlx-lm; per-token timestamps.
│   │   ├── llamacpp_runtime.py   Drive llama-cli / llama-server; parse per-token timing.
│   │   └── base.py               The runtime interface every backend implements (load, generate, timings).
│   ├── memory.py                 Peak resident memory, swap and pressure sampling; spill is an observed swap increase or pressure rise.
│   ├── concurrency.py            Ramp concurrent requests; report max users under a stated p95 ms/token budget.
│   ├── power.py                  Read on-die CPU+GPU+ANE power during a run (powermetrics; not wall power) for the energy-per-token term.
│   ├── cost.py                   The FACTS §7 crossover: local $/1M-token + break-even N vs each API row.
│   ├── roofline.py               The FACTS §8 ceiling from bandwidth ÷ bytes-per-token; labels output as a ceiling.
│   └── report.py                 Write results.json + a human-readable table with the [MEASURE] envelope.
│
├── analysis/
│   ├── when_local_wins.py        Reads results.json; produces the latency / privacy / cost verdict.
│   └── plots.py                  Charts (ms/token vs quant, tokens/sec vs bandwidth, cost crossover) → PNG.
│
├── results/
│   ├── .gitkeep                  Runs land here; git-ignored so no machine-specific number is committed.
│   └── SCHEMA.md                 The results.json schema: model, quant, runtime version, chip, macOS, timings.
│
├── scripts/
│   ├── run_full_ladder.sh        Build every rung of one variant and benchmark each, end to end.
│   └── smoke.sh                  30-second sanity run on the smallest variant, to prove the harness works.
│
└── tests/
    ├── test_registry.py          The registry matches FACTS §1 (params, context, modalities).
    ├── test_memory_math.py       The weight-memory arithmetic matches FACTS §6.
    └── test_report_schema.py     Every results.json carries the full reproducibility envelope.
```

Non-negotiables baked into the code: no key is hardcoded (all from env, `.env.example` documents
them); weights, GGUFs, and results are git-ignored so nothing over 40MB and nothing
machine-specific enters history; `report.py` refuses to write a row missing the runtime version
or the chip, so an un-reproducible number cannot ship.

---

## 2. The website — content spine

A single static `index.html` in the house style (Inter + JetBrains Mono, the design-token
palette, stat cards, two-column figure sections, dark code blocks, one mobile breakpoint). The
spine, each section behind an `.eyebrow` label:

1. **Hero** — "Gemma 4, fully local." One line on the thesis: a quantization ladder plus a
   benchmark harness that finds where a 32GB Mac beats an API. Buttons: run the harness (repo),
   read the book, the deck.
2. **The whole idea** — decode at batch 1 is memory-bandwidth bound, so on a Mac's unified
   memory the local question is "which rung fits and how fast does it read." One paragraph.
3. **The models** — the Gemma 4 lineup table from FACTS §1, with the 32GB-relevant subset
   flagged and the MoE memory-trap note stated plainly.
4. **Method** — the quantization ladder (BF16 → 8-bit → 4-bit), what each rung is on MLX vs
   GGUF vs NVIDIA (FACTS §5), and the harness metrics (TPOT, TTFT, cold-start, memory ceiling,
   concurrency, cost).
5. **Results, with honest caveats** — this is the section that keeps the project trustworthy.
   Every performance cell is one of: a [PUBLISHED] quality score with its citation, or a
   [MEASURE] placeholder that says "run the harness on your hardware" with the exact command,
   or a [DERIVED] roofline ceiling clearly marked "ceiling, not observed." No fabricated
   tokens/sec. The MoE-memory and the roofline-vs-measured gap are stated, not hidden.
6. **When does local win** — the three-way read from FACTS §10: latency (Mac wins TTFT and
   short single-stream; API wins sustained high concurrency), privacy (on-device, stated not
   dollarized), cost (the crossover formula and where the break-even sits).
7. **Reproduce** — a dark code block of the real commands: download a variant, build the ladder,
   run the harness, read `results.json`. The commands match `scripts/` exactly.
8. **Citations** — the FACTS citation list, every URL live, with the read date on the prices.

`vercel.json` carries `{ "cleanUrls": true }`; the deploy disables the default SSO gate so the
page is publicly readable.

---

## 3. The slide deck — section arc

Slidev, the "paper" aesthetic, reusing the book's hand-drawn figures. Section by section:

1. **Cover** — Gemma 4, fully local: the quantization ladder and the crossover.
2. **§1 · Why local, why now** — open weights, a 32GB Mac, and the one question worth asking.
3. **§2 · The bottleneck** — batch-1 decode is memory-bandwidth bound; bandwidth is the number.
4. **§3 · The Gemma 4 lineup** — five variants; which ones a 32GB machine can hold; the MoE trap.
5. **§4 · The quantization ladder** — BF16 → 8-bit → 4-bit; MLX INT8/INT4, GGUF Q8_0/Q4_K_M,
   and why FP8 is an NVIDIA rung, not a Mac one.
6. **§5 · AWQ and GPTQ** — activation-aware vs second-order 4-bit, and when each is the safer export.
7. **§6 · The harness** — what we measure: TPOT@1, TTFT, cold start, memory ceiling, concurrency.
8. **§7 · The roofline** — the ceiling from bandwidth ÷ bytes-per-token, and the gap to measured.
9. **§8 · Results** — the [MEASURE] table with the reproduce command on the slide; no invented cell.
10. **§9 · When local wins** — latency, privacy, cost, one slide each; the crossover formula.
11. **§10 · The crossover** — API price table (dated) vs the measured local $/1M-token and break-even N.
12. **Close · Reproduce it** — the commands, the repo, the book; run it on your own machine.

Built with `slidev build --base /lecture-<slug>/`, dropped into the decks hub as one card.

---

## 4. The companion book — chapter list (titles only)

A book-forge book in the two-surface reader (dark terminal shell + warm-white article pages).

**Part I — The ground**
1. Why run a model on your own machine
2. The one bottleneck: memory bandwidth at batch 1
3. Meet Gemma 4: five sizes and what changed
4. Unified memory, and why a Mac punches above its VRAM

**Part II — The quantization ladder**
5. Bits, bytes, and what precision buys you
6. BF16 and FP16: the full-precision starting line
7. The 8-bit rung: FP8 on NVIDIA, INT8 and Q8_0 on a Mac
8. The 4-bit rung: INT4, and how much you can drop before it hurts
9. AWQ: protecting the weights that matter
10. GPTQ: quantizing with a second-order eye
11. GGUF and llama.cpp: the portable quantized file
12. MLX: quantizing and running on Apple Silicon

**Part III — The harness**
13. What "fast" means: TPOT, TTFT, and cold start
14. Building the benchmark: measuring one token at a time
15. The memory ceiling: what fits in 32GB, and when it spills
16. Concurrency: how many users before the latency budget breaks
17. The roofline: the ceiling every measurement lives under

**Part IV — When local wins**
18. Latency: the network round trip you stop paying
19. Privacy: the data that never leaves the machine
20. Cost: the crossover where the API gets cheaper
21. Reading the results: honest tables and the reproduce command
22. Putting it together: a decision you can defend
