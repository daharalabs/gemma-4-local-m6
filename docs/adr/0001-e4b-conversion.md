# ADR 0001: How E4B is converted for the ladder

Status: accepted, 2026-12-14 (S5 issue #14). Evidence: [results/s5-spike-evidence.txt](../../results/s5-spike-evidence.txt).

## Context

The design (section 9) asks whether `mlx_lm.convert` accepts the multimodal E4B checkpoint
(`Gemma4ForConditionalGeneration`: text, vision and audio) and, if not, whether a text-only path or `mlx-vlm`
is needed. It also says llama.cpp stays the Homebrew install with no source builds. Homebrew ships
`llama-quantize` and `llama-server` but not `convert_hf_to_gguf.py`, which the GGUF F16 step needs.
A one-hour spike on the reference machine (Apple M6, 32 GB) answered both.

## Decision

1. **MLX rungs use `mlx_lm.convert` in-process and are text-only.** It converts E4B to INT4, INT8 and a
   full-precision rung without error. Its Gemma 4 `sanitize` drops the vision and audio towers (the source has
   659 vision and 752 audio tensors; the converted INT4 has none), and `MLXRuntime` loads and generates from the
   INT4 result with the chat template intact (only the INT4 output was loaded in the spike; the tower-drop count
   was taken on the INT4 output only). `mlx-vlm` is not used and not added as a dependency.
2. **The full MLX rung is bfloat16**, the source dtype, in `E4B-mlx-bf16`. `mlx_lm.convert` with no `--dtype` already
   keeps bfloat16, so the INT4 and INT8 rungs carry BF16 scales; forcing `float16` for the full rung (as the
   starter code did, in `E4B-mlx-fp16`) would make the rungs inconsistent and contradict the registry and FACTS.
3. **GGUF F16 uses the llama.cpp convert script fetched at the commit matching the Homebrew build** (build 12977,
   commit 1579b0254, full SHA in the evidence file) by a sparse, shallow git fetch of Python files into
   `tools/llama.cpp`. That is not a source build. Its Python needs live in an isolated venv, `tools/venv-gguf`
   (torch, the commit's own `gguf-py`, and transformers 5.x: the requirements file pins transformers 4.57.6, which
   cannot read this model's `tokenizer_config.json`). Quantization to Q8_0 and Q4_K_M uses Homebrew `llama-quantize`.
   `quantize/gguf_convert.py` already finds the script through `LLAMA_CPP_DIR`; S5 Task 3 adds the interpreter
   through a new optional `LLAMA_CONVERT_PYTHON` (default: the current Python), mirrored in `.env.example`.
   `tools/` is git-ignored.
4. **The GGUF rungs are text-only too.** No `--mmproj` is passed, so no vision or audio projector is produced.
   Both runtimes therefore measure the same text decode path (design section 9 and S5 plan Task 1).

## Consequences

- Multimodal inference is out of scope for every rung; the model card's multimodal claims are not measured here.
- The ladder directory names are `E4B-mlx-bf16`, `E4B-mlx-int8`, `E4B-mlx-int4`, `E4B-F16.gguf`, `E4B-Q8_0.gguf`,
  `E4B-Q4_K_M.gguf`; tasks 2 to 4 of the S5 plan rename the old `fp16` tag everywhere it appears.
- Rung sizes are smaller than the 16.0 GB source because the towers are dropped. The spike measured a Q4_K_M file of
  5.33 GB, above the 4.0 GB that `bytes_per_param` gives (8.0 B parameters x 0.5 bytes, [DERIVED]): the registry
  figures are floors for 4-bit rungs, not ceilings (scales, group metadata and kept-higher-precision tensors add
  to them), and the real sizes come from #19 ([MEASURE]).
- Reproducing the GGUF path needs network access once (the sparse fetch and the converter venv) and about 15 GB
  of disk for the F16 file.
- Anything that cannot be reproduced offline (the fetch) is recorded with its pinned SHA, so it is repeatable.
