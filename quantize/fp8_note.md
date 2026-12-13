# FP8 is an NVIDIA rung, not a Mac one

The quantization ladder is often written `BF16 → FP8 → INT4`. On a Mac the middle
rung is not literally FP8, and this file exists so the code never pretends it is.

## What FP8 is

FP8 is an 8-bit floating-point format with hardware acceleration on NVIDIA GPUs of
compute capability ≥ 8.9 (Ada Lovelace and Hopper); Blackwell adds FP4 and the MX
microscaling formats. [C9][C10] Two layouts (FACTS §5):

- **E4M3** — 1 sign / 4 exponent / 3 mantissa bits, range up to ±448. Recommended
  for weights and activations.
- **E5M2** — 1 sign / 5 exponent / 2 mantissa bits, range up to ±57344. Recommended
  for gradients.

## Why there is no `fp8_convert.py`

There is no FP8 execution path on Apple Silicon. Metal and MLX do not have an FP8
tensor type with hardware acceleration, so a Mac "8-bit" build is **INT8** (MLX) or
**Q8_0** (GGUF), both of which this repo does build (`quantize/mlx_convert.py`,
`quantize/gguf_convert.py`). Writing an `fp8_convert.py` that emitted an FP8 file the
Mac cannot run at native speed would be a claim the hardware does not support, so we
do not ship one.

## How FP8 would be served, on the hardware that has it

When the analysis says "an API is faster," the API is almost always FP8 (or FP4)
batched serving on NVIDIA, not a laptop. On that hardware you would:

```bash
# Export Gemma 4 weights to FP8 W8A8 for vLLM (NVIDIA, cc >= 8.9).
# llm-compressor produces the FP8 checkpoint; vLLM serves it.
pip install llmcompressor vllm

python - <<'PY'
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor.transformers import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

model_id = "google/gemma-4-12B-it"      # confirm the exact id on Hugging Face
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", torch_dtype="auto")
tok = AutoTokenizer.from_pretrained(model_id)

# W8A8 FP8: E4M3 weights and activations, per the vLLM FP8 recipe. [C10]
recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])
oneshot(model=model, recipe=recipe)
model.save_pretrained("gemma-4-12B-FP8")
tok.save_pretrained("gemma-4-12B-FP8")
PY

# Serve the FP8 checkpoint.
vllm serve gemma-4-12B-FP8 --quantization compressed-tensors
```

This path belongs on the NVIDIA side of the comparison. It is documented here so the
ladder is complete, and kept out of the Mac build scripts so no Mac number leans on a
format the Mac cannot run.

## Citations

- [C9] NVIDIA Hopper: H100 and FP8 support — https://lambda.ai/blog/nvidia-hopper-h100-and-fp8-support
- [C10] FP8 W8A8, vLLM docs — https://docs.vllm.ai/en/latest/quantization/fp8.html
