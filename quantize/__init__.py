"""The quantization ladder.

One ladder, built two ways depending on where the model will run (FACTS §5):

- Apple Silicon (MLX): ``full`` -> ``eight_bit`` (INT8) -> ``four_bit`` (INT4), via
  ``mlx_convert``.
- Portable / NVIDIA (GGUF): F16 -> Q8_0 -> Q4_K_M, via ``gguf_convert``, with
  ``awq_export`` and ``gptq_export`` as the 4-bit weight-only recipes for a GGUF or
  NVIDIA target.

FP8 is an NVIDIA-only rung with no Mac path; ``fp8_note.md`` explains why there is no
``fp8_convert`` here.
"""

from __future__ import annotations

RUNGS = ("full", "eight_bit", "four_bit")
