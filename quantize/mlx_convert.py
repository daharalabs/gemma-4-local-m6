"""Build the MLX rungs on Apple Silicon: full (BF16), INT8 and INT4.

Wraps mlx-lm's converter, which quantizes a Hugging Face checkpoint to grouped k-bit
weights tuned for Metal (FACTS §5 [C11][C12]). The "8-bit" rung on a Mac is INT8, not
FP8: there is no FP8 execution path on Apple Silicon, so we never emit an FP8 file here
(see ``fp8_note.md``). The rungs are text-only: mlx-lm drops the vision and audio towers
for Gemma 4 (docs/adr/0001-e4b-conversion.md).

    python -m quantize.mlx_convert --hf-path ./models/weights/E4B --bits 4 \\
        --out ./models/build/E4B-mlx-int4
"""

from __future__ import annotations

import argparse
import os


def convert(hf_path: str, out_path: str, bits: int | None = 4, group_size: int = 64) -> str:
    """Convert ``hf_path`` to MLX weights at ``out_path``.

    ``bits`` is 8 for the INT8 rung, 4 for the INT4 rung, or ``None`` for the full
    rung: no quantization, bfloat16 (the source dtype, which the INT rungs also keep).
    ``group_size`` is the number of weights that share a scale; 64 is MLX's common
    default. Returns ``out_path``.
    """
    if bits not in (None, 4, 8):
        raise ValueError("MLX rungs here are full (bits=None), INT8 (bits=8), or INT4 (bits=4)")
    from mlx_lm.convert import convert as mlx_convert  # lazy: Apple Silicon only

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if bits is None:
        mlx_convert(hf_path, mlx_path=out_path, quantize=False, dtype="bfloat16")
    else:
        mlx_convert(hf_path, mlx_path=out_path, quantize=True, q_bits=bits, q_group_size=group_size)
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--hf-path", required=True, help="Local HF checkpoint (from models/download.py)."
    )
    p.add_argument(
        "--bits", type=int, default=4, choices=(4, 8),
        help="Weight bits for the quantized rung (4 or 8).",
    )
    p.add_argument("--full", action="store_true", help="Full bf16 MLX build (no quantization).")
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--out", required=True, help="Output MLX directory.")
    args = p.parse_args(argv)
    bits = None if args.full else args.bits
    out = convert(args.hf_path, args.out, bits=bits, group_size=args.group_size)
    print(f"MLX {'bf16' if bits is None else f'INT{bits}'} build written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
