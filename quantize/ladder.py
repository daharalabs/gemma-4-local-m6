"""One entry point to build a rung of the quantization ladder for a variant.

The ladder is BF16 -> 8-bit -> 4-bit (FACTS §5). Which concrete format each rung is
depends on the target:

    target=mlx    full -> fp16 MLX,  eight_bit -> INT8 MLX,  four_bit -> INT4 MLX
    target=gguf   full -> F16 GGUF,  eight_bit -> Q8_0,      four_bit -> Q4_K_M

    # build the 4-bit MLX rung of E4B
    python -m quantize.ladder --variant E4B --target mlx --rungs four_bit

    # build every GGUF rung of 12B
    python -m quantize.ladder --variant 12B --target gguf --rungs all

The AWQ and GPTQ 4-bit recipes are exported through their own modules
(``quantize.awq_export``, ``quantize.gptq_export``) because they run on a CUDA machine,
not on the Mac; this entry point covers the two rungs a 24GB Mac builds locally.
"""

from __future__ import annotations

import argparse
import os

from models import get_variant

from . import RUNGS

# The concrete format each rung maps to, per target.
MLX_BITS = {"full": None, "eight_bit": 8, "four_bit": 4}
GGUF_TYPE = {"full": "F16", "eight_bit": "Q8_0", "four_bit": "Q4_K_M"}


def _hf_path(variant: str, hf_path: str | None) -> str:
    if hf_path:
        return hf_path
    base = os.environ.get("MODEL_DIR", "./models/weights")
    return os.path.join(base, variant)


def build_rung(variant: str, target: str, rung: str, hf_path: str | None, build_dir: str) -> str:
    """Build a single rung and return the output path."""
    if rung not in RUNGS:
        raise ValueError(f"unknown rung {rung!r}; expected one of {RUNGS}")
    src = _hf_path(variant, hf_path)
    os.makedirs(build_dir, exist_ok=True)

    if target == "mlx":
        from .mlx_convert import convert

        bits = MLX_BITS[rung]
        tag = "fp16" if bits is None else f"int{bits}"
        out = os.path.join(build_dir, f"{variant}-mlx-{tag}")
        return convert(src, out, bits=bits)

    if target == "gguf":
        from .gguf_convert import build

        qtype = GGUF_TYPE[rung]
        out = os.path.join(build_dir, f"{variant}-{qtype}.gguf")
        return build(src, out, qtype)

    raise ValueError(f"unknown target {target!r}; expected 'mlx' or 'gguf'")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--variant", required=True, help="Registry key, e.g. E4B / 12B / 26B-A4B / 31B.")
    p.add_argument("--target", default="mlx", choices=("mlx", "gguf"))
    p.add_argument("--rungs", default="four_bit",
                   help="Comma list of rungs (full,eight_bit,four_bit) or 'all'.")
    p.add_argument(
        "--hf-path", default=None, help="Source HF checkpoint (default $MODEL_DIR/<variant>)."
    )
    p.add_argument("--build-dir", default=os.environ.get("BUILD_DIR", "./models/build"))
    args = p.parse_args(argv)

    get_variant(args.variant)  # validate the variant name against the registry
    rungs = list(RUNGS) if args.rungs == "all" else [r.strip() for r in args.rungs.split(",")]
    for rung in rungs:
        out = build_rung(args.variant, args.target, rung, args.hf_path, args.build_dir)
        print(f"[{args.variant}] {rung} ({args.target}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
