"""GPTQ 4-bit export, for a GGUF or NVIDIA target.

GPTQ quantizes layer by layer, using an approximate second-order (Hessian) signal to
choose the rounding that least disturbs each layer's output. It reaches 3-4 bits with a
small quality loss and is the other common 4-bit weight-only recipe alongside AWQ; at
4-bit the two usually land within a point or two of each other on general tasks.
[C17][C18]

This runs on a CUDA machine (GPTQ needs a GPU for the calibration passes).

    python -m quantize.gptq_export --hf-path google/gemma-4-12B-it \\
        --out ./models/build/gemma-4-12B-gptq
"""

from __future__ import annotations

import argparse


def _calibration_texts(n: int = 128) -> list[str]:
    """A small, generic calibration set. Swap in domain text for a specialised model.

    GPTQ needs representative activations, not labels; a few hundred short passages is
    enough to estimate the per-layer statistics.
    """
    from datasets import load_dataset

    ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
    out = []
    for row in ds:
        text = row.get("text", "").strip()
        if len(text) > 200:
            out.append(text[:2000])
        if len(out) >= n:
            break
    return out


def export(hf_path: str, out_path: str, bits: int = 4, group_size: int = 128) -> str:
    """Quantize ``hf_path`` to ``bits``-bit GPTQ and save to ``out_path``."""
    from gptqmodel import GPTQModel, QuantizeConfig

    quant_config = QuantizeConfig(bits=bits, group_size=group_size)
    model = GPTQModel.load(hf_path, quant_config)
    model.quantize(_calibration_texts())
    model.save(out_path)
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--hf-path", required=True, help="HF checkpoint id or local path.")
    p.add_argument("--bits", type=int, default=4, choices=(3, 4))
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--out", required=True, help="Output directory for the GPTQ checkpoint.")
    args = p.parse_args(argv)
    out = export(args.hf_path, args.out, bits=args.bits, group_size=args.group_size)
    print(f"GPTQ {args.bits}-bit checkpoint written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
