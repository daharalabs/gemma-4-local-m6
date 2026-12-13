"""AWQ 4-bit weight-only export, for a GGUF or NVIDIA target.

AWQ (Activation-aware Weight Quantization) protects the roughly 1% most salient weights
by scaling them according to activation statistics gathered on a small calibration set,
then quantizes the rest to 4 bits. It was the MLSys 2024 best paper and typically holds
quality loss under a few percent at 4-bit. [C15][C16][C18]

This runs on a CUDA machine (AutoAWQ needs a GPU). It is the export you reach for when
you want a 4-bit checkpoint whose accuracy the quantize+eval gate can then check.

    python -m quantize.awq_export --hf-path google/gemma-4-12B-it \\
        --out ./models/build/gemma-4-12B-awq
"""

from __future__ import annotations

import argparse


def export(hf_path: str, out_path: str, group_size: int = 128) -> str:
    """Quantize ``hf_path`` to 4-bit AWQ and save to ``out_path``.

    ``group_size`` is the weights-per-scale group (128 is the AWQ default). Calibration
    uses AutoAWQ's built-in sample set; pass your own domain text for a better fit on a
    specialised workload.
    """
    from awq import AutoAWQForCausalLM
    from transformers import AutoTokenizer

    quant_config = {
        "zero_point": True,
        "q_group_size": group_size,
        "w_bit": 4,
        "version": "GEMM",
    }
    model = AutoAWQForCausalLM.from_pretrained(hf_path, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(hf_path, trust_remote_code=True)
    model.quantize(tokenizer, quant_config=quant_config)
    model.save_quantized(out_path)
    tokenizer.save_pretrained(out_path)
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--hf-path", required=True, help="HF checkpoint id or local path.")
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--out", required=True, help="Output directory for the AWQ checkpoint.")
    args = p.parse_args(argv)
    out = export(args.hf_path, args.out, group_size=args.group_size)
    print(f"AWQ 4-bit checkpoint written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
