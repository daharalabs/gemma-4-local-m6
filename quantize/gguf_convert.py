"""Build the GGUF rungs: F16, Q8_0, Q4_K_M, via llama.cpp.

Two steps (FACTS §5, §9): first ``convert_hf_to_gguf.py`` turns the Hugging Face
checkpoint into an F16 GGUF, then ``llama-quantize`` compresses that to the target type.
Q8_0 is symmetric 8-bit and near-lossless; Q4_K_M is ~4.5 bits per weight, the common
4-bit default. [C13][C14]

Point ``LLAMA_CPP_DIR`` at a built llama.cpp checkout so this script can find
``convert_hf_to_gguf.py`` and ``llama-quantize``; otherwise they must be on PATH.

    python -m quantize.gguf_convert --hf-path ./models/weights/E4B --type Q4_K_M \\
        --out ./models/build/E4B-Q4_K_M.gguf
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

GGUF_TYPES = ("F16", "Q8_0", "Q4_K_M", "Q5_K_M", "Q6_K")


def _tool(name: str) -> str:
    d = os.environ.get("LLAMA_CPP_DIR", "")
    if d:
        cand = os.path.join(d, name)
        if os.path.exists(cand):
            return cand
    return name


def _convert_script() -> str:
    d = os.environ.get("LLAMA_CPP_DIR", "")
    if d:
        cand = os.path.join(d, "convert_hf_to_gguf.py")
        if os.path.exists(cand):
            return cand
    return "convert_hf_to_gguf.py"


def to_f16_gguf(hf_path: str, out_f16: str) -> str:
    """Run convert_hf_to_gguf.py to produce an F16 GGUF."""
    os.makedirs(os.path.dirname(out_f16) or ".", exist_ok=True)
    cmd = [sys.executable, _convert_script(), hf_path, "--outfile", out_f16, "--outtype", "f16"]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return out_f16


def quantize_gguf(f16_path: str, out_path: str, qtype: str) -> str:
    """Run llama-quantize to compress an F16 GGUF to ``qtype``."""
    if qtype not in GGUF_TYPES:
        raise ValueError(f"unknown gguf type {qtype!r}; expected one of {GGUF_TYPES}")
    cmd = [_tool("llama-quantize"), f16_path, out_path, qtype]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return out_path


def build(hf_path: str, out_path: str, qtype: str) -> str:
    """Full path from an HF checkpoint to a quantized GGUF of type ``qtype``.

    F16 is produced as an intermediate (or as the final artifact when ``qtype`` is
    ``F16``). The intermediate is kept next to the output so a rebuild to another rung
    does not re-run the slow conversion.
    """
    if qtype == "F16":
        return to_f16_gguf(hf_path, out_path)
    f16 = os.path.join(os.path.dirname(out_path) or ".", "_f16.gguf")
    if not os.path.exists(f16):
        to_f16_gguf(hf_path, f16)
    return quantize_gguf(f16, out_path, qtype)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--hf-path", required=True, help="Local HF checkpoint (from models/download.py)."
    )
    p.add_argument("--type", default="Q4_K_M", choices=GGUF_TYPES, help="Target GGUF quant type.")
    p.add_argument("--out", required=True, help="Output .gguf path.")
    args = p.parse_args(argv)
    out = build(args.hf_path, args.out, args.type)
    print(f"GGUF {args.type} written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
