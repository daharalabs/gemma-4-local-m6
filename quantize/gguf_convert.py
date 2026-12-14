"""Build the GGUF rungs: F16, Q8_0, Q4_K_M, via llama.cpp.

Two steps (FACTS §5, §9): first ``convert_hf_to_gguf.py`` turns the Hugging Face
checkpoint into an F16 GGUF, then ``llama-quantize`` compresses that to the target type.
Q8_0 is symmetric 8-bit and near-lossless; Q4_K_M is ~4.5 bits per weight, the common
4-bit default. [C13][C14]

``convert_hf_to_gguf.py`` is found only through ``LLAMA_CPP_DIR`` (Homebrew ships the
binaries but not the script; docs/adr/0001-e4b-conversion.md says how it is fetched).
``llama-quantize`` is taken from ``LLAMA_CPP_DIR`` if it is there, else from PATH. The script
needs torch and transformers 5.x, so it runs under ``LLAMA_CONVERT_PYTHON`` when that is set
(an isolated venv), else under the current Python.

A quantized type is built from a finished F16 GGUF (``--f16-path``), never from a shared
intermediate; the F16 file is itself a rung. Both steps write ``<name>.partial`` and
rename on success, so a half-written GGUF never looks finished.

    python -m quantize.gguf_convert --hf-path ./models/weights/E4B --type F16 \\
        --out ./models/build/E4B-F16.gguf
    python -m quantize.gguf_convert --hf-path ./models/weights/E4B --type Q4_K_M \\
        --f16-path ./models/build/E4B-F16.gguf --out ./models/build/E4B-Q4_K_M.gguf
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
    cand = os.path.join(d, "convert_hf_to_gguf.py") if d else ""
    if cand and os.path.exists(cand):
        return cand
    raise FileNotFoundError(
        "convert_hf_to_gguf.py not found: set LLAMA_CPP_DIR to a directory that contains it "
        f"(LLAMA_CPP_DIR={d!r}). See docs/adr/0001-e4b-conversion.md."
    )


def _convert_python() -> str:
    """Interpreter for the convert script (it needs torch and transformers 5.x)."""
    return os.environ.get("LLAMA_CONVERT_PYTHON") or sys.executable


def _run_atomic(out_path: str, make_cmd) -> str:
    """Run a command that writes ``out_path`` into ``<out_path>.partial``, then rename.

    A stale partial is cleared first; on any failure (including Ctrl-C) the partial is
    removed, so a half-written GGUF never looks finished and an earlier finished file stays.
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    partial = out_path + ".partial"
    if os.path.exists(partial):
        os.remove(partial)
    cmd = make_cmd(partial)
    print("+", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except BaseException:
        if os.path.exists(partial):  # the tool may die before writing anything
            os.remove(partial)
        raise
    os.replace(partial, out_path)
    return out_path


def to_f16_gguf(hf_path: str, out_f16: str) -> str:
    """Run convert_hf_to_gguf.py to produce an F16 GGUF, atomically."""
    script = _convert_script()
    return _run_atomic(
        out_f16,
        lambda partial: [
            _convert_python(), script, hf_path, "--outfile", partial, "--outtype", "f16"
        ],
    )


def quantize_gguf(f16_path: str, out_path: str, qtype: str) -> str:
    """Run llama-quantize to compress an F16 GGUF to ``qtype``, atomically."""
    if qtype not in GGUF_TYPES:
        raise ValueError(f"unknown gguf type {qtype!r}; expected one of {GGUF_TYPES}")
    return _run_atomic(
        out_path, lambda partial: [_tool("llama-quantize"), f16_path, partial, qtype]
    )


def build(hf_path: str, out_path: str, qtype: str, f16_path: str | None = None) -> str:
    """Build one GGUF rung: ``F16`` from the checkpoint, any other type from a finished F16.

    ``f16_path`` is the finished F16 rung file; it is required (and must be non-empty)
    for every type except ``F16``.
    """
    if qtype not in GGUF_TYPES:
        raise ValueError(f"unknown gguf type {qtype!r}; expected one of {GGUF_TYPES}")
    if qtype == "F16":
        return to_f16_gguf(hf_path, out_path)
    if not f16_path or not os.path.isfile(f16_path) or os.path.getsize(f16_path) == 0:
        raise ValueError(f"{qtype} needs a finished F16 GGUF (f16_path); got {f16_path!r}")
    return quantize_gguf(f16_path, out_path, qtype)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--hf-path", help="Local HF checkpoint (from models/download.py); F16 only.")
    p.add_argument("--type", default="Q4_K_M", choices=GGUF_TYPES, help="Target GGUF quant type.")
    p.add_argument("--f16-path", help="Finished F16 GGUF; required for every type but F16.")
    p.add_argument("--out", required=True, help="Output .gguf path.")
    args = p.parse_args(argv)
    if args.type == "F16" and not args.hf_path:
        p.error("--type F16 needs --hf-path")
    if args.type != "F16" and not args.f16_path:
        p.error(f"--type {args.type} needs --f16-path (a finished F16 GGUF)")
    out = build(args.hf_path, args.out, args.type, f16_path=args.f16_path)
    print(f"GGUF {args.type} written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
