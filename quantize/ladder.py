"""One entry point to build the rungs of the quantization ladder for a variant.

The ladder is BF16 -> 8-bit -> 4-bit (FACTS §5). Which concrete format each rung is
depends on the target:

    target=mlx    full -> bf16 MLX,  eight_bit -> INT8 MLX,  four_bit -> INT4 MLX
    target=gguf   full -> F16 GGUF,  eight_bit -> Q8_0,      four_bit -> Q4_K_M

All rungs are text-only (docs/adr/0001-e4b-conversion.md). A finished rung is skipped on
the next run unless ``--force``; MLX rungs are built into ``<rung>.partial`` and moved into
place on success (the GGUF converter does the same per file), so an interrupted build is
never mistaken for a finished rung. A GGUF rung is quantized from the finished F16 rung,
which is built first when it is missing. Before building, the ladder refuses if the free
disk is below a [DERIVED] estimate (params x bytes per param, from the registry) plus 20%.

    # build the 4-bit MLX rung of E4B
    python -m quantize.ladder --variant E4B --target mlx --rungs four_bit

    # build every GGUF rung of E4B (needs LLAMA_CPP_DIR, see the ADR)
    python -m quantize.ladder --variant E4B --target gguf --rungs all

The AWQ and GPTQ 4-bit recipes are exported through their own modules
(``quantize.awq_export``, ``quantize.gptq_export``) because they run on a CUDA machine,
not on the Mac; this entry point covers the two targets a 32 GB Mac builds locally.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from dataclasses import dataclass

from models import bytes_per_param, get_variant

from . import RUNGS

# The concrete format each rung maps to, per target.
MLX_BITS = {"full": None, "eight_bit": 8, "four_bit": 4}
MLX_TAG = {"full": "bf16", "eight_bit": "int8", "four_bit": "int4"}
GGUF_TYPE = {"full": "F16", "eight_bit": "Q8_0", "four_bit": "Q4_K_M"}

DISK_MARGIN = 1.20  # real 4-bit files run above 0.5 bytes per weight (scales, kept tensors)


class LadderError(RuntimeError):
    """A rung failed; ``results`` holds the rungs that finished earlier in the same run."""

    def __init__(self, message: str, results: list[RungResult]):
        super().__init__(message)
        self.results = results


@dataclass
class RungResult:
    rung: str
    path: str
    status: str  # "built" or "skipped"
    size_bytes: int | None


def _hf_path(variant: str, hf_path: str | None) -> str:
    if hf_path:
        return hf_path
    base = os.environ.get("MODEL_DIR", "./models/weights")
    return os.path.join(base, variant)


def _check(target: str, rungs: list[str]) -> None:
    if target not in ("mlx", "gguf"):
        raise ValueError(f"unknown target {target!r}; expected 'mlx' or 'gguf'")
    for rung in rungs:
        if rung not in RUNGS:
            raise ValueError(f"unknown rung {rung!r}; expected one of {RUNGS}")


def rung_path(variant: str, target: str, rung: str, build_dir: str) -> str:
    """The final output path of a rung (a directory for MLX, a .gguf file for GGUF)."""
    _check(target, [rung])
    if target == "mlx":
        return os.path.join(build_dir, f"{variant}-mlx-{MLX_TAG[rung]}")
    return os.path.join(build_dir, f"{variant}-{GGUF_TYPE[rung]}.gguf")


def build_rung(
    variant: str,
    target: str,
    rung: str,
    hf_path: str | None,
    build_dir: str,
    out: str | None = None,
    f16_path: str | None = None,
) -> str:
    """Build a single rung into ``out`` (default: its final path) and return that path."""
    final = rung_path(variant, target, rung, build_dir)
    out = out or final
    src = _hf_path(variant, hf_path)
    os.makedirs(build_dir, exist_ok=True)

    if target == "mlx":
        from .mlx_convert import convert

        return convert(src, out, bits=MLX_BITS[rung])

    from .gguf_convert import build

    return build(src, out, GGUF_TYPE[rung], f16_path=f16_path)


def _size_bytes(path: str) -> int:
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            full = os.path.join(root, f)
            if os.path.exists(full):  # skip broken symlinks instead of crashing
                total += os.path.getsize(full)
    return total


def _finished(target: str, path: str) -> bool:
    if target == "mlx":
        # MLX rungs appear only by renaming a finished .partial, but a directory left by an
        # older run or a manual copy must still look complete: config plus weights.
        return (
            os.path.isdir(path)
            and os.path.isfile(os.path.join(path, "config.json"))
            and any(f.endswith(".safetensors") for f in os.listdir(path))
        )
    return os.path.isfile(path) and os.path.getsize(path) > 0


def _remove(path: str) -> None:
    if os.path.islink(path) or os.path.isfile(path):
        os.unlink(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)


def _estimate_gb(variant: str, rungs: list[str]) -> float:
    """[DERIVED] floor: total parameters (billions) x bytes per parameter, per rung."""
    params_b = get_variant(variant)["params_total_b"]
    return sum(params_b * bytes_per_param(r) for r in rungs)


def run_ladder(
    variant: str,
    target: str,
    rungs: list[str],
    hf_path: str | None,
    build_dir: str,
    force: bool = False,
    disk_usage=None,
    disk_margin: float = DISK_MARGIN,
    log=print,
) -> list[RungResult]:
    """Build ``rungs`` in order; skip finished ones; stop at the first failure."""
    rungs = list(dict.fromkeys(rungs))  # a rung named twice is built once
    _check(target, rungs)
    get_variant(variant)
    plan = list(rungs)
    if target == "gguf" and any(r != "full" for r in plan) and "full" not in plan:
        plan.insert(0, "full")  # quantized GGUF rungs are made from the F16 rung
    elif target == "gguf" and "full" in plan:
        plan.remove("full")
        plan.insert(0, "full")
    os.makedirs(build_dir, exist_ok=True)

    paths = {r: rung_path(variant, target, r, build_dir) for r in plan}
    todo = [r for r in plan if force and r in rungs or not _finished(target, paths[r])]
    need_gb = _estimate_gb(variant, todo) * disk_margin
    free_gb = (disk_usage or shutil.disk_usage)(build_dir).free / 1e9
    log(f"disk: free {free_gb:.1f} GB, estimate for {len(todo)} rung(s) incl. margin "
        f"{need_gb:.1f} GB (estimate, derived: params x bytes per param x {disk_margin})")
    if todo and free_gb < need_gb:
        raise OSError(
            f"not enough free disk to build {todo}: {free_gb:.1f} GB free, "
            f"estimate needs {need_gb:.1f} GB (derived). Nothing was written."
        )

    results: list[RungResult] = []
    for rung in plan:
        final = paths[rung]
        if rung not in todo:
            results.append(RungResult(rung, final, "skipped", _size_bytes(final)))
            continue
        f16 = paths["full"] if target == "gguf" and rung != "full" else None
        try:
            _build_one(variant, target, rung, hf_path, build_dir, final, f16)
        except Exception as exc:
            raise LadderError(
                f"rung {rung!r} ({target}) failed: {type(exc).__name__}: {exc}", results
            ) from exc
        results.append(RungResult(rung, final, "built", _size_bytes(final)))
    return results


def _build_one(variant, target, rung, hf_path, build_dir, final, f16_path) -> None:
    if target == "gguf":  # the GGUF converter is atomic per file (.partial then rename)
        build_rung(variant, target, rung, hf_path, build_dir, out=final, f16_path=f16_path)
        return
    partial = final + ".partial"
    if os.path.lexists(partial):
        _remove(partial)
    try:
        build_rung(variant, target, rung, hf_path, build_dir, out=partial)
    except BaseException:
        if os.path.lexists(partial):
            shutil.rmtree(partial, ignore_errors=True)
        raise
    # The new build is finished and is never deleted from here on. --force swaps it in by
    # moving the old rung aside first, so no step can destroy both the old and the new one.
    old = final + ".old"
    if os.path.lexists(final):
        if os.path.lexists(old):
            _remove(old)
        os.replace(final, old)
    os.replace(partial, final)
    if os.path.lexists(old):
        _remove(old)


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
    p.add_argument("--force", action="store_true", help="Rebuild rungs that already exist.")
    p.add_argument(
        "--disk-margin", type=float, default=DISK_MARGIN,
        help=f"Free-disk safety factor on the estimate (default {DISK_MARGIN}); lowering it "
        "is your call, the estimate is a floor.",
    )
    args = p.parse_args(argv)

    rungs = list(RUNGS) if args.rungs.strip() == "all" else [
        r.strip() for r in args.rungs.split(",")
    ]

    def show(results: list[RungResult]) -> None:
        for r in results:
            size = f"{r.size_bytes / 1e9:.2f} GB (measured)" if r.size_bytes is not None else "?"
            print(f"[{args.variant}] {r.rung} ({args.target}) {r.status}: {r.path}  {size}")

    try:
        results = run_ladder(
            args.variant, args.target, rungs, args.hf_path, args.build_dir,
            force=args.force, disk_margin=args.disk_margin,
        )
    except LadderError as exc:
        show(exc.results)  # what finished before the failure
        print(f"error: {exc}", file=sys.stderr)
        return 1
    show(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
