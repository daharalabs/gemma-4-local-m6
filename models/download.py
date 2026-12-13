"""Pull a Gemma 4 variant from Hugging Face and sanity-check its size.

Reads the variant from ``registry.yaml``, downloads it into ``MODEL_DIR``, and checks
the downloaded size against the expected weight memory from the parameter count. The HF
token is read from the environment (``HF_TOKEN``); it is never stored in the repo.

Only ``google/gemma-4-26B-A4B`` is citation-verified (FACTS [C2]). For the other four
variants the registry carries ``verified: false``, and this script prints a warning
asking you to confirm the exact repo id on Hugging Face before trusting the pull, rather
than asserting an id we did not read from the source.
"""

from __future__ import annotations

import argparse
import os
import sys

from . import get_variant, load_registry


def expected_full_gb(params_billions: float) -> float:
    """BF16 weight memory in GB (2 bytes/param), the yardstick for a size check."""
    return params_billions * 2.0


def dir_size_gb(path: str) -> float:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            fp = os.path.join(root, name)
            if os.path.exists(fp):
                total += os.path.getsize(fp)
    return total / 1_000_000_000


def download(variant: str, model_dir: str | None = None, revision: str | None = None) -> str:
    """Download ``variant`` into ``model_dir`` and return the local path."""
    from huggingface_hub import snapshot_download

    spec = get_variant(variant)
    repo_id = spec["repo_id"]
    if not spec.get("verified", False):
        print(
            f"[warn] {variant}: repo id {repo_id!r} follows Google's Gemma-4 naming "
            "but is not citation-verified. Confirm the exact id on Hugging Face before "
            "relying on this pull.",
            file=sys.stderr,
        )

    token = os.environ.get("HF_TOKEN") or None
    model_dir = model_dir or os.environ.get("MODEL_DIR", "./models/weights")
    target = os.path.join(model_dir, variant)
    os.makedirs(target, exist_ok=True)

    print(f"Downloading {repo_id} -> {target}")
    local = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=target,
        token=token,
        allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt", "tokenizer*"],
    )

    got = dir_size_gb(local)
    want = expected_full_gb(spec["params_total_b"])
    ratio = got / want if want else 0
    print(f"Downloaded {got:.1f} GB (BF16 weights would be ~{want:.1f} GB; ratio {ratio:.2f})")
    if got < 0.5 * want:
        print(
            "[warn] downloaded size is well below the BF16 estimate. Either the pull is "
            "incomplete or the repo ships a pre-quantized checkpoint. Check before benchmarking.",
            file=sys.stderr,
        )
    return local


def main(argv: list[str] | None = None) -> int:
    reg = load_registry()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default=os.environ.get("GEMMA_VARIANT", "E4B"),
                   choices=sorted(reg["variants"]),
                   help="Which Gemma 4 variant to pull.")
    p.add_argument("--model-dir", default=None, help="Where to store weights (default $MODEL_DIR).")
    p.add_argument("--revision", default=None, help="Optional HF revision/commit to pin.")
    p.add_argument("--list", action="store_true", help="List the variants and exit.")
    args = p.parse_args(argv)

    if args.list:
        for name, spec in reg["variants"].items():
            verified = "verified" if spec.get("verified") else "UNVERIFIED id"
            print(
                f"  {name:<8} {spec['repo_id']:<28} {spec['params_total_b']}B total  [{verified}]"
            )
        return 0

    if not os.environ.get("HF_TOKEN"):
        print("[note] HF_TOKEN is not set. Gemma weights are gated; accept the license on "
              "the model page and set HF_TOKEN in your .env before downloading.", file=sys.stderr)

    download(args.variant, model_dir=args.model_dir, revision=args.revision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
