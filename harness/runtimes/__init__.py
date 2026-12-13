"""Runtime backends for the harness.

Each backend implements the ``Runtime`` interface in ``base.py``: load a model,
generate tokens, and report per-token timings so the harness can measure TPOT, TTFT,
and cold start the same way regardless of which engine is underneath.

- ``mlx_runtime.MLXRuntime``       Apple Silicon, via mlx-lm (the Mac reference path).
- ``llamacpp_runtime.LlamaCppRuntime``  llama.cpp / GGUF, via a running llama-server.
"""

from __future__ import annotations

from .base import GenerationResult, Runtime

__all__ = ["Runtime", "GenerationResult", "load_runtime"]


def load_runtime(name: str, **kwargs) -> Runtime:
    """Construct a runtime by name. Imports are lazy so that, for example, a machine
    without MLX can still use the llama.cpp path (and vice versa)."""
    key = name.lower().replace("_", "").replace("-", "").replace(".", "")
    if key in {"mlx", "mlxlm"}:
        from .mlx_runtime import MLXRuntime

        return MLXRuntime(**kwargs)
    if key in {"llamacpp", "gguf", "llama"}:
        from .llamacpp_runtime import LlamaCppRuntime

        return LlamaCppRuntime(**kwargs)
    raise ValueError(f"unknown runtime {name!r}; expected 'mlx' or 'llamacpp'")
