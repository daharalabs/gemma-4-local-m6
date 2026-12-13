"""Every CI runner lacks MLX / Metal. Importing the harness must still work there, so
test collection never fails on a machine that cannot run real inference."""

from __future__ import annotations

import importlib
import sys

import pytest

MODULES = [
    "harness.runtimes",
    "harness.runtimes.mlx_runtime",
    "harness.runtimes.llamacpp_runtime",
    "harness.bench",
]


def test_imports_without_mlx(monkeypatch: pytest.MonkeyPatch):
    # A None entry in sys.modules makes `import mlx` raise ImportError, like a missing wheel.
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx_lm", None)
    for name in MODULES:  # force a real re-import under the blocked state
        monkeypatch.delitem(sys.modules, name, raising=False)
    for name in MODULES:
        importlib.import_module(name)
