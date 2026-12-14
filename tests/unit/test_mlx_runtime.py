"""MLXRuntime without MLX: lazy import, version lookup, guard rails."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from harness.runtimes import load_runtime
from harness.runtimes.mlx_runtime import MLXRuntime

ROOT = Path(__file__).resolve().parents[2]

_PROBE = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"mlx", "mlx_lm"}:
            raise ImportError("blocked " + name)
sys.meta_path.insert(0, Block())
import harness.runtimes.mlx_runtime as m
from harness.runtimes import load_runtime
rt = load_runtime("mlx")
assert not any(k.split(".")[0] in {"mlx", "mlx_lm"} for k in sys.modules)
try:
    rt.load("x")
except ImportError:
    print("lazy-ok")
"""


def test_import_and_construction_never_touch_mlx():
    out = subprocess.run(
        [sys.executable, "-c", _PROBE], capture_output=True, text=True, cwd=ROOT, timeout=60
    )
    assert out.returncode == 0, out.stderr
    assert "lazy-ok" in out.stdout


def test_generate_before_load_raises():
    with pytest.raises(RuntimeError, match="call load"):
        MLXRuntime().generate("hi")


def test_version_reads_the_mlx_lm_distribution(monkeypatch):
    import importlib.metadata as md

    seen = []
    monkeypatch.setattr(md, "version", lambda name: seen.append(name) or "9.9.9")
    assert MLXRuntime().version() == "9.9.9"
    assert seen == ["mlx-lm"]


def test_version_is_unknown_when_the_package_is_absent(monkeypatch):
    import importlib.metadata as md

    def missing(name):
        raise md.PackageNotFoundError(name)

    monkeypatch.setattr(md, "version", missing)
    assert MLXRuntime().version() == "unknown"


@pytest.mark.parametrize("name", ["mlx", "MLX", "mlx-lm", "mlx_lm"])
def test_load_runtime_aliases(name):
    assert isinstance(load_runtime(name), MLXRuntime)
