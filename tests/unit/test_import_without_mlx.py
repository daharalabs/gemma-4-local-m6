"""Every CI runner lacks MLX / Metal. Every module in the package must import there, so
test collection never fails on a machine that cannot run real inference.

The check runs in a fresh interpreter, so it cannot disturb module identity in this
process (no re-imports, no sys.modules juggling) and it matches a machine with no MLX
wheel at all: a meta-path finder refuses ``mlx`` and ``mlx_lm`` the way a missing wheel
does.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Optional extras that core + dev CI does not install; a module that needs one at import
# time is skipped (and listed), but an MLX import is never excused.
OPTIONAL_EXTRAS = {"matplotlib"}

PROBE = """
import importlib, importlib.abc, pkgutil, sys

class NoMLX(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"mlx", "mlx_lm"}:
            raise ImportError(f"No module named {name!r} (blocked by test)")

sys.meta_path.insert(0, NoMLX())
OPTIONAL = %(optional)r
failures, skipped, count = [], [], 0
for pkg in ("harness", "models", "quantize", "analysis"):
    root = importlib.import_module(pkg)
    names = [pkg] + [m.name for m in pkgutil.walk_packages(root.__path__, pkg + ".")]
    for name in names:
        try:
            importlib.import_module(name)
            count += 1
        except ModuleNotFoundError as e:
            if e.name in OPTIONAL:
                skipped.append(f"{name} (needs {e.name})")
            else:
                failures.append(f"{name}: {e!r}")
        except Exception as e:  # any other import-time failure is a failure
            failures.append(f"{name}: {e!r}")
print("IMPORTED", count)
print("SKIPPED", skipped)
print("FAILURES", failures)
sys.exit(1 if failures or count == 0 else 0)
"""


def test_imports_without_mlx():
    result = subprocess.run(
        [sys.executable, "-c", PROBE % {"optional": OPTIONAL_EXTRAS}],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
