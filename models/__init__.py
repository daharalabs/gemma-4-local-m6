"""The Gemma 4 model registry.

``registry.yaml`` is the pinned lineup (mirrors FACTS §1). These helpers load it and
look up a variant so the harness, the download script, and the tests all read the same
numbers. Nothing here fabricates a fact; it only reads the YAML.
"""

from __future__ import annotations

import os
from functools import lru_cache

import yaml

_REGISTRY_PATH = os.path.join(os.path.dirname(__file__), "registry.yaml")


@lru_cache(maxsize=1)
def load_registry(path: str | None = None) -> dict:
    """Load and cache registry.yaml."""
    with open(path or _REGISTRY_PATH) as f:
        return yaml.safe_load(f)


def get_variant(name: str) -> dict:
    """Return one variant's spec by its registry key (e.g. 'E4B', '12B', '26B-A4B')."""
    reg = load_registry()
    variants = reg["variants"]
    if name not in variants:
        raise KeyError(f"unknown variant {name!r}; known: {sorted(variants)}")
    return variants[name]


def bytes_per_param(rung: str) -> float:
    """Bytes per parameter for a rung (full / eight_bit / four_bit)."""
    return load_registry()["bytes_per_param"][rung]


def reference_bandwidth_gb_s() -> int:
    """The reference machine's memory bandwidth (FACTS §4)."""
    return load_registry()["reference_machine"]["memory_bandwidth_gb_s"]
