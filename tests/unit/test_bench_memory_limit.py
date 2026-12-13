"""The spill line defaults to the detected unified memory; a number is a what-if."""

from __future__ import annotations

from harness.bench import _memory_limit_gb

GIB = 2**30


def _runner(memsize):
    return lambda key: {"hw.memsize": None if memsize is None else str(memsize)}.get(key)


def test_default_is_detected_memory():
    assert _memory_limit_gb(None, _runner(32 * GIB)) == 32.0


def test_explicit_value_is_a_what_if():
    assert _memory_limit_gb(24.0, _runner(32 * GIB)) == 24.0


def test_falls_back_to_the_reference_when_undetectable():
    assert _memory_limit_gb(None, _runner(None)) == 32.0
