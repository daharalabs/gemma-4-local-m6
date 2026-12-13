"""Detect the machine and look up its published memory bandwidth.

Detection is injectable: ``runner(key)`` returns the text of ``sysctl -n key`` (or ``None``),
so tests can pass canned output and run on any OS. Bandwidth is only ever the published
figure for a known chip and memory size (FACTS §4 [C21]); otherwise it is ``None`` with a
warning, and the caller must supply ``--bandwidth-gb-s``. Nothing here guesses a number.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass

from .references import bandwidth_for

Runner = Callable[[str], "str | None"]


def sysctl(key: str) -> str | None:
    """Run ``sysctl -n key``; ``None`` if it fails, is missing or prints nothing."""
    try:
        out = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


@dataclass(frozen=True)
class Hardware:
    chip: str
    memory_gb: int | None
    bandwidth_gb_s: int | None
    warnings: tuple[str, ...]


class BandwidthUnknownError(RuntimeError):
    """No detected bandwidth and no ``--bandwidth-gb-s`` override."""


def detect_hardware(runner: Runner = sysctl) -> Hardware:
    chip = runner("machdep.cpu.brand_string") or ""
    memsize = runner("hw.memsize")
    # hw.memsize is bytes; unified memory is sold in GiB (32 GB = 34359738368 bytes).
    memory_gb = round(int(memsize) / 2**30) if memsize and memsize.isdigit() else None

    warnings: list[str] = []
    if not chip:
        warnings.append("could not read the chip name (sysctl machdep.cpu.brand_string)")
    if memory_gb is None:
        warnings.append("could not read the unified memory size (sysctl hw.memsize)")
    bandwidth = bandwidth_for(chip, memory_gb)
    if bandwidth is None and chip and memory_gb is not None:
        warnings.append(
            f"no published memory bandwidth for {chip!r} with {memory_gb} GB in FACTS §4; "
            "pass --bandwidth-gb-s"
        )
    return Hardware(chip, memory_gb, bandwidth, tuple(warnings))


def resolve_bandwidth(override: int | None, runner: Runner = sysctl) -> int:
    """The override if given, else the detected figure; refuse rather than guess."""
    if override is not None:
        if override <= 0:
            raise BandwidthUnknownError(f"--bandwidth-gb-s must be positive, got {override}")
        return override
    hw = detect_hardware(runner)
    if hw.bandwidth_gb_s is None:
        raise BandwidthUnknownError(
            "memory bandwidth unknown, so no roofline: pass --bandwidth-gb-s "
            f"({'; '.join(hw.warnings) or 'detection returned no figure'})"
        )
    return hw.bandwidth_gb_s
