"""What the machine looked like when a run started: power, load, swap, pressure, other servers.

Design §9's protocol says "plugged in, Low Power Mode off, other apps closed". Code cannot
close apps, but it can record what it saw and refuse to start when the answer is wrong or
unknown (``bench --require-quiet`` fails closed). Every key is ``None`` when it could not be
read; nothing is guessed.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Callable, Sequence

import psutil

from .memory import BYTES_PER_GB, read_pressure_level

Run = Callable[[list[str]], "tuple[int, str] | None"]


def _run(argv: list[str]) -> tuple[int, str] | None:
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.returncode, out.stdout


def _ac_power(run: Run) -> bool | None:
    res = run(["pmset", "-g", "batt"])
    if res is None or res[0] != 0:
        return None
    m = re.search(r"Now drawing from '(AC Power|Battery Power)'", res[1])
    return None if m is None else m.group(1) == "AC Power"


def _low_power_mode(run: Run) -> bool | None:
    res = run(["pmset", "-g"])
    if res is None or res[0] != 0:
        return None
    m = re.search(r"^\s*lowpowermode\s+(\d)", res[1], re.MULTILINE)
    return None if m is None else m.group(1) == "1"


def _other_llama_servers(run: Run, ignore_pids: Sequence[int]) -> int | None:
    res = run(["pgrep", "-fl", "llama-server"])
    if res is None:
        return None
    code, out = res
    if code == 1:  # pgrep: no match
        return 0
    if code != 0:
        return None
    skip = {os.getpid(), *ignore_pids}
    pids = {int(m.group(1)) for line in out.splitlines() if (m := re.match(r"\s*(\d+)\b", line))}
    return len(pids - skip)


def _try(fn, *args):
    try:
        return fn(*args)
    except Exception:  # an unreadable probe is a None, never a crash or a guess
        return None


def observe(
    run: Run = _run,
    ignore_pids: Sequence[int] = (),
    swap_probe=psutil.swap_memory,
    pressure_probe=read_pressure_level,
    loadavg=os.getloadavg,
    disk_probe=shutil.disk_usage,
    disk_path: str = ".",
) -> dict:
    swap = _try(swap_probe)
    load = _try(loadavg)
    disk = _try(disk_probe, disk_path)
    return {
        "ac_power": _ac_power(run),
        "low_power_mode": _low_power_mode(run),
        "pressure_level": _try(pressure_probe),
        "swap_used_gb": None if swap is None else round(swap.used / BYTES_PER_GB, 3),
        "load_average_1m": None if load is None else round(load[0], 2),
        "other_llama_servers": _other_llama_servers(run, ignore_pids),
        "free_disk_gb": None if disk is None else round(disk.free / BYTES_PER_GB, 3),
    }


def quiet_problems(conditions: dict) -> list[str]:
    """Why this is not the protocol's quiet machine. Unknown counts as a problem (fail closed)."""
    problems = []
    if conditions.get("ac_power") is not True:
        problems.append(
            f"not plugged in to AC power (ac_power={conditions.get('ac_power')!r}); "
            "plug in the charger"
        )
    if conditions.get("low_power_mode") is not False:
        problems.append(
            f"Low Power Mode is on or unknown (low_power_mode={conditions.get('low_power_mode')!r})"
        )
    if conditions.get("pressure_level") != 1:
        problems.append(
            f"memory pressure is not normal (pressure_level={conditions.get('pressure_level')!r}); "
            "quit memory-heavy apps"
        )
    servers = conditions.get("other_llama_servers")
    if servers is None or servers > 0:
        problems.append(
            f"other llama-server processes are running or unknown (count={servers!r}); "
            "stop them, or pass --server-pid for the attached server you are measuring"
        )
    return problems
