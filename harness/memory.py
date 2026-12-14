"""Peak resident memory and the spill signal.

"The weights fit" is not "the run fits" (FACTS §6). The KV cache and runtime overhead
push the resident set above the weight number, and past some point the OS starts
swapping. Design §9 defines **spill** as *observed swap increase or memory-pressure rise
during the run*, reported next to peak RSS and the Metal recommended working set (when MLX
exposes it). Physical memory alone is not the line, and a resident set cannot exceed RAM:
once the OS swaps, the resident set shrinks, so "peak RSS > RAM" would never fire.

All sizes here are decimal GB (bytes / 1e9). Swap is system-wide, and this machine can be
shared with other jobs, so the swap signal is the largest rise above the running minimum
seen during the run (another job freeing swap does not hide this run's growth); it still
cannot tell whose pages were swapped. Pressure is only a "rise" if the run starts at level
1. macOS compresses memory before it swaps, so a compressor-bound run can show neither
signal: the compressor and ``kern.memorystatus_level`` readings are recorded but never decide.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import math
import os
import threading
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import psutil

from .hardware import sysctl
from .references import REFERENCE_UNIFIED_MEMORY_GB
from .roofline import BYTES_PER_GB, kv_cache_bytes

PRESSURE_KEY = "kern.memorystatus_vm_pressure_level"  # 1 normal, 2 warn, 4 critical
LEVEL_KEY = "kern.memorystatus_level"  # raw, non-deciding
COMPRESSOR_KEY = "vm.compressor.segment.total"  # raw, non-deciding


def read_sysctl_int(name: str) -> int | None:
    """An integer sysctl through ``sysctlbyname`` (no subprocess, so no fork in a timed loop).

    ``None`` off macOS or when the key is missing or unreadable.
    """
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"))
        value = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        rc = libc.sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None, 0)
    except (OSError, AttributeError, TypeError):
        return None
    return int(value.value) if rc == 0 else None


def read_pressure_level() -> int | None:
    return read_sysctl_int(PRESSURE_KEY)


def metal_reset() -> None:
    """Zero the Metal peak counter so the next read covers only this run (MLX only)."""
    try:
        import mlx.core as mx

        try:
            mx.reset_peak_memory()
        except AttributeError:
            mx.metal.reset_peak_memory()
    except Exception:
        return


def metal_read() -> tuple[float | None, float | None]:
    """(Metal peak GB since the last reset, Metal recommended working set GB), or Nones."""
    try:
        import mlx.core as mx

        try:
            peak = mx.get_peak_memory()
            info = mx.device_info()
        except AttributeError:
            peak = mx.metal.get_peak_memory()
            info = mx.metal.device_info()
        recommended = info.get("max_recommended_working_set_size")
        return (
            round(peak / BYTES_PER_GB, 3),
            round(recommended / BYTES_PER_GB, 3) if recommended else None,
        )
    except Exception:
        return None, None


def _memsize_gb(runner) -> float | None:
    """``hw.memsize`` in decimal GB, or None when it is missing, malformed or not positive."""
    try:
        value = int(str(runner("hw.memsize")).strip())
    except (TypeError, ValueError):
        return None
    return value / BYTES_PER_GB if value > 0 else None


def memory_limit(arg: float | None, runner=sysctl) -> tuple[float | None, float | None, str]:
    """(limit_gb, memory_total_gb, source) for the headroom line.

    An explicit value is a what-if (``--memory-limit-gb 24`` emulates a smaller machine);
    otherwise the detected ``hw.memsize`` in decimal GB. If it cannot be read the limit is
    ``None`` with a warning, never a silent 32 GB.
    """
    total = _memsize_gb(runner)
    if arg is not None:
        if not math.isfinite(arg) or arg <= 0:
            raise ValueError(f"--memory-limit-gb must be a positive number, got {arg}")
        return arg, total, "what-if"
    if total is not None:
        return total, total, "detected"
    warnings.warn(
        "hw.memsize is unreadable: the memory limit and headroom are reported as null "
        "(no assumed size)",
        stacklevel=2,
    )
    return None, None, "unavailable"


@dataclass
class MemoryReading:
    peak_rss_gb: float | None  # None when no sampled process could be read
    rss_scope: str  # "process-tree", "client-only" or "unreadable"
    metal_peak_gb: float | None
    metal_recommended_working_set_gb: float | None
    memory_total_gb: float | None
    limit_gb: float | None
    limit_source: str  # "detected", "what-if" or "unavailable"
    headroom_gb: float | None
    headroom_basis: str | None
    over_limit: bool | None
    swap_start_gb: float
    swap_min_gb: float
    swap_peak_gb: float
    swap_increase_gb: float
    swap_tolerance_gb: float
    pressure_start: int | None
    pressure_peak: int | None
    memorystatus_level_start: int | None
    memorystatus_level_end: int | None
    compressor_segments_start: int | None
    compressor_segments_end: int | None
    spilled: bool
    sampler_error: str | None  # set if the sampling thread or the final sample failed

    def as_dict(self) -> dict:
        return asdict(self)


class MemorySampler:
    """Samples resident memory, swap and pressure on a background thread.

    ``pids_fn`` is called at every sample, so a server started after the sampler (a spawned
    llama-server appears only inside ``load``) is picked up; an empty result means the current
    process. Children are included. Pass ``rss_scope="client-only"`` when the model lives in
    a process the sampler cannot see (an attached llama-server), so nobody reads the client's
    few hundred MB as the model's footprint.
    """

    def __init__(
        self,
        pids_fn: Callable[[], Sequence[int]] | None = None,
        interval_s: float = 0.1,
        pressure_interval_s: float = 1.0,
        limit_gb: float | None = None,
        limit_source: str = "unavailable",
        memory_total_gb: float | None = None,
        rss_scope: str = "process-tree",
        # PROVISIONAL: an unmeasured noise allowance. S6 Task 4 measures idle swap wobble on
        # this machine and replaces it with that number; until then it is recorded, not trusted.
        swap_tolerance_gb: float = 0.1,
        swap_probe: Callable[[], object] = psutil.swap_memory,
        pressure_probe: Callable[[], int | None] = read_pressure_level,
        level_probe: Callable[[], int | None] = lambda: read_sysctl_int(LEVEL_KEY),
        compressor_probe: Callable[[], int | None] = lambda: read_sysctl_int(COMPRESSOR_KEY),
        metal_reset: Callable[[], None] | None = None,
        metal_read: Callable[[], tuple[float | None, float | None]] | None = None,
    ):
        self.pids_fn = pids_fn
        self.interval_s = interval_s
        self.pressure_interval_s = pressure_interval_s
        self.limit_gb = limit_gb
        self.limit_source = limit_source
        self.memory_total_gb = memory_total_gb
        self.rss_scope = rss_scope
        self.swap_tolerance_gb = swap_tolerance_gb
        self._swap_probe = swap_probe
        self._pressure_probe = pressure_probe
        self._level_probe = level_probe
        self._compressor_probe = compressor_probe
        self._metal_reset = metal_reset
        self._metal_read = metal_read
        self._peak_rss_bytes = 0
        self._swap_start: float | None = None
        self._swap_min = float("inf")
        self._swap_peak = 0.0
        self._swap_increase = 0.0
        self._pressure_start: int | None = None
        self._pressure_peak: int | None = None
        self._level = [None, None]
        self._compressor = [None, None]
        self._last_pressure = float("-inf")
        self._rss_read = False
        self._error: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --- one sample ---------------------------------------------------------------------
    def _rss_bytes(self) -> int | None:
        """Summed RSS of the sampled process trees, or None if none could be read at all."""
        pids = list(self.pids_fn() or []) if self.pids_fn else []
        roots = pids or [os.getpid()]
        seen: set[int] = set()
        total = 0
        readable = False
        for pid in roots:
            try:
                proc = psutil.Process(pid)
                family = [proc, *proc.children(recursive=True)]
            except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
                continue  # a vanished, foreign or malformed pid contributes nothing
            for p in family:
                if p.pid in seen:
                    continue
                seen.add(p.pid)
                try:
                    total += p.memory_info().rss
                    readable = True
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        return total if readable else None

    def _sample(self, now: float, first: bool = False, final: bool = False) -> None:
        with self._lock:  # the sampler thread and the final sample must not interleave
            self._sample_locked(now, first, final)

    def _sample_locked(self, now: float, first: bool, final: bool) -> None:
        rss = self._rss_bytes()
        if rss is not None:
            self._rss_read = True
            self._peak_rss_bytes = max(self._peak_rss_bytes, rss)
        swap_gb = float(self._swap_probe().used) / BYTES_PER_GB
        if self._swap_start is None:
            self._swap_start = swap_gb
        self._swap_min = min(self._swap_min, swap_gb)
        self._swap_peak = max(self._swap_peak, swap_gb)
        self._swap_increase = max(self._swap_increase, swap_gb - self._swap_min)
        if first or final or now - self._last_pressure >= self.pressure_interval_s:
            self._last_pressure = now
            level = self._pressure_probe()
            if first:
                self._pressure_start = level
                self._level[0] = self._level_probe()
                self._compressor[0] = self._compressor_probe()
            if level is not None:
                self._pressure_peak = level if self._pressure_peak is None else max(
                    self._pressure_peak, level
                )
            if final:
                self._level[1] = self._level_probe()
                self._compressor[1] = self._compressor_probe()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self._sample(time.monotonic())
            except Exception as exc:  # a probe failing must not kill the run silently
                self._error = f"{type(exc).__name__}: {exc}"
                return

    # --- context manager ----------------------------------------------------------------
    def __enter__(self) -> MemorySampler:
        if self._metal_reset:
            self._metal_reset()
        self._sample(time.monotonic(), first=True)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        try:  # a peak after the last interval still counts
            self._sample(time.monotonic(), final=True)
        except Exception as exc:  # never mask the exception from the measured block
            self._error = self._error or f"{type(exc).__name__}: {exc}"

    # --- result -------------------------------------------------------------------------
    def reading(self) -> MemoryReading:
        rss_ok = self._rss_read
        peak_rss = self._peak_rss_bytes / BYTES_PER_GB if rss_ok else None
        scope = self.rss_scope if rss_ok else "unreadable"
        metal_peak, recommended = (None, None)
        if self._metal_read:
            metal_peak, recommended = self._metal_read()
        footprint = max(peak_rss or 0.0, metal_peak or 0.0)
        # A client-only or unreadable RSS is not the model's footprint, so nothing derived
        # from it (headroom, over_limit) is reported.
        trustworthy = scope == "process-tree" or metal_peak is not None

        if not trustworthy:
            headroom, basis = None, None
        elif self.limit_source == "what-if" and self.limit_gb is not None:
            headroom, basis = self.limit_gb - footprint, "what-if-limit"
        elif recommended is not None:
            headroom, basis = recommended - footprint, "metal-recommended-working-set"
        elif self.memory_total_gb is not None:
            headroom, basis = self.memory_total_gb - footprint, "memory-total"
        else:
            headroom, basis = None, None

        swap_start = self._swap_start if self._swap_start is not None else 0.0
        pressure_rose = (
            self._pressure_start == 1
            and self._pressure_peak is not None
            and self._pressure_peak > 1
        )
        return MemoryReading(
            peak_rss_gb=None if peak_rss is None else round(peak_rss, 3),
            rss_scope=scope,
            metal_peak_gb=metal_peak,
            metal_recommended_working_set_gb=recommended,
            memory_total_gb=(
                None if self.memory_total_gb is None else round(self.memory_total_gb, 3)
            ),
            limit_gb=None if self.limit_gb is None else round(self.limit_gb, 3),
            limit_source=self.limit_source,
            headroom_gb=None if headroom is None else round(headroom, 3),
            headroom_basis=basis,
            over_limit=(
                None if self.limit_gb is None or not trustworthy else footprint > self.limit_gb
            ),
            swap_start_gb=round(swap_start, 3),
            swap_min_gb=round(0.0 if self._swap_min == float("inf") else self._swap_min, 3),
            swap_peak_gb=round(self._swap_peak, 3),
            swap_increase_gb=round(self._swap_increase, 3),
            swap_tolerance_gb=self.swap_tolerance_gb,
            pressure_start=self._pressure_start,
            pressure_peak=self._pressure_peak,
            memorystatus_level_start=self._level[0],
            memorystatus_level_end=self._level[1],
            compressor_segments_start=self._compressor[0],
            compressor_segments_end=self._compressor[1],
            spilled=self._swap_increase > self.swap_tolerance_gb or pressure_rose,
            sampler_error=self._error,
        )


def spill_context_length(
    weight_gb: float,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    bytes_per_elem: float = 2.0,
    batch: int = 1,
    limit_gb: float = REFERENCE_UNIFIED_MEMORY_GB,
    overhead_gb: float = 2.0,
) -> int:
    """Estimate the context length at which weights + KV cache cross a memory limit.

    A [DERIVED] estimate, not a measurement: it uses the FACTS §6 KV formula and a flat
    overhead allowance for activations and the runtime. Nothing calls it today; the harness
    reports the *observed* spill instead (see the module docstring). ``limit_gb`` is a
    decimal-GB figure like the weights; the default is the marketing size, not ``hw.memsize``.
    Returns the largest ``seq_len`` that still fits, or 0 if the weights alone exceed it.
    """
    budget_bytes = (limit_gb - weight_gb - overhead_gb) * BYTES_PER_GB
    if budget_bytes <= 0:
        return 0
    per_token = kv_cache_bytes(
        n_layers, n_kv_heads, head_dim, seq_len=1, bytes_per_elem=bytes_per_elem, batch=batch
    )
    if per_token <= 0:
        return 0
    return int(budget_bytes // per_token)
