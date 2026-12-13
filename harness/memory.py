"""Peak resident memory and the spill point (the reference machine's 32GB).

"The weights fit" is not "the run fits" (FACTS §6). The KV cache and runtime overhead
push the resident set above the weight number, and on a 32GB machine there is a
context length or a concurrency level where it crosses the line and the OS starts
swapping. This module measures the real peak with psutil and reports where the spill
happens, rather than trusting the weights-only arithmetic.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import psutil

from .references import REFERENCE_UNIFIED_MEMORY_GB
from .roofline import BYTES_PER_GB, kv_cache_bytes


@dataclass
class MemoryReading:
    peak_rss_gb: float
    limit_gb: float
    spilled: bool
    headroom_gb: float
    samples: int


class MemorySampler:
    """Samples a process's resident set on a background thread and keeps the peak.

    Pass the pid of the process under load. For the in-process MLX path that is the
    current process; for the llama.cpp path it is the llama-server pid. Children are
    included so a spawned worker's memory is counted too.
    """

    def __init__(
        self,
        pid: int | None = None,
        interval_s: float = 0.1,
        limit_gb: float = REFERENCE_UNIFIED_MEMORY_GB,
    ):
        self.proc = psutil.Process(pid) if pid else psutil.Process()
        self.interval_s = interval_s
        self.limit_gb = limit_gb
        self._peak_bytes = 0
        self._samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _rss_bytes(self) -> int:
        total = 0
        try:
            total += self.proc.memory_info().rss
            for child in self.proc.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        return total

    def _run(self) -> None:
        while not self._stop.is_set():
            self._peak_bytes = max(self._peak_bytes, self._rss_bytes())
            self._samples += 1
            time.sleep(self.interval_s)

    def __enter__(self) -> MemorySampler:
        self._peak_bytes = self._rss_bytes()
        self._samples = 1
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def reading(self) -> MemoryReading:
        peak_gb = self._peak_bytes / BYTES_PER_GB
        return MemoryReading(
            peak_rss_gb=round(peak_gb, 3),
            limit_gb=self.limit_gb,
            spilled=peak_gb > self.limit_gb,
            headroom_gb=round(self.limit_gb - peak_gb, 3),
            samples=self._samples,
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
    """Estimate the context length at which weights + KV cache cross the limit.

    A [DERIVED] estimate, not a measurement: it uses the FACTS §6 KV formula and a flat
    overhead allowance for activations and the runtime. The harness confirms the real
    spill point by sampling peak RSS while it ramps the context. Returns the largest
    ``seq_len`` (a whole number of tokens) that still fits, or 0 if the weights alone
    already exceed the limit.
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
