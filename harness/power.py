"""Wall / package power during a run, for the energy-per-token term.

The cost crossover (FACTS §7) needs ``energy_per_token``, which needs the machine's
power draw while it decodes. On Apple Silicon that comes from ``powermetrics``, which
reads the on-die power counters. Two honest constraints:

- ``powermetrics`` needs root. If it is not available or not permitted, this module
  returns ``None`` and the cost math falls back to a power figure you pass in
  explicitly, clearly labelled as an assumption rather than a reading.
- The "Combined Power" counter is CPU + GPU + ANE, which is close to but not identical
  to wall power (it excludes display, RAM rails, and PSU loss). It is the honest
  on-die number; if you have a wall meter, prefer it and pass ``--power-watts``.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
from dataclasses import dataclass

_COMBINED = re.compile(r"Combined Power \(CPU \+ GPU \+ ANE\):\s*([\d.]+)\s*mW")
_PACKAGE = re.compile(r"Package Power:\s*([\d.]+)\s*mW")


@dataclass
class PowerReading:
    avg_watts: float | None
    samples: int
    source: str  # "powermetrics" or "unavailable"


class PowerSampler:
    """Context manager that averages on-die power over the enclosed run.

    Streams ``powermetrics`` and collects the "Combined Power" samples between
    ``__enter__`` and ``__exit__``. If ``powermetrics`` is missing or the process
    cannot be started (no root), it yields a reading with ``avg_watts=None`` and
    ``source="unavailable"`` so the caller degrades gracefully.
    """

    def __init__(self, interval_ms: int = 500):
        self.interval_ms = interval_ms
        self._proc: subprocess.Popen | None = None
        self._watts: list[float] = []
        self._thread: threading.Thread | None = None
        self._source = "unavailable"

    def _reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            m = _COMBINED.search(line) or _PACKAGE.search(line)
            if m:
                self._watts.append(float(m.group(1)) / 1000.0)  # mW -> W

    def __enter__(self) -> PowerSampler:
        if shutil.which("powermetrics") is None:
            return self
        cmd = [
            "powermetrics",
            "--samplers", "cpu_power,gpu_power",
            "-i", str(self.interval_ms),
        ]
        try:
            self._proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
            )
        except (PermissionError, FileNotFoundError):
            self._proc = None
            return self
        self._source = "powermetrics"
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:  # pragma: no cover
                self._proc.kill()
        if self._thread:
            self._thread.join(timeout=2)

    def reading(self) -> PowerReading:
        if not self._watts:
            return PowerReading(avg_watts=None, samples=0, source=self._source)
        avg = sum(self._watts) / len(self._watts)
        return PowerReading(
            avg_watts=round(avg, 2), samples=len(self._watts), source="powermetrics"
        )


def read_power_watts(duration_s: float = 5.0, interval_ms: int = 500) -> PowerReading:
    """Convenience one-shot: sample power for a fixed window with no work in between.

    Useful for a quick idle-vs-load comparison. For the cost math, wrap the actual
    decode in a ``PowerSampler`` instead so the average covers the real workload.
    """
    import time

    with PowerSampler(interval_ms=interval_ms) as sampler:
        time.sleep(duration_s)
    return sampler.reading()
