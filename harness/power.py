"""On-die power during a run, for the energy-per-token term.

The cost crossover (FACTS §7) needs ``energy_per_token``, which needs the machine's power
draw while it decodes. On Apple Silicon that comes from ``powermetrics``, which reads the
on-die power counters. What that number is, and is not:

- It is CPU + GPU + ANE power ("Combined Power"), averaged over the enclosed run. It is
  **not wall power** (no display, SSD, RAM rails, charging or PSU loss), and it includes
  whatever else is running on the chip, so it needs the same quiet machine as the timings.
- ``powermetrics`` needs root. Without it this module produces **no number**, and says why:
  every outcome has its own ``status`` (``measured``, ``not-installed``, ``not-root``,
  ``sudo-unavailable``, ``no-samples``, ``too-few-samples``, ``off``). The cost math then falls
  back to a power figure passed explicitly, labelled as an assumption, or has none.
- ``mode="sudo"`` runs ``sudo -n powermetrics ...``: Python and the results file stay
  non-root, the privileged command is the read-only sampler, and ``-n`` means sudo never
  prompts (the operator primes it with ``sudo -v``). Both commands carry a sample-count bound,
  so a lost child ends by itself.

Everything the sampler needs from the system (``shutil.which``, ``subprocess.Popen``,
``os.geteuid``, the clock) is looked up when it runs, never bound as a default argument, so a
test that patches ``harness.power.shutil`` still neutralises it on every platform.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass

_COMBINED = re.compile(r"Combined Power \(CPU \+ GPU \+ ANE\):\s*(\d+(?:\.\d+)?)\s*mW")
_PACKAGE = re.compile(r"Package Power:\s*(\d+(?:\.\d+)?)\s*mW")
_HEADER = re.compile(r"^\*\*\* Sampled system activity")

SCOPE = (
    "on-die CPU+GPU+ANE power from powermetrics; not wall power; "
    "includes whatever else runs on the SoC"
)
_NO_NUMBER = ("off", "not-installed", "not-root", "sudo-unavailable")
_MIN_SAMPLES = 5


class _Samples:
    """Collects one watt figure per powermetrics sample, line by line.

    A sample starts at a ``*** Sampled system activity`` header, or when its counter line
    repeats (so headerless text still splits). Within a sample "Combined Power" wins and
    "Package Power" (the Intel format) is the fallback.
    """

    def __init__(self) -> None:
        self.watts: list[float] = []
        self._combined: float | None = None
        self._package: float | None = None

    def feed(self, line: str) -> None:
        if _HEADER.match(line):
            self._flush()
            return
        m = _COMBINED.search(line)
        if m:
            if self._combined is not None:
                self._flush()
            self._combined = float(m.group(1))
            return
        m = _PACKAGE.search(line)
        if m:
            if self._package is not None:
                self._flush()
            self._package = float(m.group(1))

    def finish(self) -> list[float]:
        self._flush()
        return self.watts

    def _flush(self) -> None:
        value = self._combined if self._combined is not None else self._package
        if value is not None:
            self.watts.append(value / 1000.0)  # mW -> W
        self._combined = self._package = None


def parse_powermetrics(text: str) -> list[float]:
    """Watts per sample from powermetrics output; garbled or unrelated lines are ignored."""
    samples = _Samples()
    for line in text.splitlines():
        samples.feed(line)
    return samples.finish()


def sudo_ready() -> bool:
    """True if ``sudo -n`` would run without prompting (the credential is primed).

    It tests ``sudo -n true``, not the ``powermetrics`` command itself: a sudoers rule that
    allows only powermetrics would be refused here, and one that allows ``true`` but not
    powermetrics would pass here and fail in the run. ``sudo -v`` (full sudo) is the case
    this is written for.
    """
    try:
        done = subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


@dataclass
class PowerReading:
    avg_watts: float | None
    samples: int
    source: str  # "powermetrics" only for a measurement, else "unavailable"
    status: str = "no-samples"
    detail: str | None = None  # why, when a reason is known (stderr line, exception, shortfall)
    interval_ms: int = 500
    window_s: float = 0.0
    expected_samples: int = 0
    min_watts: float | None = None
    max_watts: float | None = None
    scope: str = SCOPE

    def __post_init__(self) -> None:
        if (self.avg_watts is not None) != (self.status == "measured"):
            raise ValueError(
                "a power figure exists exactly when status is 'measured' "
                f"(got avg_watts={self.avg_watts!r}, status={self.status!r})"
            )

    def as_dict(self) -> dict:
        out = {
            "status": self.status,
            "detail": self.detail,
            "avg_watts": self.avg_watts,
            "samples": self.samples,
            "interval_ms": self.interval_ms,
            "window_s": self.window_s,
            "expected_samples": self.expected_samples,
            "min_watts": self.min_watts,
            "max_watts": self.max_watts,
            "scope": self.scope,
        }
        if self.status == "measured":  # only a reading is a measurement
            out["label"] = "MEASURE"
        return out


class PowerSampler:
    """Context manager that averages on-die power over the enclosed run.

    ``mode``: ``"auto"`` samples only if this process is already root; ``"sudo"`` runs
    ``sudo -n powermetrics``; ``"off"`` does nothing. ``max_s`` bounds the capture.

    The window starts once powermetrics is known to be running (a ``sudo -n`` that cannot
    run exits within a fraction of a second, shorter than one sample), so no idle lead-in is
    sampled before the first generation. Stopping the child never raises: a root-owned child
    that cannot be signalled is noted in ``detail`` and ends at its sample bound.
    """

    _STARTUP_CHECK_S = 0.25  # under one 500 ms sample, so nothing idle is read during it

    def __init__(
        self, interval_ms: int = 500, mode: str = "auto", max_s: int = 600,
        which=None, popen=None, geteuid=None, clock=None,
    ):
        if mode not in ("auto", "sudo", "off"):
            raise ValueError(f"mode must be auto, sudo or off, got {mode!r}")
        self.interval_ms = interval_ms
        self.mode = mode
        self.max_s = max_s
        self._which, self._popen, self._geteuid, self._clock = which, popen, geteuid, clock
        self._proc: subprocess.Popen | None = None
        self._samples = _Samples()
        self._threads: list[threading.Thread] = []
        self._status: str | None = None  # set when no sampling is possible
        self._detail: str | None = None
        self._notes: list[str] = []
        self._stderr_first: str | None = None
        self._ended_by_itself = False
        self._t0 = 0.0
        self._window = 0.0

    def _now(self) -> float:
        return (self._clock or time.perf_counter)()

    def _bound(self) -> int:
        return self.max_s * 1000 // self.interval_ms

    def _argv(self) -> list[str]:
        cmd = [
            "powermetrics", "--samplers", "cpu_power,gpu_power",
            "-i", str(self.interval_ms), "-n", str(self._bound()),
        ]
        return ["sudo", "-n", *cmd] if self.mode == "sudo" else cmd

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                self._samples.feed(line)
        except (OSError, ValueError):  # a closed pipe ends the stream
            pass
        finally:
            self._samples.finish()

    def _drain_stderr(self) -> None:
        """Read stderr to the end so a chatty child never blocks on a full pipe."""
        assert self._proc is not None and self._proc.stderr is not None
        try:
            for line in self._proc.stderr:
                line = line.strip()
                if line and self._stderr_first is None:
                    self._stderr_first = line
        except (OSError, ValueError):
            pass

    def _spawn(self, target) -> None:
        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        self._threads.append(thread)

    def _start(self) -> None:
        if self.mode == "off":
            self._status = "off"
            return
        which = self._which or shutil.which
        if which("powermetrics") is None:
            self._status = "not-installed"
            return
        geteuid = self._geteuid or os.geteuid
        if self.mode == "auto" and geteuid() != 0:
            self._status = "not-root"
            return
        popen = self._popen or subprocess.Popen
        try:
            # errors="replace": one undecodable byte must not kill the reader and stall the pipe
            self._proc = popen(
                self._argv(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, errors="replace",
            )
        except (PermissionError, FileNotFoundError) as exc:
            self._status = "sudo-unavailable" if self.mode == "sudo" else "not-installed"
            self._detail = f"{type(exc).__name__}: {exc}"
            self._proc = None
            return
        self._spawn(self._read_stdout)
        self._spawn(self._drain_stderr)
        if self.mode == "sudo":  # a sudo -n that cannot run exits at once: say so, do not wait
            try:
                code = self._proc.wait(timeout=self._STARTUP_CHECK_S)
            except subprocess.TimeoutExpired:
                code = None
            if code not in (None, 0):
                self._threads[-1].join(timeout=1)  # let stderr reach EOF before reading it
                self._status = "sudo-unavailable"
                self._detail = self._stderr_first

    def __enter__(self) -> PowerSampler:
        self._start()
        self._t0 = self._now()  # after the startup check: no idle lead-in in the window
        return self

    def _end_child(self, proc) -> None:
        """Stop powermetrics; never raise (the finished run must not be lost)."""
        for stop, grace in ((proc.terminate, 5), (proc.kill, 2)):
            try:
                stop()
                proc.wait(timeout=grace)  # also reaps the child
                return
            except subprocess.TimeoutExpired:
                continue
            except ProcessLookupError:  # already gone
                return
            except PermissionError as exc:  # e.g. a root-owned sudo child
                self._notes.append(
                    f"could not signal powermetrics ({type(exc).__name__}); "
                    "it ends at its sample bound"
                )
                return

    def __exit__(self, *exc) -> None:
        proc = self._proc
        exited_with = proc.poll() if proc is not None else None
        if proc is not None and exited_with is None:
            self._end_child(proc)
        elif proc is not None and exited_with == 0:
            self._ended_by_itself = True  # hit its -n bound before the run ended
        for thread in self._threads:
            thread.join(timeout=2)
        self._window = self._now() - self._t0
        if proc is not None and self._detail is None and exited_with not in (None, 0):
            self._detail = self._stderr_first
        if proc is not None and proc.poll() is not None:
            for pipe in (proc.stdout, proc.stderr):
                try:
                    pipe.close()
                except (AttributeError, OSError, ValueError):
                    pass

    def reading(self) -> PowerReading:
        expected = int(self._window * 1000 // self.interval_ms)
        base = {
            "interval_ms": self.interval_ms,
            "window_s": round(self._window, 3),
            "expected_samples": expected,
        }
        notes = [self._detail, *self._notes] if self._detail else list(self._notes)
        if self._status in _NO_NUMBER:
            base["expected_samples"] = 0
            return PowerReading(
                None, 0, "unavailable", self._status, detail="; ".join(notes) or None, **base
            )
        watts = self._samples.watts
        n = len(watts)
        if n == 0:
            return PowerReading(
                None, 0, "unavailable", "no-samples", detail="; ".join(notes) or None, **base
            )
        if self._ended_by_itself:
            notes.append(
                f"powermetrics reached its sample bound ({self._bound()}) before the run ended"
            )
            return PowerReading(
                None, n, "unavailable", "too-few-samples", detail="; ".join(notes), **base
            )
        if n < max(_MIN_SAMPLES, expected // 2):
            return PowerReading(
                None, n, "unavailable", "too-few-samples", detail="; ".join(notes) or None, **base
            )
        if n < 0.9 * expected:  # measured, but the tail may have been lost to buffering
            notes.append(f"{n} of {expected} expected samples; the tail may have been lost")
        return PowerReading(
            avg_watts=round(sum(watts) / n, 2), samples=n, source="powermetrics",
            status="measured", min_watts=round(min(watts), 3), max_watts=round(max(watts), 3),
            detail="; ".join(notes) or None, **base,
        )


def read_power_watts(duration_s: float = 5.0, interval_ms: int = 500) -> PowerReading:
    """Convenience one-shot: sample power for a fixed window with no work in between.

    Useful for a quick idle-vs-load comparison. For the cost math, wrap the actual
    decode in a ``PowerSampler`` instead so the average covers the real workload.
    """
    with PowerSampler(interval_ms=interval_ms) as sampler:
        time.sleep(duration_s)
    return sampler.reading()
