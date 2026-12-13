"""Write results.json with the reproducibility envelope, and refuse rows without it.

A number is only useful if a reader can tell exactly what produced it (FACTS §9). So
``Report.write`` raises rather than emit a file whose envelope is missing the runtime
version or the chip. This is the gate that keeps an un-reproducible number from
shipping. The human-readable table is a convenience; results.json is the record.
"""

from __future__ import annotations

import json
import platform
import sys
import warnings
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

from .hardware import Runner, detect_hardware, sysctl


class IncompleteEnvelopeError(RuntimeError):
    """Raised when a run is missing a required reproducibility field."""


@dataclass
class Env:
    """The reproducibility envelope. ``chip`` and ``runtime_version`` are required."""

    chip: str
    runtime: str
    runtime_version: str
    unified_memory_gb: float | None = None
    memory_bandwidth_gb_s: int | None = None
    os: str | None = None
    python: str | None = None
    power_source: str | None = None

    def validate(self, require_bandwidth: bool = False) -> None:
        missing = [k for k in ("chip", "runtime", "runtime_version") if not getattr(self, k)]
        if missing or self.runtime_version == "unknown":
            raise IncompleteEnvelopeError(
                "results.json refused: the reproducibility envelope is incomplete "
                f"(missing or unknown: {missing or ['runtime_version']}). "
                "A number without its runtime version and chip is not reproducible "
                "and does not ship (FACTS §9)."
            )
        if require_bandwidth and self.memory_bandwidth_gb_s is None:
            raise IncompleteEnvelopeError(
                "no roofline without memory bandwidth: it was not detected for this chip "
                "and memory size; pass --bandwidth-gb-s (FACTS §4)."
            )


def capture_env(
    runtime: str,
    runtime_version: str,
    power_source: str | None = None,
    bandwidth_override: int | None = None,
    runner: Runner = sysctl,
) -> Env:
    """Detect the machine and build the envelope.

    Chip, unified memory and (for a known chip and memory size) the published bandwidth
    come from ``detect_hardware``. ``bandwidth_override`` wins over detection. If neither
    gives a figure the field stays ``None`` and detection warnings are emitted.
    """
    hw = detect_hardware(runner)
    chip = hw.chip or platform.processor() or ""
    bandwidth = bandwidth_override if bandwidth_override is not None else hw.bandwidth_gb_s
    if bandwidth is None:
        for w in hw.warnings:
            warnings.warn(w, stacklevel=2)
    elif hw.bandwidth_gb_s is not None and bandwidth != hw.bandwidth_gb_s:
        warnings.warn(
            f"--bandwidth-gb-s {bandwidth} overrides the published {hw.bandwidth_gb_s} GB/s "
            f"for {hw.chip} (FACTS §4); the roofline will use the override",
            stacklevel=2,
        )

    mac_ver = platform.mac_ver()[0]
    os_str = f"macOS {mac_ver}" if mac_ver else f"{platform.system()} {platform.release()}"

    return Env(
        chip=chip,
        runtime=runtime,
        runtime_version=runtime_version,
        unified_memory_gb=hw.memory_gb,
        memory_bandwidth_gb_s=bandwidth,
        os=os_str,
        python=sys.version.split()[0],
        power_source=power_source,
    )


@dataclass
class Run:
    """One measured metric. Everything here is [MEASURE]; nothing is hardcoded."""

    model: str
    repo_id: str
    quant: str
    quant_detail: str
    runtime: str
    context_len: int
    metric: str
    value: float
    stdev: float | None = None
    n_iters: int | None = None
    raw_timings: list[float] | None = None
    label: str = "MEASURE"


@dataclass
class Report:
    env: Env
    runs: list[Run] = field(default_factory=list)
    derived: dict = field(default_factory=dict)
    schema_version: str = "1.1"

    labels: dict = field(
        default_factory=lambda: {
            "published": ["quality benchmark scores are from the model card, cited in FACTS.md §3"],
            "measure": ["every field in runs[] was measured on this machine by this harness"],
            "derived": [
                "everything in derived[] is arithmetic on a published or measured value; "
                "a ceiling or an estimate, not an observation"
            ],
        }
    )

    def add_run(self, run: Run) -> None:
        self.runs.append(run)

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "env": asdict(self.env),
            "runs": [asdict(r) for r in self.runs],
            "derived": self.derived,
            "labels": self.labels,
        }

    def write(self, path: str) -> None:
        """Validate the envelope, then write results.json. Raises if incomplete."""
        self.env.validate()
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def human_table(self) -> str:
        """A terminal-friendly summary. The reproducibility line comes first on
        purpose, so a number is never read without the machine that produced it."""
        e = self.env
        lines = [
            "Gemma 4 local — measured results",
            f"  machine : {e.chip}, {e.unified_memory_gb}GB unified"
            + (f", {e.memory_bandwidth_gb_s} GB/s" if e.memory_bandwidth_gb_s else ""),
            f"  runtime : {e.runtime} {e.runtime_version}   os: {e.os}   python: {e.python}",
            "  power   : "
            f"{e.power_source or 'not read (cost falls back to an assumed watt figure)'}",
            "",
            f"  {'model':<8} {'quant':<12} {'metric':<20} {'value':>12} {'stdev':>10}  [label]",
        ]
        for r in self.runs:
            stdev = "" if r.stdev is None else f"{r.stdev:.3f}"
            lines.append(
                f"  {r.model:<8} {r.quant_detail:<12} {r.metric:<20} "
                f"{r.value:>12.3f} {stdev:>10}  [{r.label}]"
            )
        if self.derived:
            lines.append("")
            lines.append("  derived (ceilings and estimates, not observations):")
            for k, v in self.derived.items():
                lines.append(f"    {k}: {v}")
        return "\n".join(lines)
