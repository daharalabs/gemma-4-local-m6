"""The runtime interface every backend implements.

A runtime does three things the harness cares about: load a model (and report how
long that cold start took), generate tokens for a prompt, and hand back the wall-clock
timestamp of each token so the harness can compute TTFT and TPOT without trusting a
backend's own summary. Every measured number the harness reports comes from these
timestamps, taken on the machine you run on.
"""

from __future__ import annotations

import abc
import time
from dataclasses import dataclass, field


@dataclass
class GenerationResult:
    """One generation, with the timings the harness needs.

    ``per_token_ms`` is the wall-clock gap before each generated token arrived. The
    first entry is the time to the first token (TTFT); the rest are the inter-token
    gaps whose steady-state median is TPOT. Nothing here is smoothed or invented; it
    is the raw stream of arrival times.
    """

    text: str
    prompt_tokens: int
    generated_tokens: int
    per_token_ms: list[float] = field(default_factory=list)
    # The server's own ``timings`` object (llama-server only), when the stream carried one.
    server_timings: dict | None = None

    @property
    def ttft_ms(self) -> float:
        """Time to first token, in milliseconds."""
        return self.per_token_ms[0] if self.per_token_ms else float("nan")

    def tpot_ms(self, warmup: int = 1) -> float:
        """Steady-state time per output token (median of the inter-token gaps).

        We drop the first ``warmup`` tokens because the first gap is prefill-dominated
        (that is TTFT, reported separately) and the very first decode steps are not yet
        at steady state. The median, not the mean, so one scheduler hiccup does not
        move the headline.
        """
        gaps = self.per_token_ms[warmup:]
        if not gaps:
            return float("nan")
        ordered = sorted(gaps)
        mid = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[mid]
        return 0.5 * (ordered[mid - 1] + ordered[mid])

    def tokens_per_sec(self, warmup: int = 1) -> float:
        """Sustained decode rate from the steady-state TPOT."""
        tpot = self.tpot_ms(warmup=warmup)
        return 1000.0 / tpot if tpot and tpot == tpot else float("nan")


class Runtime(abc.ABC):
    """The contract each backend fulfils.

    Subclasses set ``self._cold_start_s`` inside ``load`` and expose ``name`` and
    ``version`` so ``harness/report.py`` can stamp the reproducibility envelope. A run
    without a real runtime version does not ship, so ``version`` must return the
    resolved version or git commit of the actual engine, never a guess.
    """

    name: str = "base"

    def __init__(self) -> None:
        self._cold_start_s: float | None = None
        self._loaded = False

    @abc.abstractmethod
    def version(self) -> str:
        """The resolved version or commit of the underlying engine."""

    @abc.abstractmethod
    def _load(self, model_path: str, **kwargs) -> None:
        """Backend-specific load. Called once by ``load``."""

    @abc.abstractmethod
    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
    ) -> GenerationResult:
        """Generate up to ``max_tokens`` tokens, recording each token's arrival time."""

    def load(self, model_path: str, **kwargs) -> float:
        """Load the model and record the cold-start cost.

        Cold start is the time to bring the weights off disk into (unified) memory on
        the first load. It is measured once, here, and reported separately from TTFT
        because a warm model pays it only once.
        """
        start = time.perf_counter()
        self._load(model_path, **kwargs)
        self._cold_start_s = time.perf_counter() - start
        self._loaded = True
        return self._cold_start_s

    @property
    def cold_start_seconds(self) -> float | None:
        return self._cold_start_s

    def memory_pids(self) -> list[int]:
        """Pids of processes outside this one that hold the model (a spawned server).

        Read at every memory sample, so a process started inside ``load`` is picked up.
        An empty list means the current process holds the model.
        """
        return []

    def close(self) -> None:  # noqa: B027  (optional cleanup hook; the default is a no-op)
        """Release any resources (a spawned server, a loaded model). Default no-op."""
