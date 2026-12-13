"""How many users before the latency budget breaks (FACTS §10).

We ramp the number of concurrent requests and, at each level, measure the p95 time per
output token. The reported figure is the last concurrency level that stayed under a
stated budget (for example 50 ms/token). Above that level the API's batched serving
starts to win on throughput; below it a local machine holds.

A note on where this is meaningful: real concurrency needs a server that batches across
requests, so run this against the llama.cpp server path (many client threads hitting one
``llama-server``). The in-process MLX path serializes generations, so a ramp there
measures queueing, not batching; the harness says so rather than pretending otherwise.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from .runtimes.base import GenerationResult


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile. ``pct`` in [0, 100]."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(pct / 100.0 * len(ordered) + 0.5) - 1))
    return ordered[k]


@dataclass
class LevelResult:
    concurrency: int
    p50_tpot_ms: float
    p95_tpot_ms: float
    within_budget: bool
    completed: int
    errors: int


@dataclass
class ConcurrencyResult:
    budget_ms: float
    max_users_within_budget: int
    levels: list[LevelResult]

    def as_dict(self) -> dict:
        return {
            "budget_ms_per_token": self.budget_ms,
            "max_users_within_budget": self.max_users_within_budget,
            "levels": [vars(level) for level in self.levels],
            "label": "MEASURE",
        }


def run_level(
    request: Callable[[], GenerationResult], concurrency: int, warmup: int = 1
) -> LevelResult:
    """Fire ``concurrency`` requests at once; return the p50/p95 TPOT across them."""
    tpots: list[float] = []
    errors = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(request) for _ in range(concurrency)]
        for fut in as_completed(futures):
            try:
                res = fut.result()
                tpot = res.tpot_ms(warmup=warmup)
                if tpot == tpot:  # not NaN
                    tpots.append(tpot)
            except Exception:
                errors += 1
    p50 = percentile(tpots, 50)
    p95 = percentile(tpots, 95)
    return LevelResult(
        concurrency=concurrency,
        p50_tpot_ms=round(p50, 3),
        p95_tpot_ms=round(p95, 3),
        within_budget=False,  # set by caller against the budget
        completed=len(tpots),
        errors=errors,
    )


def find_max_users(
    request: Callable[[], GenerationResult],
    budget_ms: float = 50.0,
    levels: list[int] | None = None,
    warmup: int = 1,
) -> ConcurrencyResult:
    """Ramp concurrency and return the last level whose p95 TPOT stayed under budget.

    ``request`` is a zero-arg callable that runs one generation and returns a
    ``GenerationResult`` (typically ``lambda: runtime.generate(prompt, max_tokens)``).
    The ramp stops early once a level breaks the budget, since higher levels only get
    slower.
    """
    levels = levels or [1, 2, 4, 8, 16, 32, 64]
    results: list[LevelResult] = []
    max_ok = 0
    for level in levels:
        lr = run_level(request, level, warmup=warmup)
        lr.within_budget = lr.p95_tpot_ms == lr.p95_tpot_ms and lr.p95_tpot_ms <= budget_ms
        results.append(lr)
        if lr.within_budget:
            max_ok = level
        else:
            break
    return ConcurrencyResult(budget_ms=budget_ms, max_users_within_budget=max_ok, levels=results)
