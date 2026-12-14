"""How many users before the latency budget breaks (FACTS §10).

We ramp the number of concurrent requests and, at each level, measure the p95 time per
output token. The reported figure is the last concurrency level that stayed under a
stated budget (for example 50 ms/token). Above that level the API's batched serving
starts to win on throughput; below it a local machine holds.

Definitions, stated once (and written into the results file):

- **p95 time per token** is the nearest-rank 95th percentile over the *pooled per-token
  gaps* of every completed request at that level (each request's leading ``warmup`` gaps
  dropped). A p95 over per-request medians is kept as ``request_p95_tpot_ms`` for
  reference: with fewer than 20 requests it is just the maximum, and it cannot see a stall
  inside a request.
- A level **passes** only if every request completed: no errors, no short generations (a
  request with no steady-state gap), and p95 within the budget. Survivors never speak for
  failures.
- ``max_users_within_budget`` is the largest *tested* level that passed before the first
  failure: a lower bound on the grid that was run, not a bisected maximum. ``limited_by``
  says what ended it: the budget, the server's slot count, or the requested levels.

A note on where this is meaningful: real concurrency needs a server that batches across
requests, so run this against the llama.cpp server path (many client threads hitting one
``llama-server`` started with enough ``-np`` slots). The in-process MLX path serializes
generations, so a ramp there would measure queueing; ``bench`` refuses it.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .runtimes.base import GenerationResult

DEFAULT_LEVELS = [1, 2, 4, 8, 16, 32, 64]


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile: ``sorted(values)[ceil(pct * n / 100) - 1]``. ``pct`` in [0, 100].

    Multiplies before dividing so float error cannot push a whole rank up (7 / 100 * 100 is
    7.000000000000001). NaN for no values.
    """
    if not 0 <= pct <= 100:
        raise ValueError(f"pct must be in [0, 100], got {pct}")
    if not values:
        return float("nan")
    ordered = sorted(values)
    rank = math.ceil(pct * len(ordered) / 100)
    return ordered[min(len(ordered), max(rank, 1)) - 1]


def _round(value: float, places: int = 3) -> float | None:
    """Round a measurement; NaN becomes ``None`` so one empty level cannot block the file."""
    return None if value != value else round(value, places)


@dataclass
class LevelResult:
    concurrency: int
    completed: int  # requests with a steady-state TPOT
    errors: int
    short: int  # requests that finished but produced no steady-state gap
    error_types: dict[str, int]
    p50_tpot_ms: float | None  # pooled per-token gaps
    p95_tpot_ms: float | None
    request_p95_tpot_ms: float | None  # p95 over per-request medians (the pre-#24 definition)
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    wall_s: float | None  # barrier release to the last completion
    aggregate_tokens_per_sec: float | None  # generated tokens of every request / wall_s
    within_budget: bool = False  # set by find_max_users against the budget


@dataclass
class ConcurrencyResult:
    budget_ms: float
    max_users_within_budget: int
    levels: list[LevelResult]
    parallel_slots: int | None = None
    skipped_levels: list[int] = field(default_factory=list)
    limited_by: str = "levels"  # "budget" | "slots" | "levels"

    def as_dict(self) -> dict:
        return {
            "budget_ms_per_token": self.budget_ms,
            "max_users_within_budget": self.max_users_within_budget,
            "limited_by": self.limited_by,
            "parallel_slots": self.parallel_slots,
            "skipped_levels": self.skipped_levels,
            "percentile_method": "nearest-rank",
            "p95_definition": "pooled per-token gaps",
            "prompt": "identical for every user",
            "levels": [vars(level) for level in self.levels],
            "label": "MEASURE",
        }


def run_level(
    request: Callable[[], GenerationResult],
    concurrency: int,
    warmup: int = 1,
    barrier_timeout_s: float = 30.0,
) -> LevelResult:
    """Fire ``concurrency`` requests together; report latency, throughput and what failed.

    A barrier releases every worker at once, so ``wall_s`` starts at a defined moment and
    pool spin-up is not charged to the server.
    """
    starts: list[float] = []
    barrier = threading.Barrier(concurrency, action=lambda: starts.append(time.perf_counter()))

    def worker() -> GenerationResult:
        barrier.wait(timeout=barrier_timeout_s)
        return request()

    results: list[GenerationResult] = []
    error_types: Counter[str] = Counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(worker) for _ in range(concurrency)]
        for fut in futures:
            try:
                results.append(fut.result())
            except Exception as exc:
                error_types[type(exc).__name__] += 1
    wall = time.perf_counter() - starts[0] if starts else float("nan")

    gaps: list[float] = []
    request_tpots: list[float] = []
    ttfts: list[float] = []
    short = 0
    for res in results:
        mine = [g for g in res.per_token_ms[warmup:] if g == g]
        tpot = res.tpot_ms(warmup=warmup)
        if mine and tpot == tpot:
            gaps.extend(mine)
            request_tpots.append(tpot)
        else:
            short += 1
        if res.ttft_ms == res.ttft_ms:
            ttfts.append(res.ttft_ms)

    tokens = sum(res.generated_tokens for res in results)
    return LevelResult(
        concurrency=concurrency,
        completed=len(request_tpots),
        errors=sum(error_types.values()),
        short=short,
        error_types=dict(error_types),
        p50_tpot_ms=_round(percentile(gaps, 50)),
        p95_tpot_ms=_round(percentile(gaps, 95)),
        request_p95_tpot_ms=_round(percentile(request_tpots, 95)),
        ttft_p50_ms=_round(percentile(ttfts, 50)),
        ttft_p95_ms=_round(percentile(ttfts, 95)),
        wall_s=_round(wall),
        aggregate_tokens_per_sec=_round(tokens / wall) if wall == wall and wall > 0 else None,
    )


def _passes(level: LevelResult, budget_ms: float) -> bool:
    # An errored request and a short one are both absent from ``completed``, so requiring
    # every request to complete is the whole "survivors never speak for failures" rule.
    return (
        level.completed == level.concurrency
        and level.p95_tpot_ms is not None
        and level.p95_tpot_ms <= budget_ms
    )


def find_max_users(
    request: Callable[[], GenerationResult],
    budget_ms: float = 50.0,
    levels: list[int] | None = None,
    warmup: int = 1,
    stop_at_first_fail: bool = True,
    parallel_slots: int | None = None,
) -> ConcurrencyResult:
    """Ramp concurrency and return the last level that passed before the first failure.

    ``request`` is a zero-arg callable that runs one generation and returns a
    ``GenerationResult`` (typically ``lambda: runtime.generate(prompt, max_tokens)``).
    Levels above ``parallel_slots`` are skipped and listed: a server with fewer slots queues
    the extra requests, which would pass as batching it never did. With
    ``stop_at_first_fail=False`` the ramp keeps going so the whole curve is on file; the
    headline still stops at the first failure.
    """
    requested = levels or DEFAULT_LEVELS
    skipped = [lv for lv in requested if parallel_slots is not None and lv > parallel_slots]
    to_run = [lv for lv in requested if lv not in skipped]
    if not to_run:  # an empty ramp must not read as "0 users held"
        raise ValueError(
            f"every requested level {requested} is above the server's {parallel_slots} slots; "
            "nothing would be measured"
        )

    results: list[LevelResult] = []
    max_ok = 0
    failed = False
    for level in to_run:
        lr = run_level(request, level, warmup=warmup)
        lr.within_budget = _passes(lr, budget_ms)
        results.append(lr)
        if lr.within_budget and not failed:
            max_ok = level
        if not lr.within_budget:
            failed = True
            if stop_at_first_fail:
                break

    limited_by = "budget" if failed else ("slots" if skipped else "levels")
    return ConcurrencyResult(
        budget_ms=budget_ms,
        max_users_within_budget=max_ok,
        levels=results,
        parallel_slots=parallel_slots,
        skipped_levels=skipped,
        limited_by=limited_by,
    )
