"""The Gemma 4 local benchmark harness.

The harness produces the honest metrics of the project (FACTS §10). None of them is
pinned anywhere; each one is measured on your hardware by running the harness, and
every write carries the reproducibility envelope (chip, runtime, version) so any row
can be reproduced.

Public surface:

- ``harness.bench``      the CLI: TPOT@1, TTFT, cold-start, tokens/sec.
- ``harness.roofline``   the [DERIVED] ceiling and the memory arithmetic (FACTS §6, §8).
- ``harness.cost``       the crossover: local $/1M-token and break-even N (FACTS §7).
- ``harness.memory``     peak resident memory and the 24GB spill point.
- ``harness.concurrency`` max concurrent users under a stated p95 latency budget.
- ``harness.report``     writes results.json, refusing any row missing the envelope.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = [
    "__version__",
]
