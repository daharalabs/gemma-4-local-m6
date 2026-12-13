"""Pinned published references, in code.

Every constant here is [PUBLISHED] in FACTS.md with a citation and a read date. The
harness keeps them in one module so the memory math, the roofline, and the cost
crossover all read the same numbers, and so a reviewer can check them against
FACTS.md in one place instead of hunting through the code.

Nothing in this file is a measurement. Measurements come from the harness at run
time and land in results.json. The API prices carry the date they were read; prices
drift, so re-check them before publishing anything that quotes a crossover.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# The date the price and hardware facts below were read from their sources.
READ_DATE = "2026-12-14"

# Bytes per parameter for each rung of the quantization ladder (FACTS §5, §6).
BYTES_PER_PARAM = {
    "full": 2.0,       # BF16 / FP16
    "eight_bit": 1.0,  # INT8 (MLX) / Q8_0 (GGUF) / FP8 (NVIDIA)
    "four_bit": 0.5,   # INT4 (MLX) / Q4_K_M (GGUF) / AWQ / GPTQ
}


@dataclass(frozen=True)
class Chip:
    """An Apple Silicon chip's memory facts. All [PUBLISHED], FACTS §4."""

    name: str
    max_unified_memory_gb: int
    memory_bandwidth_gb_s: int
    citation: str


# Apple M6 memory bandwidth by unified-memory size in GB (FACTS §4 [C21]): 16 GB = 153,
# 24 and 32 GB = 170. Apple lists no other M6 configuration.
M6_BANDWIDTH_GB_S_BY_MEMORY_GB = {16: 153, 24: 170, 32: 170}

# Apple Silicon memory bandwidth (FACTS §4 [C21][C4][C7][C8]). At batch 1, single-stream
# decode is memory-bandwidth bound, so this is the number that sets the ceiling.
CHIPS = {
    "M6 (16GB)": Chip("Apple M6 (16GB)", 16, M6_BANDWIDTH_GB_S_BY_MEMORY_GB[16], "FACTS §4 [C21]"),
    "M6 (24 or 32 GB)": Chip(
        "Apple M6 (24 or 32 GB)", 32, M6_BANDWIDTH_GB_S_BY_MEMORY_GB[32], "FACTS §4 [C21]"
    ),

    # Historical comparison only: the family this project was first written against.
    # Each row carries its own marker (the drift test scopes markers to one line here).
    "M4 Pro": Chip("Apple M4 Pro", 64, 273, "FACTS §4 [C4]"),  # historical
    "M4 Max 40c": Chip("Apple M4 Max 40c GPU", 128, 546, "FACTS §4 [C7]"),  # historical
    "M4 Max 32c": Chip("Apple M4 Max 32c GPU", 128, 410, "FACTS §4 [C8]"),  # historical
}


def bandwidth_for(chip: str, memory_gb: int | None) -> int | None:
    """Published bandwidth for a detected chip name and memory size, else ``None``.

    Only the plain M6 is looked up (by memory size); FACTS §4 [C21] publishes no other M6
    part, so "M6 Pro" or "M6 Max" get ``None``. The other rows above are comparison data, not
    detection targets. ``None`` means "unknown", never "zero" or a guess.
    """
    if memory_gb is None or not re.fullmatch(r"(Apple )?M6", chip.strip()):
        return None
    return M6_BANDWIDTH_GB_S_BY_MEMORY_GB.get(memory_gb)


# The reference device this whole project is written against (FACTS §1, §4).
REFERENCE_CHIP = "M6 (24 or 32 GB)"
REFERENCE_UNIFIED_MEMORY_GB = 32


@dataclass(frozen=True)
class ApiPrice:
    """A published API price, per one million tokens, with its source and read date.

    These are the only performance-adjacent numbers we quote directly, and they are
    quotable precisely because they are published and cited. The local side of any
    comparison is always [MEASURE].
    """

    name: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    citation: str
    read_date: str = READ_DATE
    note: str = ""


# API price references (FACTS §7). Each is [PUBLISHED], date-stamped, and cited.
# Re-check before publishing; these move.
API_PRICES = {
    "gemini-2.5-flash-lite": ApiPrice(
        "Gemini 2.5 Flash-Lite (Google)", 0.10, 0.40, "FACTS §7 [C19]",
        note="Retirement on 2026-10-16 was reported 2026-07-24; unconfirmed on 2026-12-14.",
    ),
    "gemini-3.1-flash-lite": ApiPrice(
        "Gemini 3.1 Flash-Lite (Google)", 0.25, 1.50, "FACTS §7 [C19]",
    ),
    "gemma-3-12b-deepinfra": ApiPrice(
        "Gemma 3 12B (DeepInfra)", 0.05, 0.15, "FACTS §7 [C20]",
    ),
    "gemma-3-27b-deepinfra": ApiPrice(
        "Gemma 3 27B (DeepInfra)", 0.08, 0.16, "FACTS §7 [C20]",
    ),
}


# Published quality benchmark scores (FACTS §3 [C1]). These describe what the model
# knows. They say nothing about how fast it runs locally, and the harness never mixes
# the two. Kept here only so a surface can quote a score with its citation attached.
QUALITY_BENCHMARKS = {
    "MMLU-Pro":       {"31B": 85.2, "26B-A4B": 82.6, "12B": 77.2},
    "GPQA Diamond":   {"31B": 84.3, "26B-A4B": 82.3, "12B": 78.8},
    "AIME 2026":      {"31B": 89.2, "26B-A4B": 88.3, "12B": 77.5},
    "LiveCodeBench v6": {"31B": 80.0, "26B-A4B": 77.1, "12B": 72.0},
}
QUALITY_BENCHMARKS_CITATION = "FACTS §3 [C1]"
