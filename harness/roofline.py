"""The memory arithmetic and the one derived ceiling we allow.

Two kinds of number live here, both [DERIVED] (FACTS §6, §8): plain arithmetic on
published parameter counts and bandwidth. A [DERIVED] value is a ceiling or an
estimate, never an observation. Every function that returns one labels it, and the
docstrings point at the [MEASURE] step that confirms the real value.

The roofline says "no faster than X." The harness says "we actually saw Y." Keep the
two apart on every surface.
"""

from __future__ import annotations

from dataclasses import dataclass

from .references import BYTES_PER_PARAM

# 1 GB = 10^9 bytes throughout, matching the GB/s bandwidth figures in FACTS §4 and
# the weight-memory table in FACTS §6 (where 1B params at 1 byte each reads as ~1 GB).
BYTES_PER_GB = 1_000_000_000


def weight_memory_gb(params_billions: float, rung: str) -> float:
    """Weight memory in GB = parameter count x bytes per parameter (FACTS §6).

    Weights only. It excludes the KV cache, activations, and OS/runtime overhead, so
    the real resident-set peak is higher. Confirm the true peak with the harness:
    ``python -m harness.bench --model <path> --runtime mlx`` reports peak RSS.

    ``rung`` is one of ``full`` / ``eight_bit`` / ``four_bit``.
    """
    if rung not in BYTES_PER_PARAM:
        raise ValueError(f"unknown rung {rung!r}; expected one of {list(BYTES_PER_PARAM)}")
    return params_billions * BYTES_PER_PARAM[rung]


def kv_cache_bytes(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    bytes_per_elem: float = 2.0,
    batch: int = 1,
) -> float:
    """KV-cache bytes for a given context (FACTS §6 formula).

        kv_bytes = 2 x n_layers x n_kv_heads x head_dim x seq_len x bytes_per_elem x batch

    The factor of 2 is the key and the value vector. ``bytes_per_elem`` is 2 for an
    fp16/bf16 cache. Fill ``n_layers`` / ``n_kv_heads`` / ``head_dim`` from the
    variant's ``config.json`` (harness/report.py reads them so nothing is
    hand-transcribed). This is why "the weights fit" is not "the run fits": a long
    context or several concurrent users push the resident set past the weight number.
    """
    return 2 * n_layers * n_kv_heads * head_dim * seq_len * bytes_per_elem * batch


@dataclass(frozen=True)
class Roofline:
    """A single-stream decode ceiling. DERIVED — a promise about the ceiling, never a
    claim about the floor. Always presented next to the [MEASURE] command that
    produces the real sustained rate."""

    tokens_per_sec_ceiling: float
    ms_per_token_floor: float
    bytes_read_per_token: float
    memory_bandwidth_gb_s: float
    label: str = "DERIVED (ceiling, not observed)"

    def as_dict(self) -> dict:
        return {
            "tokens_per_sec_ceiling": round(self.tokens_per_sec_ceiling, 2),
            "ms_per_token_floor": round(self.ms_per_token_floor, 3),
            "bytes_read_per_token": int(self.bytes_read_per_token),
            "memory_bandwidth_gb_s": self.memory_bandwidth_gb_s,
            "label": self.label,
        }


def roofline(
    params_billions: float,
    rung: str,
    memory_bandwidth_gb_s: float,
    kv_bytes_per_token: float = 0.0,
) -> Roofline:
    """The fastest possible single-stream rate (FACTS §8).

        tokens_per_sec_ceiling = memory_bandwidth / bytes_read_per_token
        bytes_read_per_token   = model_weight_bytes + kv_bytes_per_token
        ms_per_token_floor     = 1000 / tokens_per_sec_ceiling

    Because decode at batch 1 reads every weight once per token, the ceiling tracks
    memory bandwidth. Real sustained throughput is lower: the KV cache adds bytes and
    no runtime hits 100% of peak bandwidth. The gap between this ceiling and the
    measured rate is the efficiency story a write-up can tell without inventing a
    number.

    Worked example (weights only, for intuition, a ceiling not a measurement): Gemma 4
    12B at 4-bit is 11.95B x 0.5 = ~6.0 GB. On the M4 Pro at 273 GB/s the ceiling is
    273 / 6.0 = ~45 tokens/sec, an ms/token floor near 22 ms.
    """
    weight_bytes = weight_memory_gb(params_billions, rung) * BYTES_PER_GB
    bytes_read = weight_bytes + kv_bytes_per_token
    bandwidth_bytes_per_s = memory_bandwidth_gb_s * BYTES_PER_GB
    tps = bandwidth_bytes_per_s / bytes_read
    return Roofline(
        tokens_per_sec_ceiling=tps,
        ms_per_token_floor=1000.0 / tps,
        bytes_read_per_token=bytes_read,
        memory_bandwidth_gb_s=memory_bandwidth_gb_s,
    )


if __name__ == "__main__":
    # Reproduce the FACTS §8 worked example.
    rl = roofline(params_billions=11.95, rung="four_bit", memory_bandwidth_gb_s=273)
    print("Gemma 4 12B @ 4-bit, M4 Pro 273 GB/s (weights only)")
    print(f"  weight memory : {weight_memory_gb(11.95, 'four_bit'):.2f} GB")
    print(f"  ceiling       : {rl.tokens_per_sec_ceiling:.1f} tokens/sec  [{rl.label}]")
    print(f"  ms/token floor: {rl.ms_per_token_floor:.1f} ms")
    print(
        "  measure the real sustained rate with: "
        "python -m harness.bench --model <path> --runtime mlx"
    )
