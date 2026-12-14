"""The harness CLI: measure TPOT, TTFT, cold start, and tokens/sec, then write results.

This is the [MEASURE] side of the project (FACTS §10). It loads a model on a chosen
runtime, generates real tokens, and records the arrival time of each one, so every
latency and throughput number comes from this machine and this run. It then attaches
the [DERIVED] roofline ceiling and, if you pass a measured power figure, the cost
crossover, both clearly labelled as ceilings/estimates rather than observations.

Example:

    python -m harness.bench \\
        --model ./models/build/E4B-mlx-int4 --variant E4B --runtime mlx \\
        --quant four_bit --quant-detail mlx-int4 \\
        --iters 5 --max-tokens 128 --out results/results.json

Nothing here is fabricated. If a required reproducibility field (chip, runtime version)
is missing, ``harness/report.py`` refuses to write the file.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from dataclasses import dataclass
from pathlib import Path

from models import get_variant

from .concurrency import find_max_users
from .cost import compute_crossover
from .hardware import BandwidthUnknownError, detect_hardware, resolve_bandwidth, sysctl
from .memory import MemorySampler
from .power import PowerSampler
from .references import BYTES_PER_PARAM, REFERENCE_UNIFIED_MEMORY_GB
from .report import Env, Report, Run, capture_env
from .roofline import kv_cache_bytes, roofline, weight_memory_gb
from .runtimes import load_runtime


@dataclass
class Aggregate:
    mean: float
    stdev: float
    n: int


def _agg(values: list[float]) -> Aggregate:
    clean = [v for v in values if v == v]  # drop NaN
    if not clean:
        return Aggregate(float("nan"), 0.0, 0)
    return Aggregate(
        mean=statistics.fmean(clean),
        stdev=statistics.stdev(clean) if len(clean) > 1 else 0.0,
        n=len(clean),
    )


def _read_config_dims(model_path: str) -> tuple[int, int, int] | None:
    """Read (n_layers, n_kv_heads, head_dim) from a model's config.json if present.

    Returns ``None`` when the config is missing or does not expose the fields, in which
    case the roofline is computed weights-only and labelled as such.
    """
    cfg_path = os.path.join(model_path, "config.json")
    if not os.path.exists(cfg_path):
        return None
    try:
        with open(cfg_path) as f:
            cfg = json.load(f)
    except Exception:
        return None
    text = cfg.get("text_config", cfg)  # multimodal configs nest the text tower
    n_layers = text.get("num_hidden_layers")
    n_kv_heads = text.get("num_key_value_heads") or text.get("num_attention_heads")
    head_dim = text.get("head_dim")
    if head_dim is None and text.get("hidden_size") and text.get("num_attention_heads"):
        head_dim = text["hidden_size"] // text["num_attention_heads"]
    if n_layers and n_kv_heads and head_dim:
        return int(n_layers), int(n_kv_heads), int(head_dim)
    return None


def _memory_limit_gb(arg: float | None, runner=sysctl) -> float:
    """The spill line: an explicit what-if value, else the detected unified memory."""
    if arg is not None:
        return arg
    detected = detect_hardware(runner).memory_gb
    return float(detected if detected is not None else REFERENCE_UNIFIED_MEMORY_GB)


def run_bench(args: argparse.Namespace) -> Report:
    spec = get_variant(args.variant)
    params_b = spec["params_total_b"]

    # Refuse before the long measurement if the roofline would have no bandwidth.
    try:
        resolve_bandwidth(args.bandwidth_gb_s)
    except BandwidthUnknownError as exc:
        raise SystemExit(str(exc)) from exc

    # Build the runtime.
    if args.runtime.lower() == "fake":
        runtime = load_runtime("fake")
    elif args.runtime.lower().startswith("llama") or args.runtime == "gguf":
        runtime = load_runtime(
            "llamacpp",
            server_url=args.llama_server_url,
            model_path=args.model,
            spawn=args.spawn_server,
            n_ctx=args.context,
        )
    else:
        runtime = load_runtime("mlx")

    try:
        return _measure(args, spec, params_b, runtime)
    finally:
        runtime.close()  # also on a failed envelope check, so a spawned server never leaks


def _measure(args: argparse.Namespace, spec: dict, params_b: float, runtime) -> Report:
    # Cold start: loading weights off disk into (unified) memory, timed once. Read the
    # property, not load()'s return value: attaching to a running server measures nothing
    # (None), and a health-check time must not be reported as a cold start.
    runtime.load(args.model)
    cold_start_s = runtime.cold_start_seconds

    # Warm the pipeline once (not recorded), then measure `iters` generations.
    runtime.generate("Warm up.", max_tokens=8, temperature=0.0)

    tpots: list[float] = []
    ttfts: list[float] = []
    tpss: list[float] = []
    first_raw: list[float] | None = None

    limit_gb = _memory_limit_gb(args.memory_limit_gb)
    with PowerSampler() as power, MemorySampler(limit_gb=limit_gb) as mem:
        for _ in range(args.iters):
            res = runtime.generate(args.prompt, max_tokens=args.max_tokens, temperature=0.0)
            tpots.append(res.tpot_ms(warmup=args.warmup))
            ttfts.append(res.ttft_ms)
            tpss.append(res.tokens_per_sec(warmup=args.warmup))
            if first_raw is None:
                first_raw = res.per_token_ms

    power_reading = power.reading()
    mem_reading = mem.reading()

    tpot = _agg(tpots)
    ttft = _agg(ttfts)
    tps = _agg(tpss)

    # Build the report with the reproducibility envelope.
    env: Env = capture_env(
        runtime=runtime.name,
        runtime_version=runtime.version(),
        power_source=power_reading.source if power_reading.avg_watts is not None else None,
        bandwidth_override=args.bandwidth_gb_s,
    )
    env.validate(require_bandwidth=True)
    bandwidth = env.memory_bandwidth_gb_s

    report = Report(env=env)
    common = dict(
        model=args.variant,
        repo_id=spec["repo_id"],
        quant=args.quant,
        quant_detail=args.quant_detail,
        runtime=runtime.name,
        context_len=args.context,
    )
    report.add_run(Run(**common, metric="tpot_ms", value=round(tpot.mean, 3),
                       stdev=round(tpot.stdev, 3), n_iters=tpot.n, raw_timings=first_raw))
    report.add_run(Run(**common, metric="ttft_ms", value=round(ttft.mean, 3),
                       stdev=round(ttft.stdev, 3), n_iters=ttft.n))
    report.add_run(Run(**common, metric="tokens_per_sec", value=round(tps.mean, 3),
                       stdev=round(tps.stdev, 3), n_iters=tps.n))
    if cold_start_s is not None:  # a measured 0.0 is kept; only "not measured" is omitted
        report.add_run(
            Run(**common, metric="cold_start_s", value=round(cold_start_s, 3), n_iters=1)
        )
    report.add_run(Run(**common, metric="peak_rss_gb", value=mem_reading.peak_rss_gb, n_iters=1))

    # Optional concurrency ramp (meaningful against the batching server path).
    if args.concurrency:
        conc = find_max_users(
            request=lambda: runtime.generate(args.prompt, max_tokens=args.max_tokens),
            budget_ms=args.budget_ms,
            warmup=args.warmup,
        )
        report.add_run(Run(**common, metric="max_concurrent_users",
                           value=float(conc.max_users_within_budget), n_iters=1))
        report.derived["concurrency"] = conc.as_dict()

    # Derived: the roofline ceiling. The read-bound rate uses the bytes read per token,
    # which for a Mixture-of-Experts model is the ACTIVE parameters, not the total
    # (FACTS §1 MoE trap). Memory footprint below still uses the total parameters, so a
    # 26B A4B reads like its 3.8B active budget but occupies memory like its 25.2B.
    read_params_b = spec.get("active_params_b") or params_b
    moe_note = ""
    if spec.get("active_params_b"):
        moe_note = f"; MoE read-bound uses active {read_params_b}B, not total {params_b}B"

    dims = _read_config_dims(args.model)
    if dims:
        n_layers, n_kv_heads, head_dim = dims
        kv_per_token = kv_cache_bytes(n_layers, n_kv_heads, head_dim, seq_len=1)
        rl = roofline(read_params_b, args.quant, bandwidth, kv_bytes_per_token=kv_per_token)
        rl_note = (f"weights + KV/token from config "
                   f"(layers={n_layers}, kv_heads={n_kv_heads}, head_dim={head_dim}){moe_note}")
    else:
        rl = roofline(read_params_b, args.quant, bandwidth)
        rl_note = f"weights only (config.json dims unavailable; KV cache not included){moe_note}"

    report.derived["roofline"] = {**rl.as_dict(), "basis": rl_note}
    report.derived["weight_memory_gb"] = round(weight_memory_gb(params_b, args.quant), 3)
    report.derived["memory"] = {
        "peak_rss_gb": mem_reading.peak_rss_gb,
        "limit_gb": mem_reading.limit_gb,
        "spilled": mem_reading.spilled,
        "headroom_gb": mem_reading.headroom_gb,
    }

    # Derived: the cost crossover, only if we have a power figure (measured or passed).
    watts = power_reading.avg_watts if power_reading.avg_watts is not None else args.power_watts
    if watts and tps.mean == tps.mean and tps.mean > 0:
        crossover = compute_crossover(
            tokens_per_sec=tps.mean,
            power_watts=watts,
            electricity_rate_per_kwh=args.electricity_rate,
            machine_cost_usd=args.machine_cost,
        )
        report.derived["cost_crossover"] = crossover.as_dict()
        report.derived["cost_crossover"]["power_source"] = (
            "measured (powermetrics)" if power_reading.avg_watts is not None
            else "assumed via --power-watts (not measured)"
        )

    return report


def _under_results(out: str) -> bool:
    """True when ``out`` resolves inside the repo's ``results/`` evidence directory."""
    # casefold: the reference Mac's APFS is case-insensitive, so Results/ is results/.
    results = str(Path(__file__).resolve().parent.parent / "results").casefold()
    target = str(Path(out).resolve()).casefold()
    return target == results or target.startswith(results + os.sep)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--model",
        required=True,
        help="Path to the built model dir (MLX) or .gguf file, or a HF dir.",
    )
    p.add_argument(
        "--variant",
        required=True,
        help="Registry key of the variant, e.g. E4B / 12B / 26B-A4B / 31B.",
    )
    p.add_argument(
        "--runtime", default="mlx",
        help="'mlx' (Apple Silicon), 'llamacpp' (GGUF) or 'fake' (tests only).",
    )
    p.add_argument("--quant", default="four_bit", choices=list(BYTES_PER_PARAM),
                   help="Rung: full / eight_bit / four_bit.")
    p.add_argument("--quant-detail", default="mlx-int4",
                   help="Concrete format for the record, e.g. mlx-int4, Q4_K_M, Q8_0.")
    p.add_argument(
        "--prompt",
        default="Explain, in one paragraph, why batch-1 decode is memory-bandwidth bound.",
        help="The prompt to decode.",
    )
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument(
        "--iters", type=int, default=5, help="Generations to average over (variance is reported)."
    )
    p.add_argument(
        "--warmup", type=int, default=1, help="Leading tokens dropped from the TPOT median."
    )
    p.add_argument("--context", type=int, default=4096)
    p.add_argument(
        "--memory-limit-gb",
        type=float,
        default=None,
        help="The spill line in GB (default: the detected unified memory). "
        "Pass a smaller number for a what-if on a smaller machine.",
    )
    p.add_argument(
        "--bandwidth-gb-s",
        type=int,
        default=None,
        help="Memory bandwidth for the roofline when it cannot be detected (FACTS §4).",
    )
    # concurrency
    p.add_argument(
        "--concurrency", action="store_true", help="Also ramp concurrency (use the server path)."
    )
    p.add_argument(
        "--budget-ms",
        type=float,
        default=50.0,
        help="p95 ms/token budget for the concurrency ramp.",
    )
    # cost
    p.add_argument(
        "--electricity-rate", type=float, default=0.30, help="$/kWh for the cost crossover."
    )
    p.add_argument(
        "--machine-cost",
        type=float,
        default=1999.0,
        help="Machine cost attributed to the workload, USD.",
    )
    p.add_argument(
        "--power-watts",
        type=float,
        default=None,
        help="Fallback power if powermetrics is unavailable. Marked 'assumed', not measured.",
    )
    # llama.cpp
    p.add_argument("--llama-server-url", default=os.environ.get("LLAMA_SERVER_URL"),
                   help="A running llama-server for the GGUF path.")
    p.add_argument(
        "--spawn-server",
        action="store_true",
        help="Spawn llama-server from --model (a .gguf file).",
    )
    # output
    p.add_argument("--out", default="results/results.json", help="Where to write results.json.")
    args = p.parse_args(argv)
    if args.runtime.lower() == "fake" and _under_results(args.out):
        raise SystemExit(
            "--runtime fake produces synthetic timings; write them outside results/ "
            "(pass --out <tmp path>), never into the evidence directory."
        )

    report = run_bench(args)
    print(report.human_table())
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    report.write(args.out)  # raises if the envelope is incomplete
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
