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
import hashlib
import json
import os
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

from models import get_variant

from .concurrency import DEFAULT_LEVELS, find_max_users
from .conditions import observe as observe_conditions
from .conditions import quiet_problems
from .cost import (
    add_cost_arguments,
    cost_input_gaps,
    cost_input_problems,
    crossover_from_inputs,
    positive_float,
)
from .hardware import BandwidthUnknownError, resolve_bandwidth, sysctl
from .memory import MemorySampler, memory_limit, metal_read, metal_reset
from .power import PowerSampler, sudo_ready
from .references import BYTES_PER_PARAM
from .report import Env, NonFiniteError, Report, Run, capture_env
from .roofline import kv_cache_bytes, roofline, weight_memory_gb
from .runtimes import load_runtime


@dataclass
class Aggregate:
    value: float  # the median over iterations (design §9: the headline is the median)
    stdev: float  # sample standard deviation
    n: int


def _agg(values: list[float]) -> Aggregate:
    clean = [v for v in values if v == v]  # drop NaN
    if not clean:
        return Aggregate(float("nan"), 0.0, 0)
    return Aggregate(
        value=statistics.median(clean),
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


def run_bench(args: argparse.Namespace, runner=sysctl) -> Report:
    spec = get_variant(args.variant)
    params_b = spec["params_total_b"]

    # Refuse before the long measurement if the roofline would have no bandwidth.
    try:
        resolve_bandwidth(args.bandwidth_gb_s, runner)
    except BandwidthUnknownError as exc:
        raise SystemExit(str(exc)) from exc

    server_pid = getattr(args, "server_pid", None)
    if server_pid is not None and (
        not (args.runtime.lower().startswith("llama") or args.runtime == "gguf")
        or args.spawn_server
    ):
        raise SystemExit(
            "--server-pid is only for an already running llama-server "
            "(--runtime llamacpp without --spawn-server); the sampler would otherwise "
            "measure the wrong process"
        )

    if getattr(args, "concurrency", False) and _runtime_key(args.runtime) == "mlx":
        raise SystemExit(
            "--concurrency is not supported for the in-process MLX runtime: it serializes "
            "generations on one shared model, so a ramp would measure queueing, not batching. "
            "Use --runtime llamacpp against a llama-server with enough slots."
        )

    # A sudo measurement that cannot start must fail now, not after a finished multi-minute run.
    if getattr(args, "power", "auto") == "sudo" and not sudo_ready():
        raise SystemExit(_SUDO_HINT)

    # The protocol's conditions (plugged in, Low Power Mode off, other apps closed): recorded
    # for every run; with --require-quiet an unknown or wrong answer refuses to start.
    conditions = observe_conditions(ignore_pids=[server_pid] if server_pid else [])
    if getattr(args, "require_quiet", False):
        problems = quiet_problems(conditions)
        if problems:
            raise SystemExit(
                "--require-quiet: the machine is not in the protocol's quiet state:\n  - "
                + "\n  - ".join(problems)
            )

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
            n_parallel=getattr(args, "parallel", None) if args.spawn_server else None,
        )
    else:
        runtime = load_runtime("mlx")

    try:
        return _measure(args, spec, params_b, runtime, runner, conditions)
    finally:
        runtime.close()  # also on a failed envelope check, so a spawned server never leaks


def _measure(
    args: argparse.Namespace, spec: dict, params_b: float, runtime, runner=sysctl,
    conditions: dict | None = None,
):
    # Validate the envelope BEFORE the long run: an unknown runtime version or a missing
    # bandwidth must fail now, not after minutes of measuring.
    env: Env = capture_env(
        runtime=runtime.name,
        runtime_version=runtime.version(),
        power_source=None,
        bandwidth_override=args.bandwidth_gb_s,
        runner=runner,
    )
    env.validate(require_bandwidth=True)
    bandwidth = env.memory_bandwidth_gb_s

    limit_gb, total_gb, limit_source = memory_limit(args.memory_limit_gb, runner)
    server_pid = getattr(args, "server_pid", None)
    # RSS must be the process that holds the model. A spawned llama-server is a child that
    # appears only inside load(), so pids are re-read at every sample.
    client_only = (
        runtime.name == "llama.cpp" and not args.spawn_server and not server_pid
    )
    is_mlx = runtime.name == "mlx-lm"
    mem = MemorySampler(
        pids_fn=lambda: [*runtime.memory_pids(), *([server_pid] if server_pid else [])],
        limit_gb=limit_gb,
        limit_source=limit_source,
        memory_total_gb=total_gb,
        rss_scope="client-only" if client_only else "process-tree",
        metal_reset=metal_reset if is_mlx else None,
        metal_read=metal_read if is_mlx else None,
    )

    tpots: list[float] = []
    ttfts: list[float] = []
    tpss: list[float] = []
    generated: list[int] = []
    first_raw: list[float] | None = None

    with mem:  # load, warm-up, iterations and the ramp: any swap or pressure there counts
        # Cold start: loading weights off disk into (unified) memory, timed once. Read the
        # property, not load()'s return value: attaching to a running server measures nothing
        # (None), and a health-check time must not be reported as a cold start.
        runtime.load(args.model)
        cold_start_s = runtime.cold_start_seconds

        # What the llama-server was given, and whether it honours cache_prompt: false: both
        # decide how far the ramp and the TTFT can be trusted, so both go in the file.
        server = None
        slots, slots_source = _resolve_slots(args, runtime)
        if getattr(args, "concurrency", False) and slots is not None:
            if min(getattr(args, "levels", None) or DEFAULT_LEVELS) > slots:
                raise SystemExit(
                    f"--concurrency: every requested level is above the server's {slots} slots "
                    f"(from {slots_source}); nothing would be measured. "
                    f"Pass --levels up to {slots}."
                )
        if runtime.name == "llama.cpp":
            if getattr(args, "concurrency", False) and slots is None:
                raise SystemExit(
                    "--concurrency: the server's slot count is unknown (no /props total_slots, "
                    "and not spawned here). A server with fewer slots than the level queues the "
                    "extra requests and would pass as batching it never did: start it with -np N "
                    "and pass --parallel N, or use --spawn-server --parallel N."
                )
            server = {
                "label": "MEASURE",
                "cache_check": runtime.cache_check(args.prompt),
                "parallel_slots": slots,
                "parallel_slots_source": slots_source,
            }

        # One warm-up generation with the measured shape (not recorded), then `iters` runs.
        runtime.generate(args.prompt, max_tokens=args.max_tokens, temperature=0.0)

        # The credential may have lapsed during the load and the warm-up: check again.
        if getattr(args, "power", "auto") == "sudo" and not sudo_ready():
            raise SystemExit(_SUDO_HINT)
        with PowerSampler(mode=getattr(args, "power", "auto")) as power:
            for _ in range(args.iters):
                res = runtime.generate(args.prompt, max_tokens=args.max_tokens, temperature=0.0)
                tpots.append(res.tpot_ms(warmup=args.warmup))
                ttfts.append(res.ttft_ms)
                tpss.append(res.tokens_per_sec(warmup=args.warmup))
                generated.append(res.generated_tokens)
                if first_raw is None:
                    first_raw = res.per_token_ms

        conc = None
        if args.concurrency:  # the ramp is where KV growth happens, so it is sampled too
            conc = find_max_users(
                request=lambda: runtime.generate(args.prompt, max_tokens=args.max_tokens),
                budget_ms=args.budget_ms,
                warmup=args.warmup,
                levels=getattr(args, "levels", None),
                stop_at_first_fail=not getattr(args, "full_ramp", False),
                parallel_slots=slots,
            )

    power_reading = power.reading()
    mem_reading = mem.reading()
    env.power_source = power_reading.source if power_reading.avg_watts is not None else None

    tpot = _agg(tpots)
    ttft = _agg(ttfts)
    tps = _agg(tpss)

    report = Report(env=env)
    common = dict(
        model=args.variant,
        repo_id=spec["repo_id"],
        quant=args.quant,
        quant_detail=args.quant_detail,
        runtime=runtime.name,
        context_len=args.context,
    )

    def timing_run(metric: str, agg: Aggregate, values: list[float], **extra) -> Run:
        return Run(
            **common, metric=metric, value=round(agg.value, 3), stdev=round(agg.stdev, 3),
            n_iters=agg.n, iterations=[round(v, 3) for v in values], **extra,
        )

    report.add_run(timing_run("tpot_ms", tpot, tpots, raw_timings=first_raw))
    report.add_run(timing_run("ttft_ms", ttft, ttfts))
    report.add_run(timing_run("tokens_per_sec", tps, tpss))
    if cold_start_s is not None:  # a measured 0.0 is kept; only "not measured" is omitted
        report.add_run(
            Run(**common, metric="cold_start_s", value=round(cold_start_s, 3), n_iters=1)
        )
    if mem_reading.rss_scope == "process-tree":  # a client-only or unreadable RSS is not a run
        report.add_run(
            Run(**common, metric="peak_rss_gb", value=mem_reading.peak_rss_gb, n_iters=1)
        )
    if conc is not None:
        report.add_run(Run(**common, metric="max_concurrent_users",
                           value=float(conc.max_users_within_budget), n_iters=1))
        report.derived["concurrency"] = conc.as_dict()

    report.observed = {"label": "MEASURE", "memory": mem_reading.as_dict()}
    report.observed["power"] = power_reading.as_dict()
    if server is not None:
        report.observed["server"] = server
    if conditions is not None:
        report.observed["conditions"] = conditions
    report.protocol = {
        "prompt_sha256": hashlib.sha256(args.prompt.encode()).hexdigest(),
        "max_tokens": args.max_tokens,
        "iters": args.iters,
        "warmup_generations": 1,
        "warmup_max_tokens": args.max_tokens,
        "tpot_drop_leading_tokens": args.warmup,
        "context_len": args.context,
        "generated_tokens": generated,
    }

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

    # Derived: the cost crossover, only from complete, sourced inputs (no defaults, issue #26).
    watts = power_reading.avg_watts if power_reading.avg_watts is not None else args.power_watts
    cost_requested = any(v is not None for v in _cost_kwargs(args, watts).values())
    if not (tps.value == tps.value and tps.value > 0):
        if cost_requested:
            print("no cost crossover in this file: no usable tokens/s", file=sys.stderr)
    elif cost_requested:
        kw = _cost_kwargs(args, watts)
        gaps = cost_input_gaps(**kw)
        problems = [] if gaps else cost_input_problems(**kw)
        if gaps:
            print("no cost crossover in this file; missing: " + ", ".join(gaps), file=sys.stderr)
        elif problems:  # the measured evidence is still written; only the crossover is left out
            print("no cost crossover in this file; " + "; ".join(problems), file=sys.stderr)
        else:
            power_source = (
                "measured (powermetrics)" if power_reading.avg_watts is not None
                else "assumed via --power-watts (not measured)"
            )
            try:
                crossover = crossover_from_inputs(
                    tokens_per_sec=tps.value, power_watts=watts, power_source=power_source,
                    **{k: v for k, v in kw.items() if k != "power_watts"},
                )
                block = crossover.as_dict()
            except (ValueError, OverflowError) as exc:  # absurd inputs: keep the measurements
                print(f"no cost crossover in this file; {exc}", file=sys.stderr)
            else:
                block["power_source"] = power_source
                report.derived["cost_crossover"] = block

    return report


def _cost_kwargs(args: argparse.Namespace, power_watts: float | None) -> dict:
    return {
        "power_watts": power_watts, "electricity_rate": args.electricity_rate,
        "machine_cost": args.machine_cost, "currency": args.currency,
        "electricity_rate_source": args.electricity_rate_source,
        "machine_cost_source": args.machine_cost_source, "units_per_usd": args.units_per_usd,
        "units_per_usd_source": args.units_per_usd_source,
    }


def _check_cost_inputs_before_the_run(args: argparse.Namespace) -> int | None:
    """Fail fast on cost flags that cannot work, and say early what is missing: an hour-long
    run should not be the way to find out. Silent for a run that gave no cost flag at all."""
    kw = _cost_kwargs(args, args.power_watts)
    if not any(v is not None for k, v in kw.items() if k != "power_watts"):
        return None  # no cost flag: a plain run, or only an assumed power; nothing to announce
    problems = cost_input_problems(**kw)
    if problems:
        print("error: " + "; ".join(problems), file=sys.stderr)
        return 2
    power_may_be_measured = getattr(args, "power", "auto") != "off"
    gaps = [
        g for g in cost_input_gaps(**kw)
        if not power_may_be_measured or not g.startswith("power")
    ]
    if gaps:
        print("note: the cost crossover will not be written unless these are given: "
              + ", ".join(gaps), file=sys.stderr)
    return None


_SUDO_HINT = (
    "--power sudo: `sudo -n` cannot run without a password. Run `sudo -v` in a terminal, then "
    "start the run again straight away (the credential lasts only a few minutes)."
)


def _resolve_slots(args: argparse.Namespace, runtime) -> tuple[int | None, str | None]:
    """The slot count the ramp may rely on, and where it came from.

    A server spawned here with --parallel N is told ``-np N``; otherwise the server's own
    ``/props`` is asked; otherwise the operator's ``--parallel`` is taken as declared. None
    when nothing says: the caller decides whether that is acceptable.
    """
    parallel = getattr(args, "parallel", None)
    if getattr(args, "spawn_server", False) and parallel:
        return parallel, "spawned"
    ask = getattr(runtime, "total_slots", None)
    slots = ask() if ask else None
    if slots:
        return slots, "server-props"
    if parallel:
        return parallel, "declared"
    return None, None


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _levels(text: str) -> list[int]:
    """``1,2,4,8``: strictly increasing positive integers (the ramp stops at the first failure)."""
    try:
        levels = [int(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a comma-separated list of integers"
        ) from None
    if levels != sorted(set(levels)) or levels[0] < 1:
        raise argparse.ArgumentTypeError("levels must be strictly increasing and at least 1")
    return levels


def _under_results(out: str) -> bool:
    """True when ``out`` resolves inside the repo's ``results/`` evidence directory."""
    # casefold: the reference Mac's APFS is case-insensitive, so Results/ is results/.
    results = str(Path(__file__).resolve().parent.parent / "results").casefold()
    target = str(Path(out).resolve()).casefold()
    return target == results or target.startswith(results + os.sep)


def _runtime_key(name: str) -> str:
    """The canonical runtime name used in file names (mlx, llamacpp or fake)."""
    low = name.lower()
    if low == "fake":
        return "fake"
    return "llamacpp" if low.startswith("llama") or low == "gguf" else "mlx"


_DEFAULT_DETAIL = {
    "mlx": {"full": "bf16", "eight_bit": "int8", "four_bit": "int4"},
    "llamacpp": {"full": "F16", "eight_bit": "Q8_0", "four_bit": "Q4_K_M"},
    "fake": {"full": "full", "eight_bit": "eight_bit", "four_bit": "four_bit"},
}


def default_detail(runtime: str, quant: str) -> str:
    """The format name for a rung (the ladder's), so --quant alone cannot mislabel a file."""
    return _DEFAULT_DETAIL[_runtime_key(runtime)][quant]


def default_out(args: argparse.Namespace) -> str:
    """<repo>/results/m6-32gb/<variant>-<runtime>-<detail>.json (design §9).

    Anchored at the repo, like the fake-run guard, so both agree wherever bench is run from.
    """
    name = f"{args.variant}-{_runtime_key(args.runtime)}-{args.quant_detail}.json"
    return str(Path(__file__).resolve().parent.parent / "results" / "m6-32gb" / name)


def build_parser() -> argparse.ArgumentParser:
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
    p.add_argument("--quant-detail", default=None,
                   help="Concrete format for the record and the file name (default: the rung's "
                   "format, e.g. four_bit on mlx is int4, on llamacpp Q4_K_M).")
    p.add_argument(
        "--prompt",
        default="Explain, in one paragraph, why batch-1 decode is memory-bandwidth bound.",
        help="The prompt to decode.",
    )
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument(
        "--iters", type=int, default=5,
        help="Measured generations per run (the headline is their median; stdev is reported).",
    )
    p.add_argument(
        "--warmup", type=int, default=1, help="Leading tokens dropped from the TPOT median."
    )
    p.add_argument("--context", type=int, default=4096)
    p.add_argument(
        "--memory-limit-gb",
        type=float,
        default=None,
        help="A what-if memory limit in decimal GB (default: the detected unified memory). "
        "It changes limit/headroom/over_limit in the report, never 'spilled': spill is an "
        "observed swap increase or pressure rise, not a comparison with a size.",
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
    p.add_argument(
        "--levels", type=_levels, default=None,
        help="Concurrency levels to ramp through, e.g. 1,2,4,8 (default 1,2,4,8,16,32,64).",
    )
    p.add_argument(
        "--parallel", type=_positive_int, default=None,
        help="llama-server slots (-np). With --spawn-server it is passed to the server (and -c is "
        "scaled so --context stays per slot); with an attached server it declares the slot count "
        "when /props does not report one. A ramp needs a known slot count.",
    )
    p.add_argument(
        "--full-ramp", action="store_true",
        help="Keep ramping after the first level that breaks the budget, so the whole curve is "
        "on file (the headline max still stops at the first failure).",
    )
    p.add_argument(
        "--power", choices=("auto", "sudo", "off"), default="auto",
        help="powermetrics: auto = only if already root, sudo = `sudo -n powermetrics` (run "
        "`sudo -v` first; Python and the results file stay non-root), off = none. The figure "
        "is on-die CPU+GPU+ANE power, not wall power.",
    )
    # cost
    add_cost_arguments(p)
    p.add_argument(
        "--power-watts",
        type=positive_float,
        default=None,
        help="Fallback power if powermetrics is unavailable. Marked 'assumed', not measured. "
        "The cost crossover also needs --electricity-rate, --machine-cost, --currency and a "
        "source for each (there are no defaults).",
    )
    # llama.cpp
    p.add_argument("--llama-server-url", default=os.environ.get("LLAMA_SERVER_URL"),
                   help="A running llama-server for the GGUF path.")
    p.add_argument(
        "--spawn-server",
        action="store_true",
        help="Spawn llama-server from --model (a .gguf file).",
    )
    p.add_argument(
        "--server-pid",
        type=int,
        default=None,
        help="pid of an already running llama-server, so its memory is sampled "
        "(otherwise an attached server's RSS is reported as 'client-only').",
    )
    # output
    p.add_argument(
        "--force", action="store_true",
        help="Overwrite --out if it already exists (a committed result is never replaced "
        "silently).",
    )
    p.add_argument(
        "--require-quiet", action="store_true",
        help="Refuse to start unless the machine is plugged in, Low Power Mode is off, memory "
        "pressure is normal and no other llama-server runs (unknown counts as not quiet).",
    )
    p.add_argument(
        "--out", default=None,
        help="Where to write results.json (default: results/m6-32gb/<variant>-<runtime>-"
        "<detail>.json).",
    )
    return p


def main(argv: list[str] | None = None, runner=sysctl) -> int:
    args = build_parser().parse_args(argv)
    if args.quant_detail is None:
        args.quant_detail = default_detail(args.runtime, args.quant)
    if args.out is None:
        args.out = default_out(args)
    if args.runtime.lower() == "fake" and _under_results(args.out):
        raise SystemExit(
            "--runtime fake produces synthetic timings; write them outside results/ "
            "(pass --out <tmp path>), never into the evidence directory."
        )

    if os.path.isdir(args.out):
        raise SystemExit(f"--out {args.out} is a directory; give a file path")
    if os.path.exists(args.out) and not args.force:
        raise SystemExit(
            f"refusing to overwrite {args.out} (pass --force to replace it, or --out elsewhere)"
        )

    early = _check_cost_inputs_before_the_run(args)
    if early is not None:
        return early

    report = run_bench(args, runner)
    try:
        report.write(args.out)  # raises if the envelope is incomplete
    except NonFiniteError as exc:  # a run with no measurement is neither shown nor written
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(report.human_table())
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
