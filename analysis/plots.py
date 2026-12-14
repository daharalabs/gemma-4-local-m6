"""Charts from measured results.json files.

Three plots, all drawn only from what the harness measured (plus the [DERIVED] roofline
and the dated API prices):

1. ms/token by quant rung        (the ladder's latency, per build)
2. measured tokens/sec vs the roofline ceiling  (the efficiency gap)
3. the cost crossover: API vs local as output volume grows

Pass one or more results.json files. Nothing is invented; a file that lacks a field is
skipped for that plot rather than back-filled with a guess.

    python -m analysis.plots 'results/m6-32gb/*.json' --out-dir analysis
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _load(paths: list[str]) -> list[dict]:
    files: list[str] = []
    for p in paths:
        files.extend(sorted(glob.glob(p)))
    data = []
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
            d["_path"] = f
            data.append(d)
    return data


def _series_label(d: dict, run: dict) -> str:
    """The chart label for a file's series; a fake-runtime file is marked synthetic."""
    label = f"{run.get('model', '?')} {run.get('quant_detail', '?')}"
    return f"{label} (synthetic)" if d.get("env", {}).get("runtime") == "fake" else label


def _is_fake(d: dict) -> bool:
    return d.get("env", {}).get("runtime") == "fake"


def _tpot_label(d: dict, run: dict) -> str:
    """model, quant_detail and (for a fake file) a third line marking it synthetic."""
    label = f"{run.get('model', '?')}\n{run.get('quant_detail', '?')}"
    return f"{label}\n(synthetic)" if _is_fake(d) else label


def _metric(d: dict, name: str) -> float | None:
    for run in d.get("runs", []):
        if run["metric"] == name:
            return run["value"]
    return None


def plot_tpot_by_quant(data: list[dict], out_path: str) -> str | None:
    labels, values, errs = [], [], []
    for d in data:
        tpot = _metric(d, "tpot_ms")
        if tpot is None:
            continue
        run = next((r for r in d["runs"] if r["metric"] == "tpot_ms"), {})
        labels.append(_tpot_label(d, run))
        values.append(tpot)
        errs.append(run.get("stdev") or 0.0)
    if not values:
        return None
    synthetic = any(_is_fake(d) for d in data)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, values, yerr=errs, capsize=4, color="#4C72B0")
    ax.set_ylabel(
        "ms / output token (lower is better)" if synthetic
        else "ms / output token (measured, lower is better)"
    )
    ax.set_title(
        "Time per output token by quant rung" + (" - SYNTHETIC (fake runtime)" if synthetic else "")
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_tps_vs_ceiling(data: list[dict], out_path: str) -> str | None:
    labels, measured, ceiling = [], [], []
    for d in data:
        tps = _metric(d, "tokens_per_sec")
        rl = d.get("derived", {}).get("roofline", {})
        if tps is None or not rl or not rl.get("tokens_per_sec_ceiling"):
            continue  # no ceiling to draw: skip this file rather than plot a None
        run = next((r for r in d["runs"] if r["metric"] == "tokens_per_sec"), {})
        labels.append(_series_label(d, run))
        measured.append(tps)
        ceiling.append(rl["tokens_per_sec_ceiling"])
    if not measured:
        return None
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(
        [i - 0.2 for i in x],
        ceiling,
        width=0.4,
        label="roofline ceiling (derived)",
        color="#C0C0C0",
    )
    ax.bar([i + 0.2 for i in x], measured, width=0.4, label="measured", color="#55A868")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("tokens / sec")
    synthetic = any(_is_fake(d) for d in data)
    ax.set_title(
        "Throughput against the bandwidth roofline"
        + (" - SYNTHETIC (fake runtime)" if synthetic else " (measured vs derived)")
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_cost_crossover(data: list[dict], out_path: str) -> str | None:
    # Use the first file that carries a cost crossover.
    d = next((x for x in data if x.get("derived", {}).get("cost_crossover")), None)
    if d is None:
        return None
    cost = d["derived"]["cost_crossover"]
    inputs = cost["inputs"]
    machine = inputs["machine_cost_usd"]
    local_per_token = cost["local_usd_per_1m_output_tokens"] / 1_000_000

    fig, ax = plt.subplots(figsize=(7, 4.5))
    max_n = 0
    for row in cost["vs_api"]:
        be = row.get("breakeven_output_tokens")
        if be:
            max_n = max(max_n, be * 2)
    if max_n == 0:
        max_n = 100_000_000
    xs = [max_n * i / 100 for i in range(101)]

    local_ys = [machine + n * local_per_token for n in xs]
    ax.plot(
        [x / 1e6 for x in xs],
        local_ys,
        label="local (machine + electricity)",
        color="#55A868",
        lw=2,
    )

    for row in cost["vs_api"]:
        api_per_token = row["api_output_usd_per_1m"] / 1_000_000
        api_ys = [n * api_per_token for n in xs]
        ax.plot([x / 1e6 for x in xs], api_ys, lw=1.2, label=f"{row['api_name']}")
        be = row.get("breakeven_output_tokens")
        if be:
            ax.axvline(be / 1e6, color="#999999", ls=":", lw=0.8)

    ax.set_xlabel("output tokens (millions)")
    ax.set_ylabel("total cost ($)")
    note = f"power: {cost.get('power_source', 'unknown')}"
    if _is_fake(d):
        note = "SYNTHETIC (fake runtime); " + note
    ax.set_title(f"Cost crossover: local vs API (dotted = break-even)\n{note}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("results", nargs="+", help="One or more results.json paths or globs.")
    p.add_argument("--out-dir", default="analysis")
    args = p.parse_args(argv)

    data = _load(args.results)
    if not data:
        print("no results files matched; run the harness first (make bench).")
        return 1
    os.makedirs(args.out_dir, exist_ok=True)

    made = []
    for fn, name in (
        (plot_tpot_by_quant, "tpot_by_quant.png"),
        (plot_tps_vs_ceiling, "tps_vs_ceiling.png"),
        (plot_cost_crossover, "cost_crossover.png"),
    ):
        out = fn(data, os.path.join(args.out_dir, name))
        if out:
            made.append(out)
            print(f"wrote {out}")
        else:
            print(f"skipped {name} (the measured field it needs is not in these files)")
    return 0 if made else 1


if __name__ == "__main__":
    raise SystemExit(main())
