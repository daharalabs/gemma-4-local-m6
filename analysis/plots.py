"""Charts from measured results.json files.

Four plots, all drawn only from what the harness measured (plus the [DERIVED] roofline
and the dated API prices):

1. ms/token by quant rung        (the ladder's latency, per build)
2. measured tokens/sec vs the roofline ceiling  (the efficiency gap)
3. the cost crossover: API vs local as output volume grows
4. the concurrency ramp: aggregate tokens/sec and p95 ms/token against the budget

Every plot draws from a plain-data series function (``tpot_series``, ``tps_ceiling_series``,
``cost_series``, ``concurrency_series``), so the data a chart shows can be tested and pinned
against golden files without comparing pixels. Each series row carries the file's stem, runtime,
whether the run spilled (True, False or None for unknown), whether it is synthetic, and the
server's slot count, so a chart never presents a spilled or multi-slot run as a clean headline.

Pass one or more results.json files. Nothing is invented; a file that lacks a field is
skipped for that plot rather than back-filled with a guess, and a file whose ``schema_version``
this reader does not know is skipped with a message.

    python -m analysis.plots 'results/m6-32gb/*.json' --out-dir analysis
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import matplotlib

from analysis.when_local_wins import KNOWN_SCHEMAS, _d, _num, ceiling_position

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _load(paths: list[str]) -> list[dict]:
    """Read the files; one that is unreadable or has an unknown schema is skipped with a message."""
    files: list[str] = []
    for p in paths:
        files.extend(sorted(glob.glob(p)))
    data = []
    for f in files:
        try:
            with open(f) as fh:
                d = json.load(fh)
        except (OSError, ValueError) as exc:
            print(f"skipped {f}: not readable JSON ({exc})", file=sys.stderr)
            continue
        version = d.get("schema_version") if isinstance(d, dict) else None
        if not (isinstance(version, str) and version in KNOWN_SCHEMAS):
            print(
                f"skipped {f}: schema_version {version!r} is not one this reader knows "
                f"{sorted(KNOWN_SCHEMAS)}",
                file=sys.stderr,
            )
            continue
        d["_path"] = f
        data.append(d)
    return data


def _is_fake(d: dict) -> bool:
    return _d(d.get("env")).get("runtime") == "fake"


def _is_synthetic(d: dict) -> bool:
    """A fake-runtime file or a hand-written TEST INPUT fixture: never evidence."""
    return _is_fake(d) or "TEST INPUT" in str(_d(d.get("env")).get("chip", ""))


def _run(d: dict, name: str) -> dict | None:
    runs = d.get("runs")
    for run in runs if isinstance(runs, list) else []:
        if isinstance(run, dict) and run.get("metric") == name:
            return run
    return None


def _spilled(d: dict):
    value = _d(_d(d.get("observed")).get("memory")).get("spilled")
    return value if isinstance(value, bool) else None


def _slots(d: dict):
    ramp = _d(_d(d.get("derived")).get("concurrency"))
    server = _d(_d(d.get("observed")).get("server"))
    slots = _num(ramp.get("parallel_slots")) or _num(server.get("parallel_slots"))
    return int(slots) if slots else None


def _common(d: dict) -> dict:
    """The fields every series row carries. The file tag is the stem of the path it was loaded
    from (a file not read through ``_load`` has none, so a tag never depends on a directory)."""
    return {
        "file": Path(str(d.get("_path", ""))).stem,
        "runtime": _d(d.get("env")).get("runtime"),
        "spilled": _spilled(d),
        "synthetic": _is_synthetic(d),
        "parallel_slots": _slots(d),
    }


def _rung(run: dict | None) -> str:
    run = run or {}
    return f"{run.get('model', '?')} {run.get('quant_detail', '?')}"


def tpot_series(data: list[dict]) -> list[dict]:
    rows = []
    for d in data:
        run = _run(d, "tpot_ms")
        value = _num((run or {}).get("value"))
        if value is None:
            continue
        row = _common(d)
        rows.append({
            **row,
            "label": f"{_rung(run)} / {row['runtime']} / {row['file']}",
            "tpot_ms": value,
            "stdev": _num(run.get("stdev")),
        })
    return rows


def tps_ceiling_series(data: list[dict]) -> list[dict]:
    rows = []
    for d in data:
        run = _run(d, "tokens_per_sec")
        measured = _num((run or {}).get("value"))
        ceiling = _num(_d(_d(d.get("derived")).get("roofline")).get("tokens_per_sec_ceiling"))
        if measured is None or not ceiling:
            continue  # no ceiling to draw: skip this file rather than plot a None
        stdev = _num(run.get("stdev"))
        row = _common(d)
        rows.append({
            **row,
            "label": f"{_rung(run)} / {row['runtime']} / {row['file']}",
            "measured": measured,
            "stdev": stdev,
            "ceiling": ceiling,
            "position": ceiling_position(measured, stdev, ceiling),
        })
    return rows


def concurrency_series(data: list[dict]) -> list[dict]:
    rows = []
    for d in data:
        ramp = _d(_d(d.get("derived")).get("concurrency"))
        levels = []
        for level in ramp.get("levels") if isinstance(ramp.get("levels"), list) else []:
            level = _d(level)
            users = _num(level.get("concurrency"))
            if users is None:
                continue
            levels.append({
                "users": int(users),
                "p95_tpot_ms": _num(level.get("p95_tpot_ms")),
                "aggregate_tokens_per_sec": _num(level.get("aggregate_tokens_per_sec")),
                "within_budget": level.get("within_budget"),
                "completed": _num(level.get("completed")),
                "errors": _num(level.get("errors")) or 0,
                "short": _num(level.get("short")) or 0,
            })
        if not levels:
            continue
        row = _common(d)
        rows.append({
            **row,
            "label": f"{row['runtime']} / {row['file']}",
            "budget_ms": _num(ramp.get("budget_ms_per_token")),
            "limited_by": ramp.get("limited_by"),
            "levels": levels,
        })
    return rows


def cost_series(data: list[dict]) -> dict | None:
    """The first file with a usable crossover; one missing a needed field is named and skipped."""
    for d in data:
        cost = _d(_d(d.get("derived")).get("cost_crossover"))
        if not cost:
            continue
        machine = _num(_d(cost.get("inputs")).get("machine_cost_usd"))
        local = _num(cost.get("local_usd_per_1m_output_tokens"))
        if machine is None or local is None:
            missing = "inputs.machine_cost_usd" if machine is None else "local_usd_per_1m"
            print(
                f"skipped the cost crossover in {_common(d)['file'] or '?'}: {missing} missing",
                file=sys.stderr,
            )
            continue
        rows = []
        for row in cost.get("vs_api") if isinstance(cost.get("vs_api"), list) else []:
            row = _d(row)
            price = _num(row.get("api_output_usd_per_1m"))
            if row.get("api_name") is None or price is None:
                continue
            rows.append({
                "api_name": row["api_name"],
                "api_output_usd_per_1m": price,
                "breakeven_output_tokens": _num(row.get("breakeven_output_tokens")),
            })
        return {
            **_common(d),
            "power_source": cost.get("power_source", "unknown"),
            "machine_cost_usd": machine,
            "local_usd_per_1m": local,
            "vs_api": rows,
        }
    return None


def _marks(row: dict) -> str:
    marks = []
    if row.get("spilled") is True:
        marks.append("spilled")
    elif row.get("spilled") is None:
        marks.append("spill unknown")
    if row.get("parallel_slots"):
        marks.append(f"{row['parallel_slots']} slots")
    if row.get("synthetic"):
        marks.append("synthetic")
    return f"\n({', '.join(marks)})" if marks else ""


def _bar_label(row: dict) -> str:
    rung, runtime, file = (row["label"].split(" / ") + ["", ""])[:3]
    return f"{rung}\n{runtime}, {file}{_marks(row)}"


def _hatch(bars, rows: list[dict]) -> None:
    for bar, row in zip(bars, rows, strict=True):
        if row.get("spilled") is True:
            bar.set_hatch("//")
        elif row.get("spilled") is None:
            bar.set_hatch("..")


def _caution(rows: list[dict]) -> str:
    if any(r.get("spilled") is not False for r in rows):
        return "\nhatched = the run spilled or its spill is unknown: not a headline"
    return ""


def plot_tpot_by_quant(data: list[dict], out_path: str) -> str | None:
    rows = tpot_series(data)
    if not rows:
        return None
    synthetic = any(r["synthetic"] for r in rows)
    fig, ax = plt.subplots(figsize=(max(7, 2.2 * len(rows)), 4.6))
    bars = ax.bar(
        [_bar_label(r) for r in rows], [r["tpot_ms"] for r in rows],
        yerr=[r["stdev"] or 0.0 for r in rows], capsize=4, color="#4C72B0",
    )
    _hatch(bars, rows)
    ax.set_ylabel(
        "ms / output token (lower is better)" if synthetic
        else "ms / output token (measured, lower is better)"
    )
    ax.set_title(
        "Time per output token by quant rung"
        + (" - SYNTHETIC (fake runtime)" if synthetic else "")
        + _caution(rows),
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_tps_vs_ceiling(data: list[dict], out_path: str) -> str | None:
    rows = tps_ceiling_series(data)
    if not rows:
        return None
    x = list(range(len(rows)))
    synthetic = any(r["synthetic"] for r in rows)
    fig, ax = plt.subplots(figsize=(max(7, 2.2 * len(rows)), 4.6))
    ax.bar([i - 0.2 for i in x], [r["ceiling"] for r in rows], width=0.4,
           label="roofline ceiling (derived)", color="#C0C0C0")
    bars = ax.bar([i + 0.2 for i in x], [r["measured"] for r in rows], width=0.4,
                  yerr=[r["stdev"] or 0.0 for r in rows], capsize=3, label="measured",
                  color="#55A868")
    _hatch(bars, rows)
    for i, row in zip(x, rows, strict=True):
        if row["position"] in ("above", "within"):
            ax.annotate("at/above the ceiling:\nits inputs do not describe the run"
                        if row["position"] == "above" else "at the ceiling\nwithin its stdev",
                        (i + 0.2, row["measured"]), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([_bar_label(r) for r in rows], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("tokens / sec")
    ax.set_title(
        "Throughput against the bandwidth roofline"
        + (" - SYNTHETIC (fake runtime)" if synthetic else " (measured vs derived)")
        + _caution(rows),
        fontsize=10,
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_cost_crossover(data: list[dict], out_path: str) -> str | None:
    cost = cost_series(data)
    if cost is None:
        return None
    machine = cost["machine_cost_usd"]
    local_per_token = cost["local_usd_per_1m"] / 1_000_000
    max_n = max((r["breakeven_output_tokens"] * 2 for r in cost["vs_api"]
                 if r["breakeven_output_tokens"]), default=0) or 100_000_000
    xs = [max_n * i / 100 for i in range(101)]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([x / 1e6 for x in xs], [machine + n * local_per_token for n in xs],
            label="local (machine + electricity)", color="#55A868", lw=2)
    for row in cost["vs_api"]:
        api_per_token = row["api_output_usd_per_1m"] / 1_000_000
        ax.plot([x / 1e6 for x in xs], [n * api_per_token for n in xs], lw=1.2,
                label=row["api_name"])
        if row["breakeven_output_tokens"]:
            ax.axvline(row["breakeven_output_tokens"] / 1e6, color="#999999", ls=":", lw=0.8)
    ax.set_xlabel("output tokens (millions)")
    ax.set_ylabel("total cost ($)")
    note = f"power: {cost['power_source']}; source file: {cost['file'] or '?'}"
    if cost["synthetic"]:
        note = "SYNTHETIC (fake runtime or test input); " + note
    ax.set_title(f"Cost crossover: local vs API (dotted = break-even)\n{note}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_concurrency(data: list[dict], out_path: str) -> str | None:
    rows = concurrency_series(data)
    if not rows:
        return None
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True)
    budget = None
    for row in rows:
        users = [lv["users"] for lv in row["levels"]]
        name = row["label"] + _marks(row).replace("\n", " ")
        top.plot(users, [lv["aggregate_tokens_per_sec"] for lv in row["levels"]], marker="o",
                 label=name)
        points = [(lv["users"], lv["p95_tpot_ms"]) for lv in row["levels"]
                  if lv["p95_tpot_ms"] is not None]
        if points:
            bottom.plot(*zip(*points, strict=True), marker="o", label=name)
        for lv in row["levels"]:
            if lv["errors"] or lv["short"] or lv["p95_tpot_ms"] is None:
                top.annotate("failed or short", (lv["users"], lv["aggregate_tokens_per_sec"] or 0),
                             fontsize=7, color="#C44E52")
        budget = budget or row["budget_ms"]
    if budget:
        bottom.axhline(budget, color="#C44E52", ls="--", lw=1, label=f"budget {budget:g} ms")
    top.set_ylabel("aggregate tokens / sec")
    bottom.set_ylabel("p95 ms / token (pooled gaps)")
    bottom.set_xlabel("concurrent users")
    lower_bound = any(r["limited_by"] in ("levels", "slots") for r in rows)
    synthetic = any(r["synthetic"] for r in rows)
    title = "Concurrency ramp" + (" - SYNTHETIC" if synthetic else "")
    if lower_bound:
        title += "\nthe budget never broke: the user count is at least the largest level"
    top.set_title(title + _caution(rows), fontsize=10)
    top.legend(fontsize=7)
    bottom.legend(fontsize=7)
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

    matched = [f for pattern in args.results for f in glob.glob(pattern)]
    if not matched:
        print("no results files matched; run the harness first (make bench).")
        return 1
    data = _load(args.results)
    if not data:
        print("no results files with a known schema_version; nothing to plot.")
        return 1
    os.makedirs(args.out_dir, exist_ok=True)

    made = []
    for fn, name in (
        (plot_tpot_by_quant, "tpot_by_quant.png"),
        (plot_tps_vs_ceiling, "tps_vs_ceiling.png"),
        (plot_cost_crossover, "cost_crossover.png"),
        (plot_concurrency, "concurrency.png"),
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
