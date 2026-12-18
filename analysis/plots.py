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
import textwrap
from pathlib import Path

import matplotlib

from analysis.when_local_wins import (
    KNOWN_SCHEMAS,
    _d,
    _num,
    ceiling_position,
    reaches_ceiling,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _load(paths: list[str]) -> list[dict]:
    """Read the files; one that is unreadable or has an unknown schema is skipped with a message."""
    files: list[str] = []
    for p in paths:
        files.extend(sorted(glob.glob(p)))
    data = []
    seen: set[str] = set()
    tags: dict[str, int] = {}
    for f in files:
        resolved = str(Path(f).resolve())
        if resolved in seen:  # the same file reached by two patterns is one file, not two rungs
            continue
        seen.add(resolved)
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
        stem = Path(f).stem
        tags[stem] = tags.get(stem, 0) + 1  # two different files with one stem stay distinct
        d["_tag"] = stem if tags[stem] == 1 else f"{stem}#{tags[stem]}"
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
    slots = _pos(ramp.get("parallel_slots")) or _pos(server.get("parallel_slots"))
    return int(slots) if slots else None


def _common(d: dict) -> dict:
    """The fields every series row carries. The file tag is the stem of the path it was loaded
    from (a file not read through ``_load`` has none, so a tag never depends on a directory)."""
    return {
        "file": d.get("_tag") or Path(str(d.get("_path", ""))).stem,
        "runtime": _d(d.get("env")).get("runtime"),
        "spilled": _spilled(d),
        "synthetic": _is_synthetic(d),
        "parallel_slots": _slots(d),
    }


def _esc(text) -> str:
    """Matplotlib treats $...$ as math text; a file stem or model name must print as written."""
    return str(text).replace("$", r"\$")


def _pos(value):
    """A finite number above zero, else None (a negative or zero value in a file is not drawn)."""
    number = _num(value)
    return number if number is not None and number > 0 else None


def _nonneg(value):
    number = _num(value)
    return number if number is not None and number >= 0 else None


def _rung(run: dict | None) -> str:
    run = run or {}
    return f"{run.get('model', '?')} {run.get('quant_detail', '?')}"


def tpot_series(data: list[dict]) -> list[dict]:
    rows = []
    for d in data:
        run = _run(d, "tpot_ms")
        value = _pos((run or {}).get("value"))
        if value is None:
            continue
        row = _common(d)
        rows.append({
            **row,
            "rung": _rung(run),
            "label": f"{_rung(run)} / {row['runtime']} / {row['file']}",
            "tpot_ms": value,
            "stdev": _nonneg(run.get("stdev")),
        })
    return rows


def tps_ceiling_series(data: list[dict]) -> list[dict]:
    rows = []
    for d in data:
        run = _run(d, "tokens_per_sec")
        measured = _pos((run or {}).get("value"))
        ceiling = _pos(_d(_d(d.get("derived")).get("roofline")).get("tokens_per_sec_ceiling"))
        if measured is None or not ceiling:
            continue  # no ceiling to draw: skip this file rather than plot a None
        stdev = _nonneg(run.get("stdev"))
        row = _common(d)
        rows.append({
            **row,
            "rung": _rung(run),
            "label": f"{_rung(run)} / {row['runtime']} / {row['file']}",
            "measured": measured,
            "stdev": stdev,
            "ceiling": ceiling,
            "position": ceiling_position(measured, stdev, ceiling),
            "reaches_ceiling": reaches_ceiling(measured, stdev, ceiling),
        })
    return rows


def concurrency_series(data: list[dict]) -> list[dict]:
    rows = []
    for d in data:
        ramp = _d(_d(d.get("derived")).get("concurrency"))
        levels = []
        for level in ramp.get("levels") if isinstance(ramp.get("levels"), list) else []:
            level = _d(level)
            users = _pos(level.get("concurrency"))
            if users is None or users != int(users):
                continue
            levels.append({
                "users": int(users),
                "p95_tpot_ms": _nonneg(level.get("p95_tpot_ms")),
                "aggregate_tokens_per_sec": _nonneg(level.get("aggregate_tokens_per_sec")),
                "within_budget": level.get("within_budget"),
                "completed": _num(level.get("completed")),
                "errors": _nonneg(level.get("errors")) or 0,
                "short": _nonneg(level.get("short")) or 0,
            })
        # one level per user count (the first one in the file), in ascending order
        levels = sorted({lv["users"]: lv for lv in reversed(levels)}.values(),
                        key=lambda lv: lv["users"])
        if not levels:
            continue
        row = _common(d)
        rows.append({
            **row,
            "label": f"{row['runtime']} / {row['file']}",
            "budget_ms": _pos(ramp.get("budget_ms_per_token")),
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
        machine = _nonneg(_d(cost.get("inputs")).get("machine_cost_usd"))
        local = _nonneg(cost.get("local_usd_per_1m_output_tokens"))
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
            price = _nonneg(row.get("api_output_usd_per_1m"))
            if row.get("api_name") is None or price is None:
                continue
            rows.append({
                "api_name": row["api_name"],
                "api_output_usd_per_1m": price,
                "read_date": row.get("read_date"),
                "api_note": row.get("api_note") or None,
                "breakeven_output_tokens": _pos(row.get("breakeven_output_tokens")),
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
    if (row.get("parallel_slots") or 0) > 1:  # a multi-slot server: not a single-stream headline
        marks.append(f"{row['parallel_slots']} slots")
    if row.get("synthetic"):
        marks.append("synthetic")
    return f"\n({', '.join(marks)})" if marks else ""


def _bar_label(row: dict) -> str:
    return _esc(f"{row['rung']}\n{row['runtime']}, {row['file']}{_marks(row)}")


def _hatch(bars, rows: list[dict]) -> None:
    for bar, row in zip(bars, rows, strict=True):
        if row.get("spilled") is True:
            bar.set_hatch("//")
        elif row.get("spilled") is None:
            bar.set_hatch("..")


def _caution(rows: list[dict], hatched: bool = True) -> str:
    if any(r.get("spilled") is not False for r in rows):
        what = "hatched = the run" if hatched else "a run"
        return f"\n{what} spilled or its spill is unknown: not a headline"
    return ""


def _width(rows: list[dict]) -> float:
    return max(7.0, 3.0 * len(rows))


def plot_tpot_by_quant(data: list[dict], out_path: str) -> str | None:
    rows = tpot_series(data)
    if not rows:
        return None
    synthetic = any(r["synthetic"] for r in rows)
    fig, ax = plt.subplots(figsize=(_width(rows), 5.2))
    bars = ax.bar(
        range(len(rows)), [r["tpot_ms"] for r in rows],
        yerr=[r["stdev"] or 0.0 for r in rows], capsize=4, color="#4C72B0",
    )
    _hatch(bars, rows)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([_bar_label(r) for r in rows], rotation=20, ha="right", fontsize=8)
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
    fig, ax = plt.subplots(figsize=(_width(rows), 5.6))
    ax.bar([i - 0.2 for i in x], [r["ceiling"] for r in rows], width=0.4,
           label="roofline ceiling (derived)", color="#C0C0C0")
    bars = ax.bar([i + 0.2 for i in x], [r["measured"] for r in rows], width=0.4,
                  yerr=[r["stdev"] or 0.0 for r in rows], capsize=3, label="measured",
                  color="#55A868")
    _hatch(bars, rows)
    ax.margins(y=0.3)  # room for the legend and the annotations under the title
    for i, row in zip(x, rows, strict=True):
        if row["reaches_ceiling"]:
            ax.annotate(
                "above the ceiling:\nits inputs do not describe the run"
                if row["position"] == "above" else "at the ceiling\nwithin its stdev",
                (i + 0.2, row["measured"]), xytext=(0, 14), textcoords="offset points",
                ha="center", va="bottom", fontsize=7,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([_bar_label(r) for r in rows], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("tokens / sec")
    ax.set_title(
        "Throughput against the bandwidth roofline"
        + (" - SYNTHETIC (fake runtime)" if synthetic else " (measured vs derived)")
        + _caution(rows),
        fontsize=10,
    )
    ax.legend(loc="upper left", fontsize=8)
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

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot([x / 1e6 for x in xs], [machine + n * local_per_token for n in xs],
            label="local (machine + electricity)", color="black", lw=2.5)
    for row in cost["vs_api"]:
        api_per_token = row["api_output_usd_per_1m"] / 1_000_000
        ax.plot([x / 1e6 for x in xs], [n * api_per_token for n in xs], lw=1.2,
                label=_esc(row["api_name"]))
        if row["breakeven_output_tokens"]:
            ax.axvline(row["breakeven_output_tokens"] / 1e6, color="#999999", ls=":", lw=0.8)
    ax.set_xlabel("output tokens (millions)")
    ax.set_ylabel("total cost ($)")
    note = f"power: {cost['power_source']}; source file: {cost['file'] or '?'}"
    if cost["synthetic"]:
        note = "SYNTHETIC (fake runtime or test input); " + note
    dates = sorted({r["read_date"] for r in cost["vs_api"] if r["read_date"]})
    notes = [f"{r['api_name']}: {r['api_note']}" for r in cost["vs_api"] if r["api_note"]]
    head = "\n".join(textwrap.fill(line, width=80) for line in (
        "Cost crossover: local vs API (dotted = break-even)", note,
        "power is on-die CPU+GPU+ANE, not wall power: the electricity cost is understated",
    ))
    ax.set_title(_esc(head + _caution([cost], hatched=False)), fontsize=9)
    foot = ("API prices read " + (", ".join(dates) if dates else "on an unrecorded date")
            + "; machine price and electricity rate are user-supplied; the crossover is DERIVED.")
    foot = "\n".join([foot, *notes])
    fig.text(0.01, 0.005, _esc(textwrap.fill(foot, width=110)), fontsize=6.5, va="bottom")
    fig.subplots_adjust(bottom=0.22)
    ax.legend(fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_concurrency(data: list[dict], out_path: str) -> str | None:
    rows = concurrency_series(data)
    if not rows:
        return None
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.5, 7), sharex=True)
    budgets: set[float] = set()
    for row in rows:
        users = [lv["users"] for lv in row["levels"]]
        name = _esc(row["label"] + _marks(row).replace("\n", " "))
        top.plot(users, [lv["aggregate_tokens_per_sec"] for lv in row["levels"]], marker="o",
                 label=name)
        points = [(lv["users"], lv["p95_tpot_ms"]) for lv in row["levels"]
                  if lv["p95_tpot_ms"] is not None]
        if points:
            bottom.plot(*zip(*points, strict=True), marker="o", label=name)
        for lv in row["levels"]:
            if lv["errors"] or lv["short"] or lv["p95_tpot_ms"] is None:
                for axis in (top, bottom):  # the level is on the axis even with no data point
                    axis.axvline(lv["users"], color="#C44E52", alpha=0.35, lw=6)
                top.annotate(  # in axes coordinates: visible even with no data point
                    "failed or short", (lv["users"], 0.95), xycoords=("data", "axes fraction"),
                    xytext=(-6, 0), textcoords="offset points", ha="right", va="top",
                    fontsize=7, color="#C44E52",
                )
        if row["budget_ms"]:
            budgets.add(row["budget_ms"])
    for budget in sorted(budgets):
        bottom.axhline(budget, color="#C44E52", ls="--", lw=1, label=f"budget {budget:g} ms")
    all_users = sorted({lv["users"] for r in rows for lv in r["levels"]})
    bottom.set_xticks(all_users)
    top.set_ylabel("aggregate tokens / sec")
    bottom.set_ylabel("p95 ms / token (pooled gaps)")
    bottom.set_xlabel("concurrent users")
    bounded = [r["file"] for r in rows if r["limited_by"] in ("levels", "slots")]
    title = "Concurrency ramp" + (" - SYNTHETIC" if any(r["synthetic"] for r in rows) else "")
    if bounded:
        title += "\n" + textwrap.fill(
            f"the budget never broke for {', '.join(bounded)}: the user count is at least "
            "the largest level run", width=60)
    top.set_title(title + _caution(rows, hatched=False), fontsize=10)
    for axis in (top, bottom):
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=7)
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
