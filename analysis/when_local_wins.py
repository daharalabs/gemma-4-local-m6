"""Read results.json and state the three-way verdict: latency, privacy, cost.

FACTS §10 reads "when does local win" three ways, and this module says each one plainly
from the measured file rather than from a slogan:

- **latency** — a Mac wins on TTFT and on short single-stream requests because there is
  no network round trip; an API wins on sustained high-concurrency throughput.
- **privacy** — local keeps the data on the device. We state this as an advantage; we do
  not put a dollar figure on it.
- **cost** — the crossover from FACTS §7: local wins above the break-even output volume,
  the API wins below it.

Everything printed here traces back to a measured field in results.json or to a dated,
cited API price. No verdict is asserted without the number under it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

# results/SCHEMA.md. Committed files are never edited, so every version the code has written
# stays readable; 1.0 and 1.1 files lack the observed/protocol blocks and are refused.
KNOWN_SCHEMAS = {"1.2", "1.3", "1.4", "1.5"}


def _runs_by_metric(data: dict) -> dict[str, dict]:
    out = {}
    runs = data.get("runs")
    for run in runs if isinstance(runs, list) else []:
        metric = run.get("metric") if isinstance(run, dict) else None
        if isinstance(metric, str):
            out[metric] = run
    return out


def _fmt(value, spec: str = ".1f", unit: str = "") -> str:
    return "n/a" if value is None else f"{value:{spec}}{unit}"


def _d(value) -> dict:
    """A dict, or an empty one: a null or wrong-typed block in a hand-edited file."""
    return value if isinstance(value, dict) else {}


def _num(value):
    """A finite number (bools and strings are not numbers here), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def ceiling_position(measured, stdev, ceiling) -> str | None:
    """Where a measured rate sits against its DERIVED ceiling (FACTS §0 rule 2).

    ``above``: faster than a "no faster than X" bound by more than one stdev, so the bound's inputs
    do not describe the run. ``within``: within one stdev of it on either side (at the ceiling
    within noise). ``below``: clearly below. ``None``: no usable ceiling or rate, or noise as large
    as the rate.
    """
    measured, ceiling, spread = _num(measured), _num(ceiling), _num(stdev) or 0.0
    if not ceiling or ceiling <= 0 or measured is None:
        return None
    if spread >= measured:  # the noise is as large as the rate: nothing to compare
        return None
    if measured - spread > ceiling:
        return "above"
    return "within" if measured + spread >= ceiling else "below"


def reaches_ceiling(measured, stdev, ceiling) -> bool:
    """Is a measured rate at, above, or within one stdev below its derived ceiling?

    The plots use this same predicate.
    """
    return ceiling_position(measured, stdev, ceiling) in ("above", "within")


def _tps_and_ceiling(data: dict):
    runs = _runs_by_metric(data)
    tps = runs.get("tokens_per_sec", {})
    ceiling = _d(_d(data.get("derived")).get("roofline")).get("tokens_per_sec_ceiling")
    return tps.get("value"), tps.get("stdev"), ceiling


def _conditions_line(data: dict) -> str:
    cond = _d(_d(data.get("observed")).get("conditions"))

    def get(key, unit=""):
        value = cond.get(key)
        return "not recorded" if value is None else f"{value}{unit}"

    return (
        f"Conditions at the start: pressure level {get('pressure_level')}, swap in use "
        f"{get('swap_used_gb', ' GB')}, load average {get('load_average_1m')}; other jobs "
        "(VMs, evaluations) are not detected."
    )


def caveats(data: dict) -> list[str]:
    """What limits the evidence in this file, one line each; empty when nothing recorded does.

    An empty list means only that no recorded condition tripped: an unreadable or wrong-typed
    reading counts as a caveat (it fails closed), and jobs other than llama-server are never
    detected. Swap and load are printed, not judged: no threshold is sourced.
    """
    out: list[str] = []
    obs = _d(data.get("observed"))
    mem = _d(obs.get("memory"))
    if not mem:
        out.append("There is no memory reading in this file: whether the run spilled is unknown.")
    else:
        spilled = mem.get("spilled")
        if spilled is True:
            out.append(
                "The run spilled (swap grew or memory pressure rose, see Memory): its speed "
                "figures are not a headline."
            )
        elif spilled is not False:
            out.append("Whether the run spilled is unknown: the spill signal was not recorded.")
        start, peak = _num(mem.get("pressure_start")), _num(mem.get("pressure_peak"))
        if start is None or peak is None:
            out.append("Memory pressure was not readable during the run.")
        else:
            if start > 1:
                out.append(f"Memory pressure started above normal (level {start:.0f}).")
            if peak > start and peak > 1 and spilled is not True:
                out.append(f"Memory pressure reached level {peak:.0f} during the run.")
        if mem.get("rss_scope") == "client-only":
            out.append("The RSS is the benchmark client's, not the model's footprint.")
        if mem.get("sampler_error"):
            out.append(f"Memory sampling stopped early ({mem['sampler_error']}): partial readings.")
    cond = _d(obs.get("conditions"))
    if not cond:
        out.append("No start conditions were recorded (AC power, Low Power Mode, other servers).")
    else:
        if cond.get("ac_power") is not True:
            out.append("The machine was not confirmed to be on AC power.")
        if cond.get("low_power_mode") is not False:
            out.append("Low Power Mode was on or not readable.")
        others = _num(cond.get("other_llama_servers"))
        if others is None or others != 0:
            out.append("Another llama-server may have been running (count not zero or unreadable).")
        level = _num(cond.get("pressure_level"))
        covered = _num(mem.get("pressure_start")) == level and level is not None
        if (level is None or level != 1) and not covered:
            out.append("Memory pressure at the start was not normal, or was not readable.")
    server = _d(obs.get("server"))
    llama = str(_d(data.get("env")).get("runtime", "")).startswith("llama")
    if (server or llama) and _d(server.get("cache_check")).get("bypassed") is not True:
        out.append(
            "The server's prompt cache was not shown to be bypassed, so TTFT and throughput "
            "are not clean prefill figures."
        )
    ramp = _d(_d(data.get("derived")).get("concurrency"))
    if ramp.get("limited_by") in ("levels", "slots"):
        out.append("The user count is a lower bound: the budget never broke in the ramp.")
    levels = ramp.get("levels")
    for level in levels if isinstance(levels, list) else []:
        level = _d(level)
        n = _num(level.get("concurrency"))
        done = _num(level.get("completed"))
        if n is None or done is None or done < n or level.get("errors") or level.get("short"):
            label = "?" if n is None else f"{n:.0f}"
            out.append(f"The {label} users level had failed or short requests: it is not clean.")
    cost = _d(_d(data.get("derived")).get("cost_crossover"))
    if cost and not str(cost.get("power_source", "")).startswith("measured"):
        out.append("The cost crossover uses an assumed power figure, not a measured one.")
    elif cost and _d(obs.get("power")).get("status") != "measured":
        out.append("The crossover says its power was measured, but observed.power says otherwise.")
    tps, stdev, ceiling = _tps_and_ceiling(data)
    position = ceiling_position(tps, stdev, ceiling)
    if position == "above":
        out.append("The measured rate is above the derived ceiling: the ceiling's inputs do not "
                   "describe this run.")
    elif position == "within":
        out.append("The measured rate is at the derived ceiling within its stdev.")
    return out


def _memory_lines(data: dict) -> list[str]:
    mem = _d(_d(data.get("observed")).get("memory"))
    lines = ["Memory"]
    if not mem:
        lines.append("  (no memory reading in this file)")
        return [*lines, ""]
    rss = _num(mem.get("peak_rss_gb"))
    metal = _num(mem.get("metal_peak_gb"))
    spill = mem.get("spilled")
    spilled = "yes" if spill is True else "no" if spill is False else "unknown"
    parts = [f"peak RSS {'-' if rss is None else f'{rss} GB'} ({mem.get('rss_scope')})"]
    if metal is not None:
        parts.append(f"Metal peak {metal} GB")
    parts.append(f"swap increase {_fmt(mem.get('swap_increase_gb'), '', ' GB')}")
    lines.append(f"  Observed: {', '.join(parts)}; spilled: {spilled}.")
    lines.append(
        "  Spill means swap grew past a recorded tolerance "
        f"({_fmt(mem.get('swap_tolerance_gb'), '', ' GB')}, provisional) or memory pressure "
        "rose from normal; it is not 'RSS above RAM'."
    )
    start, peak = _num(mem.get("pressure_start")), _num(mem.get("pressure_peak"))
    if start is None:
        lines.append("  Memory pressure was not readable, so only the swap signal applies.")
    else:
        note = "" if start == 1 else " (it started above normal, so a pressure rise cannot show)"
        shown = "not readable" if peak is None else f"{peak:.0f}"
        lines.append(f"  Pressure level {start:.0f} at the start, {shown} at the peak{note}.")
    if mem.get("rss_scope") == "client-only":
        lines.append(
            "  The RSS is the benchmark client's, not the model's footprint: the model lives "
            "in a server process that was not sampled."
        )
    if mem.get("sampler_error"):
        lines.append(f"  Sampling stopped early ({mem['sampler_error']}); readings are partial.")
    return [*lines, ""]


def _failed_levels(ramp: dict) -> bool:
    """Did any ramp level have failed, short or incomplete requests, or no p95?"""
    levels = ramp.get("levels")
    for level in levels if isinstance(levels, list) else []:
        level = _d(level)
        n, done = _num(level.get("concurrency")), _num(level.get("completed"))
        if (n is None or done is None or done < n or level.get("errors") or level.get("short")
                or level.get("p95_tpot_ms") is None):
            return True
    return False


def _cost_lines(cost: dict) -> list[str]:
    """The crossover, field by field; a missing field is named, never a KeyError."""
    out: list[str] = []
    cost = _d(cost)
    missing = lambda name: out.append(f"  (crossover incomplete: {name} missing)")  # noqa: E731
    local_1m = _num(cost.get("local_usd_per_1m_output_tokens"))
    src = cost.get("power_source", "")
    if local_1m is None:
        missing("local_usd_per_1m_output_tokens")
    else:
        out.append(f"  Local marginal cost: ${local_1m:.4f} per 1M output tokens ({src}).")
    out.append(
        "  Power here is on-die CPU+GPU+ANE power, not wall power: it leaves out the display, "
        "SSD and"
    )
    out.append("  charger loss, so the electricity cost is understated.")
    prov = _d(_d(cost.get("inputs")).get("provenance"))
    if prov:
        code = prov.get("currency", "")
        machine = _num(prov.get("machine_cost"))
        if machine is None:
            missing("machine_cost")
        else:
            out.append(f"  Machine: {machine:,.0f} {code} ({prov.get('machine_cost_source')}).")
        out.append(
            f"  Electricity: {prov.get('electricity_rate')} {code}/kWh "
            f"({prov.get('electricity_rate_source')})."
        )
        if prov.get("units_per_usd") is not None:
            out.append(
                f"  Exchange: {prov['units_per_usd']} {code} per USD "
                f"({prov.get('units_per_usd_source')})."
            )
    rows = cost.get("vs_api")
    for row in rows if isinstance(rows, list) else []:
        row = _d(row)
        if row.get("api_name") is None:
            missing("api_name")
            continue
        n = _num(row.get("breakeven_output_tokens"))
        head = (
            f"  vs {row['api_name']} (${row.get('api_output_usd_per_1m')}/1M, "
            f"read {row.get('read_date')}): "
        )
        if n is None:
            out.append(
                head + "local does not win on cost alone; the case rests on latency or privacy."
            )
        else:
            out.append(head + f"local wins above {n:,.0f} output tokens (payback volume).")
        if row.get("api_note"):
            out.append(f"      note: {row['api_note']}")
    notes = cost.get("notes")
    for note in notes if isinstance(notes, list) else []:
        out.append(f"  {note}")
    return out


def verdict(data: dict) -> str:
    if not isinstance(data, dict):
        raise ValueError("schema_version missing: the file is not a results.json object")
    version = data.get("schema_version")
    if not (isinstance(version, str) and version in KNOWN_SCHEMAS):
        raise ValueError(
            f"schema_version {version!r} is not one this reader knows {sorted(KNOWN_SCHEMAS)}; "
            "re-run the harness or update analysis/when_local_wins.py"
        )
    env = _d(data.get("env"))
    runs = _runs_by_metric(data)
    derived = _d(data.get("derived"))
    lines: list[str] = []
    if env.get("runtime") == "fake":
        lines.append("SYNTHETIC RESULT (runtime 'fake'): not a measurement.")
        lines.append("")

    chip = env.get("chip", "unknown machine")
    rt = f"{env.get('runtime', '?')} {env.get('runtime_version', '?')}"
    lines.append(f"When does local win — {chip} on {rt}")
    lines.append(_conditions_line(data))
    lines.append("")
    read_first = caveats(data)
    if read_first:
        lines.append("Read first")
        lines.extend(f"  - {c}" for c in read_first)
        lines.append("")

    # Latency
    ttft = _num(runs.get("ttft_ms", {}).get("value"))
    tpot = _num(runs.get("tpot_ms", {}).get("value"))
    tps = _num(runs.get("tokens_per_sec", {}).get("value"))
    conc = _num(runs.get("max_concurrent_users", {}).get("value"))
    lines.append("Latency")
    if ttft is not None and tpot is not None:
        lines.append(
            f"  Measured TTFT {ttft:.1f} ms, TPOT {tpot:.1f} ms, "
            f"{_fmt(tps)} tok/s single stream."
        )
        lines.append(
            "  On a short single-stream request there is no network round trip, so this is"
        )
        lines.append(
            "  the whole latency. An API adds its round trip on top of its own decode time."
        )
    else:
        lines.append("  (no latency run in this file; run: python -m harness.bench ...)")
    if read_first and (ttft is not None or conc is not None):
        lines.append("  These figures carry the caveats under Read first.")
    if conc is not None:
        ramp = _d(derived.get("concurrency"))
        budget = ramp.get("budget_ms_per_token")
        users = int(conc)
        limited_by = ramp.get("limited_by")
        failed = _failed_levels(ramp)
        under = f"under the {budget} ms/token budget" if budget is not None else None
        if budget is None:
            lines.append(
                f"  Held {users} concurrent users (the budget is not recorded in this file)."
            )
        elif limited_by == "slots":  # nothing was measured above the server's slots
            slots = _num(ramp.get("parallel_slots"))
            lines.append(
                f"  Held at least {users} concurrent users {under}; the ramp stopped at the"
            )
            lines.append(
                f"  server's {'recorded' if slots is None else f'{slots:.0f}'} slots, so nothing "
                "is measured above that."
            )
        elif limited_by == "levels":  # every requested level passed
            lines.append(f"  Held at least {users} concurrent users {under}; the ramp only ran")
            lines.append("  up to the requested levels, so nothing is measured above them.")
        elif limited_by == "budget" and users > 0 and not failed:  # the budget broke
            lines.append(f"  Held {users} concurrent users {under}; above that,")
            lines.append("  batched API serving is where throughput wins.")
        elif limited_by == "budget" and failed:
            lines.append(
                f"  Held {users} concurrent users {under}; the next level had failed or short "
                "requests,"
            )
            lines.append("  so no claim is made about what is above.")
        elif users == 0:
            lines.append(f"  No tested level held the {budget} ms/token budget.")
        else:  # no limit recorded (an older file) or one this reader does not know: no claim
            lines.append(f"  Held {users} concurrent users {under} (what limited the ramp is not "
                         "recorded).")
    lines.append("")

    lines.extend(_memory_lines(data))

    # Privacy
    lines.append("Privacy")
    lines.append("  The prompt and the output never left the machine. That is an advantage of the")
    lines.append("  local path; we state it rather than convert it to a price.")
    lines.append("")

    # Cost
    lines.append("Cost")
    cost = derived.get("cost_crossover")
    if cost:
        lines.extend(_cost_lines(cost))
    else:
        lines.append(
            "  (no cost crossover in this file: it needs a power figure plus --electricity-rate,"
        )
        lines.append(
            "  --machine-cost, --currency and a source for each; there are no defaults.)"
        )
    lines.append("")

    # The roofline gap, stated honestly: a ceiling is derived, never an observation.
    rl = _d(derived.get("roofline"))
    ceiling = _num(rl.get("tokens_per_sec_ceiling"))
    position = ceiling_position(tps, runs.get("tokens_per_sec", {}).get("stdev"), ceiling)
    if position:
        lines.append("Efficiency")
        basis = rl.get("basis", "")
        if position == "above":
            lines.append(
                f"  Measured {tps:.1f} tok/s is above the {ceiling:.1f} tok/s derived ceiling "
                f"by more than its stdev [{basis}]."
            )
            lines.append(
                "  The ceiling's inputs do not describe this run, and the cause is not "
                "established."
            )
        elif position == "within":
            lines.append(
                f"  Measured {tps:.1f} tok/s is at the {ceiling:.1f} tok/s derived ceiling "
                f"within its stdev [{basis}]."
            )
        else:
            lines.append(
                f"  Measured {tps:.1f} tok/s against a {ceiling:.1f} tok/s derived ceiling "
                f"({100.0 * tps / ceiling:.1f}% of the ceiling) [{basis}]."
            )
            lines.append(
                "  The ceiling is derived from bandwidth, not an observation; the gap is not "
                "attributed to a cause."
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--results", default="results/m6-32gb/E4B-mlx-int4.json",
        help="Path to a results.json from the harness.",
    )
    args = p.parse_args(argv)
    with open(args.results) as f:
        data = json.load(f)
    try:
        print(verdict(data))
    except ValueError as exc:  # an unknown schema_version: a message, not a traceback
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
