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
import sys

# results/SCHEMA.md. Committed files are never edited, so every version the code has written
# stays readable; 1.0 and 1.1 files lack the observed/protocol blocks and are refused.
KNOWN_SCHEMAS = {"1.2", "1.3", "1.4", "1.5"}


def _runs_by_metric(data: dict) -> dict[str, dict]:
    out = {}
    for run in data.get("runs", []):
        out[run["metric"]] = run
    return out


def _fmt(value, spec: str = ".1f", unit: str = "") -> str:
    return "n/a" if value is None else f"{value:{spec}}{unit}"


def _memory_lines(data: dict) -> list[str]:
    mem = data.get("observed", {}).get("memory")
    lines = ["Memory"]
    if not mem:
        lines.append("  (no memory reading in this file)")
        return [*lines, ""]
    rss = mem.get("peak_rss_gb")
    metal = mem.get("metal_peak_gb")
    spilled = {True: "yes", False: "no"}.get(mem.get("spilled"), "unknown")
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
    start, peak = mem.get("pressure_start"), mem.get("pressure_peak")
    if start is None:
        lines.append("  Memory pressure was not readable, so only the swap signal applies.")
    else:
        note = "" if start == 1 else " (it started above normal, so a pressure rise cannot show)"
        lines.append(f"  Pressure level {start} at the start, {peak} at the peak{note}.")
    if mem.get("rss_scope") == "client-only":
        lines.append(
            "  The RSS is the benchmark client's, not the model's footprint: the model lives "
            "in a server process that was not sampled."
        )
    if mem.get("sampler_error"):
        lines.append(f"  Sampling stopped early ({mem['sampler_error']}); readings are partial.")
    return [*lines, ""]


def verdict(data: dict) -> str:
    version = data.get("schema_version")
    if version not in KNOWN_SCHEMAS:
        raise ValueError(
            f"schema_version {version!r} is not one this reader knows {sorted(KNOWN_SCHEMAS)}; "
            "re-run the harness or update analysis/when_local_wins.py"
        )
    env = data.get("env", {})
    runs = _runs_by_metric(data)
    derived = data.get("derived", {})
    lines: list[str] = []
    if env.get("runtime") == "fake":
        lines.append("SYNTHETIC RESULT (runtime 'fake'): not a measurement.")
        lines.append("")

    chip = env.get("chip", "unknown machine")
    rt = f"{env.get('runtime', '?')} {env.get('runtime_version', '?')}"
    lines.append(f"When does local win — {chip} on {rt}")
    lines.append("")

    # Latency
    ttft = runs.get("ttft_ms", {}).get("value")
    tpot = runs.get("tpot_ms", {}).get("value")
    tps = runs.get("tokens_per_sec", {}).get("value")
    conc = runs.get("max_concurrent_users", {}).get("value")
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
    if conc is not None:
        ramp = derived.get("concurrency", {})
        budget = ramp.get("budget_ms_per_token")
        users = int(conc)
        limited_by = ramp.get("limited_by")
        if limited_by == "slots":  # nothing was measured above the server's slots
            lines.append(
                f"  Held at least {users} concurrent users under the {budget} ms/token budget; "
                f"the ramp stopped at the"
            )
            lines.append(
                f"  server's {ramp.get('parallel_slots')} slots, so nothing is measured above that."
            )
        elif limited_by == "levels":  # every requested level passed
            lines.append(
                f"  Held at least {users} concurrent users under the {budget} ms/token budget; "
                f"the ramp only ran"
            )
            lines.append("  up to the requested levels, so nothing is measured above them.")
        else:  # the budget broke (or a file that predates limited_by)
            lines.append(
                f"  Held {users} concurrent users under the {budget} ms/token budget; above that,"
            )
            lines.append("  batched API serving is where throughput wins.")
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
        local_1m = cost.get("local_usd_per_1m_output_tokens")
        src = cost.get("power_source", "")
        lines.append(f"  Local marginal cost: ${local_1m:.4f} per 1M output tokens ({src}).")
        prov = (cost.get("inputs") or {}).get("provenance")
        if prov:
            code = prov.get("currency", "")
            lines.append(
                f"  Machine: {prov.get('machine_cost'):,} {code} "
                f"({prov.get('machine_cost_source')})."
            )
            lines.append(
                f"  Electricity: {prov.get('electricity_rate_per_kwh')} {code}/kWh "
                f"({prov.get('electricity_rate_source')})."
            )
            if prov.get("units_per_usd") is not None:
                lines.append(
                    f"  Exchange: {prov['units_per_usd']} {code} per USD "
                    f"({prov.get('units_per_usd_source')})."
                )
        for row in cost.get("vs_api", []):
            n = row.get("breakeven_output_tokens")
            head = (
                f"  vs {row['api_name']} (${row['api_output_usd_per_1m']}/1M, "
                f"read {row['read_date']}): "
            )
            if n is None:
                lines.append(
                    head + "local does not win on cost alone; the case rests on latency or privacy."
                )
            else:
                lines.append(head + f"local wins above {n:,} output tokens (payback volume).")
            if row.get("api_note"):
                lines.append(f"      note: {row['api_note']}")
        for note in cost.get("notes", []):
            lines.append(f"  {note}")
    else:
        lines.append(
            "  (no cost crossover in this file: it needs a power figure plus --electricity-rate,"
        )
        lines.append(
            "  --machine-cost, --currency and a source for each; there are no defaults.)"
        )
    lines.append("")

    # The roofline gap, stated honestly.
    rl = derived.get("roofline")
    if rl and tps is not None:
        ceiling = rl.get("tokens_per_sec_ceiling")
        if ceiling:  # a missing or zero ceiling has nothing to compare against
            frac = 100.0 * tps / ceiling
            lines.append("Efficiency")
            lines.append(
                f"  Measured {tps:.1f} tok/s against a {ceiling:.1f} tok/s roofline ceiling "
                f"({frac:.0f}% of the ceiling; {rl.get('basis', '')})."
            )
            lines.append(
                "  The ceiling is derived from bandwidth; the gap is real overhead, "
                "not a target to fake."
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
