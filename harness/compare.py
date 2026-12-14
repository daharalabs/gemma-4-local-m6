"""Does a repeat run land within the first file's own standard deviation? (design §9, issue #23)

The yardstick is the *first* file's stdev: ``|second.value - first.value| <= first.stdev``. A file
whose stdev is zero therefore needs an identical value, which is the honest reading of "within".

    python -m harness.compare results/m6-32gb/E4B-mlx-int4.json \\
        results/m6-32gb/E4B-mlx-int4-repeat.json
"""

from __future__ import annotations

import argparse
import json

DEFAULT_METRICS = ("tpot_ms", "tokens_per_sec")


def _run(data: dict, metric: str) -> dict:
    for run in data.get("runs", []):
        if run["metric"] == metric:
            return run
    raise KeyError(f"metric {metric!r} is not in the file")


def within_stdev(first: dict, second: dict, metric: str) -> bool:
    a, b = _run(first, metric), _run(second, metric)
    if a.get("stdev") is None:
        raise ValueError(f"the first file has no stdev for {metric!r}")
    return abs(b["value"] - a["value"]) <= a["stdev"]


def compare(first: dict, second: dict, metrics=DEFAULT_METRICS) -> list[dict]:
    rows = []
    for metric in metrics:
        a, b = _run(first, metric), _run(second, metric)
        rows.append({
            "metric": metric,
            "first": a["value"],
            "second": b["value"],
            "difference": round(abs(b["value"] - a["value"]), 6),
            "first_stdev": a["stdev"],
            "within": within_stdev(first, second, metric),
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    args = p.parse_args(argv)
    with open(args.first) as f1, open(args.second) as f2:
        rows = compare(json.load(f1), json.load(f2), args.metrics)
    for r in rows:
        verdict = "within" if r["within"] else "OUTSIDE"
        print(
            f"{r['metric']:<16} first {r['first']} (stdev {r['first_stdev']}), "
            f"second {r['second']}, difference {r['difference']}: {verdict} the first file's stdev"
        )
    return 0 if all(r["within"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
