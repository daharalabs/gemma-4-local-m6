"""The crossover: where local gets cheaper than the API (FACTS §7).

Local inference trades a per-token API charge for the fixed cost of owning the machine
plus the electricity per token. There is a break-even output-token volume: below it the
API is cheaper, above it local is. We do not publish a single universal crossover
number, because it depends on the measured decode rate, the measured power, and the
reader's electricity rate. We publish the formula and let the harness fill it in.

    API cost for N output tokens   = N x api_output_price_per_token
    Local cost for N output tokens = machine_cost + N x energy_per_token x electricity_rate
        energy_per_token(Wh) = power_watts / (3600 x tokens_per_sec)
    Break-even N  =>  the two are equal.

Everything on the local side except the constants is [MEASURE]: ``tokens_per_sec`` is
the harness's sustained figure and ``power_watts`` is the reading from
``harness/power.py``. The API prices are [PUBLISHED] and dated (FACTS §7). The result
is [DERIVED from MEASURE]: real inputs, arithmetic on top.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

from .references import API_PRICES, READ_DATE, ApiPrice


def energy_per_token_wh(power_watts: float, tokens_per_sec: float) -> float:
    """Energy for one output token, in watt-hours (FACTS §7).

    power_watts / tokens_per_sec is joules per token; dividing by 3600 converts to
    watt-hours (1 Wh = 3600 J).
    """
    if tokens_per_sec <= 0:
        raise ValueError("tokens_per_sec must be positive and measured, not assumed")
    return power_watts / (3600.0 * tokens_per_sec)


def local_marginal_usd_per_token(
    power_watts: float, tokens_per_sec: float, electricity_rate_per_kwh: float
) -> float:
    """Marginal local cost per output token: electricity only (no machine cost).

    This is the local equivalent of the API's per-token price. The machine's fixed
    cost is handled separately by the break-even volume.
    """
    wh = energy_per_token_wh(power_watts, tokens_per_sec)
    return (wh / 1000.0) * electricity_rate_per_kwh  # Wh -> kWh, times $/kWh


def local_usd_per_1m_tokens(
    power_watts: float, tokens_per_sec: float, electricity_rate_per_kwh: float
) -> float:
    """Marginal local cost per one million output tokens, to compare against the
    dated API table in FACTS §7."""
    return (
        local_marginal_usd_per_token(power_watts, tokens_per_sec, electricity_rate_per_kwh)
        * 1_000_000
    )


def breakeven_output_tokens(
    machine_cost_usd: float,
    api_output_price_per_token: float,
    local_marginal_per_token: float,
) -> float | None:
    """The output-token volume where local and API cost the same.

        N = machine_cost / (api_price_per_token - local_marginal_per_token)

    Returns ``None`` when the API's per-token price is at or below the local marginal
    cost: in that regime local never breaks even on cost alone, and the case for local
    rests on latency or privacy instead (FACTS §10), not on dollars.
    """
    denom = api_output_price_per_token - local_marginal_per_token
    if denom <= 0:
        return None
    return machine_cost_usd / denom


@dataclass
class CrossoverResult:
    api_name: str
    api_output_usd_per_1m: float
    api_citation: str
    read_date: str
    local_usd_per_1m: float
    breakeven_output_tokens: float | None
    label: str = "DERIVED from MEASURE (local side measured; API prices published, dated)"

    def as_dict(self) -> dict:
        return {
            "api_name": self.api_name,
            "api_output_usd_per_1m": self.api_output_usd_per_1m,
            "api_citation": self.api_citation,
            "read_date": self.read_date,
            "local_usd_per_1m": round(self.local_usd_per_1m, 4),
            "breakeven_output_tokens": (
                None
                if self.breakeven_output_tokens is None
                else round(self.breakeven_output_tokens)
            ),
            "label": self.label,
        }


@dataclass
class Crossover:
    tokens_per_sec: float
    power_watts: float
    electricity_rate_per_kwh: float
    machine_cost_usd: float
    local_usd_per_1m: float
    results: list[CrossoverResult] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "inputs": {
                "tokens_per_sec": self.tokens_per_sec,
                "power_watts": self.power_watts,
                "electricity_rate_per_kwh": self.electricity_rate_per_kwh,
                "machine_cost_usd": self.machine_cost_usd,
            },
            "local_usd_per_1m_output_tokens": round(self.local_usd_per_1m, 4),
            "vs_api": [r.as_dict() for r in self.results],
        }


def compute_crossover(
    tokens_per_sec: float,
    power_watts: float,
    electricity_rate_per_kwh: float,
    machine_cost_usd: float,
    api_prices: dict[str, ApiPrice] | None = None,
) -> Crossover:
    """Compute the local $/1M-token figure and the break-even N against each API row.

    ``tokens_per_sec`` and ``power_watts`` must be measured (from the harness and from
    ``powermetrics``). Passing an assumed value produces an assumed crossover; the
    caller is responsible for labelling it as such.
    """
    api_prices = api_prices or API_PRICES
    local_per_token = local_marginal_usd_per_token(
        power_watts, tokens_per_sec, electricity_rate_per_kwh
    )
    local_1m = local_per_token * 1_000_000
    results: list[CrossoverResult] = []
    for price in api_prices.values():
        api_out_per_token = price.output_usd_per_1m / 1_000_000
        results.append(
            CrossoverResult(
                api_name=price.name,
                api_output_usd_per_1m=price.output_usd_per_1m,
                api_citation=price.citation,
                read_date=price.read_date,
                local_usd_per_1m=local_1m,
                breakeven_output_tokens=breakeven_output_tokens(
                    machine_cost_usd, api_out_per_token, local_per_token
                ),
            )
        )
    return Crossover(
        tokens_per_sec=tokens_per_sec,
        power_watts=power_watts,
        electricity_rate_per_kwh=electricity_rate_per_kwh,
        machine_cost_usd=machine_cost_usd,
        local_usd_per_1m=local_1m,
        results=results,
    )


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Compute the local $/1M-token cost and the break-even N vs the "
        "dated API price table (FACTS §7). Requires measured inputs; nothing is assumed."
    )
    p.add_argument("--tokens-per-sec", type=float, required=True,
                   help="Measured sustained decode rate from the harness.")
    p.add_argument("--power-watts", type=float, required=True,
                   help="Power during decode in watts: on-die CPU+GPU+ANE from harness/power.py "
                   "(not wall power), or an assumption you state.")
    p.add_argument("--electricity-rate", type=float, default=0.30,
                   help="Your electricity rate in $/kWh (default 0.30; set your own).")
    p.add_argument("--machine-cost", type=float, default=1999.0,
                   help="Machine cost attributed to this workload, in USD.")
    args = p.parse_args(argv)

    x = compute_crossover(
        tokens_per_sec=args.tokens_per_sec,
        power_watts=args.power_watts,
        electricity_rate_per_kwh=args.electricity_rate,
        machine_cost_usd=args.machine_cost,
    )
    print(f"Local marginal cost: ${x.local_usd_per_1m:.4f} per 1M output tokens "
          f"(measured {args.tokens_per_sec:.1f} tok/s at {args.power_watts:.1f} W, "
          f"{args.electricity_rate:.2f} $/kWh)")
    print(f"API prices read {READ_DATE}; re-check before quoting.")
    for r in x.results:
        if r.breakeven_output_tokens is None:
            verdict = "local never wins on cost alone (API marginal price <= local marginal cost)"
        else:
            verdict = f"local wins above {r.breakeven_output_tokens:,.0f} output tokens"
        print(f"  vs {r.api_name} (${r.api_output_usd_per_1m}/1M out): {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
