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
import math
from dataclasses import dataclass, field

from .references import API_PRICES, READ_DATE, ApiPrice

LABEL_MEASURED = (
    "DERIVED from MEASURE (power measured; price and rate user-supplied; "
    "API prices published, dated)"
)

NOTES = (
    "payback volume: output tokens at which buying the machine beats paying the API; it "
    "ignores resale value, lifetime, idle draw and other use of the machine.",
    "decode only: the comparison uses output-token prices, so input and prefill costs are "
    "excluded on both sides.",
    "energy per token pairs average power over the whole timed window (prefill included) with "
    "the median decode rate; where the two rates differ, the electricity cost per token is "
    "understated.",
)


def _require_positive(name: str, value: float) -> float:
    """A positive, finite number or ValueError. ``is not None`` elsewhere, never truthiness:
    0 W is a mistake to report, not a missing value."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive, finite number (got {value!r})")
    return float(value)


def positive_float(text: str) -> float:
    """argparse type for the cost flags: positive and finite."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a positive, finite number")
    return value


def to_usd(amount: float, currency: str, units_per_usd: float | None) -> float:
    """Convert ``amount`` of ``currency`` to USD (the API prices are USD, FACTS §7).

    ``units_per_usd`` is how many units of ``currency`` one US dollar buys, the way a
    reference rate is quoted (for example INR per USD). USD needs no rate; any other
    currency needs one, so a forgotten rate is an error, never a silent 1:1.
    """
    amount = _require_positive("amount", amount)
    code = (currency or "").strip().upper()
    if not code:
        raise ValueError("currency is required (use USD for dollars)")
    if code == "USD":
        return amount
    if units_per_usd is None:
        raise ValueError(
            f"{code} is not USD: pass --units-per-usd ({code} per 1 USD) and its source"
        )
    return _require_positive(
        "converted amount", amount / _require_positive("units_per_usd", units_per_usd)
    )


def energy_per_token_wh(power_watts: float, tokens_per_sec: float) -> float:
    """Energy for one output token, in watt-hours (FACTS §7).

    power_watts / tokens_per_sec is joules per token; dividing by 3600 converts to
    watt-hours (1 Wh = 3600 J).
    """
    _require_positive("tokens_per_sec", tokens_per_sec)
    _require_positive("power_watts", power_watts)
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
    api_note: str = ""
    label: str = (
        "DERIVED (power assumed, not measured; price and rate user-supplied; "
        "API prices published, dated)"
    )

    def as_dict(self) -> dict:
        return {
            "api_name": self.api_name,
            "api_output_usd_per_1m": self.api_output_usd_per_1m,
            "api_citation": self.api_citation,
            "api_note": self.api_note,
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
    provenance: dict | None = None

    def as_dict(self) -> dict:
        inputs = {
            "tokens_per_sec": self.tokens_per_sec,
            "power_watts": self.power_watts,
            "electricity_rate_per_kwh": self.electricity_rate_per_kwh,
            "machine_cost_usd": self.machine_cost_usd,
        }
        if self.provenance is not None:
            inputs["provenance"] = self.provenance
        return {
            "inputs": inputs,
            "local_usd_per_1m_output_tokens": round(self.local_usd_per_1m, 4),
            "vs_api": [r.as_dict() for r in self.results],
            "notes": list(NOTES),
        }


def compute_crossover(
    tokens_per_sec: float,
    power_watts: float,
    electricity_rate_per_kwh: float,
    machine_cost_usd: float,
    api_prices: dict[str, ApiPrice] | None = None,
    provenance: dict | None = None,
) -> Crossover:
    """Compute the local $/1M-token figure and the break-even N against each API row.

    Every input is USD and must be positive and finite (``ValueError`` otherwise). Use
    ``to_usd`` first for another currency. ``tokens_per_sec`` and ``power_watts`` should
    be measured; an assumed value produces an assumed crossover, and ``provenance``
    (how each input was obtained, as the user gave it) is how the caller says so.
    """
    _require_positive("electricity_rate_per_kwh", electricity_rate_per_kwh)
    _require_positive("machine_cost_usd", machine_cost_usd)
    api_prices = api_prices or API_PRICES
    measured = str((provenance or {}).get("power_source", "")).startswith("measured")
    label_kw = {"label": LABEL_MEASURED} if measured else {}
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
                api_note=price.note,
                **label_kw,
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
        provenance=provenance,
    )


def _blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def cost_input_gaps(
    *,
    power_watts: float | None,
    electricity_rate: float | None,
    machine_cost: float | None,
    currency: str | None,
    electricity_rate_source: str | None,
    machine_cost_source: str | None,
    units_per_usd: float | None,
    units_per_usd_source: str | None,
) -> list[str]:
    """Names of the inputs a crossover needs and does not have yet (empty = complete).

    There are no defaults: a price, a rate, a currency and where each came from are all
    required, plus an exchange rate and its source when the currency is not USD.
    """
    gaps: list[str] = []
    if power_watts is None:
        gaps.append("power (a powermetrics reading or --power-watts)")
    if electricity_rate is None:
        gaps.append("--electricity-rate")
    if machine_cost is None:
        gaps.append("--machine-cost")
    if _blank(currency):
        gaps.append("--currency")
    if _blank(electricity_rate_source):
        gaps.append("--electricity-rate-source")
    if _blank(machine_cost_source):
        gaps.append("--machine-cost-source")
    if not _blank(currency) and currency.strip().upper() != "USD":
        if units_per_usd is None:
            gaps.append("--units-per-usd")
        if _blank(units_per_usd_source):
            gaps.append("--units-per-usd-source")
    return gaps


def cost_input_problems(
    *,
    power_watts: float | None,
    electricity_rate: float | None,
    machine_cost: float | None,
    currency: str | None,
    electricity_rate_source: str | None,
    machine_cost_source: str | None,
    units_per_usd: float | None,
    units_per_usd_source: str | None,
) -> list[str]:
    """Inputs that are present but wrong (empty = none), found before anything is run.

    A gap is an input that was not given; a problem is one that was given and cannot be
    used, or that contradicts another. Both stop a crossover from being written.
    """
    problems: list[str] = []
    if power_watts is not None:
        try:
            _require_positive("power_watts", power_watts)
        except ValueError as exc:
            problems.append(str(exc))
    code = "" if _blank(currency) else currency.strip().upper()
    if code == "USD" and (units_per_usd is not None or not _blank(units_per_usd_source)):
        flag = "--units-per-usd" if units_per_usd is not None else "--units-per-usd-source"
        problems.append(
            f"{flag} was given with --currency USD: a USD price needs no exchange rate, so "
            "--currency is probably wrong for this price"
        )
    if code and electricity_rate is not None and machine_cost is not None:
        amounts = (("electricity rate", electricity_rate), ("machine cost", machine_cost))
        for name, amount in amounts:
            try:
                to_usd(amount, code, units_per_usd)
            except ValueError as exc:
                if "--units-per-usd" in str(exc) and units_per_usd is None:
                    continue  # a missing exchange rate is a gap, reported as such
                problems.append(f"{name}: {exc}")
    return problems


def crossover_from_inputs(
    *,
    tokens_per_sec: float,
    power_watts: float,
    power_source: str,
    electricity_rate: float,
    machine_cost: float,
    currency: str,
    electricity_rate_source: str,
    machine_cost_source: str,
    units_per_usd: float | None = None,
    units_per_usd_source: str | None = None,
    api_prices: dict[str, ApiPrice] | None = None,
) -> Crossover:
    """Convert the user's price and rate to USD and compute the crossover, recording
    the values as the user gave them next to where each came from."""
    code = currency.strip().upper()
    provenance: dict = {
        "machine_cost": machine_cost,
        "electricity_rate": electricity_rate,
        "currency": code,
        "machine_cost_source": machine_cost_source.strip(),
        "electricity_rate_source": electricity_rate_source.strip(),
        "power_source": power_source,
    }
    if code != "USD":
        provenance["units_per_usd"] = units_per_usd
        provenance["units_per_usd_source"] = (units_per_usd_source or "").strip()
    return compute_crossover(
        tokens_per_sec=tokens_per_sec,
        power_watts=power_watts,
        electricity_rate_per_kwh=to_usd(electricity_rate, code, units_per_usd),
        machine_cost_usd=to_usd(machine_cost, code, units_per_usd),
        api_prices=api_prices,
        provenance=provenance,
    )


def add_cost_arguments(p: argparse.ArgumentParser) -> None:
    """The cost flags, shared by ``harness.bench`` and ``harness.cost``. None has a
    default: an unsourced rate or price must never reach a result file."""
    p.add_argument("--electricity-rate", type=positive_float, default=None,
                   help="Your electricity rate per kWh, in --currency (a number you can source).")
    p.add_argument("--electricity-rate-source", default=None,
                   help="Where the rate comes from (a bill, a tariff order with its page).")
    p.add_argument("--machine-cost", type=positive_float, default=None,
                   help="Purchase price of the machine, in --currency.")
    p.add_argument("--machine-cost-source", default=None,
                   help="Where the price comes from (an invoice, a store page with its date).")
    p.add_argument("--currency", default=None,
                   help="Currency of the price and the rate (USD, INR, ...); required.")
    p.add_argument("--units-per-usd", type=positive_float, default=None,
                   help="For a non-USD currency: units of it per 1 USD, as a reference rate is "
                   "quoted (the API prices are USD).")
    p.add_argument("--units-per-usd-source", default=None,
                   help="Where that exchange rate comes from, with its date.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m harness.cost",
        description="Compute the local cost per 1M output tokens and the payback volume vs "
        "the dated API price table (FACTS §7). The price, the rate and their sources are "
        "yours to supply; nothing is assumed except what you pass.",
    )
    p.add_argument("--tokens-per-sec", type=positive_float, required=True,
                   help="Measured sustained decode rate from the harness.")
    p.add_argument("--power-watts", type=positive_float, required=True,
                   help="Power during decode in watts: on-die CPU+GPU+ANE from harness/power.py "
                   "(not wall power). Printed as 'assumed, not measured' here, because this "
                   "command cannot tell where the number came from.")
    add_cost_arguments(p)
    return p


def _main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    gaps = cost_input_gaps(
        power_watts=args.power_watts, electricity_rate=args.electricity_rate,
        machine_cost=args.machine_cost, currency=args.currency,
        electricity_rate_source=args.electricity_rate_source,
        machine_cost_source=args.machine_cost_source, units_per_usd=args.units_per_usd,
        units_per_usd_source=args.units_per_usd_source,
    )
    if gaps:
        p.error("missing: " + ", ".join(gaps) + " (every cost input needs a value and a source)")
    problems = cost_input_problems(
        power_watts=args.power_watts, electricity_rate=args.electricity_rate,
        machine_cost=args.machine_cost, currency=args.currency,
        electricity_rate_source=args.electricity_rate_source,
        machine_cost_source=args.machine_cost_source, units_per_usd=args.units_per_usd,
        units_per_usd_source=args.units_per_usd_source,
    )
    if problems:
        p.error("; ".join(problems))

    x = crossover_from_inputs(
        tokens_per_sec=args.tokens_per_sec, power_watts=args.power_watts,
        power_source="assumed via --power-watts (not measured)",
        electricity_rate=args.electricity_rate, machine_cost=args.machine_cost,
        currency=args.currency, electricity_rate_source=args.electricity_rate_source,
        machine_cost_source=args.machine_cost_source, units_per_usd=args.units_per_usd,
        units_per_usd_source=args.units_per_usd_source,
    )
    prov = x.provenance or {}
    code = prov["currency"]
    print(f"Local marginal cost: ${x.local_usd_per_1m:.4f} per 1M output tokens "
          f"({args.tokens_per_sec:.1f} tok/s at {args.power_watts:.1f} W)")
    print(f"  power: {args.power_watts:.1f} W, assumed, not measured (nothing here read a meter)")
    print(f"  machine: {prov['machine_cost']:,.2f} {code} ({prov['machine_cost_source']})")
    print(f"  electricity: {prov['electricity_rate']:.4f} {code}/kWh "
          f"({prov['electricity_rate_source']})")
    if code != "USD":
        print(f"  exchange: {prov['units_per_usd']} {code} per USD "
              f"({prov['units_per_usd_source']})")
    print(f"API prices read {READ_DATE}; re-check before quoting.")
    for r in x.results:
        if r.breakeven_output_tokens is None:
            verdict = "local never wins on cost alone (API marginal price <= local marginal cost)"
        else:
            verdict = f"payback above {r.breakeven_output_tokens:,.0f} output tokens"
        print(f"  vs {r.api_name} (${r.api_output_usd_per_1m}/1M out): {verdict}")
        if r.api_note:
            print(f"      note: {r.api_note}")
    for note in NOTES:
        print(f"  {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
