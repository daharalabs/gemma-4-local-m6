"""FACTS.md and harness/references.py must agree on read dates, API prices and the M6 figure."""

from __future__ import annotations

import re
from pathlib import Path

from harness.references import API_PRICES, READ_DATE

FACTS = (Path(__file__).resolve().parents[2] / "FACTS.md").read_text()

# FACTS §7 table rows -> API_PRICES keys.
ROW_KEYS = {
    "Gemini 2.5 Flash-Lite (Google)": "gemini-2.5-flash-lite",
    "Gemini 3.1 Flash-Lite (Google)": "gemini-3.1-flash-lite",
    "Gemma 3 12B (DeepInfra)": "gemma-3-12b-deepinfra",
    "Gemma 3 27B (DeepInfra)": "gemma-3-27b-deepinfra",
}


def _section(text: str, start: str, end: str) -> str:
    return text[text.index(start) : text.index(end)]


def test_read_date_matches_facts_price_stamp():
    m = re.search(r"date-stamped \*\*read (\d{4}-\d{2}-\d{2})\*\*", FACTS)
    assert m, "FACTS §7 must carry a 'date-stamped **read YYYY-MM-DD**' stamp"
    assert m.group(1) == READ_DATE


def test_every_api_price_carries_the_read_date():
    assert {p.read_date for p in API_PRICES.values()} == {READ_DATE}


def test_facts_price_table_matches_api_prices():
    for label, key in ROW_KEYS.items():
        m = re.search(
            rf"\|\s*{re.escape(label)}\s*\|\s*\$([\d.]+)\s*\|\s*\$([\d.]+)\s*\|", FACTS
        )
        assert m, f"FACTS §7 has no row for {label}"
        price = API_PRICES[key]
        assert (float(m.group(1)), float(m.group(2))) == (
            price.input_usd_per_1m,
            price.output_usd_per_1m,
        ), label


def test_m6_bandwidth_is_cited_to_apple():
    hardware = _section(FACTS, "## 4. Hardware", "## 5.")
    assert "| Apple M6 | 16GB | 153 GB/s |" in hardware
    assert "| Apple M6 | 24GB or 32GB | 170 GB/s |" in hardware
    assert "[C21]" in hardware
    c21 = re.search(r"^- \[C21\] .*$", FACTS, re.MULTILINE)
    assert c21 and "https://www.apple.com/" in c21.group(0)
