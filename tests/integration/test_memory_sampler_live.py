"""MemorySampler with the real psutil, swap and pressure probes (any OS; no Metal needed)."""

from __future__ import annotations

import pytest

from harness.memory import MemorySampler

pytestmark = pytest.mark.integration


def test_real_sampler_sees_an_allocation_in_this_process():
    with MemorySampler(interval_s=0.02) as sampler:
        block = bytearray(b"\x01") * 200_000_000  # touched, so the pages are really resident
        sampler._sample(__import__("time").monotonic())
        assert len(block) == 200_000_000
    reading = sampler.reading()
    assert reading.peak_rss_gb >= 0.19
    assert reading.rss_scope == "process-tree"
    assert isinstance(reading.spilled, bool)  # the machine's own swap is not this test's business
    assert reading.swap_tolerance_gb == 0.1
    assert reading.pressure_start in (None, 1, 2, 4)
    assert reading.limit_source == "unavailable" and reading.limit_gb is None


def test_the_reading_serializes_to_json():
    import json

    with MemorySampler() as sampler:
        pass
    json.dumps(sampler.reading().as_dict(), allow_nan=False)
