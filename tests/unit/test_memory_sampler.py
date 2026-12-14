"""MemorySampler: spill is observed swap increase or pressure rise (design §9), no hardware."""

from __future__ import annotations

import os
import warnings
from types import SimpleNamespace

import pytest

from harness.memory import MemorySampler, memory_limit

GB = 10**9


class Probes:
    """Scripted swap and pressure readings; the sampler thread never fires (huge interval)."""

    def __init__(self, swap_gb=0.0, pressure=1):
        self.swap_gb = swap_gb
        self.pressure = pressure
        self.level = 50
        self.compressor = 100

    def swap(self):
        return SimpleNamespace(used=int(self.swap_gb * GB))

    def pressure_probe(self):
        return self.pressure

    def level_probe(self):
        return self.level

    def compressor_probe(self):
        return self.compressor


def sampler(p: Probes, **kw) -> MemorySampler:
    return MemorySampler(
        interval_s=3600, pressure_interval_s=0.0, swap_probe=p.swap,
        pressure_probe=p.pressure_probe, level_probe=p.level_probe,
        compressor_probe=p.compressor_probe, **kw,
    )


def run(p: Probes, swaps, **kw):
    """Start, move swap through ``swaps`` (one sample each), stop; return the reading."""
    s = sampler(p, **kw)
    with s:
        for i, value in enumerate(swaps, start=1):
            p.swap_gb = value
            s._sample(float(i))
    return s.reading()


def test_a_rise_above_the_running_minimum_is_a_spill_even_after_swap_fell():
    p = Probes(swap_gb=18.0)
    r = run(p, [17.0, 17.9])  # another job freed 1 GB, then this run pushed 0.9 GB in
    assert r.swap_start_gb == 18.0 and r.swap_min_gb == 17.0 and r.swap_peak_gb == 18.0
    assert r.swap_increase_gb == pytest.approx(0.9)
    assert r.spilled is True


def test_swap_only_falling_is_not_a_spill():
    r = run(Probes(swap_gb=18.0), [17.0, 16.0])
    assert r.swap_increase_gb == 0.0 and r.spilled is False


def test_a_rise_below_the_tolerance_is_not_a_spill_and_the_tolerance_is_in_the_reading():
    r = run(Probes(swap_gb=18.0), [18.05], swap_tolerance_gb=0.1)
    assert r.swap_tolerance_gb == 0.1 and r.spilled is False
    r = run(Probes(swap_gb=18.0), [18.5], swap_tolerance_gb=0.1)
    assert r.spilled is True


def test_a_high_baseline_of_used_swap_alone_is_not_a_spill():
    r = run(Probes(swap_gb=40.0), [40.0, 40.0, 40.0])
    assert r.spilled is False and r.swap_start_gb == 40.0


def test_pressure_rising_from_normal_is_a_spill():
    p = Probes(swap_gb=1.0, pressure=1)
    s = sampler(p)
    with s:
        p.pressure = 2
        s._sample(1.0)
    r = s.reading()
    assert (r.pressure_start, r.pressure_peak, r.spilled) == (1, 2, True)


def test_pressure_that_starts_elevated_cannot_fire_and_is_reported():
    p = Probes(pressure=2)
    s = sampler(p)
    with s:
        p.pressure = 4
        s._sample(1.0)
    r = s.reading()
    assert r.pressure_start == 2 and r.pressure_peak == 4 and r.spilled is False


def test_unreadable_pressure_never_decides_and_swap_still_does():
    p = Probes(swap_gb=1.0, pressure=None)
    r = run(p, [1.0, 2.0])
    assert r.pressure_start is None and r.pressure_peak is None
    assert r.spilled is True


def test_final_sample_on_exit_catches_a_late_peak():
    p = Probes(swap_gb=1.0)
    s = sampler(p)
    with s:
        p.swap_gb = 9.0  # no interval sample fires; only the exit sample can see this
    assert s.reading().swap_peak_gb == 9.0
    assert s.reading().spilled is True


def test_recorded_but_non_deciding_readings():
    p = Probes()
    s = sampler(p)
    with s:
        p.level, p.compressor = 40, 150
    r = s.reading()
    assert (r.memorystatus_level_start, r.memorystatus_level_end) == (50, 40)
    assert (r.compressor_segments_start, r.compressor_segments_end) == (100, 150)
    assert r.spilled is False


def test_pids_fn_is_read_at_every_sample_and_empty_means_this_process():
    calls = []

    def pids():
        calls.append(len(calls))
        return [os.getpid()] if len(calls) > 1 else []

    s = MemorySampler(pids_fn=pids, interval_s=3600, swap_probe=Probes().swap,
                      pressure_probe=lambda: None, level_probe=lambda: None,
                      compressor_probe=lambda: None)
    with s:
        s._sample(1.0)
    assert len(calls) >= 3  # enter, manual, exit
    assert s.reading().peak_rss_gb > 0


def test_a_vanished_pid_is_skipped_without_raising():
    s = MemorySampler(pids_fn=lambda: [2**22 + 12345], interval_s=3600,
                      swap_probe=Probes().swap, pressure_probe=lambda: None,
                      level_probe=lambda: None, compressor_probe=lambda: None)
    with s:
        pass
    assert s.reading().peak_rss_gb == 0.0


def test_rss_scope_passes_through():
    r = run(Probes(), [], rss_scope="client-only")
    assert r.rss_scope == "client-only"


# --- limits and headroom -----------------------------------------------------------------


def _runner(memsize):
    return lambda key: memsize if key == "hw.memsize" else None


def test_detected_limit_is_hw_memsize_in_decimal_gb():
    limit, total, source = memory_limit(None, _runner(str(32 * 2**30)))
    assert limit == total == pytest.approx(34.359738368) and source == "detected"


def test_an_explicit_limit_is_a_what_if_and_keeps_the_detected_total():
    limit, total, source = memory_limit(24.0, _runner(str(32 * 2**30)))
    assert (limit, source) == (24.0, "what-if") and total == pytest.approx(34.359738368)


def test_unreadable_memsize_gives_none_and_a_warning_not_32():
    with pytest.warns(UserWarning, match="hw.memsize"):
        limit, total, source = memory_limit(None, _runner(None))
    assert (limit, total, source) == (None, None, "unavailable")


@pytest.mark.parametrize("bad", [0, -1.0])
def test_a_non_positive_limit_is_rejected(bad):
    with pytest.raises(ValueError, match="positive"):
        memory_limit(bad, _runner("1"))


def test_no_limit_means_no_headroom_and_no_over_limit():
    r = run(Probes(), [])
    assert (r.limit_gb, r.headroom_gb, r.headroom_basis, r.over_limit) == (None, None, None, None)
    assert r.limit_source == "unavailable"


def test_metal_working_set_becomes_the_headroom_basis_and_peak_counts():
    s = sampler(Probes(), limit_gb=34.36, limit_source="detected", memory_total_gb=34.36,
                metal_read=lambda: (20.0, 26.8))
    with s:
        pass
    r = s.reading()
    assert r.metal_peak_gb == 20.0 and r.metal_recommended_working_set_gb == 26.8
    assert r.headroom_basis == "metal-recommended-working-set"
    assert r.headroom_gb == pytest.approx(26.8 - max(r.peak_rss_gb, 20.0), abs=1e-3)


def test_without_metal_the_headroom_is_against_total_memory():
    s = sampler(Probes(), limit_gb=34.36, limit_source="detected", memory_total_gb=34.36)
    with s:
        pass
    r = s.reading()
    assert r.headroom_basis == "memory-total" and r.metal_peak_gb is None


def test_a_what_if_limit_drives_over_limit_but_never_spilled():
    s = sampler(Probes(swap_gb=1.0), limit_gb=0.001, limit_source="what-if",
                memory_total_gb=34.36)
    with s:
        pass
    r = s.reading()
    assert r.over_limit is True and r.headroom_basis == "what-if-limit"
    assert r.headroom_gb == pytest.approx(0.001 - r.peak_rss_gb, abs=1e-3)
    assert r.spilled is False  # a smaller what-if line is not a spill


def test_metal_reset_runs_on_enter():
    seen = []
    s = sampler(Probes(), metal_reset=lambda: seen.append("reset"), metal_read=lambda: (0.0, 1.0))
    with s:
        pass
    assert seen == ["reset"]


def test_reading_as_dict_is_json_serializable():
    import json

    json.dumps(run(Probes(), [1.0]).as_dict())


def test_no_warning_noise_when_everything_is_readable():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        memory_limit(None, _runner("34359738368"))
