"""Hardware detection is injectable: canned ``sysctl`` text stands in for the machine, so
ubuntu CI can test it. Bandwidth is only ever the published figure (FACTS §4 [C21]) or None."""

from __future__ import annotations

import pytest

from harness.hardware import (
    BandwidthUnknownError,
    Hardware,
    detect_hardware,
    resolve_bandwidth,
)
from harness.references import bandwidth_for

GIB = 2**30


def _runner(chip: str | None, memsize: int | None):
    values = {
        "machdep.cpu.brand_string": chip,
        "hw.memsize": None if memsize is None else str(memsize),
    }
    return lambda key: values.get(key)


def test_m6_32gb_is_170():
    # 32 GB is 34359738368 bytes; dividing by 1e9 would give 34 and miss the 32 GB row.
    hw = detect_hardware(_runner("Apple M6", 32 * GIB))
    assert hw == Hardware("Apple M6", 32, 170, ())


def test_m6_24gb_is_170_and_16gb_is_153():
    assert detect_hardware(_runner("Apple M6", 24 * GIB)).bandwidth_gb_s == 170
    assert detect_hardware(_runner("Apple M6", 16 * GIB)).bandwidth_gb_s == 153


def test_one_word_chip_name_does_not_raise():
    # "Apple M6" has no suffix word; the old key.split()[1] lookup raised IndexError.
    assert detect_hardware(_runner("Apple M6", 32 * GIB)).chip == "Apple M6"


def test_unlisted_memory_size_gives_none_and_a_warning():
    hw = detect_hardware(_runner("Apple M6", 48 * GIB))
    assert hw.bandwidth_gb_s is None
    assert hw.memory_gb == 48
    assert len(hw.warnings) == 1 and "48" in hw.warnings[0]


def test_unknown_chip_gives_none_and_a_warning():
    hw = detect_hardware(_runner("Apple M9", 32 * GIB))
    assert hw.bandwidth_gb_s is None
    assert len(hw.warnings) == 1 and "Apple M9" in hw.warnings[0]


def test_failed_sysctl_never_raises():
    hw = detect_hardware(_runner(None, None))
    assert hw.chip == "" and hw.memory_gb is None and hw.bandwidth_gb_s is None
    assert hw.warnings


def test_m4_is_not_given_a_bandwidth_by_memory_size():
    # historical comparison chip: detection must not look it up
    assert bandwidth_for("Apple M4 Pro", 24) is None  # historical


def test_bandwidth_for_matches_the_word_m6_only():
    assert bandwidth_for("Apple M60", 32) is None
    assert bandwidth_for("Apple M6", 32) == 170


@pytest.mark.parametrize("chip", ["Apple M6 Pro", "Apple M6 Max", "Apple M6 Ultra"])
def test_unpublished_m6_variants_get_none_and_a_warning(chip):
    hw = detect_hardware(_runner(chip, 32 * GIB))
    assert hw.bandwidth_gb_s is None
    assert len(hw.warnings) == 1 and chip in hw.warnings[0]


@pytest.mark.parametrize("bad", [0, -170])
def test_non_positive_override_is_refused(bad):
    with pytest.raises(BandwidthUnknownError, match="positive"):
        resolve_bandwidth(bad, _runner("Apple M6", 32 * GIB))


def test_override_wins_over_detection():
    assert resolve_bandwidth(123, _runner("Apple M6", 32 * GIB)) == 123


def test_detection_used_without_override():
    assert resolve_bandwidth(None, _runner("Apple M6", 32 * GIB)) == 170


def test_no_override_and_unknown_chip_refuses():
    with pytest.raises(BandwidthUnknownError, match="--bandwidth-gb-s"):
        resolve_bandwidth(None, _runner("Apple M9", 32 * GIB))
