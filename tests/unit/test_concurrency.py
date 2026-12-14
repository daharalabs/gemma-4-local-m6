"""The concurrency ramp: percentile, the pass rule, pooled p95, throughput, slots (issue #24).

All requests here are closures returning synthetic ``GenerationResult`` timings: test inputs,
never evidence.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from harness.concurrency import find_max_users, percentile, run_level
from harness.runtimes.base import GenerationResult


def _result(gaps, generated=None):
    return GenerationResult(
        text="x", prompt_tokens=3, generated_tokens=generated or len(gaps), per_token_ms=list(gaps)
    )


def _fixed(gaps, generated=None):
    return lambda: _result(gaps, generated)


# -- percentile -------------------------------------------------------------------------------


@pytest.mark.parametrize("pct", [50, 95])
def test_percentile_is_nearest_rank(pct):
    for n in range(1, 41):
        values = list(range(1, n + 1))
        rank = (pct * n + 99) // 100  # integer ceil(pct * n / 100)
        assert percentile(values, pct) == values[max(rank, 1) - 1], (n, pct)


def test_percentile_known_cases():
    assert percentile([1, 2], 50) == 1  # the old round() returned 2
    assert percentile(list(range(1, 21)), 95) == 19  # the old round() returned the max, 20
    assert percentile([5.0], 95) == 5.0 and percentile([3, 1, 2], 0) == 1


def test_percentile_multiplies_before_dividing():
    # 7 / 100 * 100 is 7.000000000000001 in floats, which would round up to rank 8.
    assert percentile(list(range(1, 101)), 7) == 7


def test_percentile_empty_is_nan_and_bad_pct_raises():
    assert percentile([], 50) != percentile([], 50)  # NaN
    with pytest.raises(ValueError):
        percentile([1.0], 101)
    with pytest.raises(ValueError):
        percentile([1.0], -1)


# -- the pass rule ----------------------------------------------------------------------------


def _every_other_call(good, bad):
    """Thread-safe: odd calls run ``bad``, even calls run ``good``."""
    lock, calls = threading.Lock(), [0]

    def request():
        with lock:
            calls[0] += 1
            n = calls[0]
        return bad() if n % 2 else good()

    return request


def test_level_fails_when_any_request_errors():
    def boom():
        raise ValueError("server said no")

    request = _every_other_call(_fixed([50.0, 10.0, 10.0]), boom)
    res = find_max_users(request, budget_ms=50, levels=[4])
    level = res.levels[0]
    assert (level.errors, level.completed) == (2, 2)
    assert level.error_types == {"ValueError": 2}
    assert level.p95_tpot_ms == 10.0  # the survivors are fast, and the level still fails
    assert level.within_budget is False and res.max_users_within_budget == 0


def test_short_generation_is_counted_not_dropped():
    request = _every_other_call(_fixed([50.0, 10.0, 10.0]), _fixed([50.0]))  # one token only
    res = find_max_users(request, budget_ms=50, levels=[2])
    level = res.levels[0]
    assert (level.short, level.completed, level.errors) == (1, 1, 0)
    assert level.within_budget is False


def test_p95_is_pooled_over_token_gaps_not_per_request_medians():
    # Every request has a median gap of 10 ms but 13 of its 127 gaps stall at 90 ms.
    gaps = [100.0] + [90.0] * 13 + [10.0] * 114
    res = find_max_users(_fixed(gaps), budget_ms=50, levels=[4])
    level = res.levels[0]
    assert level.request_p95_tpot_ms == 10.0  # the old definition would pass this level
    assert level.p95_tpot_ms == 90.0
    assert level.within_budget is False


def test_all_requests_failing_gives_none_not_nan():
    def boom():
        raise RuntimeError("down")

    res = find_max_users(boom, budget_ms=50, levels=[2])
    level = res.levels[0]
    assert level.p50_tpot_ms is None and level.p95_tpot_ms is None and level.within_budget is False
    json.dumps(res.as_dict(), allow_nan=False)  # a bad level must not stop the file being written


# -- the ramp ---------------------------------------------------------------------------------


def _slower_with_load(base_ms=10.0, hold_s=0.05, gap_of=None):
    """Each request's gaps grow with the level's peak in-flight count; the sleep makes them
    overlap. Every read happens before the last request leaves, so all see the same peak."""
    lock, state = threading.Lock(), {"inflight": 0, "peak": 0}

    def request():
        with lock:
            state["inflight"] += 1
            state["peak"] = max(state["peak"], state["inflight"])
        time.sleep(hold_s)
        with lock:
            n = state["peak"]
        gap = gap_of(n) if gap_of else base_ms * n
        with lock:
            state["inflight"] -= 1
            if state["inflight"] == 0:
                state["peak"] = 0
        return _result([100.0] + [gap] * 5)

    return request


def test_ramp_stops_at_first_failing_level_and_full_ramp_continues():
    stopped = find_max_users(_slower_with_load(), budget_ms=25, levels=[1, 2, 4, 8])
    assert [lv.concurrency for lv in stopped.levels] == [1, 2, 4]
    assert stopped.max_users_within_budget == 2 and stopped.limited_by == "budget"

    full = find_max_users(
        _slower_with_load(), budget_ms=25, levels=[1, 2, 4, 8], stop_at_first_fail=False
    )
    assert [lv.concurrency for lv in full.levels] == [1, 2, 4, 8]
    assert full.max_users_within_budget == 2  # the first failure still ends the headline


def test_headline_stops_at_the_first_failure_even_if_a_later_level_passes():
    # Levels 1, 2 and 8 are fast, level 4 is slow: a ramp is not assumed monotonic. The slow
    # band is 3-5 so a thread that starts late (peak 3) still fails the level.
    request = _slower_with_load(gap_of=lambda n: 100.0 if 3 <= n <= 5 else 10.0)
    res = find_max_users(request, budget_ms=30, levels=[1, 2, 4, 8], stop_at_first_fail=False)
    assert [lv.within_budget for lv in res.levels] == [True, True, False, True]
    assert res.max_users_within_budget == 2 and res.limited_by == "budget"


def test_first_level_failing_gives_zero():
    res = find_max_users(_fixed([50.0, 10.0, 10.0]), budget_ms=5, levels=[1, 2])
    assert res.max_users_within_budget == 0 and res.limited_by == "budget"


def test_levels_above_parallel_slots_are_skipped_and_listed():
    res = find_max_users(
        _fixed([50.0, 10.0, 10.0]), budget_ms=50, levels=[1, 2, 4], parallel_slots=2
    )
    assert [lv.concurrency for lv in res.levels] == [1, 2]
    assert res.skipped_levels == [4] and res.parallel_slots == 2
    assert res.max_users_within_budget == 2 and res.limited_by == "slots"


def test_a_ramp_with_no_runnable_level_raises_instead_of_reporting_zero_users():
    with pytest.raises(ValueError, match="slots"):
        find_max_users(_fixed([50.0, 10.0, 10.0]), levels=[2, 4], parallel_slots=1)


def test_limited_by_levels_when_everything_passed_and_nothing_was_skipped():
    res = find_max_users(_fixed([50.0, 10.0, 10.0]), budget_ms=50, levels=[1, 2])
    assert res.max_users_within_budget == 2 and res.limited_by == "levels"
    assert res.skipped_levels == [] and res.parallel_slots is None


def test_as_dict_names_its_definitions():
    d = find_max_users(_fixed([50.0, 10.0, 10.0]), levels=[1]).as_dict()
    assert d["percentile_method"] == "nearest-rank"
    assert d["p95_definition"] == "pooled per-token gaps"
    assert d["prompt"] == "identical for every user" and d["label"] == "MEASURE"
    assert {"skipped_levels", "limited_by", "parallel_slots", "budget_ms_per_token"} <= set(d)


# -- one level --------------------------------------------------------------------------------


def test_level_reports_aggregate_throughput_ttft_and_wall_time():
    def request():
        time.sleep(0.05)
        return _result([30.0, 10.0, 10.0], generated=10)

    level = run_level(request, concurrency=4)
    assert level.wall_s >= 0.05
    assert level.aggregate_tokens_per_sec == pytest.approx(40 / level.wall_s, rel=0.05)
    assert level.ttft_p50_ms == 30.0 and level.ttft_p95_ms == 30.0


def test_all_workers_overlap():  # the barrier itself only fixes where wall_s starts
    lock, inflight, peak = threading.Lock(), [0], [0]

    def request():
        with lock:
            inflight[0] += 1
            peak[0] = max(peak[0], inflight[0])
        time.sleep(0.05)
        with lock:
            inflight[0] -= 1
        return _result([30.0, 10.0, 10.0])

    run_level(request, concurrency=8)
    assert peak[0] == 8
