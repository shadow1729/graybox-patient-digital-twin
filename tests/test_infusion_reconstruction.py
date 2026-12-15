"""Dose reconstruction: exact piecewise-constant intervals, never resampled.

A common and expensive failure. The cases below are the ones that actually break naive
implementations: an overlap, a rate step minutes after a bolus, and a bolus charted
with a start and end rather than an amount.
"""

from __future__ import annotations

import pytest

from data_harmonization.infusions import (
    DoseEvent,
    build_schedule,
    compress_equal_rates,
    schedule_rate_integral,
    schedule_total_dose,
)


def test_single_continuous_infusion():
    schedule = build_schedule([DoseEvent(0.0, 24.0, rate=1000.0)], 0.0, 24.0)
    assert schedule.rates == (1000.0,)
    assert schedule.breakpoints == (0.0, 24.0)
    assert schedule.boluses == ()
    assert schedule_rate_integral(schedule) == pytest.approx(24000.0)


def test_rate_change_splits_at_exact_time():
    events = [DoseEvent(0.0, 3.0, rate=500.0), DoseEvent(3.0, 10.0, rate=900.0)]
    schedule = build_schedule(events, 0.0, 10.0)
    assert schedule.breakpoints == (0.0, 3.0, 10.0)
    assert schedule.rates == (500.0, 900.0)
    assert schedule_rate_integral(schedule) == pytest.approx(500 * 3 + 900 * 7)


def test_overlapping_infusions_are_summed_not_overwritten():
    """Two lines running at once is a real ICU state, not a charting error."""
    events = [
        DoseEvent(0.0, 6.0, rate=400.0),
        DoseEvent(2.0, 4.0, rate=300.0),
    ]
    schedule = build_schedule(events, 0.0, 6.0)
    assert schedule.breakpoints == (0.0, 2.0, 4.0, 6.0)
    assert schedule.rates == (400.0, 700.0, 400.0)


def test_short_event_becomes_bolus_and_leaves_infusion_untouched():
    events = [
        DoseEvent(0.0, 0.05, rate=60000.0, kind="bolus"),  # 3000 U over 3 minutes
        DoseEvent(0.0, 12.0, rate=800.0),
    ]
    schedule = build_schedule(events, 0.0, 12.0)
    assert schedule.boluses == ((0.0, pytest.approx(3000.0)),)
    assert schedule.rates == (800.0,)


def test_explicit_bolus_amount_wins_over_rate_times_duration():
    event = DoseEvent(1.0, 1.1, rate=0.0, amount=4500.0, kind="bolus")
    schedule = build_schedule([event], 0.0, 6.0)
    assert schedule.boluses == ((1.0, 4500.0),)


def test_events_outside_window_are_clipped():
    schedule = build_schedule([DoseEvent(-2.0, 30.0, rate=600.0)], 0.0, 12.0)
    assert schedule.breakpoints == (0.0, 12.0)
    assert schedule_rate_integral(schedule) == pytest.approx(7200.0)


def test_zero_length_event_creates_no_extra_segment():
    events = [DoseEvent(0.0, 12.0, rate=500.0), DoseEvent(4.0, 4.0, rate=0.0)]
    schedule = build_schedule(events, 0.0, 12.0)
    assert schedule.breakpoints == (0.0, 12.0)
    assert schedule.rates == (500.0,)


def test_window_with_only_a_zero_length_event_has_no_dosing():
    with pytest.raises(ValueError, match="no dosing events"):
        build_schedule([DoseEvent(4.0, 4.0, rate=0.0)], 0.0, 12.0)


def test_no_events_raises():
    with pytest.raises(ValueError, match="no dosing events"):
        build_schedule([], 0.0, 12.0)


def test_invalid_window_raises():
    with pytest.raises(ValueError, match="t1 must be greater"):
        build_schedule([DoseEvent(0.0, 1.0, rate=1.0)], 5.0, 5.0)


def test_negative_dose_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        DoseEvent(0.0, 1.0, rate=-5.0)


def test_compress_merges_equal_adjacent_rates():
    events = [
        DoseEvent(0.0, 2.0, rate=500.0),
        DoseEvent(2.0, 4.0, rate=500.0),
        DoseEvent(4.0, 6.0, rate=800.0),
    ]
    schedule = build_schedule(events, 0.0, 6.0)
    compressed = compress_equal_rates(schedule)
    assert compressed.breakpoints == (0.0, 4.0, 6.0)
    assert compressed.rates == (500.0, 800.0)
    assert schedule_rate_integral(compressed) == pytest.approx(schedule_rate_integral(schedule))


def test_total_dose_counts_infusion_and_bolus():
    schedule = build_schedule(
        [DoseEvent(0.0, 0.05, rate=80000.0, kind="bolus"), DoseEvent(0.0, 10.0, rate=1000.0)],
        0.0,
        10.0,
    )
    assert schedule_total_dose(schedule) == pytest.approx(4000.0 + 10000.0)
