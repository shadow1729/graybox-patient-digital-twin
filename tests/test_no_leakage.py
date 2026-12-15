"""Draw-time indexing and the leakage guard.

A model that sees a lab before it was drawn will look excellent and be worthless. The
test that matters: a row drawn inside the window but posted after it must be kept,
and a row drawn after the window must be dropped even if it was posted inside it.
"""

from __future__ import annotations

import polars as pl
import pytest

from data_harmonization.labs import (
    LeakageError,
    assert_draw_time,
    deduplicate_same_draw,
    duplicate_draw_count,
    filter_window,
    resolve_time_column,
    to_observation_series,
)


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "charttime": [1.0, 5.0, 9.0, 11.0],
            "storetime": [2.0, 12.0, 9.5, 10.0],
            "valuenum": [35.0, 55.0, 70.0, 90.0],
        }
    )


def test_storetime_is_rejected_outright():
    with pytest.raises(LeakageError, match="result-posting"):
        assert_draw_time("storetime")


def test_charttime_is_accepted():
    assert_draw_time("charttime")
    assert_draw_time("labresultoffset")


def test_resolve_time_column():
    assert resolve_time_column("mimic") == "charttime"
    assert resolve_time_column("eicu") == "labresultoffset"
    with pytest.raises(KeyError):
        resolve_time_column("unknown")


def test_window_keeps_drawn_inside_even_if_posted_later():
    kept = filter_window(_frame(), "charttime", 10.0)
    # 5.0 was drawn inside and posted at 12.0 -> must be kept.
    assert kept["charttime"].to_list() == [1.0, 5.0, 9.0]


def test_window_drops_drawn_outside_even_if_posted_inside():
    kept = filter_window(_frame(), "charttime", 10.0)
    # 11.0 was drawn after the cut and posted at 10.0 -> must be dropped.
    assert 11.0 not in kept["charttime"].to_list()


def test_window_rejects_posting_time_column():
    with pytest.raises(LeakageError):
        filter_window(_frame(), "storetime", 10.0)


def test_observation_series_is_sorted_float64():
    times, values = to_observation_series(
        pl.DataFrame({"labresultoffset": [30, -60, 0], "valuenum": [3.0, 1.0, 2.0]}),
        "labresultoffset",
    )
    assert times.dtype == "float64"
    assert times.tolist() == [-60.0, 0.0, 30.0]
    assert values.tolist() == [1.0, 2.0, 3.0]


def test_duplicate_draws_are_averaged_and_counted():
    times = [0.0, 0.005, 4.0]
    values = [40.0, 60.0, 50.0]
    t, v = deduplicate_same_draw(times, values)
    assert t.tolist() == [0.0, 4.0]
    assert v.tolist() == [50.0, 50.0]
    assert duplicate_draw_count(times) == 1


def test_filter_window_requires_the_column():
    with pytest.raises(KeyError):
        filter_window(pl.DataFrame({"x": [1]}), "charttime", 5.0)
