"""Lab observation loading, indexed strictly by blood draw time.

A failure mode this module exists to prevent: in MIMIC-IV ``storetime`` (result posting) can lag
``charttime`` (draw) by one to four hours. Fitting on posting time leaks future
information into the past and destroys dose-response causality. This module makes
the correct column the only reachable one.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import polars as pl

# The column that must be used, per source.
DRAW_TIME_COLUMN: Final[dict[str, str]] = {
    "mimic": "charttime",
    "eicu": "labresultoffset",
}

# Columns that must never be used as the observation time.
FORBIDDEN_TIME_COLUMNS: Final[frozenset[str]] = frozenset({"storetime", "charttime_posted"})


class LeakageError(ValueError):
    """Raised when an observation is aligned to result-posting time."""


def resolve_time_column(source: str) -> str:
    """Return the draw-time column for ``source``."""
    try:
        return DRAW_TIME_COLUMN[source]
    except KeyError as exc:
        raise KeyError(f"unknown source {source!r}; expected one of {sorted(DRAW_TIME_COLUMN)}") from exc


def assert_draw_time(time_column: str) -> None:
    """Refuse any column that represents result posting rather than draw."""
    if time_column in FORBIDDEN_TIME_COLUMNS:
        raise LeakageError(
            f"{time_column!r} is result-posting time, not blood draw time; "
            "using it leaks future information into the past"
        )


def filter_window(
    frame: pl.DataFrame,
    time_column: str,
    t_end_h: float,
    *,
    t_start_h: float = 0.0,
) -> pl.DataFrame:
    """Keep observations drawn inside ``[t_start_h, t_end_h]``.

    The cut is applied to the draw time only. A row whose result was posted after
    the window closes but drawn inside it is kept; a row drawn after the window is
    dropped regardless of when it was posted.
    """
    assert_draw_time(time_column)
    if t_end_h < t_start_h:
        raise ValueError("t_end_h must be >= t_start_h")
    if time_column not in frame.columns:
        raise KeyError(f"{time_column!r} not in frame columns {frame.columns}")

    return frame.filter(
        (pl.col(time_column) >= t_start_h) & (pl.col(time_column) <= t_end_h)
    ).sort(time_column)


def to_observation_series(
    frame: pl.DataFrame,
    time_column: str,
    value_column: str = "valuenum",
    *,
    drop_missing: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(times_h, values)`` as float64 arrays, ascending in time."""
    assert_draw_time(time_column)
    if time_column not in frame.columns or value_column not in frame.columns:
        raise KeyError(f"frame must contain {time_column!r} and {value_column!r}")

    selected = frame.select([time_column, value_column])
    if drop_missing:
        selected = selected.drop_nulls()
    selected = selected.sort(time_column)

    times = selected[time_column].to_numpy().astype(np.float64)
    values = selected[value_column].to_numpy().astype(np.float64)
    return times, values


def deduplicate_same_draw(
    times_h: np.ndarray, values: np.ndarray, tolerance_h: float = 1.0 / 60.0
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse repeat results drawn within ``tolerance_h`` of each other.

    Duplicate draws happen when a lab is re-run. Averaging is the least surprising
    choice and keeps the observation noise model honest; the count is reported by
    :func:`duplicate_draw_count`.
    """
    times_h = np.asarray(times_h, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if times_h.size == 0:
        return times_h, values

    keep_t, keep_v = [times_h[0]], [values[0]]
    for t, v in zip(times_h[1:], values[1:], strict=True):
        if t - keep_t[-1] <= tolerance_h:
            keep_v[-1] = 0.5 * (keep_v[-1] + v)
        else:
            keep_t.append(t)
            keep_v.append(v)
    return np.asarray(keep_t), np.asarray(keep_v)


def duplicate_draw_count(
    times_h: np.ndarray, tolerance_h: float = 1.0 / 60.0
) -> int:
    times_h = np.asarray(times_h, dtype=np.float64)
    if times_h.size < 2:
        return 0
    return int(np.sum(np.diff(times_h) <= tolerance_h))
