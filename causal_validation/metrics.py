"""Error, therapeutic-range and calibration metrics.

All metrics are computed at fixed prediction horizons so the paper table cannot
quietly compare different windows. Missing values are never imputed: a NaN in the
input propagates and is reported, because silently dropping it inflates accuracy.
"""

from __future__ import annotations

import numpy as np


def rmse(predicted: object, observed: object) -> float:
    p = np.asarray(predicted, dtype=np.float64)
    o = np.asarray(observed, dtype=np.float64)
    if p.shape != o.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {o.shape}")
    if p.size == 0:
        raise ValueError("empty input")
    return float(np.sqrt(np.mean((p - o) ** 2)))


def mape(predicted: object, observed: object, *, epsilon: float = 1e-8) -> float:
    """Mean absolute percentage error.

    Observations closer to zero than ``epsilon`` are excluded rather than allowed to
    dominate: aPTT and creatinine never legitimately approach zero, so a near-zero
    denominator means a data error.
    """
    p = np.asarray(predicted, dtype=np.float64)
    o = np.asarray(observed, dtype=np.float64)
    if p.shape != o.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {o.shape}")
    mask = np.abs(o) > epsilon
    if not np.any(mask):
        raise ValueError("no observable values above epsilon")
    return float(np.mean(np.abs((p[mask] - o[mask]) / o[mask])) * 100.0)


def time_in_therapeutic_range(values: object, low: float, high: float) -> float:
    """Fraction of samples inside ``[low, high]``."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        raise ValueError("empty input")
    if low > high:
        raise ValueError("low must be <= high")
    return float(np.mean((v >= low) & (v <= high)))


def empirical_coverage(intervals: np.ndarray, observed: object) -> float:
    """Fraction of observations inside ``[lower, upper]``.

    ``intervals`` has shape ``(n, 2)``: column 0 lower, column 1 upper.
    """
    intervals = np.asarray(intervals, dtype=np.float64)
    o = np.asarray(observed, dtype=np.float64)
    if intervals.ndim != 2 or intervals.shape[1] != 2:
        raise ValueError("intervals must have shape (n, 2)")
    if intervals.shape[0] != o.shape[0]:
        raise ValueError("interval and observation counts differ")
    lower, upper = intervals[:, 0], intervals[:, 1]
    if np.any(upper < lower):
        raise ValueError("upper bound below lower bound")
    return float(np.mean((o >= lower) & (o <= upper)))


def calibration_slope(predicted: object, observed: object) -> float:
    """Least-squares slope of observed on predicted.

    A perfectly calibrated forecaster has slope 1. Slope < 1 means the model is
    over-dispersed; slope > 1 means under-dispersed.
    """
    p = np.asarray(predicted, dtype=np.float64)
    o = np.asarray(observed, dtype=np.float64)
    if p.size < 2:
        raise ValueError("need at least two points")
    if np.allclose(p, p[0]):
        raise ValueError("predicted values have no variance")
    design = np.column_stack([p, np.ones_like(p)])
    slope, _ = np.linalg.lstsq(design, o, rcond=None)[0]
    return float(slope)


def subgroup_report(
    predicted: object,
    observed: object,
    groups: object,
    *,
    name: str = "group",
) -> list[dict[str, object]]:
    """Per-subgroup RMSE and calibration, never pooled into one number."""
    p = np.asarray(predicted, dtype=np.float64)
    o = np.asarray(observed, dtype=np.float64)
    g = np.asarray(groups)
    if not (p.shape == o.shape == g.shape):
        raise ValueError("predicted, observed and groups must share a shape")

    rows = []
    for value in np.unique(g):
        mask = g == value
        row = {
            name: value,
            "n": int(mask.sum()),
            "rmse": rmse(p[mask], o[mask]),
        }
        try:
            row["calibration_slope"] = calibration_slope(p[mask], o[mask])
        except ValueError:
            row["calibration_slope"] = None
        rows.append(row)
    return rows
