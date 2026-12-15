"""Split conformal prediction intervals for dynamic trajectories.

The FDA/EMA 2026 Good AI Practice principles require calibrated uncertainty, not
bare point predictions. Split conformal is the right tool here because it needs no
distributional assumption and its coverage guarantee is finite-sample.

The finite-sample correction matters and is easy to get wrong: with ``n``
calibration residuals, the ``1 - alpha`` quantile is taken at
``ceil((n + 1) * (1 - alpha)) / n``, not at the empirical ``1 - alpha`` quantile.
Using the naive quantile silently under-covers in small cohorts, which is exactly
the regime a single-centre ICU study is in.
"""

from __future__ import annotations

import numpy as np


def conformal_quantile(residuals: object, level: float) -> float:
    """Finite-sample corrected quantile of absolute residuals.

    Args:
        residuals: signed residuals on the calibration split.
        level: target coverage, e.g. ``0.90``.

    Returns:
        The half-width of the interval.
    """
    r = np.abs(np.asarray(residuals, dtype=np.float64))
    r = r[np.isfinite(r)]
    n = r.size
    if n == 0:
        raise ValueError("no finite calibration residuals")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")

    rank = int(np.ceil((n + 1) * level))
    if rank > n:
        # Coverage of ``level`` is not attainable with this many points; return the
        # largest observed residual and let the caller report the shortfall.
        return float(np.max(r))
    return float(np.sort(r)[rank - 1])


def interval(prediction: object, half_width: float) -> np.ndarray:
    """Symmetric interval ``[pred - q, pred + q]`` with shape ``(n, 2)``."""
    p = np.asarray(prediction, dtype=np.float64)
    if half_width < 0:
        raise ValueError("half_width must be non-negative")
    return np.column_stack([p - half_width, p + half_width])


def trajectory_intervals(
    residuals_by_horizon: dict[float, np.ndarray],
    level: float,
) -> dict[float, float]:
    """One conformal half-width per prediction horizon.

    Horizons are calibrated separately on purpose: uncertainty at 24 h is not the
    uncertainty at 6 h, and pooling them produces intervals that are too wide early
    and too narrow late.
    """
    return {
        float(horizon): conformal_quantile(residuals, level)
        for horizon, residuals in residuals_by_horizon.items()
    }


def attainable_level(n: int) -> float:
    """Largest coverage guaranteed with ``n`` calibration points (finite-sample)."""
    if n < 1:
        raise ValueError("need at least one calibration point")
    return n / (n + 1)
