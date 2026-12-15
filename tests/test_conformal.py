"""Conformal coverage and the finite-sample correction.

The finite-sample rank is the whole point: with nine calibration points, a nominal
90% interval can only be guaranteed at rank 9 of 9, and the naive empirical quantile
would under-cover. That is the regime a single-centre study actually operates in.
"""

from __future__ import annotations

import numpy as np
import pytest

from causal_validation.conformal import (
    attainable_level,
    conformal_quantile,
    interval,
    trajectory_intervals,
)


def test_finite_sample_rank_is_used():
    residuals = np.arange(1.0, 10.0)  # 1..9
    q = conformal_quantile(residuals, 0.90)
    # rank = ceil(10 * 0.9) = 9 -> the 9th smallest absolute residual
    assert q == pytest.approx(9.0)


def test_unattainable_level_returns_the_max():
    q = conformal_quantile([1.0, 2.0], 0.999)
    assert q == pytest.approx(2.0)


def test_half_width_converges_to_the_true_quantile():
    # Quantiles are taken over absolute residuals, so the target is the 90th
    # percentile of the half-normal, 1.6449 -- not the 1.2816 of the signed normal.
    rng = np.random.default_rng(0)
    q = conformal_quantile(rng.normal(size=5000), 0.90)
    assert 1.58 < q < 1.72


def test_empirical_coverage_on_synthetic_data():
    rng = np.random.default_rng(42)
    calib = rng.normal(size=1000)
    test = rng.normal(size=1000)
    q = conformal_quantile(calib, 0.90)
    covered = np.mean(np.abs(test) <= q)
    assert covered >= 0.87  # finite-sample slack


def test_interval_shape_and_ordering():
    iv = interval([1.0, 2.0], 0.5)
    assert iv.shape == (2, 2)
    assert np.all(iv[:, 1] > iv[:, 0])


def test_negative_half_width_rejected():
    with pytest.raises(ValueError):
        interval([1.0], -0.1)


def test_empty_residuals_rejected():
    with pytest.raises(ValueError, match="no finite"):
        conformal_quantile([np.nan], 0.9)


def test_horizons_are_calibrated_separately():
    residuals = {6.0: np.linspace(0.1, 1.0, 50), 24.0: np.linspace(0.1, 4.0, 50)}
    widths = trajectory_intervals(residuals, 0.9)
    assert widths[24.0] > widths[6.0]


def test_attainable_level():
    assert attainable_level(9) == pytest.approx(0.9)
    with pytest.raises(ValueError):
        attainable_level(0)
