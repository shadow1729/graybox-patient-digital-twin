"""Stabilized inverse-probability-of-treatment weights for the titration process.

Clinicians titrate heparin in response to the aPTT, so treatment assignment is
confounded by the very state the model is trying to explain. Longitudinal stabilized
IPTW reweights each decision so the weighted pseudo-population has dose changes
independent of the prior response.

Stabilized weights:

    w_i = P(A = a_i) / P(A = a_i | history)

are preferred to raw inverse weights because their mean is near 1 and their variance
is far smaller, which keeps the effective sample size usable.

This module computes weights. It does not estimate the propensity model: that needs
the cohort and a prespecified feature set, and pretending otherwise in a scaffold
would be misleading.
"""

from __future__ import annotations

import numpy as np


def stabilized_weights(
    treatment: np.ndarray,
    propensity: np.ndarray,
    *,
    clip: float = 0.05,
) -> np.ndarray:
    """Stabilized IPTW weights for a binary treatment.

    Args:
        treatment: 0/1 array of observed dose-change decisions.
        propensity: P(treatment = 1 | history) from the propensity model.
        clip: lower bound on the propensity, to bound the weight variance.

    Returns:
        Weight per observation, mean approximately 1.
    """
    a = np.asarray(treatment, dtype=np.float64)
    p = np.asarray(propensity, dtype=np.float64)
    if a.shape != p.shape:
        raise ValueError("treatment and propensity must share a shape")
    if not np.all((a == 0) | (a == 1)):
        raise ValueError("treatment must be binary")
    if not 0.0 < clip < 0.5:
        raise ValueError("clip must be in (0, 0.5)")
    if np.any(p <= 0) or np.any(p >= 1):
        raise ValueError("propensity must be strictly inside (0, 1)")

    p = np.clip(p, clip, 1.0 - clip)
    marginal = float(np.mean(a))
    numerator = np.where(a == 1, marginal, 1.0 - marginal)
    denominator = np.where(a == 1, p, 1.0 - p)
    return numerator / denominator


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish effective sample size ``(sum w)^2 / sum w^2``.

    If this collapses relative to ``n``, the weights are unstable and the causal
    estimate is driven by a handful of patients. Report it next to every IPTW result.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        raise ValueError("empty weights")
    if np.any(w < 0):
        raise ValueError("weights must be non-negative")
    denom = float(np.sum(w**2))
    if denom == 0:
        raise ValueError("all weights are zero")
    return float(np.sum(w) ** 2 / denom)


def weight_diagnostics(weights: np.ndarray) -> dict[str, float]:
    w = np.asarray(weights, dtype=np.float64)
    return {
        "n": float(w.size),
        "mean": float(np.mean(w)),
        "max": float(np.max(w)),
        "cv": float(np.std(w) / np.mean(w)) if np.mean(w) > 0 else float("inf"),
        "effective_n": effective_sample_size(w),
    }
