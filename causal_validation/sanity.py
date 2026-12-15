"""Physiological sanity and mass-balance checks.

The evaluation asks for a "zero physiological violation rate" over a counterfactual dose
grid. That claim is only meaningful if the checks are concrete, so each one below is
a falsifiable predicate with a named failure mode:

* non-negativity: a concentration, amount or aPTT below zero is impossible.
* mass balance: with elimination switched off, total drug must be conserved exactly.
* observation plausibility: aPTT below the assay floor is a solver artefact, not a
  patient.
"""

from __future__ import annotations

import numpy as np


def non_negativity_violations(trajectory: np.ndarray, tolerance: float = 1e-9) -> int:
    """Count state samples below zero beyond ``tolerance``."""
    y = np.asarray(trajectory, dtype=np.float64)
    if y.size == 0:
        raise ValueError("empty trajectory")
    return int(np.sum(y < -tolerance))


def mass_balance_error(
    states: np.ndarray,
    initial_total: float,
    *,
    compartments: tuple[int, ...] = (0, 1),
) -> float:
    """Worst absolute deviation of the compartment total from ``initial_total``.

    Only valid when elimination is disabled; with clearance on, mass is *supposed* to
    leave the system.
    """
    y = np.asarray(states, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError("states must be (n_times, n_states)")
    total = y[:, list(compartments)].sum(axis=1)
    return float(np.max(np.abs(total - initial_total)))


def relative_mass_error(
    states: np.ndarray,
    initial_total: float,
    *,
    compartments: tuple[int, ...] = (0, 1),
) -> float:
    if initial_total <= 0:
        raise ValueError("initial_total must be positive")
    return mass_balance_error(states, initial_total, compartments=compartments) / initial_total


def trajectory_report(
    trajectory: np.ndarray, *, response_index: int = 1, response_floor: float = 0.0
) -> dict[str, object]:
    """One-row summary used in the sanity table."""
    y = np.asarray(trajectory, dtype=np.float64)
    finite = np.all(np.isfinite(y))
    return {
        "n_samples": int(y.shape[0]) if y.ndim == 2 else int(y.size),
        "all_finite": bool(finite),
        "negative_states": non_negativity_violations(y),
        "response_below_floor": int(np.sum(y[:, response_index] < response_floor))
        if y.ndim == 2
        else int(np.sum(y[response_index] < response_floor)),
    }


def violates_sanity(report: dict[str, object]) -> bool:
    """Boolean used by the counterfactual grid: any violation fails the trajectory."""
    return (
        not report.get("all_finite", False)
        or int(report.get("negative_states", 1)) > 0
        or int(report.get("response_below_floor", 1)) > 0
    )
