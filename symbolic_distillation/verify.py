"""Fidelity and plausibility checks for distilled equations.

The distillation gate: the distilled symbolic equation must be clinically
interpretable **and** retain >=95% of the full twin's accuracy. Both halves are
tested here, because a beautiful equation that loses accuracy is a loss, and an
accurate equation nobody believes is a press release.
"""

from __future__ import annotations

import numpy as np

FIDELITY_THRESHOLD = 0.95


def r2_score(predicted: object, observed: object) -> float:
    p = np.asarray(predicted, dtype=np.float64)
    o = np.asarray(observed, dtype=np.float64)
    if p.shape != o.shape:
        raise ValueError("shape mismatch")
    if p.size < 2:
        raise ValueError("need at least two points")
    ss_res = float(np.sum((o - p) ** 2))
    ss_tot = float(np.sum((o - np.mean(o)) ** 2))
    if ss_tot == 0.0:
        raise ValueError("observed values have no variance")
    return 1.0 - ss_res / ss_tot


def fidelity(
    full_model_prediction: object, distilled_prediction: object, observed: object
) -> dict[str, float]:
    """Compare a distilled equation against the full residual network.

    ``retained_accuracy`` is the ratio of R^2 values. A value >= 0.95 satisfies the
    plan's gate; below 0.80 the distillation has thrown away the signal.
    """
    full_r2 = r2_score(full_model_prediction, observed)
    distilled_r2 = r2_score(distilled_prediction, observed)
    if full_r2 <= 0:
        retained = float("-inf")
    else:
        retained = distilled_r2 / full_r2
    return {
        "full_r2": full_r2,
        "distilled_r2": distilled_r2,
        "retained_accuracy": retained,
    }


def retains_accuracy(report: dict[str, float], threshold: float = FIDELITY_THRESHOLD) -> bool:
    return bool(report["retained_accuracy"] >= threshold)


def coefficient_plausibility(coefficients: dict[str, float]) -> dict[str, object]:
    """Flag non-physiological signs on named coefficients.

    Only the checks with an unambiguous clinical direction are encoded. Anything
    requiring judgement is reported as ``needs_review`` rather than guessed.
    """
    expected_sign = {
        "crp": 1.0,          # inflammation increases heparin resistance
        "fibrinogen": 1.0,
        "antithrombin": -1.0,  # depletion reduces heparin effect
        "creatinine": 1.0,   # worse renal function, slower vancomycin clearance
    }
    flags: dict[str, object] = {}
    for name, coefficient in coefficients.items():
        if coefficient == 0:
            flags[name] = "zero"
            continue
        sign = 1.0 if coefficient > 0 else -1.0
        if name in expected_sign:
            flags[name] = "consistent" if sign == expected_sign[name] else "contradicts_prior"
        else:
            flags[name] = "needs_review"
    return flags
