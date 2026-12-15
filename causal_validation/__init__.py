"""Causal validation: is the twin identifying mechanism, or memorizing titration?

Four independent checks, each targeting a distinct failure mode:

* :mod:`causal_validation.monotonicity` -- sign inversion from confounding by indication
* :mod:`causal_validation.iptw` -- time-varying treatment assignment
* :mod:`causal_validation.dose_shift` -- the decisive counterfactual extrapolation test
* :mod:`causal_validation.conformal` -- calibrated, finite-sample uncertainty
* :mod:`causal_validation.sanity` -- physiological impossibility
"""

from .conformal import (
    attainable_level,
    conformal_quantile,
    interval,
    trajectory_intervals,
)
from .dose_shift import (
    abrupt_intervention_windows,
    counterfactual_schedules,
    masked_error,
    shift_schedule,
)
from .iptw import effective_sample_size, stabilized_weights, weight_diagnostics
from .metrics import (
    calibration_slope,
    empirical_coverage,
    mape,
    rmse,
    subgroup_report,
    time_in_therapeutic_range,
)
from .monotonicity import (
    check_monotone,
    dose_response_jacobian,
    monotonicity_penalty,
    sweep_monotonicity,
)
from .sanity import (
    mass_balance_error,
    non_negativity_violations,
    relative_mass_error,
    trajectory_report,
    violates_sanity,
)

__all__ = [
    "abrupt_intervention_windows",
    "attainable_level",
    "calibration_slope",
    "check_monotone",
    "conformal_quantile",
    "counterfactual_schedules",
    "dose_response_jacobian",
    "effective_sample_size",
    "empirical_coverage",
    "interval",
    "mape",
    "masked_error",
    "mass_balance_error",
    "monotonicity_penalty",
    "non_negativity_violations",
    "relative_mass_error",
    "rmse",
    "shift_schedule",
    "stabilized_weights",
    "subgroup_report",
    "sweep_monotonicity",
    "time_in_therapeutic_range",
    "trajectory_intervals",
    "trajectory_report",
    "violates_sanity",
    "weight_diagnostics",
]
