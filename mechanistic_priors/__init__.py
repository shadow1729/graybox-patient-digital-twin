"""Mechanistic PK/PD priors for the gray-box twin.

Public surface:

* :mod:`mechanistic_priors.solver` -- float64, event-split Diffrax integration
* :mod:`mechanistic_priors.heparin` -- primary wedge (1-compartment + aPTT PD)
* :mod:`mechanistic_priors.vancomycin` -- backup wedge (2-compartment + CrCl)
* :mod:`mechanistic_priors.analytic` -- closed forms used as ground truth
* :mod:`mechanistic_priors.ekf` -- online state assimilation
"""

from .analytic import (
    one_comp_bolus_concentration,
    one_comp_infusion_concentration,
    relative_error,
    two_comp_bolus_amounts,
    two_comp_bolus_concentration,
)
from .ekf import GaussianState, assimilate, predict, update
from .heparin import HeparinModel, HeparinParams, params_from_prior, time_in_therapeutic_range
from .solver import (
    DTYPE,
    DoseSchedule,
    SolverConfig,
    assert_float64,
    bolus_then_infusion,
    constant_infusion_schedule,
    simulate,
    solve_interval,
)
from .vancomycin import (
    VancomycinModel,
    VancomycinParams,
    cockcroft_gault_crcl,
)
from .vancomycin import params_from_prior as vancomycin_params_from_prior

__all__ = [
    "DTYPE",
    "DoseSchedule",
    "GaussianState",
    "HeparinModel",
    "HeparinParams",
    "SolverConfig",
    "VancomycinModel",
    "VancomycinParams",
    "assert_float64",
    "assimilate",
    "bolus_then_infusion",
    "cockcroft_gault_crcl",
    "constant_infusion_schedule",
    "one_comp_bolus_concentration",
    "one_comp_infusion_concentration",
    "params_from_prior",
    "predict",
    "relative_error",
    "simulate",
    "solve_interval",
    "time_in_therapeutic_range",
    "two_comp_bolus_amounts",
    "two_comp_bolus_concentration",
    "update",
    "vancomycin_params_from_prior",
]
