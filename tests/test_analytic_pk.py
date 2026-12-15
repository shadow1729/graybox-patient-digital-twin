"""The Phase 1 exit gate: solver reproduces closed-form PK to <1e-6 relative error.

If the solver cannot reproduce an equation it already knows, no amount of neural
residual will make its patient predictions trustworthy.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from mechanistic_priors.analytic import (
    one_comp_bolus_concentration,
    one_comp_infusion_concentration,
    relative_error,
    two_comp_bolus_amounts,
)
from mechanistic_priors.heparin import HeparinModel, params_from_prior
from mechanistic_priors.solver import DoseSchedule, SolverConfig, simulate
from mechanistic_priors.vancomycin import VancomycinModel
from mechanistic_priors.vancomycin import params_from_prior as vanc_params

TOLERANCE = 1e-6

# Production tolerances (rtol=1e-6, atol=1e-8) are set for speed on real cohorts.
# The accuracy gate is checked at tighter tolerances so that the comparison is
# limited by the solver, not by the absolute error floor at the tail of the decay.
TIGHT = SolverConfig(rtol=1e-10, atol=1e-12)


def _linear_heparin(weight_kg: float = 70.0):
    """Heparin with saturable clearance switched off, so it is exactly linear."""
    return params_from_prior(weight_kg=weight_kg, vmax_u_per_h=0.0)


def test_one_compartment_bolus_matches_closed_form():
    vd = 0.06 * 70.0
    cl = 2.9
    dose = 5600.0
    params = _linear_heparin()
    model = HeparinModel()

    schedule = DoseSchedule(breakpoints=(0.0, 24.0), rates=(0.0,), boluses=((0.0, dose),))
    saveat = [0.0, 0.5, 2.0, 6.0, 12.0, 24.0]
    times, states = simulate(model, schedule, saveat, params, TIGHT)

    approx = states[:, 0] / vd
    exact = one_comp_bolus_concentration(times, dose, vd, cl)
    assert relative_error(approx, exact) < TOLERANCE


def test_one_compartment_infusion_matches_closed_form():
    vd = 0.06 * 70.0
    cl = 2.9
    rate = 1260.0  # U/h, 18 U/kg/h at 70 kg
    params = _linear_heparin()
    model = HeparinModel()

    schedule = DoseSchedule(breakpoints=(0.0, 24.0), rates=(rate,))
    saveat = [0.0, 0.25, 1.0, 3.0, 8.0, 24.0]
    times, states = simulate(model, schedule, saveat, params, TIGHT)

    approx = states[:, 0] / vd
    exact = one_comp_infusion_concentration(times, rate, vd, cl)
    assert relative_error(approx, exact) < TOLERANCE


def test_one_compartment_stop_after_infusion_matches_closed_form():
    vd = 0.06 * 70.0
    cl = 2.9
    rate = 1260.0
    duration = 6.0
    params = _linear_heparin()
    model = HeparinModel()

    schedule = DoseSchedule(breakpoints=(0.0, duration, 24.0), rates=(rate, 0.0))
    saveat = [0.0, 2.0, 6.0, 8.0, 12.0, 24.0]
    times, states = simulate(model, schedule, saveat, params, TIGHT)

    approx = states[:, 0] / vd
    exact = one_comp_infusion_concentration(times, rate, vd, cl, duration_h=duration)
    assert relative_error(approx, exact) < TOLERANCE


def test_superposition_holds_for_linear_system():
    """A linear PK system must satisfy bolus + infusion = combined."""
    params = _linear_heparin()
    model = HeparinModel()
    cfg = TIGHT
    saveat = [0.0, 1.0, 4.0, 12.0]
    bolus, rate = 4000.0, 1000.0

    only_bolus = simulate(
        model, DoseSchedule((0.0, 12.0), (0.0,), ((0.0, bolus),)), saveat, params, cfg
    )[1][:, 0]
    only_infusion = simulate(
        model, DoseSchedule((0.0, 12.0), (rate,)), saveat, params, cfg
    )[1][:, 0]
    both = simulate(
        model, DoseSchedule((0.0, 12.0), (rate,), ((0.0, bolus),)), saveat, params, cfg
    )[1][:, 0]

    assert relative_error(both, only_bolus + only_infusion) < TOLERANCE


def test_two_compartment_bolus_matches_closed_form(vancomycin_params):
    dose = 1050.0  # mg
    model = VancomycinModel()
    schedule = DoseSchedule(breakpoints=(0.0, 24.0), rates=(0.0,), boluses=((0.0, dose),))
    saveat = [0.0, 1.0, 4.0, 8.0, 12.0, 24.0]
    times, states = simulate(model, schedule, saveat, vancomycin_params, TIGHT)

    exact_a1, exact_a2 = two_comp_bolus_amounts(
        times,
        dose,
        float(vancomycin_params.v1_l),
        float(vancomycin_params.v2_l),
        float(vancomycin_params.cl_l_per_h),
        float(vancomycin_params.q_l_per_h),
    )
    assert relative_error(states[:, 0], exact_a1) < TOLERANCE
    assert relative_error(states[:, 1], exact_a2) < TOLERANCE


def test_two_compartment_initial_condition_is_exact(vancomycin_params):
    """At t=0 the whole dose must be in the central compartment."""
    dose = 1050.0
    model = VancomycinModel()
    schedule = DoseSchedule((0.0, 1.0), (0.0,), ((0.0, dose),))
    _, states = simulate(model, schedule, [0.0], vancomycin_params, SolverConfig())
    assert states[0, 0] == pytest.approx(dose, rel=1e-12)
    assert states[0, 1] == pytest.approx(0.0, abs=1e-12)


def test_two_compartment_mass_conserved_without_elimination():
    params = vanc_params(weight_kg=70.0, cl_l_per_h=0.0)
    model = VancomycinModel()
    dose = 1000.0
    schedule = DoseSchedule((0.0, 24.0), (0.0,), ((0.0, dose),))
    _, states = simulate(model, schedule, [0.0, 6.0, 24.0], params, SolverConfig())
    total = states[:, 0] + states[:, 1]
    assert np.allclose(total, dose, rtol=0, atol=1e-8)


def test_aptt_baseline_is_recovered_without_drug():
    params = params_from_prior(70.0)
    model = HeparinModel()
    schedule = DoseSchedule((0.0, 48.0), (0.0,))
    _, states = simulate(model, schedule, [0.0, 24.0, 48.0], params, SolverConfig())
    assert np.allclose(states[:, 1], 30.0, atol=1e-6)
    assert jnp.all(states[:, 0] == 0.0)
