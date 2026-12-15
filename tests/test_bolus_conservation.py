"""Bolus conservation and the impulse limit.

Two independent guarantees:

1. With elimination disabled, a bolus can never create or destroy drug.
2. Modelling a bolus as a very short infusion converges to the exact impulse as the
   duration shrinks -- which is what licenses the differentiable ``rollout`` used in
   training to stand in for the exact ``simulate`` used in reporting.
"""

from __future__ import annotations

import numpy as np
import pytest

from mechanistic_priors.analytic import relative_error
from mechanistic_priors.heparin import HeparinModel, params_from_prior
from mechanistic_priors.solver import DoseSchedule, SolverConfig, rollout, simulate
from mechanistic_priors.vancomycin import VancomycinModel
from mechanistic_priors.vancomycin import params_from_prior as vanc_params


def test_bolus_is_conserved_without_elimination():
    params = params_from_prior(70.0, cl_lin_l_per_h=0.0, vmax_u_per_h=0.0)
    model = HeparinModel()
    dose = 5600.0
    schedule = DoseSchedule((0.0, 24.0), (0.0,), ((0.0, dose),))
    _, states = simulate(model, schedule, [0.0, 1.0, 6.0, 24.0], params, SolverConfig())
    assert np.allclose(states[:, 0], dose, rtol=0, atol=1e-8)


def test_infusion_plus_bolus_total_is_exact():
    """Amount delivered equals rate x duration plus bolus, with no losses."""
    params = params_from_prior(70.0, cl_lin_l_per_h=0.0, vmax_u_per_h=0.0)
    model = HeparinModel()
    dose, rate = 3000.0, 800.0
    schedule = DoseSchedule((0.0, 12.0), (rate,), ((0.0, dose),))
    _, states = simulate(model, schedule, [12.0], params, SolverConfig())
    expected = dose + rate * 12.0
    assert states[0, 0] == pytest.approx(expected, rel=1e-10)


def test_impulse_limit_of_finite_infusion():
    """A 1-minute bolus must reproduce the instantaneous impulse."""
    params = params_from_prior(70.0)
    model = HeparinModel()
    dose = 5600.0
    saveat = [0.5, 1.0, 3.0, 6.0]

    impulse = simulate(
        model,
        DoseSchedule((0.0, 6.0), (0.0,), ((0.0, dose),)),
        saveat,
        params,
        SolverConfig(),
    )[1]

    # A 3.6-second infusion delivering the same 5600 U.
    duration = 1.0e-3
    finite = rollout(
        model,
        DoseSchedule((0.0, duration, 6.0), (dose / duration, 0.0)),
        saveat,
        params,
        SolverConfig(),
    )

    assert relative_error(finite[:, 0], impulse[:, 0]) < 5e-3


def test_bolus_after_start_is_not_double_counted():
    params = params_from_prior(70.0, cl_lin_l_per_h=0.0, vmax_u_per_h=0.0)
    model = HeparinModel()
    schedule = DoseSchedule((0.0, 10.0), (0.0,), ((2.0, 1000.0), (5.0, 500.0)))
    _, states = simulate(model, schedule, [2.0, 5.0, 10.0], params, SolverConfig())
    assert states[0, 0] == pytest.approx(1000.0, rel=1e-12)
    assert states[1, 0] == pytest.approx(1500.0, rel=1e-12)
    assert states[2, 0] == pytest.approx(1500.0, rel=1e-12)


def test_vancomycin_bolus_conserved_without_clearance():
    params = vanc_params(weight_kg=70.0, cl_l_per_h=0.0)
    model = VancomycinModel()
    dose = 1200.0
    schedule = DoseSchedule((0.0, 24.0), (0.0,), ((0.0, dose),))
    _, states = simulate(model, schedule, [0.0, 12.0, 24.0], params, SolverConfig())
    assert np.allclose(states.sum(axis=1), dose, rtol=0, atol=1e-8)


def test_schedule_rejects_bad_shapes():
    with pytest.raises(ValueError, match="at least two breakpoints"):
        DoseSchedule((0.0,), ())
    with pytest.raises(ValueError, match="one entry per interval"):
        DoseSchedule((0.0, 1.0, 2.0), (1.0,))
    with pytest.raises(ValueError, match="strictly increasing"):
        DoseSchedule((0.0, 2.0, 1.0), (1.0, 1.0))


def test_saveat_outside_window_is_rejected():
    model = HeparinModel()
    params = params_from_prior(70.0)
    with pytest.raises(ValueError, match="inside the schedule window"):
        simulate(model, DoseSchedule((0.0, 1.0), (0.0,)), [2.0], params, SolverConfig())
