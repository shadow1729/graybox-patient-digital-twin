"""Sign consistency of the dose response.

Confounding by indication makes the *wrong* model look better in hindsight, so this
check cannot be replaced by a fit metric. The heparin test asserts the physical
direction; the inverted-model test asserts the penalty actually fires.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from causal_validation.monotonicity import (
    check_monotone,
    dose_response_jacobian,
    monotonicity_penalty,
    sweep_monotonicity,
)
from mechanistic_priors.heparin import HeparinModel, params_from_prior


def _state(params, amount: float = 3000.0):
    y0 = HeparinModel().initial_state(params)
    return y0.at[0].set(jnp.asarray(amount, dtype=jnp.float64))


def test_heparin_dose_response_is_positive(heparin_params):
    y = _state(heparin_params)
    jac = dose_response_jacobian(HeparinModel(), y, heparin_params)
    assert float(jac[1]) > 0.0
    assert float(monotonicity_penalty(jac, response_index=1)) == pytest.approx(0.0)


def test_check_monotone_reports_consistency(heparin_params):
    report = check_monotone(HeparinModel(), _state(heparin_params), heparin_params)
    assert report["monotone"] is True
    assert report["derivative"] > 0.0


def test_inverted_potency_is_penalized():
    """A model where more drug lowers aPTT must be flagged, not fitted."""
    params = params_from_prior(70.0, emax=-2.0)
    y = _state(params)
    jac = dose_response_jacobian(HeparinModel(), y, params)
    assert float(jac[1]) < 0.0
    assert float(monotonicity_penalty(jac, response_index=1)) > 0.0


def test_sweep_over_states(heparin_params):
    amounts = np.linspace(0.0, 8000.0, 32)
    states = jnp.stack(
        [HeparinModel().initial_state(heparin_params).at[0].set(a) for a in amounts]
    )
    report = sweep_monotonicity(HeparinModel(), states, heparin_params)
    assert report["n_states"] == 32
    assert report["fraction_monotone"] == pytest.approx(1.0)
    assert report["worst_violation"] == pytest.approx(0.0)


def test_zero_drug_has_zero_drive():
    params = params_from_prior(70.0)
    y = HeparinModel().initial_state(params)
    # At zero concentration the Hill term is exactly zero, so the derivative of the
    # response with respect to dose is zero but never negative.
    jac = dose_response_jacobian(HeparinModel(), y, params)
    assert float(jac[1]) >= 0.0
