"""float64 is mandatory, so it is enforced by tests rather than by hope.

A fatal mistake in this class of project: float32 ODE integration of bolus impulses either stalls
a stiff solver or silently accumulates drift. If these tests ever fail, every
downstream number is suspect.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from mechanistic_priors.heparin import HeparinModel, params_from_prior
from mechanistic_priors.solver import (
    DoseSchedule,
    SolverConfig,
    assert_float64,
    simulate,
)


def test_jax_is_configured_for_float64():
    assert jnp.ones(3).dtype == jnp.float64
    assert jnp.float64(1.0).dtype == jnp.dtype("float64")


def test_assert_float64_rejects_float32():
    with pytest.raises(TypeError, match="float64"):
        assert_float64(jnp.ones(2, dtype=jnp.float32))


def test_assert_float64_rejects_integers():
    with pytest.raises(TypeError, match="floating-point"):
        assert_float64(jnp.arange(3))


def test_simulated_trajectory_is_float64():
    model = HeparinModel()
    params = params_from_prior(70.0)
    schedule = DoseSchedule(
        breakpoints=(0.0, 6.0, 24.0), rates=(1200.0, 0.0), boluses=((0.0, 5600.0),)
    )
    times, states = simulate(
        model, schedule, [0.0, 1.0, 6.0, 12.0, 24.0], params, SolverConfig()
    )
    assert states.dtype == np.float64
    assert times.dtype == np.float64
    assert np.all(np.isfinite(states))


def test_solver_config_rejects_unknown_method():
    with pytest.raises(ValueError, match="unknown solver"):
        SolverConfig(method="euler_forward").solver()
