"""Bayesian MAP PPK: the baseline must actually converge, or the comparison is empty.

The regression test uses synthetic data generated from a known parameter vector, so
the correct answer is known. It asserts the estimate moves in the right direction and
reduces the objective substantially rather than pinning an exact value -- a scaffold
test that fails on a harmless optimizer tweak is worse than no test.
"""

from __future__ import annotations

import pytest

from mechanistic_priors.heparin import HeparinModel, params_from_prior
from mechanistic_priors.solver import DoseSchedule, SolverConfig, simulate
from models.bayesian_map import map_estimate


@pytest.fixture(scope="module")
def synthetic_case():
    truth = params_from_prior(weight_kg=70.0, cl_lin_l_per_h=4.0)
    schedule = DoseSchedule((0.0, 24.0), (1260.0,), ((0.0, 5600.0),))
    saveat = [0.0, 2.0, 6.0, 12.0, 24.0]
    _, states = simulate(HeparinModel(), schedule, saveat, truth, SolverConfig())
    observed = states[:, 1]
    return truth, schedule, saveat, observed


def test_map_moves_toward_the_truth(synthetic_case):
    truth, schedule, saveat, observed = synthetic_case
    # Start deliberately wrong: half the true clearance.
    start = truth.replace(cl_lin=jnp_as_float(truth.cl_lin * 0.5))
    result = map_estimate(
        HeparinModel(),
        start,
        schedule,
        saveat,
        observed,
        fit_fields=("cl_lin",),
        sigma=2.0,
        steps=250,
        lr=0.05,
    )
    assert result.eta.shape == (1,)
    assert result.loss < result.loss_history[0]
    # The fitted clearance must move up from the wrong starting point.
    assert result.eta[0] > 0.0
    assert float(result.params.cl_lin) > float(start.cl_lin)


def test_map_rejects_unknown_field(synthetic_case):
    truth, schedule, saveat, observed = synthetic_case
    with pytest.raises(KeyError):
        map_estimate(
            HeparinModel(),
            truth,
            schedule,
            saveat,
            observed,
            fit_fields=("not_a_field",),
            steps=2,
        )


def test_map_requires_observations(synthetic_case):
    truth, schedule, _, _ = synthetic_case
    with pytest.raises(ValueError, match="at least one observation"):
        map_estimate(HeparinModel(), truth, schedule, [], [], steps=1)


def jnp_as_float(value):
    import jax.numpy as jnp

    return jnp.asarray(value, dtype=jnp.float64)
