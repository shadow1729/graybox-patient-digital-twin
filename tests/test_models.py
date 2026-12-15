"""Model composition, prior anchoring and the ablation registry.

The most important test here is the identity check: with the residual switched off,
the gray-box model must reproduce the mechanistic model exactly. If that identity ever
breaks, the gray-box claim is meaningless.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mechanistic_priors.heparin import HeparinModel, params_from_prior
from mechanistic_priors.solver import DoseSchedule, SolverConfig, simulate
from models.graybox_ude import GrayBoxUDE, UDEArgs, log_prior_penalty, total_objective
from models.pikan import ChebyKANLayer, KANResidual, chebyshev_basis
from models.population_ppk import StaticPopulationPPK
from models.registry import describe, get, ladder
from models.residual import ResidualMLP


def test_residual_starts_near_zero():
    residual = ResidualMLP(in_dim=4, out_dim=2, hidden=16, layers=2, key=jax.random.PRNGKey(0))
    out = residual(jnp.zeros(4, dtype=jnp.float64))
    assert out.shape == (2,)
    assert np.all(np.abs(np.asarray(out)) < 1e-2)


def test_nonneg_residual_cannot_return_negative():
    residual = ResidualMLP(
        in_dim=3, out_dim=2, hidden=8, layers=1, nonneg=True, key=jax.random.PRNGKey(1)
    )
    out = residual(jnp.asarray([1.0, -2.0, 0.5], dtype=jnp.float64))
    assert np.all(np.asarray(out) >= 0.0)


def test_graybox_equals_mechanistic_when_residual_is_off(heparin_params):
    model = GrayBoxUDE(
        HeparinModel(), n_covariate=3, hidden=8, layers=1, key=jax.random.PRNGKey(0)
    )
    model = eqx.tree_at(lambda m: m.residual.out_scale, model, jnp.asarray(0.0, dtype=jnp.float64))

    schedule = DoseSchedule((0.0, 12.0), (1200.0,), ((0.0, 5000.0),))
    saveat = [0.0, 1.0, 6.0, 12.0]

    physical = simulate(HeparinModel(), schedule, saveat, heparin_params, SolverConfig())[1]
    args = UDEArgs(mech=heparin_params, covariates=jnp.zeros(3, dtype=jnp.float64))
    composed = simulate(model, schedule, saveat, args, SolverConfig())[1]

    assert np.allclose(composed, physical, rtol=0, atol=1e-8)


def test_graybox_residual_output_shape(heparin_params):
    model = GrayBoxUDE(HeparinModel(), n_covariate=2, hidden=8, layers=1, key=jax.random.PRNGKey(0))
    y = jnp.asarray([1000.0, 30.0], dtype=jnp.float64)
    x = jnp.asarray([0.5, 1.0], dtype=jnp.float64)
    assert model.residual_term(y, x).shape == (2,)


def test_prior_penalty_is_zero_at_the_prior():
    theta = jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float64)
    penalty = log_prior_penalty(theta, theta, jnp.ones(3, dtype=jnp.float64))
    assert float(penalty) == pytest.approx(0.0)


def test_prior_penalty_grows_with_deviation():
    mean = jnp.asarray([1.0], dtype=jnp.float64)
    sd = jnp.asarray([0.5], dtype=jnp.float64)
    small = float(log_prior_penalty(jnp.asarray([1.2], dtype=jnp.float64), mean, sd))
    large = float(log_prior_penalty(jnp.asarray([2.0], dtype=jnp.float64), mean, sd))
    assert large > small > 0.0


def test_prior_penalty_rejects_non_positive_theta():
    with pytest.raises(ValueError, match="strictly positive"):
        log_prior_penalty(
            jnp.asarray([0.0], dtype=jnp.float64),
            jnp.asarray([1.0], dtype=jnp.float64),
            jnp.asarray([1.0], dtype=jnp.float64),
        )


def test_total_objective_is_additive():
    theta = jnp.asarray([1.1], dtype=jnp.float64)
    mean = jnp.asarray([1.0], dtype=jnp.float64)
    sd = jnp.asarray([1.0], dtype=jnp.float64)
    residual = jnp.asarray([0.1, -0.2], dtype=jnp.float64)

    obj = total_objective(
        1.0,
        theta,
        mean,
        sd,
        residual,
        0.5,
        lambda_prior=1.0,
        lambda_l1=0.0,
        lambda_grad=0.0,
    )
    expected = 1.0 + float(log_prior_penalty(theta, mean, sd))
    assert float(obj) == pytest.approx(expected)


def test_chebyshev_basis_values():
    z = jnp.asarray([0.5], dtype=jnp.float64)
    basis = chebyshev_basis(z, 3)  # shape (1, 4)
    _0, _1, _2, _3 = (float(basis[0, k]) for k in range(4))
    # T0=1, T1=z, T2=2z^2-1, T3=4z^3-3z
    assert _0 == pytest.approx(1.0)
    assert _1 == pytest.approx(0.5)
    assert _2 == pytest.approx(2 * 0.25 - 1.0)
    assert _3 == pytest.approx(4 * 0.125 - 1.5)


def test_kan_layer_shapes():
    layer = ChebyKANLayer(3, 2, degree=2, key=jax.random.PRNGKey(0))
    out = layer(jnp.ones(3, dtype=jnp.float64))
    assert out.shape == (2,)


def test_kan_with_zero_coefficients_is_zero():
    residual = KANResidual(3, 2, degree=2, key=jax.random.PRNGKey(0))
    residual = eqx.tree_at(lambda m: m.layer.coeffs, residual, jnp.zeros_like(residual.layer.coeffs))
    out = residual(jnp.asarray([0.1, 0.2, 0.3], dtype=jnp.float64))
    assert np.allclose(np.asarray(out), 0.0)


def test_static_population_ppk_predicts_the_mechanical_baseline(heparin_params):
    baseline = StaticPopulationPPK(HeparinModel(), lambda **kw: params_from_prior(**kw))
    schedule = DoseSchedule((0.0, 12.0), (1260.0,), ((0.0, 5600.0),))
    out = baseline.predict(schedule, [0.0, 6.0, 12.0], weight_kg=70.0)
    assert out.shape == (3,)
    assert out[-1] > out[0]


def test_registry_reports_honest_status():
    statuses = {spec.name: spec.status for spec in ladder()}
    assert statuses["bayesian_map_ppk"] == "implemented"
    assert statuses["grud"] == "stub"
    assert "Ablation ladder" in describe()
    with pytest.raises(KeyError):
        get("nonexistent")
