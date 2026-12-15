"""Online assimilation: the filter must learn from a lab and admit it is unsure.

The failure this guards against is the documented 2025 one: a model that is right
before the drug level arrives and wrong afterwards because it never updated. An EKF
that ignores its own innovation is that failure in miniature.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from mechanistic_priors.ekf import GaussianState, assimilate, predict, rk4_step, update


def _decay_flow(t, y, params):
    k = params
    return -k * y


def _identity_observation(y):
    return y[0]


def test_initial_state_validates_shapes():
    with pytest.raises(ValueError):
        GaussianState(mean=jnp.zeros(2), cov=jnp.zeros((3, 3)))


def test_rk4_matches_exponential_decay():
    k = 0.5
    y = jnp.asarray([2.0])
    exact = 2.0 * np.exp(-k * 1.0)
    approx = rk4_step(_decay_flow, y, 0.0, 1.0, k)
    assert float(approx[0]) == pytest.approx(exact, rel=1e-3)


def test_predict_increases_uncertainty():
    state = GaussianState(mean=jnp.asarray([1.0]), cov=jnp.asarray([[0.1]]))
    posterior = predict(state, _decay_flow, 1.0, 0.5, jnp.asarray([[0.05]]), n_substeps=2)
    assert float(posterior.cov[0, 0]) > float(state.cov[0, 0])


def test_update_reduces_uncertainty_and_reports_innovation():
    state = GaussianState(mean=jnp.asarray([1.0]), cov=jnp.asarray([[1.0]]))
    posterior, innovation = update(state, 3.0, _identity_observation, 1.0)
    assert float(posterior.cov[0, 0]) < float(state.cov[0, 0])
    assert innovation == pytest.approx(2.0)
    # Kalman gain is 0.5, so the mean moves half way to the observation.
    assert float(posterior.mean[0]) == pytest.approx(2.0)


def test_update_ignores_a_very_noisy_measurement():
    state = GaussianState(mean=jnp.asarray([1.0]), cov=jnp.asarray([[0.01]]))
    posterior, _ = update(state, 100.0, _identity_observation, 1e6)
    assert float(posterior.mean[0]) == pytest.approx(1.0, abs=1e-2)


def test_covariance_stays_positive_definite_over_many_updates():
    state = GaussianState(mean=jnp.asarray([0.0]), cov=jnp.asarray([[1.0]]))
    for k in range(50):
        state = predict(state, _decay_flow, 0.5, 0.2, jnp.asarray([[1e-3]]))
        state, _ = update(state, float(np.sin(k)), _identity_observation, 0.5)
    assert float(state.cov[0, 0]) > 0.0
    assert np.isfinite(float(state.cov[0, 0]))


def test_assimilate_tracks_a_constant_signal():
    observations = [(float(t), 5.0) for t in range(1, 11)]
    initial = GaussianState(mean=jnp.asarray([0.0]), cov=jnp.asarray([[10.0]]))
    result = assimilate(
        observations,
        _decay_flow,
        _identity_observation,
        params=0.0,  # no dynamics, so the truth is constant
        initial=initial,
        process_cov=jnp.asarray([[0.01]]),
        measurement_var=0.25,
    )
    assert abs(result["mean"][-1][0] - 5.0) < 0.1
    # The first innovation is large by construction: the prior mean is 0 and the
    # first lab is 5. Every later innovation must be small.
    assert abs(result["innovation"][0] - 5.0) < 1.0
    assert np.all(np.abs(result["innovation"][1:]) < 0.5)


def test_assimilate_rejects_unordered_observations():
    initial = GaussianState(mean=jnp.asarray([0.0]), cov=jnp.asarray([[1.0]]))
    with pytest.raises(ValueError, match="ascending"):
        assimilate(
            [(2.0, 1.0), (1.0, 1.0)],
            _decay_flow,
            _identity_observation,
            params=0.0,
            initial=initial,
            process_cov=jnp.asarray([[0.01]]),
            measurement_var=0.1,
        )
