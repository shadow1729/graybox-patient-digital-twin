"""Baseline 3: Bayesian MAP population PK -- the clinical gold standard.

Why this baseline is mandatory: the May 2025 vancomycin study (4,059 MIMIC-IV
patients) found hybrid ML beat population PK *before* drug levels existed, but
classic Bayesian MAP PPK beat the hybrid ML *once real levels arrived*. Any claim
that the twin is clinically useful therefore has exactly one meaningful test: beat
MAP PPK **after** the observation.

The estimate here is the standard empirical-Bayes objective, optimized with Optax
rather than a pharmacometric package so the whole thing stays differentiable and
CPU-friendly:

    eta_hat = argmin_eta  sum_k ((y_k - h(x(t_k; eta))) / sigma)^2 + sum_j eta_j^2

with ``theta = theta_pop * exp(eta)`` on the fitted parameter subset. The second
term is the N(0, 1) prior on the random effects, which is what makes the estimate
*maximum a posteriori* rather than ordinary least squares.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from mechanistic_priors.solver import DTYPE, DoseSchedule, SolverConfig, rollout


class MAPResult(NamedTuple):
    """Posterior mode and diagnostics."""

    eta: np.ndarray
    params: object
    loss: float
    loss_history: np.ndarray
    converged: bool


def _log_scale_params(base: object, eta: jnp.ndarray, fields: tuple[str, ...]) -> object:
    updates = {f: getattr(base, f) * jnp.exp(eta[i]) for i, f in enumerate(fields)}
    return base.replace(**updates)


def map_estimate(
    model: object,
    base_params: object,
    schedule: DoseSchedule,
    obs_times: list[float] | np.ndarray,
    obs_values: list[float] | np.ndarray,
    *,
    fit_fields: tuple[str, ...] = ("cl_l_per_h",),
    sigma: float = 5.0,
    cfg: SolverConfig | None = None,
    steps: int = 400,
    lr: float = 0.02,
) -> MAPResult:
    """Fit individual random effects to one patient's observations.

    Args:
        model: mechanistic model (or gray-box model) with ``observation``.
        base_params: population parameter vector.
        schedule: exact piecewise-constant dosing.
        obs_times: observation times in hours, ascending.
        obs_values: observed response values.
        fit_fields: parameter names to give a random effect.
        sigma: assay standard deviation in the response's own units.
        steps: optimizer iterations.
        lr: Adam learning rate.

    Returns:
        :class:`MAPResult` with the posterior mode on the log scale.
    """
    cfg = cfg or SolverConfig()
    obs_t = jnp.asarray(np.asarray(obs_times, dtype=np.float64), dtype=DTYPE)
    obs_y = jnp.asarray(np.asarray(obs_values, dtype=np.float64), dtype=DTYPE)

    if obs_t.shape != obs_y.shape:
        raise ValueError("obs_times and obs_values must have the same length")
    if obs_t.size < 1:
        raise ValueError("need at least one observation")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    for f in fit_fields:
        if not hasattr(base_params, f):
            raise KeyError(f"{type(base_params).__name__} has no field {f!r}")

    def objective(eta: jnp.ndarray) -> jnp.ndarray:
        params = _log_scale_params(base_params, eta, fit_fields)
        states = rollout(model, schedule, obs_t, params, cfg)
        predicted = model.observation(states, params)
        residuals = (predicted - obs_y) / sigma
        return jnp.sum(residuals**2) + jnp.sum(eta**2)

    value_and_grad = jax.jit(jax.value_and_grad(objective))
    optimizer = optax.adam(lr)
    eta = jnp.zeros(len(fit_fields), dtype=DTYPE)
    opt_state = optimizer.init(eta)

    history = np.empty(steps, dtype=np.float64)
    for i in range(steps):
        loss, grad = value_and_grad(eta)
        updates, opt_state = optimizer.update(grad, opt_state, eta)
        eta = optax.apply_updates(eta, updates)
        history[i] = float(loss)

    final_loss, _ = value_and_grad(eta)
    converged = bool(history[-1] <= history[0] * 0.5 or history[-1] < 1e-6)

    return MAPResult(
        eta=np.asarray(eta),
        params=_log_scale_params(base_params, eta, fit_fields),
        loss=float(final_loss),
        loss_history=history,
        converged=converged,
    )
