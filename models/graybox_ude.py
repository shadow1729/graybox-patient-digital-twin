"""Gray-box UDE: mechanistic backbone plus a constrained residual.

    dy/dt = f_phys(y, u; theta(t)) + N_phi(y, x, u, z)

This module is the *composer*, not the physics. It delegates every mechanistic
term to :mod:`mechanistic_priors` and only owns the residual, its scaling, and the
prior/shrinkage penalties that keep the decomposition honest.

Covariate handling: ``x`` is a per-patient vector held constant across the rollout
in this scaffold. Time-varying ``x_i(t)`` is allowed; that is a deliberate
later refinement, because a constant vector makes the first identifiability
results interpretable and the symbolic distillation target unambiguous.
"""

from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from mechanistic_priors.solver import DTYPE
from models.residual import ResidualMLP


class UDEArgs(NamedTuple):
    """Everything the gray-box right-hand side needs besides ``(t, y)``."""

    mech: object          # HeparinParams or VancomycinParams
    covariates: jnp.ndarray  # shape (n_covariate,)


class GrayBoxUDE(eqx.Module):
    """Mechanistic dynamics plus a small, shrunk neural residual."""

    mechanistic: object = eqx.field(static=True)
    residual: ResidualMLP
    n_state: int = eqx.field(static=True)
    n_covariate: int = eqx.field(static=True)

    def __init__(
        self,
        mechanistic: object,
        n_covariate: int,
        *,
        hidden: int = 32,
        layers: int = 2,
        activation: str = "tanh",
        key: jax.Array | None = None,
    ) -> None:
        n_state = int(mechanistic.n_states)
        self.mechanistic = mechanistic
        self.n_state = n_state
        self.n_covariate = int(n_covariate)
        self.residual = ResidualMLP(
            in_dim=n_state + int(n_covariate),
            out_dim=n_state,
            hidden=hidden,
            layers=layers,
            activation=activation,
            key=key,
        )

    # -- ODEPKModel interface -------------------------------------------------

    def initial_state(self, args: UDEArgs) -> jnp.ndarray:
        return self.mechanistic.initial_state(args.mech)

    def apply_bolus(self, y: jnp.ndarray, amount: float) -> jnp.ndarray:
        return self.mechanistic.apply_bolus(y, amount)

    def with_infusion(self, args: UDEArgs, rate: float) -> UDEArgs:
        return UDEArgs(
            mech=self.mechanistic.with_infusion(args.mech, rate),
            covariates=args.covariates,
        )

    def residual_term(self, y: jnp.ndarray, covariates: jnp.ndarray) -> jnp.ndarray:
        features = jnp.concatenate([y, covariates])
        return self.residual(features)

    def rhs(self, t: jnp.ndarray, y: jnp.ndarray, args: UDEArgs) -> jnp.ndarray:
        physical = self.mechanistic.rhs(t, y, args.mech)
        return physical + self.residual_term(y, args.covariates)

    def observe(self, y: jnp.ndarray) -> jnp.ndarray:
        return self.mechanistic.observe(y)


def log_prior_penalty(
    theta: jnp.ndarray,
    prior_mean: jnp.ndarray,
    prior_log_sd: jnp.ndarray,
) -> jnp.ndarray:
    """Gaussian penalty on ``log(theta)``: the anti-parameter-stealing term.

    ``L_prior = sum ((log theta - log prior_mean) / sd_log)^2``

    Anchoring is what makes counterfactual dose shifts extrapolate: without it the
    residual absorbs baseline clearance and ``theta`` drifts to values that fit the
    observed dose range but mean nothing outside it.
    """
    theta = jnp.asarray(theta, dtype=DTYPE)
    prior_mean = jnp.asarray(prior_mean, dtype=DTYPE)
    prior_log_sd = jnp.asarray(prior_log_sd, dtype=DTYPE)
    if theta.shape != prior_mean.shape or theta.shape != prior_log_sd.shape:
        raise ValueError("theta, prior_mean and prior_log_sd must have the same shape")
    if jnp.any(theta <= 0):
        raise ValueError("theta must be strictly positive")
    if jnp.any(prior_log_sd <= 0):
        raise ValueError("prior_log_sd must be strictly positive")
    return jnp.sum(((jnp.log(theta) - jnp.log(prior_mean)) / prior_log_sd) ** 2)


def total_objective(
    data_loss: jnp.ndarray,
    theta: jnp.ndarray,
    prior_mean: jnp.ndarray,
    prior_log_sd: jnp.ndarray,
    residual_value: jnp.ndarray,
    residual_grad_norm_sq: jnp.ndarray,
    *,
    lambda_prior: float = 1.0e-2,
    lambda_l1: float = 1.0e-4,
    lambda_grad: float = 1.0e-3,
) -> jnp.ndarray:
    """Full training objective.

    ``data_loss + lambda_prior * L_prior + lambda_l1 * ||N_phi||_1
    + lambda_grad * ||grad N_phi||^2``
    """
    return (
        data_loss
        + lambda_prior * log_prior_penalty(theta, prior_mean, prior_log_sd)
        + lambda_l1 * jnp.sum(jnp.abs(residual_value))
        + lambda_grad * residual_grad_norm_sq
    )
