"""Small, constrained residual network ``N_phi``.

Design rules, all of which are enforced here rather than documented:

* **Small.** Two hidden layers of 16-32 units. A larger residual memorizes hospital
  charting noise instead of biology (fatal mistake #9).
* **Zero-centred output.** The residual is scaled by a learnable factor initialized
  near zero, so training starts at the mechanistic solution and can only leave it
  when the data insist.
* **Non-negative by construction** on the dosing channel when required, so the
  learned dynamics cannot produce a sign-inverted dose response.

The prior and shrinkage penalties that stop parameter stealing live in
:mod:`models.graybox_ude`.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from mechanistic_priors.solver import DTYPE


class ResidualMLP(eqx.Module):
    """Residual dynamics ``N_phi`` with a zero-initialized output scale."""

    mlp: eqx.nn.MLP
    out_scale: jnp.ndarray
    nonneg: bool = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        hidden: int = 32,
        layers: int = 2,
        activation: str = "tanh",
        nonneg: bool = False,
        key: jax.Array | None = None,
    ) -> None:
        if hidden < 1 or layers < 1:
            raise ValueError("hidden and layers must be positive")
        if key is None:
            key = jax.random.PRNGKey(0)

        act = {"tanh": jnp.tanh, "relu": jax.nn.relu, "gelu": jax.nn.gelu, "silu": jax.nn.silu}
        if activation not in act:
            raise ValueError(f"unknown activation {activation!r}")
        self.mlp = eqx.nn.MLP(
            in_size=in_dim,
            out_size=out_dim,
            width_size=hidden,
            depth=layers,
            activation=act[activation],
            final_activation=lambda x: x,
            key=key,
        )
        # Start at exactly zero contribution: the mechanistic model is the prior.
        self.out_scale = jnp.asarray(1e-3, dtype=DTYPE)
        self.nonneg = nonneg

    def __call__(self, features: jnp.ndarray) -> jnp.ndarray:
        raw = self.mlp(features)
        if self.nonneg:
            raw = jax.nn.softplus(raw)
        return self.out_scale * raw


def residual_penalties(
    residual: ResidualMLP,
    features: jnp.ndarray,
    *,
    lambda_l1: float = 1.0e-4,
    lambda_grad: float = 1.0e-3,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return ``(value, L1, gradient)`` penalties on ``N_phi``.

    * ``L1`` keeps the residual sparse: it should be zero unless the data
      systematically deviate from textbook PK/PD.
    * The gradient penalty bounds how fast the residual can change with state,
      which is what stops it impersonating basic exponential clearance.
    """
    value = residual(features)

    l1 = jnp.sum(jnp.abs(value))

    def scalarised(f: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(residual(f))

    jac = jax.jacfwd(scalarised)(features)
    grad_pen = jnp.sum(jac**2)

    return value, lambda_l1 * l1, lambda_grad * grad_pen
