"""Chebyshev-basis Kolmogorov-Arnold residual (PIKAN variant).

A KAN replaces fixed activations with learned univariate edge functions. The
original formulation uses B-splines; a Chebyshev basis is an equivalent function
space, cheaper to evaluate in JAX, and numerically stable on ``[-1, 1]`` after a
``tanh`` rescaling.

This is the alternative residual for the ablation "UDE vs PIKAN". It is experimental
and deliberately single-layer: residual capacity is capped, and a deep KAN
would violate that cap.

Reference for the basis choice: ChebyKAN-style layers, a published KAN variant.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from mechanistic_priors.solver import DTYPE


def chebyshev_basis(z: jnp.ndarray, degree: int) -> jnp.ndarray:
    """Evaluate ``T_0 .. T_degree`` at ``z``.

    Recurrence: ``T_0 = 1``, ``T_1 = z``, ``T_k = 2 z T_{k-1} - T_{k-2}``.

    Returns an array of shape ``(..., degree + 1)``.
    """
    if degree < 0:
        raise ValueError("degree must be non-negative")
    z = jnp.asarray(z, dtype=DTYPE)
    terms = [jnp.ones_like(z)]
    if degree >= 1:
        terms.append(z)
    for _ in range(2, degree + 1):
        terms.append(2.0 * z * terms[-1] - terms[-2])
    return jnp.stack(terms, axis=-1)


class ChebyKANLayer(eqx.Module):
    """One KAN layer with learnable Chebyshev edge functions."""

    coeffs: jnp.ndarray  # (in_dim, out_dim, degree + 1)
    in_dim: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)
    degree: int = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        degree: int = 3,
        key: jax.Array | None = None,
        scale: float = 1e-3,
    ) -> None:
        if in_dim < 1 or out_dim < 1:
            raise ValueError("in_dim and out_dim must be positive")
        if degree < 1:
            raise ValueError("degree must be at least 1")
        if key is None:
            key = jax.random.PRNGKey(0)
        shape = (in_dim, out_dim, degree + 1)
        # Small init keeps the residual near zero at the start of training.
        self.coeffs = scale * jax.random.normal(key, shape, dtype=DTYPE)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.degree = degree

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        if x.shape[-1] != self.in_dim:
            raise ValueError(f"expected last axis {self.in_dim}, got {x.shape[-1]}")
        z = jnp.tanh(x)  # map R -> (-1, 1), where Chebyshev is well conditioned
        basis = chebyshev_basis(z, self.degree)  # (..., in, degree+1)
        return jnp.einsum("...ik,ijk->...j", basis, self.coeffs)


class KANResidual(eqx.Module):
    """Single-layer KAN residual with the same interface as ``ResidualMLP``."""

    layer: ChebyKANLayer

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        degree: int = 3,
        key: jax.Array | None = None,
    ) -> None:
        self.layer = ChebyKANLayer(in_dim, out_dim, degree=degree, key=key)

    def __call__(self, features: jnp.ndarray) -> jnp.ndarray:
        return self.layer(features)
