"""Sample the learned residual on a clean physiological grid.

Symbolic regression is only as good as the data you hand it. Sampling ``N_phi`` on
the *training* states alone teaches it the charting distribution; sampling on a clean
grid over physiologically plausible states lets it state a law rather than a lookup
table. Held-out sampling then tests whether that law generalizes.

Distillation runs on ``N_phi`` evaluated across clean
state grids, followed by a coefficient re-fit with the mechanistic parameters fixed,
to verify no accuracy is lost.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mechanistic_priors.solver import DTYPE


def sample_state_grid(
    bounds: np.ndarray | list[tuple[float, float]],
    n_points: int,
    *,
    key: jax.Array | None = None,
    seed: int = 0,
) -> jnp.ndarray:
    """Uniform random states inside ``bounds``.

    ``bounds`` is ``(n_state, 2)``: ``(low, high)`` per state. Bounds are required
    rather than optional because an unbounded grid produces absurd states and the
    distilled equation then describes nonsense.
    """
    b = np.asarray(bounds, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != 2:
        raise ValueError("bounds must have shape (n_state, 2)")
    if np.any(b[:, 1] <= b[:, 0]):
        raise ValueError("every upper bound must exceed its lower bound")
    if n_points < 1:
        raise ValueError("n_points must be positive")

    key = jax.random.PRNGKey(seed) if key is None else key
    low = jnp.asarray(b[:, 0], dtype=DTYPE)
    high = jnp.asarray(b[:, 1], dtype=DTYPE)
    u = jax.random.uniform(key, (n_points, b.shape[0]), dtype=DTYPE)
    return low + (high - low) * u


def evaluate_residual(
    model: object,
    states: jnp.ndarray,
    covariates: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Evaluate ``N_phi`` at each state, with optional fixed covariates.

    Returns an array of shape ``(n_points, n_state)``.
    """
    states = jnp.asarray(states, dtype=DTYPE)
    if states.ndim != 2:
        raise ValueError("states must be (n_points, n_state)")

    if covariates is None:
        return jax.vmap(model.residual_term)(states, jnp.zeros((states.shape[0], 0), DTYPE))
    covariates = jnp.asarray(covariates, dtype=DTYPE)
    if covariates.ndim == 1:
        covariates = jnp.broadcast_to(covariates, (states.shape[0], covariates.shape[0]))
    if covariates.shape[0] != states.shape[0]:
        raise ValueError("covariates must have one row per state")
    return jax.vmap(model.residual_term)(states, covariates)


def build_distillation_dataset(
    model: object,
    bounds: np.ndarray | list[tuple[float, float]],
    n_points: int,
    *,
    response_index: int = 1,
    covariates: jnp.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(states, covariates, residual_response)`` as NumPy arrays.

    Only the response channel is distilled by default: distilling every state at
    once produces a tangled expression that no clinician will trust.
    """
    states = sample_state_grid(bounds, n_points, seed=seed)
    residual = evaluate_residual(model, states, covariates)
    target = np.asarray(residual[:, response_index], dtype=np.float64)
    cov_out = (
        np.zeros((n_points, 0), dtype=np.float64)
        if covariates is None
        else np.broadcast_to(np.asarray(covariates, dtype=np.float64), (n_points, np.size(covariates)))
    )
    return np.asarray(states, dtype=np.float64), cov_out, target
