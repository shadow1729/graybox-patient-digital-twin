"""Extended Kalman filter for online bedside state assimilation.

Why this exists: the May 2025 vancomycin study found that Tier-1 hybrid ML beat
population PK *before* drug levels arrived, but lost to Bayesian MAP PPK *after*.
That failure is a synchronization failure, not a modelling failure. A twin that
updates its latent state the moment a lab is charted does not have it.

The filter here is deliberately model-agnostic: it needs a flow ``f(t, y, params)``,
an observation operator ``h(y)`` and the measurement noise. Jacobians are taken
with ``jax.jacfwd`` so any JAX PK model works without hand-derived derivatives.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np

from .solver import DTYPE

Flow = Callable[[float, jnp.ndarray, object], jnp.ndarray]
Observation = Callable[[jnp.ndarray], jnp.ndarray]


@dataclass(frozen=True)
class GaussianState:
    """Gaussian belief over the physiological state."""

    mean: jnp.ndarray
    cov: jnp.ndarray

    def __post_init__(self) -> None:
        mean = jnp.asarray(self.mean, dtype=DTYPE)
        cov = jnp.asarray(self.cov, dtype=DTYPE)
        if mean.ndim != 1:
            raise ValueError("mean must be 1-D")
        if cov.shape != (mean.size, mean.size):
            raise ValueError("cov shape must match mean size")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "cov", cov)


def rk4_step(f: Flow, y: jnp.ndarray, t: float, dt: float, params: object) -> jnp.ndarray:
    """One classical RK4 step, used only to build the discrete transition map."""
    k1 = f(t, y, params)
    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1, params)
    k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2, params)
    k4 = f(t + dt, y + dt * k3, params)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def transition_jacobian(
    f: Flow, y: jnp.ndarray, t: float, dt: float, params: object
) -> jnp.ndarray:
    """Jacobian of the discrete transition with respect to the state."""
    return jax.jacfwd(lambda yy: rk4_step(f, yy, t, dt, params))(y)


def predict(
    state: GaussianState,
    f: Flow,
    dt: float,
    params: object,
    process_cov: jnp.ndarray,
    n_substeps: int = 1,
) -> GaussianState:
    """Propagate the belief forward by ``dt`` hours.

    Covariance uses the standard EKF linearization ``P <- F P F^T + Q``. Process
    noise is added once per substep, which is the usual discretization choice.
    """
    if dt <= 0:
        raise ValueError("dt must be positive")
    if n_substeps < 1:
        raise ValueError("n_substeps must be at least 1")

    h = dt / n_substeps
    mean = state.mean
    cov = state.cov
    t = 0.0
    for _ in range(n_substeps):
        F = transition_jacobian(f, mean, t, h, params)
        mean = rk4_step(f, mean, t, h, params)
        cov = F @ cov @ F.T + jnp.asarray(process_cov, dtype=DTYPE)
        t += h
    return GaussianState(mean=mean, cov=cov)


def update(
    state: GaussianState,
    z: float,
    h: Observation,
    measurement_var: float,
    H: jnp.ndarray | None = None,
) -> tuple[GaussianState, float]:
    """Kalman update with one scalar observation.

    Returns the posterior and the innovation (``z - h(mean)``). The innovation is
    returned because a large, persistent innovation is the online drift signal the
    twin should surface to the clinician.
    """
    mean = state.mean
    R = jnp.asarray(measurement_var, dtype=DTYPE)
    if H is None:
        H = jax.jacfwd(h)(mean)[None, :]
    else:
        H = jnp.asarray(H, dtype=DTYPE)[None, :]

    innovation = jnp.asarray(z, dtype=DTYPE) - jnp.asarray(h(mean), dtype=DTYPE)
    S = H @ state.cov @ H.T + R
    K = state.cov @ H.T / S
    new_mean = mean + (K[:, 0] * innovation)
    # Joseph form keeps the covariance symmetric positive definite under
    # round-off; the plain (I - KH) P form can drift on long ICU stays.
    I_KH = jnp.eye(mean.size, dtype=DTYPE) - K @ H
    Joseph = I_KH @ state.cov @ I_KH.T + R * (K @ K.T)
    return GaussianState(mean=new_mean, cov=Joseph), float(innovation)


def assimilate(
    observations: list[tuple[float, float]],
    f: Flow,
    h: Observation,
    params: object,
    initial: GaussianState,
    process_cov: jnp.ndarray,
    measurement_var: float,
) -> dict[str, np.ndarray]:
    """Run predict/update across a patient's lab series.

    ``observations`` is a list of ``(time_hours, value)`` in ascending time order.
    Returns arrays of posterior means, standard deviations, innovations and the
    predicted value before each update, which is what a calibration plot needs.
    """
    times = [t for t, _ in observations]
    if any(b < a for a, b in pairwise(times)):
        raise ValueError("observations must be in ascending time order")

    state = initial
    prev_t = 0.0
    means, sds, innovations, predicted = [], [], [], []

    for t, z in observations:
        if t > prev_t:
            state = predict(state, f, t - prev_t, params, process_cov)
            prev_t = t
        pred = float(h(state.mean))
        state, innov = update(state, z, h, measurement_var)
        means.append(np.asarray(state.mean))
        sds.append(np.sqrt(np.diag(np.asarray(state.cov))))
        innovations.append(innov)
        predicted.append(pred)

    return {
        "mean": np.asarray(means),
        "sd": np.asarray(sds),
        "innovation": np.asarray(innovations),
        "predicted": np.asarray(predicted),
        "param_names": np.asarray(getattr(params, "_fields", ())),
    }
