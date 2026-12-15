"""Closed-form PK solutions used as numerical ground truth.

Every ODE solver in this repository is validated against these expressions before
it is allowed near patient data. The numerical gate is explicit: the solver must
reproduce analytical 1- and 2-compartment solutions to <1e-6 relative error.

Conventions match :mod:`mechanistic_priors.heparin` and
:mod:`mechanistic_priors.vancomycin`:

* 1-compartment heparin: amount in U, volume in L, concentration in U/L.
* 2-compartment vancomycin: amount in mg, volume in L, concentration in mg/L.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .solver import DTYPE


def one_comp_bolus_concentration(
    t: object, dose: float, vd_l: float, cl_l_per_h: float
) -> jnp.ndarray:
    """Concentration after an IV bolus for a linear 1-compartment model.

    ``C(t) = (D / V) * exp(-k t)`` with ``k = CL / V``.
    """
    if vd_l <= 0:
        raise ValueError("vd_l must be positive")
    k = cl_l_per_h / vd_l
    t = jnp.asarray(t, dtype=DTYPE)
    return (dose / vd_l) * jnp.exp(-k * t)


def one_comp_infusion_concentration(
    t: object,
    rate: float,
    vd_l: float,
    cl_l_per_h: float,
    duration_h: float | None = None,
) -> jnp.ndarray:
    """Concentration during and after a constant IV infusion.

    While running:  ``C(t) = (R/CL) * (1 - exp(-k t))``
    After stopping: ``C(t) = C(T) * exp(-k (t - T))``

    ``duration_h=None`` means the infusion never stops.
    """
    if vd_l <= 0:
        raise ValueError("vd_l must be positive")
    if cl_l_per_h <= 0:
        raise ValueError("cl_l_per_h must be positive")
    k = cl_l_per_h / vd_l
    t = jnp.asarray(t, dtype=DTYPE)
    steady_scale = rate / cl_l_per_h
    if duration_h is None:
        return steady_scale * (1.0 - jnp.exp(-k * t))
    t_end = jnp.asarray(duration_h, dtype=DTYPE)
    during = steady_scale * (1.0 - jnp.exp(-k * jnp.minimum(t, t_end)))
    at_end = steady_scale * (1.0 - jnp.exp(-k * t_end))
    after = at_end * jnp.exp(-k * jnp.maximum(t - t_end, 0.0))
    return jnp.where(t <= t_end, during, after)


def two_comp_rates(v1_l: float, v2_l: float, cl_l_per_h: float, q_l_per_h: float) -> tuple:
    """Return ``(alpha, beta, k10, k12, k21)`` for the 2-compartment system.

    ``alpha`` and ``beta`` are the fast and slow hybrid rate constants:
    ``alpha,beta = 0.5 * ((k10 + k12 + k21) +/- sqrt(...^2 - 4 k10 k21))``.
    """
    if min(v1_l, v2_l) <= 0:
        raise ValueError("volumes must be positive")
    k10 = cl_l_per_h / v1_l
    k12 = q_l_per_h / v1_l
    k21 = q_l_per_h / v2_l
    s = k10 + k12 + k21
    disc = s * s - 4.0 * k10 * k21
    if disc < 0:  # pragma: no cover - only reachable with inconsistent inputs
        raise ValueError("non-physical 2-compartment parameters")
    root = float(np.sqrt(disc))
    alpha = 0.5 * (s + root)
    beta = 0.5 * (s - root)
    return alpha, beta, k10, k12, k21


def two_comp_bolus_amounts(
    t: object,
    dose: float,
    v1_l: float,
    v2_l: float,
    cl_l_per_h: float,
    q_l_per_h: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Central and peripheral amounts after an IV bolus (mg).

    Derived from the Laplace transform of the two-compartment system:

        A1(t) = D * [(alpha - k21) e^{-alpha t} + (k21 - beta) e^{-beta t}] / (alpha - beta)
        A2(t) = D * k12 * [e^{-beta t} - e^{-alpha t}] / (alpha - beta)
    """
    alpha, beta, _, k12, k21 = two_comp_rates(v1_l, v2_l, cl_l_per_h, q_l_per_h)
    t = jnp.asarray(t, dtype=DTYPE)
    denom = alpha - beta
    a1 = dose * ((alpha - k21) * jnp.exp(-alpha * t) + (k21 - beta) * jnp.exp(-beta * t)) / denom
    a2 = dose * k12 * (jnp.exp(-beta * t) - jnp.exp(-alpha * t)) / denom
    return a1, a2


def two_comp_bolus_concentration(
    t: object,
    dose: float,
    v1_l: float,
    v2_l: float,
    cl_l_per_h: float,
    q_l_per_h: float,
) -> jnp.ndarray:
    """Central compartment concentration (mg/L) after an IV bolus."""
    a1, _ = two_comp_bolus_amounts(t, dose, v1_l, v2_l, cl_l_per_h, q_l_per_h)
    return a1 / v1_l


def relative_error(approx: object, exact: object) -> float:
    """Max relative error between two arrays, ignoring near-zero denominators."""
    approx = np.asarray(approx, dtype=np.float64)
    exact = np.asarray(exact, dtype=np.float64)
    scale = np.maximum(np.abs(exact), 1e-12)
    return float(np.max(np.abs(approx - exact) / scale))
