"""Vancomycin in critical illness: 2-compartment linear PK, creatinine-linked CL.

Backup wedge. The clinical benchmark it must beat is Bayesian MAP population PK,
which is the entrenched bedside standard and which Tier-1 hybrid ML models failed
to beat once real drug levels arrived (Microbiology Spectrum, May 2025).

State vector: ``[A1 (mg, central), A2 (mg, peripheral)]``.

    k10 = CL(t) / V1,  k12 = Q / V1,  k21 = Q / V2
    dA1/dt = -(k10 + k12) A1 + k21 A2 + u_inf(t)
    dA2/dt =  k12 A1 - k21 A2
    C1(t)  = A1 / V1                    [mg/L = mcg/mL]

``CL(t)`` is linked to dynamic creatinine clearance:

    CL(t) = CL_pop * (CrCl(t) / 100)^a * (weight / 70)^b

The hidden pathophysiology the residual should discover is subclinical AKI lag:
glomerular filtration falls hours to days before serum creatinine rises, so the
creatinine-linked clearance is systematically optimistic exactly when the patient
is most vulnerable to nephrotoxicity.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from .solver import DTYPE


class VancomycinParams(NamedTuple):
    v1_l: jnp.ndarray
    v2_l: jnp.ndarray
    cl_l_per_h: jnp.ndarray
    q_l_per_h: jnp.ndarray
    u_inf: jnp.ndarray = jnp.asarray(0.0, dtype=DTYPE)  # mg/h

    def replace(self, **kwargs: object) -> VancomycinParams:
        return self._replace(**kwargs)


def cockcroft_gault_crcl(
    age_years: float,
    weight_kg: float,
    creatinine_mg_per_dl: float,
    *,
    female: bool = False,
) -> float:
    """Cockcroft-Gault creatinine clearance in mL/min.

    Uses actual body weight, which is the convention in the ICU vancomycin
    literature. Creatinine must be in mg/dL.
    """
    if creatinine_mg_per_dl <= 0:
        raise ValueError("creatinine must be positive")
    base = (140.0 - age_years) * weight_kg / (72.0 * creatinine_mg_per_dl)
    return base * (0.85 if female else 1.0)


def params_from_prior(
    weight_kg: float,
    *,
    v1_l_per_kg: float = 0.50,
    v2_l_per_kg: float = 0.70,
    cl_l_per_h: float = 4.5,
    q_l_per_h: float = 6.0,
    crcl_ml_per_min: float = 100.0,
    crcl_reference_ml_per_min: float = 100.0,
    cl_crcl_exponent: float = 1.0,
    cl_weight_exponent: float = 0.75,
    infusion_mg_per_h: float = 0.0,
) -> VancomycinParams:
    """Build a parameter vector from config priors plus renal function."""
    if weight_kg <= 0:
        raise ValueError("weight_kg must be positive")
    if crcl_ml_per_min < 0:
        raise ValueError("creatinine clearance must be non-negative")
    renal_scale = (crcl_ml_per_min / crcl_reference_ml_per_min) ** cl_crcl_exponent
    weight_scale = (weight_kg / 70.0) ** cl_weight_exponent
    return VancomycinParams(
        v1_l=jnp.asarray(v1_l_per_kg * weight_kg, dtype=DTYPE),
        v2_l=jnp.asarray(v2_l_per_kg * weight_kg, dtype=DTYPE),
        cl_l_per_h=jnp.asarray(cl_l_per_h * renal_scale * weight_scale, dtype=DTYPE),
        q_l_per_h=jnp.asarray(q_l_per_h, dtype=DTYPE),
        u_inf=jnp.asarray(infusion_mg_per_h, dtype=DTYPE),
    )


class VancomycinModel:
    """Mechanistic two-compartment vancomycin operator."""

    name = "vancomycin"
    state_names = ("central_mg", "peripheral_mg")
    n_states = 2

    def initial_state(self, params: VancomycinParams) -> jnp.ndarray:
        return jnp.asarray([0.0, 0.0], dtype=DTYPE)

    def rhs(self, t: jnp.ndarray, y: jnp.ndarray, params: VancomycinParams) -> jnp.ndarray:
        a1, a2 = y[0], y[1]
        k10 = params.cl_l_per_h / params.v1_l
        k12 = params.q_l_per_h / params.v1_l
        k21 = params.q_l_per_h / params.v2_l
        d_a1 = -(k10 + k12) * a1 + k21 * a2 + params.u_inf
        d_a2 = k12 * a1 - k21 * a2
        return jnp.asarray([d_a1, d_a2], dtype=DTYPE)

    def apply_bolus(self, y: jnp.ndarray, amount: float) -> jnp.ndarray:
        if amount < 0:
            raise ValueError("dose must be non-negative")
        return y.at[0].add(jnp.asarray(amount, dtype=DTYPE))

    def observe(self, y: jnp.ndarray, params: VancomycinParams | None = None) -> jnp.ndarray:
        """Central compartment concentration in mg/L (single state or trajectory)."""
        if params is None:
            return y[..., 0]
        return y[..., 0] / params.v1_l

    def concentration(self, y: jnp.ndarray, params: VancomycinParams) -> jnp.ndarray:
        return y[..., 0] / params.v1_l

    def observation(self, y: jnp.ndarray, params: VancomycinParams) -> jnp.ndarray:
        """The quantity a clinician measures: central concentration in mg/L."""
        return self.concentration(y, params)

    def with_infusion(self, params: VancomycinParams, rate_mg_per_h: float) -> VancomycinParams:
        return params.replace(u_inf=jnp.asarray(rate_mg_per_h, dtype=DTYPE))
