"""IV unfractionated heparin: 1-compartment PK + indirect-response aPTT PD.

Mechanistic backbone (``f_phys``):

    C_p(t)   = A_p(t) / V_d                          [Units/L]
    dA_p/dt  = u_inf(t) + u_bolus(t)
               - CL_lin * C_p(t)
               - V_max * C_p(t) / (K_m + C_p(t))
    d(aPTT)/dt = k_in * (1 + E_max * C_p^gamma / (EC_50^gamma + C_p^gamma))
                 - k_out * aPTT

with ``k_in = k_out * aPTT_baseline`` so an unexposed patient sits at baseline.

What the residual is expected to learn in critical illness: the effective shift in
potency and clearance caused by factor VIII / fibrinogen / platelet factor 4
elevation, antithrombin III consumption and systemic inflammation — the clinical
phenomenon known as *heparin resistance*. That is the symbolic-distillation target.

Unit conventions (deliberately explicit, because unit bugs are silent):

    amount           Units (U)
    volume           L
    concentration    U/L      (config files use U/mL; convert at the boundary)
    rate             U/h
    time             h
    aPTT             s
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from .solver import DTYPE

# 1 U/mL = 1000 U/L. Kept as a named constant so the conversion is greppable.
U_PER_ML_TO_U_PER_L = 1000.0


class HeparinParams(NamedTuple):
    """Differentiable parameter vector for one patient.

    A ``NamedTuple`` of scalars is a JAX pytree, so it flows through
    ``diffrax`` and can be differentiated with respect to with no extra plumbing.
    """

    vd_l: jnp.ndarray
    cl_lin: jnp.ndarray        # L/h
    vmax: jnp.ndarray          # U/h
    km: jnp.ndarray            # U/L
    kin: jnp.ndarray           # s/h
    kout: jnp.ndarray          # 1/h
    emax: jnp.ndarray          # fractional
    ec50: jnp.ndarray          # U/L
    hill: jnp.ndarray
    u_inf: jnp.ndarray = jnp.asarray(0.0, dtype=DTYPE)  # U/h, constant per segment

    def replace(self, **kwargs: object) -> HeparinParams:
        return self._replace(**kwargs)


def params_from_prior(
    weight_kg: float,
    *,
    vd_l_per_kg: float = 0.06,
    cl_lin_l_per_h: float = 2.9,
    vmax_u_per_h: float = 900.0,
    km_u_per_ml: float = 0.45,
    aptt_baseline_s: float = 30.0,
    k_out_per_h: float = 0.5,
    emax: float = 2.0,
    ec50_u_per_ml: float = 0.40,
    hill: float = 1.5,
    infusion_u_per_h: float = 0.0,
) -> HeparinParams:
    """Build a parameter vector from the config priors and a patient weight.

    The defaults mirror ``configs/drug/heparin.yaml``. They are literature-anchored
    starting points, not fitted values.
    """
    if weight_kg <= 0:
        raise ValueError("weight_kg must be positive")
    vd = vd_l_per_kg * weight_kg
    kin = k_out_per_h * aptt_baseline_s
    return HeparinParams(
        vd_l=jnp.asarray(vd, dtype=DTYPE),
        cl_lin=jnp.asarray(cl_lin_l_per_h, dtype=DTYPE),
        vmax=jnp.asarray(vmax_u_per_h, dtype=DTYPE),
        km=jnp.asarray(km_u_per_ml * U_PER_ML_TO_U_PER_L, dtype=DTYPE),
        kin=jnp.asarray(kin, dtype=DTYPE),
        kout=jnp.asarray(k_out_per_h, dtype=DTYPE),
        emax=jnp.asarray(emax, dtype=DTYPE),
        ec50=jnp.asarray(ec50_u_per_ml * U_PER_ML_TO_U_PER_L, dtype=DTYPE),
        hill=jnp.asarray(hill, dtype=DTYPE),
        u_inf=jnp.asarray(infusion_u_per_h, dtype=DTYPE),
    )


def concentration(amount_u: jnp.ndarray, params: HeparinParams) -> jnp.ndarray:
    """Plasma heparin concentration in U/L."""
    return amount_u / params.vd_l


def clearance(amount_u: jnp.ndarray, params: HeparinParams) -> jnp.ndarray:
    """Total heparin elimination rate in U/h (linear + saturable)."""
    c = concentration(amount_u, params)
    linear = params.cl_lin * c
    saturable = params.vmax * c / (params.km + c)
    return linear + saturable


def pd_drive(amount_u: jnp.ndarray, params: HeparinParams) -> jnp.ndarray:
    """Fractional activation of aPTT production, 0 at zero concentration."""
    c = concentration(amount_u, params)
    c_hill = c ** params.hill
    ec50_hill = params.ec50 ** params.hill
    return params.emax * c_hill / (ec50_hill + c_hill)


class HeparinModel:
    """Mechanistic heparin PK/PD operator.

    State vector: ``[A_p (U), aPTT (s)]``.
    """

    name = "heparin"
    state_names = ("heparin_amount_u", "aptt_s")
    n_states = 2

    def initial_state(self, params: HeparinParams) -> jnp.ndarray:
        return jnp.asarray([0.0, params.kin / params.kout], dtype=DTYPE)

    def rhs(self, t: jnp.ndarray, y: jnp.ndarray, params: HeparinParams) -> jnp.ndarray:
        amount, aptt = y[0], y[1]
        d_amount = params.u_inf - clearance(amount, params)
        d_aptt = params.kin * (1.0 + pd_drive(amount, params)) - params.kout * aptt
        return jnp.asarray([d_amount, d_aptt], dtype=DTYPE)

    def apply_bolus(self, y: jnp.ndarray, amount: float) -> jnp.ndarray:
        """Apply a bolus as an exact impulse in the dosing compartment."""
        if amount < 0:
            raise ValueError("bolus amount must be non-negative")
        return y.at[0].add(jnp.asarray(amount, dtype=DTYPE))

    def observe(self, y: jnp.ndarray) -> jnp.ndarray:
        """aPTT in seconds; works on a single state or a stacked trajectory."""
        return y[..., 1]

    def observation(self, y: jnp.ndarray, params: HeparinParams | None = None) -> jnp.ndarray:
        """The quantity a clinician actually measures (aPTT, seconds)."""
        return self.observe(y)

    def with_infusion(self, params: HeparinParams, rate_u_per_h: float) -> HeparinParams:
        return params.replace(u_inf=jnp.asarray(rate_u_per_h, dtype=DTYPE))


def time_in_therapeutic_range(
    aptt_s: jnp.ndarray, low: float = 60.0, high: float = 80.0
) -> jnp.ndarray:
    """Fraction of samples inside the target aPTT band."""
    inside = (aptt_s >= low) & (aptt_s <= high)
    return jnp.mean(inside.astype(jnp.float64))
