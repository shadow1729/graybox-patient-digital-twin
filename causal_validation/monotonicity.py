"""Hard structural monotonicity of the direct dosing channel.

The confounding-by-indication trap: clinicians raise the heparin dose *because* the
aPTT is dangerously low. An unconstrained model therefore learns "high dose -> low
aPTT", which is exactly wrong, and it looks *better* on retrospective data than the
truth. Sign constraints plus IPTW are the defence.

Implemented as:

    penalty = mean( max(0, -d(dy/dt)/d(rate))^2 )

which is zero when every state's derivative is non-decreasing in the infusion rate
and grows quadratically when any channel inverts.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mechanistic_priors.solver import DTYPE


def dose_response_jacobian(
    model: object,
    y: jnp.ndarray,
    params: object,
    *,
    channel: int = 0,
    time: float = 0.0,
) -> jnp.ndarray:
    """Derivative of ``dy/dt`` with respect to the drug compartment.

    This is ``d(d(aPTT)/dt)/dC_p``: the partial derivative of each state's
    derivative with respect to the amount of drug present. Differentiating with
    respect to the *infusion rate* instead would be wrong -- the rate affects aPTT
    only through the compartment, so that derivative is identically zero.

    Returns a vector with one entry per state. For heparin the aPTT entry must be
    non-negative everywhere: raising the drug burden cannot lower the coagulation
    response.
    """
    y = jnp.asarray(y, dtype=DTYPE)
    t = jnp.asarray(time, dtype=DTYPE)

    def flow(amount: jnp.ndarray) -> jnp.ndarray:
        perturbed = y.at[channel].set(amount)
        return model.rhs(t, perturbed, params)

    return jax.jacfwd(flow)(y[channel])


def monotonicity_penalty(jacobian: jnp.ndarray, response_index: int = 1) -> jnp.ndarray:
    """Quadratic penalty on sign inversion of the response channel."""
    derivative = jacobian[response_index]
    return jnp.mean(jnp.maximum(0.0, -derivative) ** 2)


def check_monotone(
    model: object,
    y: jnp.ndarray,
    params: object,
    *,
    response_index: int = 1,
    tolerance: float = 1e-9,
    channel: int = 0,
) -> dict[str, object]:
    """Report whether the dose response is sign-consistent at one state."""
    jac = dose_response_jacobian(model, y, params, channel=channel)
    derivative = float(np.asarray(jac[response_index]))
    return {
        "derivative": derivative,
        "monotone": derivative >= -tolerance,
        "penalty": float(np.asarray(monotonicity_penalty(jac, response_index))),
    }


def sweep_monotonicity(
    model: object,
    states: jnp.ndarray,
    params: object,
    *,
    response_index: int = 1,
    channel: int = 0,
) -> dict[str, object]:
    """Check monotonicity across a batch of states.

    Returns the fraction of states with a sign-consistent dose response and the
    worst violation, which is what the paper's "100% physiological sanity" claim
    must be backed by.
    """
    states = jnp.asarray(states, dtype=DTYPE)
    if states.ndim != 2:
        raise ValueError("states must be (n_states, state_dim)")
    jac = jax.vmap(
        lambda y: dose_response_jacobian(model, y, params, channel=channel)
    )(states)
    derivatives = np.asarray(jac[:, response_index])
    violation = np.maximum(0.0, -derivatives)
    return {
        "n_states": int(states.shape[0]),
        "fraction_monotone": float(np.mean(derivatives >= -1e-9)),
        "worst_violation": float(violation.max()),
        "mean_derivative": float(derivatives.mean()),
    }
