"""Baseline 5: unconstrained Neural ODE.

Continuous-time neural dynamics with **no** compartmental backbone, no sign
constraints, and no prior anchoring. It exists to isolate one question in the
ablation ladder: how much of the gray-box twin's performance comes from the
mechanistic inductive bias rather than from continuous-time modelling per se?

Expected behaviour under the decisive test: it fits the observed dose range
and then violates physiology -- negative concentrations, non-monotone dose response,
or mass that appears from nowhere -- when asked to extrapolate to a +/-50% dose
shift. That failure is the point of including it.
"""

from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from mechanistic_priors.solver import DTYPE


class NeuralODEArgs(NamedTuple):
    """Per-patient conditioning vector for the vector field."""

    condition: jnp.ndarray  # (n_covariate,)
    infusion: jnp.ndarray = jnp.asarray(0.0, dtype=DTYPE)


class NeuralODE(eqx.Module):
    """Free-form continuous-time dynamics.

    State is ``[response, ...]``; the first component is the observed quantity. The
    only structural element retained is the bolus impulse, because without it the
    model cannot see dosing at all and the comparison would be vacuous.
    """

    field: eqx.nn.MLP
    n_state: int = eqx.field(static=True)
    observation_index: int = eqx.field(static=True)

    def __init__(
        self,
        n_state: int,
        n_covariate: int,
        *,
        hidden: int = 32,
        layers: int = 2,
        observation_index: int = 0,
        key: jax.Array | None = None,
    ) -> None:
        if key is None:
            key = jax.random.PRNGKey(0)
        self.n_state = int(n_state)
        self.observation_index = int(observation_index)
        self.field = eqx.nn.MLP(
            in_size=n_state + n_covariate + 2,  # state + condition + (infusion, time)
            out_size=n_state,
            width_size=hidden,
            depth=layers,
            activation=jnp.tanh,
            final_activation=lambda x: x,
            key=key,
        )

    def initial_state(self, args: NeuralODEArgs) -> jnp.ndarray:  # noqa: ARG002
        return jnp.zeros(self.n_state, dtype=DTYPE)

    def apply_bolus(self, y: jnp.ndarray, amount: float) -> jnp.ndarray:
        return y.at[self.observation_index].add(jnp.asarray(amount, dtype=DTYPE))

    def with_infusion(self, args: NeuralODEArgs, rate: float) -> NeuralODEArgs:
        return args._replace(infusion=jnp.asarray(rate, dtype=DTYPE))

    def rhs(self, t: jnp.ndarray, y: jnp.ndarray, args: NeuralODEArgs) -> jnp.ndarray:
        features = jnp.concatenate(
            [
                y,
                args.condition,
                jnp.asarray([args.infusion, t], dtype=DTYPE),
            ]
        )
        return self.field(features)

    def observation(self, y: jnp.ndarray, params: object | None = None) -> jnp.ndarray:
        return y[..., self.observation_index]
