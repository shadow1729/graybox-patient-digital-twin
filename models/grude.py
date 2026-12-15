"""Baseline 4: GRU-D -- irregular time-series deep learning, no mechanistic physics.

STATUS: **not implemented.** This is an intentional, documented gap rather than a
silent one.

Why it is a stub
----------------
A faithful GRU-D needs three things this scaffold does not yet have: per-variable
observation masks, per-variable time-since-last-observation gaps, and a decay
parameterization for each. Writing those without real cohort data would produce an
implementation that cannot be validated, which is worse than no implementation.

What it must do -- the contract
-------------------------------
``GRUD(input_dim, hidden_dim, output_dim)`` must expose::

    prediction = model(times_h, values, masks)   # (T, D) -> (T, output_dim)

with the standard decayed hidden state::

    gamma_t = exp(-max(0, W_gamma * delta_t + b_gamma))
    x_hat_t = m_t * x_t + (1 - m_t) * (gamma_t * x_last + (1 - gamma_t) * x_mean)
    h_t     = GRU(x_hat_t, h_{t-1})

Evaluation requirement: it must be *trained on raw trajectories with
no mechanistic equations* and then stress-tested on the dose-shift counterfactual
grid. Its expected failure mode -- non-physical response under abrupt dose changes
-- is the evidence that the mechanistic backbone earns its place.

Implementation notes for whoever picks this up
----------------------------------------------
1. Use ``equinox`` + ``optax`` so the model sits in the same training loop as the
   UDE; do not add a PyTorch dependency for one baseline.
2. Impute the mean **from the training fold only** -- fitting the mean before
   splitting is leakage (fatal mistake #6).
3. Report it with the same five metrics, especially dose-shift error and
   physiological violation rate. Accuracy alone is not the comparison.
"""

from __future__ import annotations


class GRUD:
    """Placeholder for Baseline 4. Raises on construction by design."""

    name = "grud"

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError(
            "GRU-D is a documented stub. See the module docstring for the required "
            "interface and the evaluation it must support. Do not add a silent "
            "fallback: an unvalidated black-box baseline would make the ablation "
            "ladder uninterpretable."
        )
