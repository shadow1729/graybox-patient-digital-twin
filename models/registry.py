"""Model registry: the ablation ladder as named, discoverable rungs.

Keeping this in one place stops the paper table from drifting away from the code.
``status`` is honest: ``implemented``, ``stub`` or ``partial``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    tier: int
    status: str
    description: str


LADDER: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="clinical_nomogram",
        tier=1,
        status="partial",
        description=(
            "Weight-based institutional protocol (Raschke-style heparin). "
            "Prior constants live in configs/drug/heparin.yaml under dosing."
        ),
    ),
    ModelSpec(
        name="static_population_ppk",
        tier=2,
        status="implemented",
        description="Mechanistic ODE with population parameters, no online updating.",
    ),
    ModelSpec(
        name="bayesian_map_ppk",
        tier=3,
        status="implemented",
        description=(
            "Empirical-Bayes MAP on individual random effects; the clinical gold "
            "standard the twin must beat after real labs arrive."
        ),
    ),
    ModelSpec(
        name="grud",
        tier=4,
        status="stub",
        description="GRU-D irregular time series; documented gap, see models/grude.py.",
    ),
    ModelSpec(
        name="neural_ode",
        tier=5,
        status="implemented",
        description="Unconstrained Neural ODE; isolates the value of the mechanistic backbone.",
    ),
    ModelSpec(
        name="graybox_ude",
        tier=6,
        status="implemented",
        description="Mechanistic backbone + constrained neural residual + prior shrinkage.",
    ),
    ModelSpec(
        name="pikan",
        tier=6,
        status="partial",
        description="Chebyshev KAN residual; experimental alternative to the UDE residual.",
    ),
)


def ladder() -> tuple[ModelSpec, ...]:
    return LADDER


def describe() -> str:
    lines = ["Ablation ladder (evaluate in this order):"]
    for spec in LADDER:
        lines.append(f"  {spec.tier}. {spec.name:24s} [{spec.status}] {spec.description}")
    return "\n".join(lines)


def get(name: str) -> ModelSpec:
    for spec in LADDER:
        if spec.name == name:
            return spec
    raise KeyError(f"unknown model {name!r}; available: {[s.name for s in LADDER]}")
