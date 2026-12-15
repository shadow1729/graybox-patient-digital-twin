"""Models in the ablation ladder, from clinical nomogram to gray-box twin."""

from .bayesian_map import MAPResult, map_estimate
from .graybox_ude import GrayBoxUDE, UDEArgs, log_prior_penalty, total_objective
from .neural_ode import NeuralODE, NeuralODEArgs
from .pikan import ChebyKANLayer, KANResidual, chebyshev_basis
from .population_ppk import StaticPopulationPPK
from .registry import LADDER, ModelSpec, describe, get, ladder
from .residual import ResidualMLP, residual_penalties

__all__ = [
    "LADDER",
    "ChebyKANLayer",
    "GrayBoxUDE",
    "KANResidual",
    "MAPResult",
    "ModelSpec",
    "NeuralODE",
    "NeuralODEArgs",
    "ResidualMLP",
    "StaticPopulationPPK",
    "UDEArgs",
    "chebyshev_basis",
    "describe",
    "get",
    "ladder",
    "log_prior_penalty",
    "map_estimate",
    "residual_penalties",
    "total_objective",
]
