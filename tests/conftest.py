"""Shared fixtures and path setup.

The suite must run with no protected data and no network. Anything that needs a
cohort belongs in an integration marker, not here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow `pytest` without an editable install
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def heparin_params():
    from mechanistic_priors.heparin import params_from_prior

    return params_from_prior(weight_kg=70.0)


@pytest.fixture(scope="session")
def vancomycin_params():
    from mechanistic_priors.vancomycin import params_from_prior

    return params_from_prior(weight_kg=70.0, crcl_ml_per_min=90.0)
