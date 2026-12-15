"""Explicit unit registry and conversions.

Silent unit mismatch is one of the most expensive error classes in clinical data
engineering: a creatinine read as umol/L when it is mg/dL changes a Cockcroft-Gault
clearance by a factor of 88 and turns a therapeutic vancomycin dose into a
nephrotoxic one. So conversions are **whitelisted**, unknown pairs raise, and there
is no permissive "assume it is already canonical" path.
"""

from __future__ import annotations

from typing import Final

# Canonical units used everywhere downstream.
CANONICAL_UNITS: Final[dict[str, str]] = {
    "aptt": "s",
    "anti_xa": "IU/mL",
    "vancomycin": "mg/L",
    "creatinine": "mg/dL",
    "crp": "mg/L",
    "fibrinogen": "mg/dL",
    "platelet": "10^3/uL",
    "albumin": "g/dL",
    "hematocrit": "%",
    "wbc": "10^3/uL",
    "antithrombin": "%",
    "lactate": "mmol/L",
    "weight": "kg",
    "height": "cm",
}

# (analyte, from_unit, to_unit) -> multiplicative factor, applied as value * factor.
_CONVERSIONS: Final[dict[tuple[str, str, str], float]] = {
    # creatinine: 1 mg/dL = 88.4 umol/L
    ("creatinine", "mg/dL", "umol/L"): 88.4,
    ("creatinine", "umol/L", "mg/dL"): 1.0 / 88.4,
    # vancomycin: mg/L == ug/mL; ug/L is 1000x smaller
    ("vancomycin", "mg/L", "ug/mL"): 1.0,
    ("vancomycin", "ug/mL", "mg/L"): 1.0,
    ("vancomycin", "ug/L", "mg/L"): 1.0e-3,
    ("vancomycin", "mg/L", "ug/L"): 1.0e3,
    ("vancomycin", "mcg/mL", "mg/L"): 1.0,
    # aPTT
    ("aptt", "s", "min"): 1.0 / 60.0,
    ("aptt", "min", "s"): 60.0,
    # anti-Xa
    ("anti_xa", "IU/mL", "IU/L"): 1.0e3,
    ("anti_xa", "IU/L", "IU/mL"): 1.0e-3,
    # CRP
    ("crp", "mg/L", "mg/dL"): 1.0e-2,
    ("crp", "mg/dL", "mg/L"): 1.0e2,
    # fibrinogen: 1 g/L = 100 mg/dL
    ("fibrinogen", "g/L", "mg/dL"): 1.0e2,
    ("fibrinogen", "mg/dL", "g/L"): 1.0e-2,
    # platelets: 10^3/uL == 10^9/L
    ("platelet", "10^3/uL", "10^9/L"): 1.0,
    ("platelet", "10^9/L", "10^3/uL"): 1.0,
    # albumin
    ("albumin", "g/L", "g/dL"): 1.0e-1,
    ("albumin", "g/dL", "g/L"): 1.0e1,
    # hematocrit
    ("hematocrit", "fraction", "%"): 1.0e2,
    ("hematocrit", "%", "fraction"): 1.0e-2,
    # lactate
    ("lactate", "mg/dL", "mmol/L"): 1.0 / 9.01,
    ("lactate", "mmol/L", "mg/dL"): 9.01,
}


def normalise_unit(unit: str) -> str:
    """Normalise a unit string without guessing magnitudes.

    Only presentational noise is removed: case, spaces, and the Greek mu. No
    prefixes are invented, because ``mg`` and ``mcg`` must stay distinguishable.
    """
    cleaned = unit.strip().replace("\u03bc", "u").replace("\u00b5", "u")
    cleaned = cleaned.replace(" ", "")
    # Case is never meaningful in these unit strings, so it is normalised away.
    # Prefixes are not, because mg and mcg must stay distinguishable.
    return cleaned.lower()


def _normalised_table() -> dict[tuple[str, str, str], float]:
    """Rebuild the conversion table with normalised unit keys."""
    return {
        (analyte, normalise_unit(src), normalise_unit(dst)): factor
        for (analyte, src, dst), factor in _CONVERSIONS.items()
    }


_NORMALISED_CONVERSIONS: Final[dict[tuple[str, str, str], float]] = _normalised_table()


def convert(value: float, analyte: str, from_unit: str, to_unit: str) -> float:
    """Convert ``value`` for ``analyte`` between whitelisted units.

    Raises:
        KeyError: the analyte is unknown, or the pair is not whitelisted.
        ValueError: ``value`` is negative where the analyte cannot be negative.
    """
    if analyte not in CANONICAL_UNITS:
        raise KeyError(f"unknown analyte {analyte!r}; add it to CANONICAL_UNITS first")

    src = normalise_unit(from_unit)
    dst = normalise_unit(to_unit)
    if src == dst:
        return float(value)
    if value < 0:
        raise ValueError(f"{analyte}: negative value {value} cannot be converted")

    try:
        factor = _NORMALISED_CONVERSIONS[(analyte, src, dst)]
    except KeyError as exc:
        raise KeyError(
            f"no whitelisted conversion for {analyte}: {from_unit!r} -> {to_unit!r}. "
            "Add it explicitly rather than assuming a factor."
        ) from exc
    return float(value) * factor


def to_canonical(value: float, analyte: str, from_unit: str) -> float:
    """Convert to the project's canonical unit for ``analyte``."""
    return convert(value, analyte, from_unit, CANONICAL_UNITS[analyte])


def is_canonical(analyte: str, unit: str) -> bool:
    if analyte not in CANONICAL_UNITS:
        raise KeyError(f"unknown analyte {analyte!r}")
    return normalise_unit(unit) == normalise_unit(CANONICAL_UNITS[analyte])
