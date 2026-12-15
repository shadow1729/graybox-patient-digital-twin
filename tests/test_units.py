"""Unit conversions and cohort accounting.

A creatinine misread by a factor of 88 is the difference between a therapeutic and a
nephrotoxic vancomycin dose, so the conversion table is tested rather than trusted.
"""

from __future__ import annotations

import pytest

from data_harmonization.consort import ConsortTracker
from data_harmonization.units import (
    CANONICAL_UNITS,
    convert,
    is_canonical,
    normalise_unit,
    to_canonical,
)


def test_creatinine_conversion_roundtrip():
    mg_dl = 1.2
    umol_l = convert(mg_dl, "creatinine", "mg/dL", "umol/L")
    assert umol_l == pytest.approx(106.08, rel=1e-9)
    assert convert(umol_l, "creatinine", "umol/L", "mg/dL") == pytest.approx(mg_dl)


def test_same_unit_is_identity():
    assert convert(55.0, "aptt", "s", "s") == 55.0


def test_unknown_pair_raises_instead_of_guessing():
    with pytest.raises(KeyError, match="no whitelisted conversion"):
        convert(1.0, "creatinine", "mg/dL", "mmol/L")


def test_unknown_analyte_raises():
    with pytest.raises(KeyError, match="unknown analyte"):
        convert(1.0, "troponin", "ng/L", "ug/L")


def test_negative_value_rejected():
    with pytest.raises(ValueError, match="negative"):
        convert(-1.0, "creatinine", "mg/dL", "umol/L")


def test_mu_normalisation():
    assert normalise_unit("\u03bcg/mL") == "ug/ml"
    assert normalise_unit("mcg/mL") == "mcg/ml"


def test_vancomycin_ug_per_ml_equals_mg_per_l():
    assert convert(25.0, "vancomycin", "ug/mL", "mg/L") == 25.0


def test_to_canonical_targets_the_registry():
    assert to_canonical(1.2, "creatinine", "mg/dL") == 1.2
    assert is_canonical("aptt", "s")
    assert CANONICAL_UNITS["vancomycin"] == "mg/L"


def test_consort_tracker_records_attrition():
    tracker = ConsortTracker(title="heparin demo")
    tracker.start(100)
    tracker.filter("adult", 90, "age >= 18")
    tracker.filter("has infusion", 80, "no heparin order")
    assert tracker.final_n == 80
    assert tracker.total_excluded() == 20
    rows = tracker.to_rows()
    assert rows[0]["excluded"] == 10
    assert "Final cohort: 80" in tracker.render_markdown()


def test_consort_rejects_impossible_counts():
    tracker = ConsortTracker()
    tracker.start(10)
    with pytest.raises(ValueError):
        tracker.filter("too many", 11)


def test_consort_requires_start():
    with pytest.raises(RuntimeError, match="start"):
        ConsortTracker().filter("x", 1)
