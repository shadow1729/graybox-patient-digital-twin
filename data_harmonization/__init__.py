"""Harmonisation layer: MIMIC-IV and eICU-CRD -> one continuous-time cohort.

Nothing here is imported at package import time, so the rest of the project works
without any data present.
"""

from .consort import ConsortStep, ConsortTracker
from .infusions import (
    DEFAULT_BOLUS_MAX_DURATION_H,
    DoseEvent,
    build_schedule,
    compress_equal_rates,
    schedule_rate_integral,
    schedule_total_dose,
    summarise,
)
from .labs import (
    DRAW_TIME_COLUMN,
    FORBIDDEN_TIME_COLUMNS,
    LeakageError,
    assert_draw_time,
    deduplicate_same_draw,
    filter_window,
    resolve_time_column,
    to_observation_series,
)
from .timeline import (
    assert_monotonic,
    clip_to_stay,
    hours_since,
    hours_to_seconds,
    minutes_to_hours,
    seconds_to_hours,
)
from .units import CANONICAL_UNITS, convert, is_canonical, normalise_unit, to_canonical

__all__ = [
    "CANONICAL_UNITS",
    "ConsortStep",
    "ConsortTracker",
    "DEFAULT_BOLUS_MAX_DURATION_H",
    "DRAW_TIME_COLUMN",
    "DoseEvent",
    "FORBIDDEN_TIME_COLUMNS",
    "LeakageError",
    "assert_draw_time",
    "assert_monotonic",
    "build_schedule",
    "clip_to_stay",
    "compress_equal_rates",
    "convert",
    "deduplicate_same_draw",
    "filter_window",
    "hours_since",
    "hours_to_seconds",
    "is_canonical",
    "minutes_to_hours",
    "normalise_unit",
    "resolve_time_column",
    "schedule_rate_integral",
    "schedule_total_dose",
    "seconds_to_hours",
    "summarise",
    "to_canonical",
    "to_observation_series",
]
