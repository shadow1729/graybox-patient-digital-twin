"""Time coordinate harmonisation across MIMIC-IV and eICU-CRD.

The project rule: convert every event to **continuous hours elapsed since ICU
admission**, with ``t = 0.0`` at ICU ``intime``, preserving sub-hour precision.

MIMIC-IV uses shifted absolute timestamps; eICU-CRD uses relative integer minute
offsets from hospital/ICU admission. Both collapse to the same coordinate here.
"""

from __future__ import annotations

import numpy as np

NS_PER_HOUR = 3_600_000_000_000


def hours_since(times: object, origin: object) -> np.ndarray:
    """Hours elapsed from ``origin`` to each entry of ``times``.

    Accepts anything NumPy can cast to ``datetime64[ns]``: arrays, lists of
    datetimes, or a pandas Series. Sub-hour precision is preserved.
    """
    t = np.asarray(times, dtype="datetime64[ns]")
    o = np.asarray(origin, dtype="datetime64[ns]")
    delta = (t - o) / np.timedelta64(1, "h")
    return np.asarray(delta, dtype=np.float64)


def minutes_to_hours(minutes: object) -> np.ndarray:
    """eICU relative minute offsets -> hours."""
    return np.asarray(minutes, dtype=np.float64) / 60.0


def seconds_to_hours(seconds: object) -> np.ndarray:
    return np.asarray(seconds, dtype=np.float64) / 3600.0


def hours_to_seconds(hours: object) -> np.ndarray:
    return np.asarray(hours, dtype=np.float64) * 3600.0


def clip_to_stay(
    times_h: object, values: object, min_h: float = 0.0, max_h: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Keep events inside the observation window, preserving order.

    Events before ICU admission (negative elapsed time) are dropped: a lab drawn on
    the ward before transfer is not part of the ICU trajectory, and including it
    shifts the baseline the twin assimilates.
    """
    t = np.asarray(times_h, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    mask = t >= min_h
    if max_h is not None:
        mask &= t <= max_h
    order = np.argsort(t[mask], kind="stable")
    return t[mask][order], v[mask][order]


def assert_monotonic(times_h: object, name: str = "times") -> None:
    t = np.asarray(times_h, dtype=np.float64)
    if t.size > 1 and np.any(np.diff(t) < 0):
        raise ValueError(f"{name} must be non-decreasing")
