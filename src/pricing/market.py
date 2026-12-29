"""Market-state signal built only from information available at request time.

Definitions (all in 15-minute slots of New York local time):
* counts[z, b]: number of valid completed trips with pickup zone z whose request
  fell in global slot b (the full January-March population, not the sample).
* profile[z, dow, slot]: mean count for zone z over TRAINING days only (no test rows).
* recent_requests_60m: counts in the four slots strictly before the request slot.
  The request's own slot is excluded, so the signal cannot contain the trip itself.
* expected_requests_60m: profile values for those same four slots.
* demand_pressure = (recent + s) / (expected + s), with smoothing s (>0).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SLOTS_PER_DAY = 96  # 15-minute slots
START_DOW = 0  # 2024-01-01 was a Monday (pandas weekday 0)


def bin_index(values: pd.Series | pd.DatetimeIndex, start: pd.Timestamp, bin_minutes: int) -> np.ndarray:
    """Integer slot index relative to the window start (floor, non-negative inside window)."""
    stamps = pd.DatetimeIndex(values)
    seconds = (stamps - start).total_seconds().to_numpy()
    return np.floor(seconds / (60.0 * bin_minutes)).astype(np.int64)


def accumulate_counts(counts: np.ndarray, zone_idx: np.ndarray, bin_idx: np.ndarray) -> np.ndarray:
    """Add trip counts into a (zones x bins) int64 matrix in place and return it."""
    n_zones, n_bins = counts.shape
    if len(bin_idx) == 0:
        return counts
    if (bin_idx < 0).any() or (bin_idx >= n_bins).any():
        raise ValueError("bin index outside the modelling window")
    flat = zone_idx.astype(np.int64) * n_bins + bin_idx
    counts += np.bincount(flat, minlength=n_zones * n_bins).reshape(n_zones, n_bins)
    return counts


def typical_profile(counts: np.ndarray, n_train_days: int, start_dow: int = START_DOW) -> np.ndarray:
    """Mean count per (zone, weekday, slot-of-day) using only the first n_train_days."""
    n_zones = counts.shape[0]
    if n_train_days <= 0:
        raise ValueError("n_train_days must be positive")
    days = counts[:, : n_train_days * SLOTS_PER_DAY].reshape(n_zones, n_train_days, SLOTS_PER_DAY)
    days = days.astype(np.float64)
    dow_of_day = (start_dow + np.arange(n_train_days)) % 7
    profile = np.zeros((n_zones, 7, SLOTS_PER_DAY), dtype=np.float64)
    for dow in range(7):
        selected = dow_of_day == dow
        if selected.any():
            profile[:, dow, :] = days[:, selected, :].mean(axis=1)
    return profile


def lagged_window(
    zone_idx: np.ndarray,
    bin_idx: np.ndarray,
    counts: np.ndarray,
    profile: np.ndarray,
    lags: int,
    start_dow: int = START_DOW,
) -> tuple[np.ndarray, np.ndarray]:
    """Recent and expected counts over the `lags` slots strictly before each request slot."""
    recent = np.zeros(len(bin_idx), dtype=np.float64)
    expected = np.zeros(len(bin_idx), dtype=np.float64)
    for k in range(1, lags + 1):
        previous = bin_idx - k
        valid = previous >= 0
        zones = zone_idx[valid]
        slots = previous[valid]
        recent[valid] += counts[zones, slots]
        dow = (start_dow + slots // SLOTS_PER_DAY) % 7
        slot_of_day = slots % SLOTS_PER_DAY
        expected[valid] += profile[zones, dow, slot_of_day]
    return recent, expected


def expected_for_timestamp(
    zone: int, request_time: pd.Timestamp, profile: np.ndarray, lags: int, bin_minutes: int = 15
) -> float:
    """Serving-side version of the expected count, computed from wall-clock time.

    Must agree with `lagged_window` for the same request (checked in tests).
    """
    total = 0.0
    for k in range(1, lags + 1):
        stamp = request_time - pd.Timedelta(minutes=bin_minutes * k)
        slot = (stamp.hour * 60 + stamp.minute) // bin_minutes
        total += float(profile[zone, stamp.weekday(), slot])
    return total


def demand_pressure(recent: np.ndarray | float, expected: np.ndarray | float, smoothing: float) -> np.ndarray:
    """Smoothed ratio of observed to typical recent demand; 1.0 means typical."""
    if smoothing <= 0:
        raise ValueError("smoothing must be positive")
    return (np.asarray(recent, dtype=np.float64) + smoothing) / (np.asarray(expected, dtype=np.float64) + smoothing)
