"""Serving/training parity for the demand-pressure inputs (DP-R9 consistency requirement)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pricing.market import bin_index, expected_for_timestamp, lagged_window

START = pd.Timestamp("2024-01-01 00:00:00")


@pytest.mark.parametrize(
    "stamps",
    [
        ["2024-01-02 08:00:00", "2024-01-02 17:45:00", "2024-02-29 23:59:00"],
        ["2024-03-04 18:00:00", "2024-03-10 00:15:00"],
    ],
)
def test_serving_expected_count_matches_training_window(stamps: list[str]) -> None:
    rng = np.random.default_rng(7)
    profile = rng.uniform(0.0, 50.0, size=(265, 7, 96))
    times = pd.to_datetime(stamps)
    zones = np.array([1, 132, 263])[: len(times)]
    bins = bin_index(pd.Series(times), START, 15)
    counts = np.zeros((265, 60 * 24 * 7))  # not used for the expected count
    _, expected_train = lagged_window(zones, bins, counts, profile, lags=4)
    expected_serve = np.array(
        [expected_for_timestamp(int(z), t, profile, lags=4) for z, t in zip(zones, times, strict=True)]
    )
    np.testing.assert_allclose(expected_train, expected_serve, rtol=1e-12)
