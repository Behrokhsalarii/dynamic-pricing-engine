"""Leakage guards: the target, settlement amounts and policy outputs must never be features."""

from __future__ import annotations

import pandas as pd
import pytest

from pricing.features import (
    BANNED_AS_FEATURES,
    FEATURE_SETS,
    TARGET,
    add_derived_features,
    feature_columns,
    validate_feature_spec,
)


@pytest.mark.parametrize("name", sorted(FEATURE_SETS))
def test_feature_sets_exclude_banned_columns(name: str) -> None:
    columns = feature_columns(name)
    assert not set(columns) & BANNED_AS_FEATURES


def test_target_and_settlement_columns_are_banned() -> None:
    for banned in (TARGET, "driver_pay", "cost_per_minute", "dynamic_price", "multiplier", "policy_branch"):
        assert banned in BANNED_AS_FEATURES


def test_validate_rejects_target_as_feature() -> None:
    with pytest.raises(ValueError, match="banned"):
        validate_feature_spec(["PULocationID", TARGET])


def test_validate_rejects_duplicates() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        validate_feature_spec(["hour", "hour"])


def test_unknown_feature_set_raises() -> None:
    with pytest.raises(KeyError):
        feature_columns("with_target")


def test_add_derived_features_is_idempotent_and_correct() -> None:
    frame = pd.DataFrame(
        {
            "trip_time": [600.0, 1200.0],
            "recent_requests_60m": [0.0, 9.0],
            "demand_pressure": [1.0, 2.0],
        }
    )
    once = add_derived_features(frame)
    twice = add_derived_features(once)
    assert list(once["trip_minutes"]) == [10.0, 20.0]
    assert pd.testing.assert_frame_equal(once, twice) is None
    assert once.loc[0, "recent_requests_60m_log1p"] == 0.0
