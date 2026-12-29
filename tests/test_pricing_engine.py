"""Serving API: predict_price contract, explicit validation, and base-fare override semantics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from pricing.features import feature_columns
from pricing.pricing_engine import PricingEngine

ZONES = [1, 2, 3, 4]


class ConstantModel:
    """Stand-in for the fitted pipeline: predicts a fixed fare for every row."""

    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.value)


def _engine(base_value: float = 20.0) -> PricingEngine:
    profile = np.ones((265, 7, 96))  # indexed by zone ID (0..264), 15-minute slots, flat at 1.0
    bundle: dict[str, Any] = {
        "base_pipeline": ConstantModel(base_value),
        "policy": {"alpha": 0.5, "lower": 0.8, "upper": 1.5, "smoothing": 1.0, "lags": 4},
        "profile": profile,
        "zone_ids": ZONES,
        "feature_columns": feature_columns("no_market"),
        "metadata": {"test": True},
    }
    return PricingEngine(bundle)


def _record(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "PULocationID": 1,
        "DOLocationID": 2,
        "hvfhs_license_num": "HV0003",
        "shared_request_flag": "N",
        "wav_request_flag": "N",
        "request_datetime": "2024-03-04T18:00:00",
        "trip_miles": 3.0,
        "trip_minutes": 15.0,
        "recent_requests_60m": 9.0,
    }
    record.update(overrides)
    return record


def test_contract_keys_and_multiplier_applied_to_base_only() -> None:
    engine = _engine(20.0)
    out = engine.predict_price(_record())
    assert set(out) >= {"base_fare_pred", "multiplier", "dynamic_price", "policy_branch"}
    assert out["base_fare_source"] == "model"
    assert out["base_fare_pred"] == pytest.approx(20.0)
    assert out["dynamic_price"] == pytest.approx(out["base_fare_pred"] * out["multiplier"], rel=1e-6)


def test_supplied_base_fare_overrides_model_and_is_labelled() -> None:
    engine = _engine(20.0)
    out = engine.predict_price(_record(), base_fare=12.5)
    assert out["base_fare_source"] == "supplied"
    assert out["base_fare_pred"] == pytest.approx(12.5)
    assert out["dynamic_price"] == pytest.approx(12.5 * out["multiplier"], rel=1e-6)


@pytest.mark.parametrize("bad", [0.0, -3.0, float("nan"), float("inf")])
def test_invalid_supplied_base_fare_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="base_fare"):
        _engine().predict_price(_record(), base_fare=bad)


def test_unseen_zone_is_rejected_explicitly() -> None:
    with pytest.raises(ValueError, match="not a served taxi zone"):
        _engine().predict_price(_record(PULocationID=999))


def test_unknown_platform_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown platform"):
        _engine().predict_price(_record(hvfhs_license_num="HV9999"))


@pytest.mark.parametrize("missing", ["trip_miles", "recent_requests_60m", "request_datetime"])
def test_missing_required_key_is_rejected(missing: str) -> None:
    record = _record()
    record.pop(missing)
    with pytest.raises(ValueError, match="missing required keys"):
        _engine().predict_price(record)


def test_non_positive_trip_estimate_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        _engine().predict_price(_record(trip_miles=0.0))


def test_bundle_without_required_keys_is_rejected() -> None:
    with pytest.raises(ValueError, match="missing keys"):
        PricingEngine({"base_pipeline": ConstantModel(1.0)})


def test_pricing_is_deterministic_for_identical_inputs() -> None:
    engine = _engine()
    assert engine.predict_price(_record()) == engine.predict_price(_record())
