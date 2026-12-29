"""Feature specification, leakage guards and per-family preprocessing pipelines.

All encoders and scalers are fitted inside a sklearn Pipeline on training rows only.
Nominal variables (zones, hour, weekday, platform, flags) are one-hot encoded for
linear and random-forest models. The gradient-boosting model uses native categorical
handling on the same categories. Ordinal label codes are never used as numbers for
linear models.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "base_passenger_fare"
GROUP = "day"

ZONE_COLS = ["PULocationID", "DOLocationID"]
TIME_COLS = ["hour", "dow"]
PLATFORM_COLS = ["hvfhs_license_num", "shared_request_flag", "wav_request_flag"]
ROUTE_COLS = ["trip_miles", "trip_minutes"]
MARKET_COLS = ["recent_requests_60m_log1p", "demand_pressure_log"]

CATEGORICAL_COLS = ZONE_COLS + TIME_COLS + PLATFORM_COLS
NUMERIC_COLS = ROUTE_COLS + MARKET_COLS

FEATURE_SETS: dict[str, list[str]] = {
    "full": ZONE_COLS + TIME_COLS + PLATFORM_COLS + ROUTE_COLS + MARKET_COLS,
    "no_market": ZONE_COLS + TIME_COLS + PLATFORM_COLS + ROUTE_COLS,
    "no_route": ZONE_COLS + TIME_COLS + PLATFORM_COLS + MARKET_COLS,
    "booking_only": ZONE_COLS + TIME_COLS + PLATFORM_COLS,
}

# Columns that are outcomes of the trip, settlement amounts, or derived from the target.
BANNED_AS_FEATURES: frozenset[str] = frozenset(
    {
        TARGET,
        "driver_pay",
        "cost_per_minute",
        "dynamic_price",
        "multiplier",
        "policy_branch",
        "tips",
        "tolls",
        "bcf",
        "sales_tax",
        "congestion_surcharge",
        "airport_fee",
        "on_scene_datetime",
        "pickup_datetime",
        "dropoff_datetime",
        "wait_seconds",
        "driver_share",
        "fare_per_mile",
        "fare_per_minute",
        "observed_multiplier",
        "realized_margin",
        "split",
        GROUP,
    }
)

MAX_HGB_CATEGORIES = 200  # HistGradientBoosting needs codes < max_bins (255)


def add_derived_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add model inputs derived from raw request-time and route-proxy columns.

    Idempotent: safe to call on training frames and on serving records.
    """
    out = frame.copy()
    out["trip_minutes"] = out["trip_time"].astype(float) / 60.0
    out["recent_requests_60m_log1p"] = np.log1p(out["recent_requests_60m"].astype(float))
    out["demand_pressure_log"] = np.log(out["demand_pressure"].astype(float))
    return out


def feature_columns(feature_set: str) -> list[str]:
    """Return the ordered column list of a named feature set after leakage checks."""
    if feature_set not in FEATURE_SETS:
        raise KeyError(f"unknown feature set {feature_set!r}; choose from {sorted(FEATURE_SETS)}")
    columns = list(FEATURE_SETS[feature_set])
    validate_feature_spec(columns)
    return columns


def validate_feature_spec(columns: list[str]) -> None:
    """Raise if a feature is banned (target-derived, settlement, outcome or split column)."""
    leaked = sorted(set(columns) & BANNED_AS_FEATURES)
    if leaked:
        raise ValueError(f"banned columns used as features: {leaked}")
    if len(set(columns)) != len(columns):
        raise ValueError("duplicate feature names")


def _split_columns(columns: list[str]) -> tuple[list[str], list[str]]:
    categorical = [c for c in columns if c in CATEGORICAL_COLS]
    numeric = [c for c in columns if c not in CATEGORICAL_COLS]
    return categorical, numeric


def build_preprocessor(
    kind: str, feature_set: str, min_frequency: int, scale_numeric: bool, max_categories: int = 80
) -> tuple[ColumnTransformer, list[str]]:
    """Build the column transformer for one model family.

    kind: "sparse_onehot" (ridge), "dense_onehot" (random forest), or "ordinal" (HGB).
    Returns the transformer and the ordered categorical columns (for HGB masks).
    """
    columns = feature_columns(feature_set)
    categorical, numeric = _split_columns(columns)
    transformers: list[tuple[str, Any, list[str]]] = []
    if categorical:
        if kind == "sparse_onehot":
            encoder: Any = OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=min_frequency,
                max_categories=max_categories,
                sparse_output=True,
            )
        elif kind == "dense_onehot":
            encoder = OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=min_frequency,
                max_categories=max_categories,
                sparse_output=False,
                dtype=np.float32,
            )
        elif kind == "ordinal":
            encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=np.nan,
                encoded_missing_value=np.nan,
                min_frequency=min_frequency,
                max_categories=MAX_HGB_CATEGORIES,
                dtype=np.float64,
            )
        else:
            raise ValueError(f"unknown preprocessing kind {kind!r}")
        transformers.append(("categorical", encoder, categorical))
    if numeric:
        transformers.append(("numeric", StandardScaler() if scale_numeric else "passthrough", numeric))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False), categorical
