"""Self-contained pricing bundle and the predict_price serving API.

The bundle is one joblib file holding: the fitted fare pipeline (no market features),
the policy parameters, the training-only demand profile, the feature spec, and golden
records with their expected outputs for fresh-process verification.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from pricing import __version__
from pricing.features import add_derived_features, feature_columns
from pricing.market import demand_pressure, expected_for_timestamp
from pricing.policy import branch_labels, multiplier

KNOWN_LICENSES = ("HV0002", "HV0003", "HV0004", "HV0005")
REQUIRED_KEYS = (
    "PULocationID",
    "DOLocationID",
    "hvfhs_license_num",
    "shared_request_flag",
    "wav_request_flag",
    "request_datetime",
    "trip_miles",
    "trip_minutes",
    "recent_requests_60m",
)


def _library_versions() -> dict[str, str]:
    import joblib
    import numpy
    import pandas
    import sklearn

    return {
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class PricingEngine:
    """Loads a bundle and prices a single trip request using only its own artifacts."""

    def __init__(self, bundle: Mapping[str, Any]) -> None:
        required = {"base_pipeline", "policy", "profile", "zone_ids", "feature_columns", "metadata"}
        missing = required - set(bundle)
        if missing:
            raise ValueError(f"bundle is missing keys: {sorted(missing)}")
        self.base_pipeline = bundle["base_pipeline"]
        self.policy = dict(bundle["policy"])
        self.profile = np.asarray(bundle["profile"])
        self.zone_ids = set(int(z) for z in bundle["zone_ids"])
        self.feature_columns = list(bundle["feature_columns"])
        self.metadata = dict(bundle["metadata"])

    @classmethod
    def load(cls, path: str | Path) -> PricingEngine:
        return cls(joblib.load(path))

    def _validate(self, record: Mapping[str, Any]) -> None:
        missing = [k for k in REQUIRED_KEYS if k not in record]
        if missing:
            raise ValueError(f"record is missing required keys: {missing}")
        for key in ("PULocationID", "DOLocationID"):
            if int(record[key]) not in self.zone_ids:
                raise ValueError(f"{key}={record[key]} is not a served taxi zone")
        if str(record["hvfhs_license_num"]) not in KNOWN_LICENSES:
            raise ValueError(f"unknown platform license {record['hvfhs_license_num']!r}")
        for key in ("shared_request_flag", "wav_request_flag"):
            if str(record[key]) not in ("Y", "N"):
                raise ValueError(f"{key} must be 'Y' or 'N'")
        if float(record["trip_miles"]) <= 0 or float(record["trip_minutes"]) <= 0:
            raise ValueError("trip_miles and trip_minutes must be positive estimates")
        if float(record["recent_requests_60m"]) < 0:
            raise ValueError("recent_requests_60m cannot be negative")

    def predict_price(self, features: Mapping[str, Any], base_fare: float | None = None) -> dict[str, Any]:
        """Return the dynamic price for one request.

        ``base_fare`` (no-surge fare) is optional. When supplied it replaces the model's
        prediction and is reported with ``base_fare_source = "supplied"``; otherwise the
        fitted pipeline predicts it. The multiplier is applied to the base fare only.
        """
        record = features
        self._validate(record)
        request_time = pd.Timestamp(record["request_datetime"])
        zone = int(record["PULocationID"])
        expected = expected_for_timestamp(zone, request_time, self.profile, int(self.policy["lags"]))
        recent = float(record["recent_requests_60m"])
        pressure = float(demand_pressure(recent, expected, float(self.policy["smoothing"]))[()])
        frame = pd.DataFrame(
            [
                {
                    "PULocationID": zone,
                    "DOLocationID": int(record["DOLocationID"]),
                    "hour": request_time.hour,
                    "dow": request_time.weekday(),
                    "hvfhs_license_num": str(record["hvfhs_license_num"]),
                    "shared_request_flag": str(record["shared_request_flag"]),
                    "wav_request_flag": str(record["wav_request_flag"]),
                    "trip_miles": float(record["trip_miles"]),
                    "trip_time": float(record["trip_minutes"]) * 60.0,
                    "recent_requests_60m": recent,
                    "expected_requests_60m": expected,
                    "demand_pressure": pressure,
                }
            ]
        )
        frame = add_derived_features(frame)
        if base_fare is None:
            base = float(self.base_pipeline.predict(frame[self.feature_columns])[0])
            source = "model"
        else:
            if not np.isfinite(float(base_fare)) or float(base_fare) <= 0:
                raise ValueError("base_fare must be a positive finite number")
            base = float(base_fare)
            source = "supplied"
        mult = float(
            multiplier(
                np.array([pressure]),
                float(self.policy["alpha"]),
                float(self.policy["lower"]),
                float(self.policy["upper"]),
            )[0]
        )
        branch = str(branch_labels(np.array([mult]), float(self.policy["lower"]), float(self.policy["upper"]))[0])
        return {
            "base_fare_pred": round(base, 6),
            "base_fare_source": source,
            "demand_pressure": round(pressure, 6),
            "multiplier": round(mult, 6),
            "dynamic_price": round(base * mult, 6),
            "policy_branch": branch,
            "currency_units": "dataset currency (USD for NYC trips)",
        }


def build_bundle(
    *,
    base_pipeline: Any,
    alpha: float,
    lower: float,
    upper: float,
    smoothing: float,
    lags: int,
    profile: np.ndarray,
    zone_ids: list[int],
    feature_set: str,
    data_hash: str,
    config_hash: str,
    golden_records: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a self-contained bundle dictionary (serialisable with joblib)."""
    columns = feature_columns(feature_set)
    metadata: dict[str, Any] = {
        "package_version": __version__,
        "python": platform.python_version(),
        "library_versions": _library_versions(),
        "git_sha": _git_sha(),
        "data_sha256": data_hash,
        "config_sha256": config_hash,
        "feature_set": feature_set,
        "as_of": (
            "trip_miles and trip_minutes are realised trip values used as proxies for a quote-time route "
            "estimate; market profile fitted on training months only"
        ),
        "created_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "artifact_sha256_note": "computed by the caller after save",
    }
    if extra:
        metadata.update(extra)
    golden = []
    engine = PricingEngine(
        {
            "base_pipeline": base_pipeline,
            "policy": {"alpha": alpha, "lower": lower, "upper": upper, "smoothing": smoothing, "lags": lags},
            "profile": profile,
            "zone_ids": zone_ids,
            "feature_columns": columns,
            "metadata": metadata,
        }
    )
    for record in golden_records:
        golden.append({"input": record, "expected": engine.predict_price(record)})
    metadata["golden_count"] = len(golden)
    return {
        "base_pipeline": base_pipeline,
        "policy": {"alpha": alpha, "lower": lower, "upper": upper, "smoothing": smoothing, "lags": lags},
        "profile": profile,
        "zone_ids": zone_ids,
        "feature_columns": columns,
        "metadata": metadata,
        "golden": golden,
    }


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
