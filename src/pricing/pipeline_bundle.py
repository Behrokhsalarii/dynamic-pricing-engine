"""Build, save and verify the deployable bundle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from pricing.config import config_hash
from pricing.features import feature_columns
from pricing.pipeline_model import run_modeling
from pricing.pricing_engine import build_bundle, file_sha256


def golden_inputs(rows: pd.DataFrame) -> list[dict[str, Any]]:
    """Serving-style request records (no target, no settlement fields)."""
    records = []
    for _, row in rows.iterrows():
        records.append(
            {
                "PULocationID": int(row["PULocationID"]),
                "DOLocationID": int(row["DOLocationID"]),
                "hvfhs_license_num": str(row["hvfhs_license_num"]),
                "shared_request_flag": str(row["shared_request_flag"]),
                "wav_request_flag": str(row["wav_request_flag"]),
                "request_datetime": pd.Timestamp(row["request_datetime"]).isoformat(),
                "trip_miles": float(row["trip_miles"]),
                "trip_minutes": float(row["trip_time"]) / 60.0,
                "recent_requests_60m": float(row["recent_requests_60m"]),
            }
        )
    return records


def train_and_bundle(
    frame: pd.DataFrame,
    cfg: dict[str, Any],
    root: Path,
    profile: np.ndarray,
    *,
    reports_dir: Path,
    figures_dir: Path | None,
    bundle_path: Path | None,
    data_hash: str,
) -> dict[str, Any]:
    """Run the modelling stage and, when a path is given, save the bundle and its manifest."""
    artifacts = run_modeling(frame, cfg, reports_dir, figures_dir)
    golden = golden_inputs(artifacts["golden_rows"])
    cfg_hash = config_hash(cfg)
    bundle = build_bundle(
        base_pipeline=artifacts["base_model"],
        alpha=artifacts["alpha"],
        lower=artifacts["lower"],
        upper=artifacts["upper"],
        smoothing=float(cfg["market"]["smoothing"]),
        lags=int(cfg["market"]["lags"]),
        profile=profile,
        zone_ids=artifacts["zone_ids"],
        feature_set="no_market",
        data_hash=data_hash,
        config_hash=cfg_hash,
        golden_records=golden,
        extra={
            "winner_family": artifacts["winner"],
            "best_params": {
                k: {kk: (vv if not hasattr(vv, "item") else vv.item()) for kk, vv in v.items()}
                for k, v in artifacts["best_params"].items()
            },
        },
    )
    manifest: dict[str, Any] = {
        "bundle_file": None,
        "feature_columns": feature_columns("no_market"),
        "golden_count": len(golden),
        "policy": bundle["policy"],
        "winner_family": artifacts["winner"],
    }
    if bundle_path is not None:
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, bundle_path, compress=3)
        manifest["bundle_file"] = bundle_path.name
        manifest["bundle_sha256"] = file_sha256(bundle_path)
        manifest["bundle_bytes"] = bundle_path.stat().st_size
        (bundle_path.parent / "bundle_manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8"
        )
    return {"artifacts": artifacts, "bundle": bundle, "manifest": manifest}
