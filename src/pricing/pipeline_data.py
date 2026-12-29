"""Data stages: streaming aggregation of the raw Parquet files and the modelling frame.

Stage 1 (aggregate): one streaming pass over all raw row groups. Produces demand counts
per zone and 15-minute slot, zone-hour sums for the identification audit, daily market
series, a reproducible 0.5% trip sample, and a drop log for every validity rule.

Stage 2 (frame): joins the sample with request-time market features computed from
the counts. Market profile = training days only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pricing.config import config_hash
from pricing.data import apply_validity, iter_row_groups, verify_sha256
from pricing.market import (
    accumulate_counts,
    bin_index,
    demand_pressure,
    lagged_window,
    typical_profile,
)

SAMPLE_COLUMNS = [
    "request_datetime",
    "pickup_datetime",
    "dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "hvfhs_license_num",
    "shared_request_flag",
    "wav_request_flag",
    "trip_miles",
    "trip_time",
    "base_passenger_fare",
    "driver_pay",
]
TIME_BANDS = [
    (0, 5, "overnight"),
    (6, 9, "morning_peak"),
    (10, 14, "midday"),
    (15, 19, "evening_peak"),
    (20, 23, "late_evening"),
]
DISTANCE_EDGES = [0.0, 2.0, 5.0, 10.0, np.inf]
DISTANCE_LABELS = ["under_2_mi", "2_to_5_mi", "5_to_10_mi", "over_10_mi"]


def _label_time_band(hour: np.ndarray) -> np.ndarray:
    labels = np.empty(len(hour), dtype=object)
    for low, high, name in TIME_BANDS:
        labels[(hour >= low) & (hour <= high)] = name
    return labels


def load_zone_lookup(path: str | Path, expected_sha256: str | None = None) -> pd.DataFrame:
    """Read the TLC taxi-zone lookup; verify its SHA-256 when an expected digest is configured."""
    if expected_sha256:
        verify_sha256(path, expected_sha256)
    lookup = pd.read_csv(path)
    lookup = lookup.rename(columns={"LocationID": "zone_id", "Borough": "borough", "Zone": "zone_name"})
    return lookup[["zone_id", "borough", "zone_name"]]


def stage_aggregate(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    """Stream the raw months, validate rows, and write counts, sums, sample and drop logs."""
    d = cfg["data"]
    raw_dir = root / d["raw_dir"]
    processed = root / d["processed_dir"]
    reports = root / "reports"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(d["window_start"])
    end = pd.Timestamp(d["window_end"])
    bin_minutes = int(d["bin_minutes"])
    z_min, z_max = int(d["zone_min_id"]), int(d["zone_max_id"])
    n_bins = int((end - start) / pd.Timedelta(minutes=bin_minutes))
    n_hours = int((end - start) / pd.Timedelta(hours=1))
    n_days = int((end - start) / pd.Timedelta(days=1))
    n_zones = z_max + 1

    counts = np.zeros((n_zones, n_bins), dtype=np.int64)
    trips_zone_hour = np.zeros((n_zones, n_hours), dtype=np.int64)
    fare_zone_hour = np.zeros((n_zones, n_hours), dtype=np.float64)
    miles_zone_hour = np.zeros((n_zones, n_hours), dtype=np.float64)
    daily = {k: np.zeros(n_days) for k in ("trips", "fare", "driver_pay", "miles", "minutes")}
    seed = int(cfg["project"]["seed"])
    fraction = float(d["sample_fraction"])
    samples: list[pd.DataFrame] = []
    drop_log: dict[str, Any] = {"months": {}}

    for month_index, month in enumerate(d["months"]):
        path = raw_dir / f"fhvhv_tripdata_{month}.parquet"
        verify_sha256(path, d["hashes"][month])
        month_totals: dict[str, int] = {}
        for row_group, frame in iter_row_groups(path):
            clean, log = apply_validity(frame, start, end, z_min, z_max)
            for key, value in log.items():
                month_totals[key] = month_totals.get(key, 0) + int(value)
            if clean.empty:
                continue
            zone = clean["PULocationID"].to_numpy(dtype=np.int64)
            request = clean["request_datetime"]
            bins = bin_index(request, start, bin_minutes)
            hours = bin_index(request, start, 60)
            accumulate_counts(counts, zone, bins)
            flat = zone * n_hours + hours
            size = n_zones * n_hours
            trips_zone_hour += np.bincount(flat, minlength=size).reshape(n_zones, n_hours)
            fare_zone_hour += np.bincount(
                flat, weights=clean["base_passenger_fare"].to_numpy(), minlength=size
            ).reshape(n_zones, n_hours)
            miles_zone_hour += np.bincount(flat, weights=clean["trip_miles"].to_numpy(), minlength=size).reshape(
                n_zones, n_hours
            )
            day = bin_index(request, start, 1440)
            for key, values in (
                ("trips", np.ones(len(clean))),
                ("fare", clean["base_passenger_fare"].to_numpy()),
                ("driver_pay", clean["driver_pay"].to_numpy()),
                ("miles", clean["trip_miles"].to_numpy()),
                ("minutes", clean["trip_time"].to_numpy() / 60.0),
            ):
                daily[key] += np.bincount(day, weights=values, minlength=n_days)[:n_days]
            rng = np.random.default_rng([seed, month_index, row_group])
            keep = rng.random(len(clean)) < fraction
            sample = clean.loc[keep, SAMPLE_COLUMNS].copy()
            sample["month"] = month
            samples.append(sample)
        drop_log["months"][month] = month_totals

    sample_df = pd.concat(samples, ignore_index=True)
    for column in ("hvfhs_license_num", "shared_request_flag", "wav_request_flag"):
        sample_df[column] = sample_df[column].astype(str)
    sample_df.to_parquet(processed / "sample_trips.parquet", index=False)
    np.savez_compressed(
        processed / "timeline_counts.npz",
        counts=counts,
        trips_zone_hour=trips_zone_hour,
        fare_zone_hour=fare_zone_hour,
        miles_zone_hour=miles_zone_hour,
        daily_trips=daily["trips"],
        daily_fare=daily["fare"],
        daily_driver_pay=daily["driver_pay"],
        daily_miles=daily["miles"],
        daily_minutes=daily["minutes"],
        window_start=np.array(str(start)),
        bin_minutes=np.array(bin_minutes),
    )
    totals = {k: sum(m.get(k, 0) for m in drop_log["months"].values()) for k in next(iter(drop_log["months"].values()))}
    summary = {
        "source": "NYC TLC HVFHV trip records 2024-01..2024-03 (Parquet, SHA-256 verified)",
        "window": [str(start), str(end)],
        "totals": totals,
        "valid_trips": int(totals["kept_rows"]),
        "sample_trips": int(len(sample_df)),
        "sample_fraction": fraction,
        "months": drop_log["months"],
        "config_sha256": config_hash(cfg),
    }
    (reports / "cleaning_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    daily_frame = pd.DataFrame(
        {
            "date": pd.date_range(start, periods=n_days, freq="D").strftime("%Y-%m-%d"),
            "trips": daily["trips"].astype(int),
            "mean_fare": daily["fare"] / np.maximum(daily["trips"], 1),
            "mean_driver_pay": daily["driver_pay"] / np.maximum(daily["trips"], 1),
            "driver_share_of_fare": daily["driver_pay"] / np.maximum(daily["fare"], 1e-9),
            "mean_miles": daily["miles"] / np.maximum(daily["trips"], 1),
            "mean_minutes": daily["minutes"] / np.maximum(daily["trips"], 1),
        }
    )
    daily_frame.to_csv(reports / "daily_market_series.csv", index=False)
    return summary


def stage_frame(cfg: dict[str, Any], root: Path) -> pd.DataFrame:
    """Attach request-time market features to the sample and write the modelling frame."""
    d = cfg["data"]
    processed = root / d["processed_dir"]
    reports = root / "reports"
    start = pd.Timestamp(d["window_start"])
    bin_minutes = int(d["bin_minutes"])
    lags = int(cfg["market"]["lags"])
    smoothing = float(cfg["market"]["smoothing"])

    archive = np.load(processed / "timeline_counts.npz")
    counts = archive["counts"]
    sample = pd.read_parquet(processed / "sample_trips.parquet")
    first_test = pd.Timestamp(f"{d['test_months'][0]}-01")
    n_train_days = int((first_test - start).days)
    profile = typical_profile(counts, n_train_days)

    sample = sample.reset_index(drop=True)
    zone = sample["PULocationID"].to_numpy(dtype=np.int64)
    bins = bin_index(sample["request_datetime"], start, bin_minutes)
    recent, expected = lagged_window(zone, bins, counts, profile, lags)
    pressure = demand_pressure(recent, expected, smoothing)

    lookup = load_zone_lookup(root / d["zone_lookup"], d.get("zone_lookup_sha256"))
    borough = sample["PULocationID"].map(lookup.set_index("zone_id")["borough"])
    hour = sample["request_datetime"].dt.hour.to_numpy()
    test_start = pd.Timestamp(f"{d['test_months'][0]}-01")
    request_month = sample["request_datetime"].dt.strftime("%Y-%m")
    frame = pd.DataFrame(
        {
            "request_datetime": sample["request_datetime"],
            "request_month": request_month,
            "file_month": sample["month"],
            # Split by request time: a few trips are stored in the adjacent month's file.
            "split": np.where(sample["request_datetime"] >= test_start, "test", "train"),
            "day": ((sample["request_datetime"] - start).dt.total_seconds() // 86400).astype(int),
            "hour": hour,
            "dow": sample["request_datetime"].dt.weekday.to_numpy(),
            "PULocationID": sample["PULocationID"].astype(int),
            "DOLocationID": sample["DOLocationID"].astype(int),
            "hvfhs_license_num": sample["hvfhs_license_num"],
            "shared_request_flag": sample["shared_request_flag"],
            "wav_request_flag": sample["wav_request_flag"],
            "trip_miles": sample["trip_miles"].astype(float),
            "trip_time": sample["trip_time"].astype(float),
            "base_passenger_fare": sample["base_passenger_fare"].astype(float),
            "driver_pay": sample["driver_pay"].astype(float),
            "recent_requests_60m": recent,
            "expected_requests_60m": expected,
            "demand_pressure": pressure,
            "pu_borough": borough.fillna("Unknown").astype(str),
            "time_band": _label_time_band(hour),
            "distance_band": pd.cut(
                sample["trip_miles"].astype(float), bins=DISTANCE_EDGES, labels=DISTANCE_LABELS, right=False
            ).astype(str),
        }
    )
    if not np.isfinite(frame[["recent_requests_60m", "expected_requests_60m", "demand_pressure"]].to_numpy()).all():
        raise ValueError("non-finite market features")
    frame.to_parquet(processed / "modeling_frame.parquet", index=False)
    np.savez_compressed(processed / "market_profile.npz", profile=profile, n_train_days=np.array(n_train_days))

    spill = int((frame["request_month"] != frame["file_month"]).sum())
    train_days = sorted(frame.loc[frame["split"] == "train", "day"].unique().tolist())
    test_days = sorted(frame.loc[frame["split"] == "test", "day"].unique().tolist())
    split_summary = {
        "train_months": d["train_months"],
        "test_months": d["test_months"],
        "train_rows": int((frame["split"] == "train").sum()),
        "test_rows": int((frame["split"] == "test").sum()),
        "train_days": len(train_days),
        "test_days": len(test_days),
        "shared_days": sorted(set(train_days) & set(test_days)),
        "profile_days_used": n_train_days,
        "profile_uses_test_days": False,
        "time_order": "all train days precede all test days",
        "split_key": "request_datetime (not file month)",
        "sample_rows_in_adjacent_month_file": spill,
        "train_months_config": d["train_months"],
    }
    if split_summary["shared_days"]:
        raise ValueError("train and test share calendar days")
    if max(train_days) >= min(test_days):
        raise ValueError("train days are not strictly before test days")
    (reports / "split_summary.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")
    return frame


def stage_identification(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    """Run the zone-hour identification audit on the full population panel."""
    from pricing.elasticity_audit import run_audit, zone_hour_panel

    processed = root / cfg["data"]["processed_dir"]
    reports = root / "reports"
    archive = np.load(processed / "timeline_counts.npz")
    panel = zone_hour_panel(
        archive["trips_zone_hour"],
        archive["fare_zone_hour"],
        archive["miles_zone_hour"],
        int(cfg["elasticity_audit"]["min_trips_per_cell"]),
    )
    summary, verdict = run_audit(panel)
    summary.to_csv(reports / "identification_audit.csv", index=False)
    verdict = {**verdict, "cells": int(len(panel))}
    (reports / "identification_audit.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return verdict
