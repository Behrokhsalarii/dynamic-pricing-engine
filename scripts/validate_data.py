"""Validate data artefacts before modelling: pinned digests, reconciliation, split and leakage contracts.

Exits non-zero on the first failed check, so ``make validate`` stops the pipeline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pricing.config import load_config  # noqa: E402
from pricing.data import sha256_file  # noqa: E402
from pricing.features import BANNED_AS_FEATURES, feature_columns  # noqa: E402


def check(condition: bool, message: str, failures: list[str]) -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {message}")
    if not condition:
        failures.append(message)


def main() -> int:
    cfg = load_config(ROOT / "config" / "config.yaml")
    data = cfg["data"]
    failures: list[str] = []

    for month in data["months"]:
        path = ROOT / data["raw_dir"] / f"fhvhv_tripdata_{month}.parquet"
        digest = sha256_file(path) if path.exists() else "missing"
        check(digest == data["hashes"][month], f"raw SHA-256 matches pin: {path.name}", failures)
    zone = ROOT / data["zone_lookup"]
    check(
        zone.exists() and sha256_file(zone) == data["zone_lookup_sha256"],
        "zone lookup SHA-256 matches pin",
        failures,
    )

    cleaning = json.loads((ROOT / "reports" / "cleaning_report.json").read_text(encoding="utf-8"))
    totals = cleaning["totals"]
    dropped = sum(v for k, v in totals.items() if k.startswith("dropped_"))
    check(
        totals["input_rows"] == totals["kept_rows"] + dropped,
        "cleaning report reconciles: input = kept + dropped",
        failures,
    )
    check(
        sum(m["input_rows"] for m in cleaning["months"].values()) == totals["input_rows"],
        "per-month input rows sum to total",
        failures,
    )

    split = json.loads((ROOT / "reports" / "split_summary.json").read_text(encoding="utf-8"))
    check(split["shared_days"] == [], "no calendar day is shared between train and test", failures)
    check(split["profile_uses_test_days"] is False, "demand profile uses training days only", failures)
    check(split["time_order"] == "all train days precede all test days", "train precedes test in time", failures)

    frame = pd.read_parquet(ROOT / data["processed_dir"] / "modeling_frame.parquet", columns=["split", "day"])
    check(set(frame["split"]) == {"train", "test"}, "modelling frame has train and test rows", failures)
    overlap = set(frame.loc[frame.split == "train", "day"]) & set(frame.loc[frame.split == "test", "day"])
    check(not overlap, "train and test share no day in the modelling frame", failures)

    columns = feature_columns("full")
    check(not set(columns) & BANNED_AS_FEATURES, "primary feature set contains no banned column", failures)
    check(
        "cost_per_minute" not in columns and "driver_pay" not in columns,
        "cost and driver pay are absent from features",
        failures,
    )

    if failures:
        print(f"validation failed: {len(failures)} check(s)")
        return 1
    print("validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
