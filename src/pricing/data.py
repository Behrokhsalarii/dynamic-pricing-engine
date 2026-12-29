"""Raw data access, integrity checks and trip validity rules.

Source: NYC Taxi & Limousine Commission, High Volume For-Hire Vehicle (HVFHV)
trip records, 2024-01 to 2024-03 (Uber, Lyft and Via trips dispatched in NYC).
Monetary fields are in US dollars. Timestamps are naive New York local time.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RAW_COLUMNS: list[str] = [
    "hvfhs_license_num",
    "request_datetime",
    "pickup_datetime",
    "dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_miles",
    "trip_time",
    "base_passenger_fare",
    "driver_pay",
    "shared_request_flag",
    "access_a_ride_flag",
    "wav_request_flag",
]
STRING_COLUMNS: list[str] = [
    "hvfhs_license_num",
    "shared_request_flag",
    "access_a_ride_flag",
    "wav_request_flag",
]


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_sha256(path: str | Path, expected: str) -> None:
    """Raise ValueError if the file does not match the expected digest."""
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def iter_row_groups(path: str | Path, columns: Sequence[str] = RAW_COLUMNS) -> Iterator[tuple[int, pd.DataFrame]]:
    """Yield (row_group_index, DataFrame) with string columns dictionary-encoded.

    Reading by row group with column projection keeps memory bounded on
    the ~20M-row monthly files.
    """
    parquet = pq.ParquetFile(path, read_dictionary=[c for c in STRING_COLUMNS if c in columns])
    for index in range(parquet.num_row_groups):
        table = parquet.read_row_group(index, columns=list(columns))
        yield index, table.to_pandas()


def validity_rules(
    frame: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    zone_min: int,
    zone_max: int,
) -> list[tuple[str, pd.Series]]:
    """Ordered, named validity rules. A row must pass all of them to be used.

    The order matters only for reporting how many rows each rule removes.
    """
    zones_ok = frame["PULocationID"].between(zone_min, zone_max) & frame["DOLocationID"].between(zone_min, zone_max)
    fare = frame["base_passenger_fare"]
    return [
        (
            "request_outside_window",
            (frame["request_datetime"] >= window_start) & (frame["request_datetime"] < window_end),
        ),
        ("pickup_before_request", frame["pickup_datetime"] >= frame["request_datetime"]),
        ("dropoff_not_after_pickup", frame["dropoff_datetime"] > frame["pickup_datetime"]),
        ("zone_not_in_service_area", zones_ok),
        ("access_a_ride_administered", frame["access_a_ride_flag"].astype(str) != "Y"),
        ("fare_not_positive_or_missing", np.isfinite(fare) & (fare > 0)),
        ("miles_not_positive_or_missing", frame["trip_miles"] > 0),
        ("trip_time_not_positive_or_missing", frame["trip_time"] > 0),
        ("driver_pay_not_positive_or_missing", frame["driver_pay"] > 0),
    ]


def apply_validity(
    frame: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    zone_min: int,
    zone_max: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter rows by the validity rules and return the kept rows plus a drop log."""
    remaining = pd.Series(True, index=frame.index)
    log: dict[str, int] = {"input_rows": int(len(frame))}
    for name, ok in validity_rules(frame, window_start, window_end, zone_min, zone_max):
        log[f"dropped_{name}"] = int((remaining & ~ok.fillna(False).astype(bool)).sum())
        remaining &= ok.fillna(False).astype(bool)
    log["kept_rows"] = int(remaining.sum())
    return frame.loc[remaining].copy(), log
