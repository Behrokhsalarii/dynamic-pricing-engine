"""Download the NYC TLC High-Volume FHV trip records (2024-01 to 2024-03) and the taxi-zone lookup.

Every file is verified against the SHA-256 digest pinned in ``config/config.yaml``. A file that is
already present and matches is kept; a mismatching file is never used. Run from the repository root:

    python scripts/download_data.py
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pricing.config import load_config  # noqa: E402
from pricing.data import sha256_file  # noqa: E402

TRIP_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_{month}.parquet"
ZONE_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"


def _fetch(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as handle:  # noqa: S310
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            handle.write(block)
    partial.replace(destination)


def ensure_file(url: str, destination: Path, expected_sha256: str, *, force: bool = False) -> str:
    """Return ``present``, ``downloaded``; raise ``ValueError`` if the digest does not match."""
    if destination.exists() and not force and sha256_file(destination) == expected_sha256:
        return "present"
    _fetch(url, destination)
    actual = sha256_file(destination)
    if actual != expected_sha256:
        destination.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch for {destination.name}: expected {expected_sha256}, got {actual}")
    return "downloaded"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="re-download even when the file already matches")
    args = parser.parse_args()

    cfg = load_config(ROOT / "config" / "config.yaml")
    data = cfg["data"]
    raw_dir = ROOT / data["raw_dir"]
    for month in data["months"]:
        destination = raw_dir / f"fhvhv_tripdata_{month}.parquet"
        status = ensure_file(TRIP_URL.format(month=month), destination, data["hashes"][month], force=args.force)
        print(f"{destination.relative_to(ROOT)}: {status}, sha256 verified")

    zone_path = ROOT / data["zone_lookup"]
    status = ensure_file(ZONE_URL, zone_path, data["zone_lookup_sha256"], force=args.force)
    print(f"{zone_path.relative_to(ROOT)}: {status}, sha256 verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
