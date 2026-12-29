"""Run the modelling stage on the saved modelling frame and write the bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pricing.config import load_config  # noqa: E402
from pricing.data import sha256_file  # noqa: E402
from pricing.pipeline_bundle import train_and_bundle  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    processed = ROOT / cfg["data"]["processed_dir"]
    frame = pd.read_parquet(processed / "modeling_frame.parquet")
    profile = np.load(processed / "market_profile.npz")["profile"]
    # Data fingerprint: pinned raw-file digests, zone-lookup digest and the modelling-frame digest.
    components = {
        "raw_trip_files_sha256": cfg["data"]["hashes"],
        "zone_lookup_sha256": cfg["data"]["zone_lookup_sha256"],
        "modeling_frame_sha256": sha256_file(processed / "modeling_frame.parquet"),
        "market_profile_sha256": sha256_file(processed / "market_profile.npz"),
    }
    data_hash = hashlib.sha256(json.dumps(components, sort_keys=True).encode("utf-8")).hexdigest()
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "data_fingerprint.json").write_text(
        json.dumps({"data_sha256": data_hash, "components": components}, indent=2) + "\n", encoding="utf-8"
    )
    started = time.time()
    result = train_and_bundle(
        frame,
        cfg,
        ROOT,
        profile,
        reports_dir=ROOT / "reports",
        figures_dir=ROOT / "figures",
        bundle_path=ROOT / "models" / "pricing_bundle.joblib",
        data_hash=data_hash,
    )
    head = result["artifacts"]["headline"]
    print(
        f"winner={head['winner_family']} alpha={head['policy_alpha']} seconds={time.time() - started:.0f}", flush=True
    )


if __name__ == "__main__":
    main()
