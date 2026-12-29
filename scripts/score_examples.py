"""Price example requests in a fresh Python process that loads only the bundle.

Writes ``outputs/example_predictions.json``. The bundle contains everything needed; no pipeline code
or data files are read by the scoring step itself other than the bundle.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models" / "pricing_bundle.joblib"
OUTPUT = ROOT / "outputs" / "example_predictions.json"

SCORER = """
import json, sys
sys.path.insert(0, sys.argv[1])
from pricing.pricing_engine import PricingEngine
engine = PricingEngine.load(sys.argv[2])
requests = json.loads(sys.argv[3])
results = []
for item in requests:
    base = item.pop("base_fare", None)
    results.append({"input": item, "output": engine.predict_price(item, base_fare=base)})
print(json.dumps(results))
"""

EXAMPLES = [
    {
        "PULocationID": 132,
        "DOLocationID": 230,
        "hvfhs_license_num": "HV0003",
        "shared_request_flag": "N",
        "wav_request_flag": "N",
        "request_datetime": "2024-03-04T18:00:00",
        "trip_miles": 8.2,
        "trip_minutes": 32.0,
        "recent_requests_60m": 900.0,
    },
    {
        "PULocationID": 132,
        "DOLocationID": 230,
        "hvfhs_license_num": "HV0005",
        "shared_request_flag": "N",
        "wav_request_flag": "N",
        "request_datetime": "2024-03-04T03:00:00",
        "trip_miles": 8.2,
        "trip_minutes": 32.0,
        "recent_requests_60m": 40.0,
        "base_fare": 30.0,
    },
]


def main() -> int:
    proc = subprocess.run(
        [sys.executable, "-c", SCORER, str(ROOT / "src"), str(BUNDLE), json.dumps(EXAMPLES)],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    results = json.loads(proc.stdout.strip().splitlines()[-1])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for row in results:
        out = row["output"]
        print(
            f"base={out['base_fare_pred']:.2f} ({out['base_fare_source']}) multiplier={out['multiplier']:.3f} "
            f"dynamic={out['dynamic_price']:.2f} branch={out['policy_branch']}"
        )
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
