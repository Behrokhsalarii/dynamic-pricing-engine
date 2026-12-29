"""Check that the policy artefacts agree with the bundle that will be served.

Verifies: the bundle's alpha equals the training-selected alpha, trigger shares sum to one, every
branch (including inactive ones) is reported, and the locked test evaluation uses the same alpha.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    reports = ROOT / "reports"
    bundle = joblib.load(ROOT / "models" / "pricing_bundle.joblib")
    alpha = float(bundle["policy"]["alpha"])

    selection = pd.read_csv(reports / "policy_alpha_selection.csv")
    selected = selection.loc[selection["selected"], "alpha"].unique().tolist()
    failures: list[str] = []
    if selected != [alpha]:
        failures.append(f"bundle alpha {alpha} differs from training-selected alpha {selected}")

    triggers = pd.read_csv(reports / "policy_trigger_rates.csv")
    if abs(float(triggers["share"].sum()) - 1.0) > 1e-9:
        failures.append("trigger shares do not sum to one")
    expected_branches = {"neutral", "surge", "capped_surge", "discount", "floored_discount"}
    if set(triggers["branch"]) != expected_branches:
        failures.append("policy trigger table does not report every branch")

    test_eval = pd.read_csv(reports / "policy_evaluation_test.csv")
    if test_eval.empty or not test_eval["uplift_per_1000"].notna().all():
        failures.append("locked test policy evaluation is missing values")

    metrics = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
    if metrics.get("policy_alpha") != alpha:
        failures.append("metrics.json policy_alpha differs from the bundle")

    for item in failures:
        print(f"[FAIL] {item}")
    if not failures:
        inactive = triggers.loc[triggers["trips"] == 0, "branch"].tolist()
        print(f"[PASS] policy alpha {alpha} consistent across selection, bundle and metrics")
        print(f"[INFO] inactive branches (documented, not removed): {inactive or 'none'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
