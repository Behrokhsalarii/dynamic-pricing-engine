"""End-to-end modelling on the committed real-data fixture (reduced budgets), then a fresh-process check.

The fixture is a 17,000-trip sample of the real modelling frame (12,000 training trips from Jan-Feb 2024,
5,000 test trips from March 2024) plus the training-only demand profile. It exercises every code path of the
modelling stage. The reported results come from the full configuration (config/config.yaml), not from here.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pricing.config import load_config
from pricing.pipeline_bundle import train_and_bundle

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("fixture_run")
    reports = out / "reports"
    bundle_path = out / "pricing_bundle.joblib"
    cfg = load_config(FIXTURES / "config_fixture.yaml")
    frame = pd.read_parquet(FIXTURES / "modeling_frame_fixture.parquet")
    profile = np.load(FIXTURES / "market_profile_fixture.npz")["profile"]
    result = train_and_bundle(
        frame,
        cfg,
        ROOT,
        profile,
        reports_dir=reports,
        figures_dir=None,
        bundle_path=bundle_path,
        data_hash="fixture-sha256-not-applicable",
    )
    return {"out": out, "reports": reports, "bundle": bundle_path, "result": result}


def test_fixture_run_writes_required_reports(built: dict) -> None:
    required = [
        "tuning_results.csv",
        "cv_folds.csv",
        "cv_summary.csv",
        "cv_paired_differences.csv",
        "test_results.csv",
        "test_bootstrap_differences.csv",
        "permutation_importance.csv",
        "partial_dependence.csv",
        "error_by_segment.csv",
        "policy_alpha_selection.csv",
        "policy_trigger_rates.csv",
        "policy_evaluation_test.csv",
        "simulator_population.csv",
        "simulator_segments.csv",
        "metrics.json",
    ]
    for name in required:
        assert (built["reports"] / name).exists(), name


def test_baselines_are_present_in_test_table(built: dict) -> None:
    table = pd.read_csv(built["reports"] / "test_results.csv")
    assert {"global_mean", "distance_time_linear"} <= set(table["model"])


def test_winner_beats_the_distance_baseline_on_fixture_test(built: dict) -> None:
    table = pd.read_csv(built["reports"] / "test_results.csv")
    winner = table[(table["role"] == "winner")].iloc[0]
    baseline = table[(table["model"] == "distance_time_linear") & (table["feature_set"] == "full")].iloc[0]
    assert winner["mae"] < baseline["mae"]


def test_bundle_manifest_records_hashes_and_versions(built: dict) -> None:
    manifest = built["result"]["manifest"]
    assert manifest["bundle_sha256"]
    assert manifest["golden_count"] == 5
    assert "policy" in manifest


def test_simulator_population_flags_boundary_results(built: dict) -> None:
    pop = pd.read_csv(built["reports"] / "simulator_population.csv")
    assert pop["boundary_flag"].notna().all()
    assert (pop.loc[pop["scenario"] == "constant_e=-0.3", "is_boundary"]).all()


def test_fresh_process_reproduces_golden_predictions(built: dict) -> None:
    bundle = built["bundle"]
    import joblib

    stored = joblib.load(bundle)["golden"]
    script = (
        "import json, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import joblib\n"
        "from pricing.pricing_engine import PricingEngine\n"
        "bundle = joblib.load(sys.argv[2])\n"
        "engine = PricingEngine(bundle)\n"
        "out = [engine.predict_price(g['input']) for g in bundle['golden']]\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(ROOT / "src"), str(bundle)],
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    fresh = json.loads(proc.stdout.strip().splitlines()[-1])
    assert len(fresh) == len(stored) == 5
    for got, golden in zip(fresh, stored, strict=True):
        for key in ("base_fare_pred", "multiplier", "dynamic_price"):
            assert got[key] == pytest.approx(golden["expected"][key], abs=1e-9)
        assert got["policy_branch"] == golden["expected"]["policy_branch"]
