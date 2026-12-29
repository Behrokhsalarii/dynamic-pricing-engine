"""Elasticity audit: the verdict is fixed and two-way demeaning removes both fixed effects."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricing.elasticity_audit import VERDICT, run_audit, two_way_demean

REQUIRED_VERDICT = (
    "Price elasticity of demand is not identified from this dataset; "
    "the simulator's scenarios are assumptions, not estimates."
)


def test_verdict_text_is_exactly_the_required_sentence() -> None:
    assert VERDICT == REQUIRED_VERDICT


def test_two_way_demean_removes_group_means() -> None:
    rng = np.random.default_rng(3)
    a = rng.integers(0, 5, 400)
    b = rng.integers(0, 7, 400)
    x = rng.normal(size=400) + a * 2.0 - b * 1.5
    resid = two_way_demean(x, a, b)
    assert abs(pd.Series(resid).groupby(a).mean()).max() < 1e-6
    assert abs(pd.Series(resid).groupby(b).mean()).max() < 1e-6


def test_run_audit_reports_three_specs_and_the_verdict(rng: np.random.Generator) -> None:
    n = 600
    panel = pd.DataFrame(
        {
            "trips": rng.integers(10, 200, n),
            "mean_fare": rng.uniform(8, 40, n),
            "mean_miles": rng.uniform(1, 10, n),
            "zone": rng.integers(1, 30, n),
            "hour_of_week": rng.integers(0, 168, n),
        }
    )
    table, info = run_audit(panel)
    assert table["specification"].tolist() == ["1_pooled", "2_plus_trip_mix", "3_zone_and_hour_of_week_fe"]
    assert info["verdict"] == REQUIRED_VERDICT
    assert "elastic" not in info["verdict"].lower().replace("elasticity", "")
