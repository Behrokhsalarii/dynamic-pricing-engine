"""Metric definitions and day-clustered bootstrap behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from pricing.evaluate import cluster_bootstrap_difference, paired_fold_summary, regression_metrics


def test_regression_metrics_hand_checked_values() -> None:
    y = np.array([10.0, 20.0, 30.0])
    p = np.array([12.0, 18.0, 33.0])
    m = regression_metrics(y, p)
    assert m["mae"] == pytest.approx((2 + 2 + 3) / 3)
    assert m["rmse"] == pytest.approx(np.sqrt((4 + 4 + 9) / 3))
    assert m["bias"] == pytest.approx((2 - 2 + 3) / 3)


def test_regression_metrics_reject_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        regression_metrics(np.array([1.0, 2.0]), np.array([1.0]))


def test_identical_predictions_have_zero_bootstrap_difference(rng: np.random.Generator) -> None:
    y = rng.uniform(5, 30, 400)
    pred = y + rng.normal(0, 2, 400)
    days = np.repeat(np.arange(20), 20)
    out = cluster_bootstrap_difference(y, pred, pred, days, metric="mae", n_boot=200, seed=1)
    assert out["difference"] == pytest.approx(0.0)


def test_better_model_gets_negative_difference_with_ci_below_zero(rng: np.random.Generator) -> None:
    y = rng.uniform(5, 30, 2000)
    good = y + rng.normal(0, 1, 2000)
    bad = y + rng.normal(0, 5, 2000)
    days = np.repeat(np.arange(40), 50)
    out = cluster_bootstrap_difference(y, good, bad, days, metric="mae", n_boot=300, seed=2)
    assert out["difference"] < 0
    assert out["ci_high"] < 0


def test_bootstrap_rejects_unknown_metric(rng: np.random.Generator) -> None:
    y = rng.uniform(size=10)
    with pytest.raises(ValueError):
        cluster_bootstrap_difference(y, y, y, np.zeros(10, dtype=int), metric="mape")


def test_paired_fold_summary_requires_two_folds() -> None:
    with pytest.raises(ValueError):
        paired_fold_summary(np.array([0.1]))
    summary = paired_fold_summary(np.array([0.1, 0.2, 0.3]))
    assert summary["mean_difference"] == pytest.approx(0.2)
