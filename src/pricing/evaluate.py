"""Regression metrics and uncertainty estimates.

Trips are not independent: they share market conditions within a day. Therefore
the test-set intervals resample whole calendar days (cluster bootstrap), not trips.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE (primary), RMSE, R^2, median absolute percentage error, P90 absolute error, bias."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and aligned")
    errors = y_pred - y_true
    abs_err = np.abs(errors)
    total = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - float(np.sum(errors**2)) / total if total > 0 else float("nan")
    return {
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "r2": r2,
        "mdape": float(np.median(abs_err / np.maximum(y_true, 1e-9))),
        "p90_abs_error": float(np.quantile(abs_err, 0.9)),
        "bias": float(errors.mean()),
    }


def _day_sums(loss: np.ndarray, days: np.ndarray, n_days: int) -> tuple[np.ndarray, np.ndarray]:
    sums = np.bincount(days, weights=loss, minlength=n_days)
    counts = np.bincount(days, minlength=n_days).astype(np.float64)
    return sums, counts


def cluster_bootstrap_difference(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    days: np.ndarray,
    *,
    metric: str = "mae",
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap CI for metric(A) - metric(B), resampling whole days with replacement.

    A negative difference means A is better for MAE/RMSE.
    """
    if metric not in {"mae", "rmse"}:
        raise ValueError("metric must be 'mae' or 'rmse'")
    codes = pd.factorize(np.asarray(days), sort=True)[0]
    n_days = int(codes.max()) + 1
    err_a = pred_a - y_true
    err_b = pred_b - y_true
    loss_a = np.abs(err_a) if metric == "mae" else err_a**2
    loss_b = np.abs(err_b) if metric == "mae" else err_b**2
    sum_a, count = _day_sums(loss_a, codes, n_days)
    sum_b, _ = _day_sums(loss_b, codes, n_days)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_days, size=(n_boot, n_days))
    total_a = sum_a[draws].sum(axis=1) / count[draws].sum(axis=1)
    total_b = sum_b[draws].sum(axis=1) / count[draws].sum(axis=1)
    diff = total_a - total_b
    if metric == "rmse":
        diff = np.sqrt(total_a) - np.sqrt(total_b)
    point_a = float(loss_a.mean())
    point_b = float(loss_b.mean())
    point = point_a - point_b if metric == "mae" else np.sqrt(point_a) - np.sqrt(point_b)
    return {
        "difference": float(point),
        "ci_low": float(np.quantile(diff, 0.025)),
        "ci_high": float(np.quantile(diff, 0.975)),
        "p_two_sided_bootstrap": float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))),
    }


def paired_fold_summary(differences: np.ndarray) -> dict[str, float]:
    """Mean and t-interval across paired folds (indicative only: repeated folds are correlated)."""
    values = np.asarray(differences, dtype=np.float64)
    n = values.size
    if n < 2:
        raise ValueError("need at least two paired folds")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    half = float(stats.t.ppf(0.975, df=n - 1)) * sd / np.sqrt(n)
    return {"n_folds": int(n), "mean_difference": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half}


def summarize_folds(fold_frame: pd.DataFrame, metrics: tuple[str, ...] = ("mae", "rmse", "r2")) -> dict[str, Any]:
    """Mean and standard deviation of each metric across repeated folds."""
    out: dict[str, Any] = {"n_folds": int(len(fold_frame))}
    for name in metrics:
        out[f"{name}_mean"] = float(fold_frame[name].mean())
        out[f"{name}_sd"] = float(fold_frame[name].std(ddof=1))
    return out


def cluster_bootstrap_mean(
    values: np.ndarray, days: np.ndarray, *, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Mean with a day-clustered bootstrap 95% interval."""
    values = np.asarray(values, dtype=np.float64)
    codes = pd.factorize(np.asarray(days), sort=True)[0]
    n_days = int(codes.max()) + 1
    sums = np.bincount(codes, weights=values, minlength=n_days)
    counts = np.bincount(codes, minlength=n_days).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_days, size=(n_boot, n_days))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
    }
