"""Model interpretation on held-out data: grouped permutation importance, partial dependence, error by segment.

Impurity importances are deliberately not used as evidence. Redundant features are
permuted together as groups so that the effect of a group is not diluted by its
correlated members.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from pricing.evaluate import regression_metrics


def grouped_permutation_importance(
    model: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: Mapping[str, list[str]],
    *,
    n_repeats: int,
    seed: int,
) -> pd.DataFrame:
    """Increase in MAE when all columns of a group are permuted jointly (same row order)."""
    rng = np.random.default_rng(seed)
    base_mae = regression_metrics(y, model.predict(X))["mae"]
    rows = []
    for name, columns in groups.items():
        deltas = []
        for _ in range(n_repeats):
            permuted = X.copy()
            order = rng.permutation(len(X))
            permuted[columns] = X[columns].to_numpy()[order]
            deltas.append(regression_metrics(y, model.predict(permuted))["mae"] - base_mae)
        rows.append(
            {
                "feature_group": name,
                "columns": ", ".join(columns),
                "mae_increase_mean": float(np.mean(deltas)),
                "mae_increase_sd": float(np.std(deltas, ddof=1)) if n_repeats > 1 else 0.0,
                "baseline_mae": float(base_mae),
            }
        )
    return pd.DataFrame(rows).sort_values("mae_increase_mean", ascending=False).reset_index(drop=True)


def partial_dependence_1d(
    model: Pipeline, X: pd.DataFrame, feature: str, grid: np.ndarray, *, max_rows: int, seed: int
) -> pd.DataFrame:
    """Average prediction when `feature` is set to each grid value (sampled rows)."""
    sample = X.sample(n=min(max_rows, len(X)), random_state=seed) if len(X) > max_rows else X
    rows = []
    for value in grid:
        work = sample.copy()
        work[feature] = float(value)
        rows.append({"feature": feature, "value": float(value), "mean_prediction": float(model.predict(work).mean())})
    return pd.DataFrame(rows)


def error_by_segment(y: np.ndarray, pred: np.ndarray, segments: pd.DataFrame) -> pd.DataFrame:
    """MAE, bias and median APE for each level of each segment column."""
    rows = []
    for column in segments.columns:
        for level, idx in segments.groupby(column, observed=True).groups.items():
            positions = segments.index.get_indexer(idx)
            metrics = regression_metrics(y[positions], pred[positions])
            rows.append(
                {
                    "segment": column,
                    "level": str(level),
                    "trips": int(len(positions)),
                    "mae": metrics["mae"],
                    "bias": metrics["bias"],
                    "mdape": metrics["mdape"],
                }
            )
    return pd.DataFrame(rows)
