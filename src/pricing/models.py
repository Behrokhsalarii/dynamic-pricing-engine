"""Model families, equal-budget tuning and repeated day-grouped cross-validation.

Design choices that matter for honest comparison:
* Folds are grouped by calendar day, so no day contributes to both training and
  validation. Trips on the same day share market conditions.
* The same fold assignment is used for every model in a repetition (paired folds).
* Every tuned family receives the same number of random configurations.
* Baselines (global mean, distance-time linear regression) run through the same harness.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline

from pricing.evaluate import regression_metrics
from pricing.features import ROUTE_COLS, build_preprocessor, feature_columns

SEARCH_SPACES: dict[str, dict[str, list[Any]]] = {
    "ridge": {"alpha": [0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]},
    "hgb": {
        "learning_rate": [0.03, 0.1],
        "max_leaf_nodes": [15, 31, 63, 127],
        "min_samples_leaf": [20, 50, 100, 200],
        "l2_regularization": [0.0, 1.0],
    },
    "rf": {
        "n_estimators": [30, 60, 120],
        "max_depth": [8, 12, 16, None],
        "min_samples_leaf": [5, 20, 50],
        "max_features": [0.33, 0.6, 1.0],
    },
}
BASELINE_FAMILIES = ("global_mean", "distance_time_linear")
TUNED_FAMILIES = tuple(SEARCH_SPACES)


def sample_configs(family: str, budget: int, seed: int) -> list[dict[str, Any]]:
    """Draw `budget` distinct configurations uniformly from the family's grid."""
    space = SEARCH_SPACES[family]
    keys = sorted(space)
    grid = [dict(zip(keys, values, strict=True)) for values in itertools.product(*(space[k] for k in keys))]
    if budget > len(grid):
        raise ValueError(f"budget {budget} exceeds grid size {len(grid)} for {family}")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(grid), size=budget, replace=False)
    return [grid[int(i)] for i in sorted(chosen)]


def build_estimator(
    family: str,
    params: dict[str, Any],
    feature_set: str,
    *,
    min_zone_frequency: int,
    max_categories: int,
    rf_max_samples: float,
    seed: int,
) -> Pipeline:
    """Return an unfitted pipeline (preprocessing + model) for one family."""
    if family == "global_mean":
        return Pipeline([("model", DummyRegressor(strategy="mean"))])
    if family == "distance_time_linear":
        from sklearn.compose import ColumnTransformer

        route = ColumnTransformer([("route", "passthrough", ROUTE_COLS)], remainder="drop")
        return Pipeline([("preprocess", route), ("model", LinearRegression())])
    if family == "ridge":
        pre, _ = build_preprocessor("sparse_onehot", feature_set, min_zone_frequency, True, max_categories)
        model: Any = Ridge(alpha=float(params["alpha"]))
    elif family == "hgb":
        pre, categorical = build_preprocessor("ordinal", feature_set, min_zone_frequency, False)
        mask = np.array([True] * len(categorical) + [False] * (len(feature_columns(feature_set)) - len(categorical)))
        model = HistGradientBoostingRegressor(
            learning_rate=float(params["learning_rate"]),
            max_leaf_nodes=int(params["max_leaf_nodes"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            l2_regularization=float(params["l2_regularization"]),
            max_iter=int(params.get("max_iter", 300)),
            early_stopping=False,
            categorical_features=mask,
            random_state=seed,
        )
    elif family == "rf":
        pre, _ = build_preprocessor("dense_onehot", feature_set, min_zone_frequency, False, max_categories)
        model = RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=float(params["max_features"]),
            max_samples=rf_max_samples,
            bootstrap=True,
            n_jobs=2,
            random_state=seed,
        )
    else:
        raise KeyError(f"unknown family {family!r}")
    return Pipeline([("preprocess", pre), ("model", model)])


def grouped_folds(groups: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Assign whole groups (days) to folds at random; returns (train_idx, test_idx) pairs."""
    unique = np.unique(groups)
    if n_splits < 2 or n_splits > len(unique):
        raise ValueError("need 2 <= n_splits <= number of groups")
    rng = np.random.default_rng(seed)
    order = rng.permutation(unique)
    fold_of_group = {int(g): i % n_splits for i, g in enumerate(order)}
    fold_ids = np.array([fold_of_group[int(g)] for g in groups])
    folds = []
    for k in range(n_splits):
        test = np.flatnonzero(fold_ids == k)
        train = np.flatnonzero(fold_ids != k)
        folds.append((train, test))
    return folds


def tune_family(
    family: str,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    feature_set: str,
    *,
    budget: int,
    inner_folds: int,
    min_zone_frequency: int,
    max_categories: int,
    rf_max_samples: float,
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Select hyper-parameters with an equal budget and day-grouped inner CV on training data."""
    configs = sample_configs(family, budget, seed)
    folds = grouped_folds(groups, inner_folds, seed + 1000)
    rows = []
    for config_id, params in enumerate(configs):
        maes = []
        for train, test in folds:
            est = build_estimator(
                family,
                params,
                feature_set,
                min_zone_frequency=min_zone_frequency,
                max_categories=max_categories,
                rf_max_samples=rf_max_samples,
                seed=seed,
            )
            est.fit(X.iloc[train], y[train])
            maes.append(regression_metrics(y[test], est.predict(X.iloc[test]))["mae"])
        rows.append(
            {
                "family": family,
                "config_id": config_id,
                **params,
                "inner_mae_mean": float(np.mean(maes)),
                "inner_mae_sd": float(np.std(maes, ddof=1)),
            }
        )
    table = pd.DataFrame(rows)
    best = int(np.argmin(table["inner_mae_mean"].to_numpy()))
    best_params = {k: v for k, v in configs[best].items()}
    return best_params, table


def repeated_grouped_cv(
    make_estimator: Callable[[], Pipeline],
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int,
    n_repeats: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Repeated day-grouped K-fold. Returns per-fold metrics and first-repeat out-of-fold predictions."""
    records = []
    oof = np.full(len(y), np.nan)
    for repeat in range(n_repeats):
        for fold, (train, test) in enumerate(grouped_folds(groups, n_splits, seed + repeat)):
            est = make_estimator()
            est.fit(X.iloc[train], y[train])
            pred = est.predict(X.iloc[test])
            records.append(
                {"repeat": repeat, "fold": fold, "n_test": int(len(test)), **regression_metrics(y[test], pred)}
            )
            if repeat == 0:
                oof[test] = pred
    return pd.DataFrame(records), oof
