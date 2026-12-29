"""Modelling stage: tuning, paired repeated CV, locked test, interpretation, policy and simulator.

Order of operations (fixed, and recorded in reports/metrics.json):
1. Equal-budget tuning for each tuned family, inside training months only.
2. Repeated day-grouped CV on training months for baselines, tuned families, and the
   winner's feature-set ablations. Winner = lowest mean CV MAE among tuned families.
3. Policy alpha is chosen on training months using out-of-fold predictions.
4. The locked test month is predicted once per model and reported. No test metric
   influences selection.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.pipeline import Pipeline

from pricing import __version__
from pricing.evaluate import (
    cluster_bootstrap_difference,
    cluster_bootstrap_mean,
    paired_fold_summary,
    regression_metrics,
)
from pricing.features import (
    MARKET_COLS,
    PLATFORM_COLS,
    ROUTE_COLS,
    TARGET,
    TIME_COLS,
    ZONE_COLS,
    add_derived_features,
    feature_columns,
)
from pricing.interpretation import error_by_segment, grouped_permutation_importance
from pricing.models import BASELINE_FAMILIES, build_estimator, repeated_grouped_cv, tune_family
from pricing.policy import choose_alpha, multiplier, policy_uplift, trigger_rates
from pricing.simulator import (
    analytic_constant_elasticity_optimum,
    demand_factor,
    multiplier_grid,
    optimal_multiplier,
    profit_per_trip_sum,
    sweep_table,
)

ABLATION_SETS = ("no_market", "no_route", "booking_only")
PRIMARY_FEATURE_SET = "full"


def _cv_summary(cv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (family, feature_set), part in cv.groupby(["family", "feature_set"], sort=False):
        rows.append(
            {
                "family": family,
                "feature_set": feature_set,
                "folds": int(len(part)),
                "mae_mean": part["mae"].mean(),
                "mae_sd": part["mae"].std(ddof=1),
                "rmse_mean": part["rmse"].mean(),
                "rmse_sd": part["rmse"].std(ddof=1),
                "r2_mean": part["r2"].mean(),
                "r2_sd": part["r2"].std(ddof=1),
            }
        )
    return pd.DataFrame(rows)


def _fold_paired(cv: pd.DataFrame, a: tuple[str, str], b: tuple[str, str]) -> np.ndarray:
    """MAE differences (a - b) on identical (repeat, fold) pairs."""
    left = cv[(cv["family"] == a[0]) & (cv["feature_set"] == a[1])].set_index(["repeat", "fold"])["mae"]
    right = cv[(cv["family"] == b[0]) & (cv["feature_set"] == b[1])].set_index(["repeat", "fold"])["mae"]
    joined = pd.concat([left, right], axis=1, keys=["a", "b"]).dropna()
    return (joined["a"] - joined["b"]).to_numpy()


def _pdp_market(
    model: Pipeline, sample: pd.DataFrame, grid: np.ndarray, smoothing: float, columns: list[str]
) -> pd.DataFrame:
    """Joint market-state curve: set demand pressure and recompute the recent count consistently."""
    rows = []
    expected = sample["expected_requests_60m"].to_numpy(float)
    for value in grid:
        work = sample.copy()
        recent = np.maximum(value * (expected + smoothing) - smoothing, 0.0)
        work["recent_requests_60m"] = recent
        work["demand_pressure"] = value
        work = add_derived_features(work)
        rows.append({"demand_pressure": float(value), "mean_prediction": float(model.predict(work[columns]).mean())})
    return pd.DataFrame(rows)


def _pdp_miles(model: Pipeline, sample: pd.DataFrame, grid: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Distance curve with each trip's minutes-per-mile pace held fixed."""
    rows = []
    pace = (sample["trip_minutes"] / sample["trip_miles"]).to_numpy(float)
    for value in grid:
        work = sample.copy()
        work["trip_miles"] = float(value)
        work["trip_minutes"] = float(value) * pace
        work["trip_time"] = work["trip_minutes"] * 60.0
        work = add_derived_features(work)
        rows.append({"trip_miles": float(value), "mean_prediction": float(model.predict(work[columns]).mean())})
    return pd.DataFrame(rows)


def _factory(family: str, params: dict[str, Any], feature_set: str, kw: dict[str, Any]) -> Callable[[], Pipeline]:
    """Return a zero-argument constructor for a fresh, unfitted pipeline (one per CV fold)."""

    def make() -> Pipeline:
        return build_estimator(family, params, feature_set, **kw)

    return make


def run_modeling(
    frame: pd.DataFrame,
    cfg: dict[str, Any],
    reports_dir: Path,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Run every modelling step and write reports. Returns the objects needed for the bundle."""
    m = cfg["model"]
    seed = int(cfg["project"]["seed"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    frame = add_derived_features(frame)
    train = frame[frame["split"] == "train"].reset_index(drop=True)
    test = frame[frame["split"] == "test"].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError("both train and test frames must be non-empty")

    all_cols = feature_columns(PRIMARY_FEATURE_SET)
    y_tr = train[TARGET].to_numpy(float)
    y_te = test[TARGET].to_numpy(float)
    g_tr = train["day"].to_numpy(int)
    g_te = test["day"].to_numpy(int)
    kw: dict[str, Any] = {
        "min_zone_frequency": int(m["min_zone_frequency"]),
        "max_categories": int(m["max_zone_categories"]),
        "rf_max_samples": float(m["rf_max_samples"]),
        "seed": seed,
    }
    tuned = list(m["families"])

    # 1. Equal-budget tuning (training months only).
    best_params: dict[str, dict[str, Any]] = {}
    tuning_tables = []
    for family in tuned:
        params, table = tune_family(
            family,
            train[all_cols],
            y_tr,
            g_tr,
            PRIMARY_FEATURE_SET,
            budget=int(m["tuning_budget"]),
            inner_folds=int(m["inner_folds"]),
            **kw,
        )
        best_params[family] = params
        tuning_tables.append(table)
    pd.concat(tuning_tables, ignore_index=True).to_csv(reports_dir / "tuning_results.csv", index=False)

    # 2. Repeated paired day-grouped CV: baselines, tuned families, then ablations of the winner.
    cv_frames: list[pd.DataFrame] = []
    oof: dict[tuple[str, str], np.ndarray] = {}
    specs: list[tuple[str, str, dict[str, Any]]] = [(f, PRIMARY_FEATURE_SET, {}) for f in BASELINE_FAMILIES]
    specs += [(f, PRIMARY_FEATURE_SET, best_params[f]) for f in tuned]
    for family, feature_set, params in specs:
        fold_df, pred = repeated_grouped_cv(
            _factory(family, params, feature_set, kw),
            train[all_cols],
            y_tr,
            g_tr,
            n_splits=int(m["outer_folds"]),
            n_repeats=int(m["outer_repeats"]),
            seed=seed + 10,
        )
        fold_df.insert(0, "family", family)
        fold_df.insert(1, "feature_set", feature_set)
        cv_frames.append(fold_df)
        oof[(family, feature_set)] = pred
    cv_results = pd.concat(cv_frames, ignore_index=True)
    cv_summary = _cv_summary(cv_results)
    winner_row = (
        cv_summary[(cv_summary["feature_set"] == PRIMARY_FEATURE_SET) & (cv_summary["family"].isin(tuned))]
        .sort_values("mae_mean")
        .iloc[0]
    )
    winner = str(winner_row["family"])
    ranked = cv_summary[
        (cv_summary["feature_set"] == PRIMARY_FEATURE_SET) & (cv_summary["family"].isin(tuned))
    ].sort_values("mae_mean")
    runner_up = str(ranked.iloc[1]["family"]) if len(ranked) > 1 else winner

    for feature_set in ABLATION_SETS:
        fold_df, pred = repeated_grouped_cv(
            _factory(winner, best_params[winner], feature_set, kw),
            train[all_cols],
            y_tr,
            g_tr,
            n_splits=int(m["outer_folds"]),
            n_repeats=int(m["outer_repeats"]),
            seed=seed + 10,
        )
        fold_df.insert(0, "family", winner)
        fold_df.insert(1, "feature_set", feature_set)
        cv_results = pd.concat([cv_results, fold_df], ignore_index=True)
        oof[(winner, feature_set)] = pred
    cv_summary = _cv_summary(cv_results)
    cv_results.to_csv(reports_dir / "cv_folds.csv", index=False)
    cv_summary.to_csv(reports_dir / "cv_summary.csv", index=False)

    paired_rows = []
    for other in [f for f in BASELINE_FAMILIES] + [f for f in tuned if f != winner]:
        other_fs = PRIMARY_FEATURE_SET
        diff = _fold_paired(cv_results, (winner, PRIMARY_FEATURE_SET), (other, other_fs))
        summary = paired_fold_summary(diff)
        paired_rows.append({"comparison": f"{winner} minus {other}", **summary, "metric": "mae"})
    for feature_set in ABLATION_SETS:
        diff = _fold_paired(cv_results, (winner, feature_set), (winner, PRIMARY_FEATURE_SET))
        summary = paired_fold_summary(diff)
        paired_rows.append(
            {"comparison": f"{winner} [{feature_set}] minus {winner} [full]", **summary, "metric": "mae"}
        )
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(reports_dir / "cv_paired_differences.csv", index=False)

    # 3. Locked test month: fit once on training months, predict once.
    test_rows: list[dict[str, Any]] = []
    test_preds: dict[str, np.ndarray] = {}
    fitted: dict[str, Pipeline] = {}
    for family in list(BASELINE_FAMILIES) + tuned:
        params = best_params.get(family, {})
        est = build_estimator(family, params, PRIMARY_FEATURE_SET, **kw)
        est.fit(train[all_cols], y_tr)
        pred = est.predict(test[all_cols])
        test_preds[family] = pred
        fitted[family] = est
        test_rows.append(
            {
                "model": family,
                "feature_set": PRIMARY_FEATURE_SET,
                "role": "winner" if family == winner else ("baseline" if family in BASELINE_FAMILIES else "candidate"),
                **regression_metrics(y_te, pred),
            }
        )
    final_model = fitted[winner]
    for feature_set in ABLATION_SETS:
        est = build_estimator(winner, best_params[winner], feature_set, **kw)
        est.fit(train[all_cols], y_tr)
        pred = est.predict(test[all_cols])
        test_preds[f"{winner}|{feature_set}"] = pred
        test_rows.append(
            {"model": winner, "feature_set": feature_set, "role": "ablation", **regression_metrics(y_te, pred)}
        )
    base_model = build_estimator(winner, best_params[winner], "no_market", **kw)
    base_model.fit(train[all_cols], y_tr)
    base_te = base_model.predict(test[all_cols])
    test_rows.append(
        {"model": winner, "feature_set": "no_market", "role": "base_fare_model", **regression_metrics(y_te, base_te)}
    )
    test_table = pd.DataFrame(test_rows)
    test_table.to_csv(reports_dir / "test_results.csv", index=False)

    boot_rows = []
    for rival in list(BASELINE_FAMILIES) + [runner_up]:
        if rival == winner:
            continue
        for metric in ("mae", "rmse"):
            res = cluster_bootstrap_difference(
                y_te,
                test_preds[winner],
                test_preds[rival],
                g_te,
                metric=metric,
                n_boot=int(m["bootstrap_draws"]),
                seed=seed,
            )
            boot_rows.append({"comparison": f"{winner} minus {rival}", "metric": metric, **res})
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(reports_dir / "test_bootstrap_differences.csv", index=False)

    # 4. Interpretation on the locked test month (winner, full features).
    rng_seed = seed
    sample_idx = np.random.default_rng(rng_seed).choice(
        len(test), size=min(int(m["permutation_rows"]), len(test)), replace=False
    )
    sample_idx.sort()
    X_sample = test.iloc[sample_idx][all_cols].reset_index(drop=True)
    y_sample = y_te[sample_idx]
    groups = {
        "zones": ZONE_COLS,
        "time_of_request": TIME_COLS,
        "platform_and_flags": PLATFORM_COLS,
        "route_estimate": ROUTE_COLS,
        "market_state": MARKET_COLS,
    }
    perm = grouped_permutation_importance(
        final_model, X_sample, y_sample, groups, n_repeats=int(m["permutation_repeats"]), seed=seed
    )
    perm.to_csv(reports_dir / "permutation_importance.csv", index=False)

    pressure_grid = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0])
    smoothing = float(cfg["market"]["smoothing"])
    pdp_market = _pdp_market(
        final_model, test.iloc[sample_idx].reset_index(drop=True), pressure_grid, smoothing, all_cols
    )
    miles_grid = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0])
    pdp_miles = _pdp_miles(final_model, test.iloc[sample_idx].reset_index(drop=True), miles_grid, all_cols)
    pd.concat(
        [
            pdp_market.rename(columns={"demand_pressure": "feature_value"}).assign(curve="demand_pressure"),
            pdp_miles.rename(columns={"trip_miles": "feature_value"}).assign(curve="trip_miles"),
        ],
        ignore_index=True,
    ).to_csv(reports_dir / "partial_dependence.csv", index=False)

    test_pred_final = test_preds[winner]
    segments = test[["pu_borough", "time_band", "distance_band", "hvfhs_license_num", "shared_request_flag"]].copy()
    error_by_segment(y_te, test_pred_final, segments).to_csv(reports_dir / "error_by_segment.csv", index=False)

    # 5. Observed platform multiplier against demand pressure (descriptive, not causal).
    mult_tr_obs = train[TARGET].to_numpy(float) / oof[(winner, "no_market")]
    mult_te_obs = y_te / base_te
    deciles = pd.qcut(test["demand_pressure"], 10, labels=False, duplicates="drop")
    rows = []
    for level in sorted(pd.unique(deciles)):
        idx = np.flatnonzero(deciles.to_numpy() == level)
        ci = cluster_bootstrap_mean(mult_te_obs[idx], g_te[idx], n_boot=int(m["bootstrap_draws"]), seed=seed)
        rows.append(
            {
                "pressure_decile": int(level) + 1,
                "mean_demand_pressure": float(test["demand_pressure"].to_numpy()[idx].mean()),
                "trips": int(len(idx)),
                "mean_observed_multiplier": ci["mean"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
                "median_observed_multiplier": float(np.median(mult_te_obs[idx])),
            }
        )
    observed = pd.DataFrame(rows)
    observed.to_csv(reports_dir / "observed_multiplier_by_pressure.csv", index=False)
    res_te = stats.spearmanr(test["demand_pressure"], mult_te_obs)
    res_tr = stats.spearmanr(train["demand_pressure"], mult_tr_obs)
    rho_te, p_te = float(res_te.statistic), float(res_te.pvalue)
    rho_tr, p_tr = float(res_tr.statistic), float(res_tr.pvalue)
    observed_stats = {
        "spearman_test": {"rho": float(rho_te), "p_value": float(p_te), "n": int(len(test))},
        "spearman_train_oof": {"rho": float(rho_tr), "p_value": float(p_tr), "n": int(len(train))},
        "note": "Observed multiplier = fare / no-surge prediction. Descriptive association, not a causal effect.",
    }

    # 6. Policy: alpha selected on training months only (OOF base fares, observed driver pay).
    lo, up = float(cfg["policy"]["lower"]), float(cfg["policy"]["upper"])
    scenarios = list(cfg["simulator"]["scenarios"])
    alpha, alpha_table = choose_alpha(
        oof[(winner, "no_market")],
        train["driver_pay"].to_numpy(float),
        train["demand_pressure"].to_numpy(float),
        [float(a) for a in cfg["policy"]["alpha_grid"]],
        scenarios,
        lo,
        up,
    )
    alpha_table.to_csv(reports_dir / "policy_alpha_selection.csv", index=False)
    mult_te = multiplier(test["demand_pressure"].to_numpy(float), alpha, lo, up)
    triggers = trigger_rates(mult_te, lo, up)
    triggers["status"] = np.where(triggers["trips"] > 0, "active", "inactive: 0% of trips, must be documented")
    triggers.to_csv(reports_dir / "policy_trigger_rates.csv", index=False)
    cost_te = test["driver_pay"].to_numpy(float)
    policy_rows = []
    for scenario in scenarios:
        up_row = policy_uplift(base_te, cost_te, mult_te, scenario)
        policy_rows.append({"scenario": scenario["name"], **up_row})
    pd.DataFrame(policy_rows).to_csv(reports_dir / "policy_evaluation_test.csv", index=False)

    # 7. Profit simulator on the test population (demand scenarios are assumptions).
    grid = multiplier_grid(
        float(cfg["simulator"]["grid_min"]), float(cfg["simulator"]["grid_max"]), float(cfg["simulator"]["grid_step"])
    )
    population_rows = []
    curve_rows = []
    for scenario in scenarios:
        result = optimal_multiplier(base_te, cost_te, grid, scenario)
        population_rows.append(result)
        profits = np.array([profit_per_trip_sum(base_te, cost_te, np.full(len(base_te), mm), scenario) for mm in grid])
        baseline = profit_per_trip_sum(base_te, cost_te, np.ones(len(base_te)), scenario)
        for mm, pr in zip(grid, profits, strict=True):
            curve_rows.append(
                {
                    "scenario": scenario["name"],
                    "multiplier": float(mm),
                    "uplift_per_1000": 1000.0 * (pr - baseline) / len(base_te),
                    "demand_factor": float(demand_factor(mm, scenario)),
                }
            )
        if scenario["type"] == "constant":
            analytic = analytic_constant_elasticity_optimum(
                float(scenario["elasticity"]), float(base_te.sum()), float(cost_te.sum())
            )
            population_rows[-1]["analytic_interior_m_star"] = analytic if analytic is not None else float("nan")
    population = pd.DataFrame(population_rows)
    population.to_csv(reports_dir / "simulator_population.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(reports_dir / "simulator_curves.csv", index=False)
    test_sim = test[["pu_borough", "time_band"]].copy()
    test_sim["base_pred"] = base_te
    test_sim["driver_pay"] = cost_te
    segments_table = sweep_table(test_sim, ["pu_borough", "time_band"], scenarios, grid, "base_pred", "driver_pay")
    segments_table.to_csv(reports_dir / "simulator_segments.csv", index=False)

    realized = {
        "mean_fare": float(y_te.mean()),
        "mean_driver_pay": float(cost_te.mean()),
        "driver_share_of_fare_median": float(np.median(cost_te / y_te)),
        "mean_realized_margin_per_trip": float((y_te - cost_te).mean()),
        "note": (
            "Realized margin = observed base fare - observed driver pay (descriptive, excludes tolls, tips and fees)."
        ),
    }

    # 8. Summary metrics and figures.
    headline = {
        "package_version": __version__,
        "winner_family": winner,
        "runner_up_family": runner_up,
        "selected_params": {
            k: (None if v is None else (v.item() if hasattr(v, "item") else v)) for k, v in best_params[winner].items()
        },
        "primary_metric": "mae",
        "cv_winner": winner_row.to_dict(),
        "test_winner": test_table[(test_table["model"] == winner) & (test_table["role"] == "winner")].iloc[0].to_dict(),
        "policy_alpha": alpha,
        "policy_bounds": [lo, up],
        "observed_multiplier": observed_stats,
        "realized_economics_test": realized,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_days": int(len(np.unique(g_tr))),
        "test_days": int(len(np.unique(g_te))),
        "seed": seed,
    }
    (reports_dir / "metrics.json").write_text(
        json.dumps(headline, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8"
    )
    if figures_dir is not None:
        from pricing.plots import make_figures

        make_figures(
            figures_dir=figures_dir,
            cv_summary=cv_summary,
            test_table=test_table,
            y_test=y_te,
            pred_test=test_pred_final,
            pdp_market=pdp_market,
            pdp_miles=pdp_miles,
            observed=observed,
            curves=pd.DataFrame(curve_rows),
            permutation=perm,
        )

    golden_positions = np.argsort(test["demand_pressure"].to_numpy())[
        np.round(np.array([0.05, 0.3, 0.5, 0.8, 0.95]) * (len(test) - 1)).astype(int)
    ]
    golden_rows = test.iloc[golden_positions]
    zone_ids = sorted(set(train["PULocationID"].astype(int)) | set(train["DOLocationID"].astype(int)))
    return {
        "winner": winner,
        "final_model": final_model,
        "base_model": base_model,
        "alpha": alpha,
        "lower": lo,
        "upper": up,
        "best_params": best_params,
        "golden_rows": golden_rows,
        "zone_ids": zone_ids,
        "headline": headline,
    }
