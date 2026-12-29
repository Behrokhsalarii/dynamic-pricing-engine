"""Figures for the report. Matplotlib with the non-interactive Agg backend only."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_figures(
    *,
    figures_dir: Path,
    cv_summary: pd.DataFrame,
    test_table: pd.DataFrame,
    y_test: np.ndarray,
    pred_test: np.ndarray,
    pdp_market: pd.DataFrame,
    pdp_miles: pd.DataFrame,
    observed: pd.DataFrame,
    curves: pd.DataFrame,
    permutation: pd.DataFrame,
) -> None:
    """Write the report figures as PNG files."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    cv = cv_summary[cv_summary["feature_set"] == "full"].sort_values("mae_mean")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(cv["family"], cv["mae_mean"], xerr=cv["mae_sd"], color="#4C78A8")
    ax.set_xlabel("Repeated day-grouped CV MAE (currency units, lower is better)")
    ax.set_title("Model families on training months (paired folds)")
    _save(fig, figures_dir / "cv_model_comparison.png")

    rng = np.random.default_rng(0)
    idx = rng.choice(len(y_test), size=min(5000, len(y_test)), replace=False)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(y_test[idx], pred_test[idx], s=4, alpha=0.3, color="#4C78A8")
    top = float(np.quantile(y_test, 0.99))
    ax.plot([0, top], [0, top], color="black", lw=1)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("Observed base fare (test month, 5,000 trips shown)")
    ax.set_ylabel("Predicted base fare")
    ax.set_title("Locked test month: actual vs predicted (top 1% clipped)")
    _save(fig, figures_dir / "test_actual_vs_predicted.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(pdp_miles["trip_miles"], pdp_miles["mean_prediction"], marker="o")
    axes[0].set_xlabel("Trip miles (pace held fixed)")
    axes[0].set_ylabel("Mean predicted base fare")
    axes[0].set_title("Partial dependence: distance")
    axes[1].plot(pdp_market["demand_pressure"], pdp_market["mean_prediction"], marker="o", color="#F58518")
    axes[1].set_xlabel("Demand pressure (recent / typical)")
    axes[1].set_title("Partial dependence: market state")
    _save(fig, figures_dir / "partial_dependence.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(
        observed["mean_demand_pressure"],
        observed["mean_observed_multiplier"],
        yerr=[
            observed["mean_observed_multiplier"] - observed["ci_low"],
            observed["ci_high"] - observed["mean_observed_multiplier"],
        ],
        marker="o",
        capsize=3,
        color="#54A24B",
    )
    ax.axhline(1.0, color="grey", lw=1, ls="--")
    ax.set_xlabel("Demand pressure decile mean (test month)")
    ax.set_ylabel("Observed fare / no-surge prediction")
    ax.set_title("Observed platform multiplier vs demand pressure (association, not causal)")
    _save(fig, figures_dir / "observed_multiplier_by_pressure.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for scenario, part in curves.groupby("scenario"):
        ax.plot(part["multiplier"], part["uplift_per_1000"], label=scenario)
    ax.axhline(0, color="grey", lw=1)
    ax.set_xlabel("Multiplier applied to no-surge fare")
    ax.set_ylabel("Profit uplift vs m = 1 (per 1,000 trips)")
    ax.set_title("Simulator: profit curves under assumed demand responses")
    ax.legend(fontsize=7)
    _save(fig, figures_dir / "simulator_profit_curves.png")

    perm = permutation.sort_values("mae_increase_mean")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(perm["feature_group"], perm["mae_increase_mean"], xerr=perm["mae_increase_sd"], color="#B279A2")
    ax.set_xlabel("MAE increase when the group is permuted (test month)")
    ax.set_title("Grouped permutation importance")
    _save(fig, figures_dir / "permutation_importance.png")
