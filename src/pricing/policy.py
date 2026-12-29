"""Pricing policy: a bounded multiplier on the fare model output.

multiplier = clip(1 + alpha * (demand_pressure - 1), lower, upper)

The policy uses only the market-state signal, so it cannot see the trip's own
price. Alpha is selected on training months with out-of-fold fare predictions and
the simulator (never on the locked test month).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricing.simulator import demand_factor, profit_per_trip_sum


def multiplier(pressure: np.ndarray, alpha: float, lower: float, upper: float) -> np.ndarray:
    """Clipped linear policy in demand pressure."""
    if not (0 < lower <= 1 <= upper):
        raise ValueError("bounds must satisfy 0 < lower <= 1 <= upper")
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    raw = 1.0 + alpha * (np.asarray(pressure, dtype=np.float64) - 1.0)
    return np.clip(raw, lower, upper)


def branch_labels(mult: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """Mutually exclusive branch labels that sum to 100% of trips."""
    labels = np.full(mult.shape, "neutral", dtype=object)
    labels[mult > 1.0] = "surge"
    labels[np.isclose(mult, upper) & (mult > 1.0)] = "capped_surge"
    labels[mult < 1.0] = "discount"
    labels[np.isclose(mult, lower) & (mult < 1.0)] = "floored_discount"
    return labels


def trigger_rates(mult: np.ndarray, lower: float, upper: float) -> pd.DataFrame:
    """Share of trips in each policy branch; shares sum to 1."""
    labels = branch_labels(mult, lower, upper)
    counts = pd.Series(labels).value_counts()
    order = ["neutral", "surge", "capped_surge", "discount", "floored_discount"]
    table = pd.DataFrame({"branch": order, "trips": [int(counts.get(b, 0)) for b in order]})
    table["share"] = table["trips"] / len(mult)
    if abs(table["share"].sum() - 1.0) > 1e-12:
        raise AssertionError("trigger shares must sum to 1")
    return table


def policy_uplift(
    base_fare: np.ndarray,
    driver_cost: np.ndarray,
    mult: np.ndarray,
    scenario: dict,
) -> dict[str, float]:
    """Profit uplift of a per-trip multiplier against the no-surge baseline (m = 1)."""
    baseline = profit_per_trip_sum(base_fare, driver_cost, np.ones_like(mult), scenario)
    policy = profit_per_trip_sum(base_fare, driver_cost, mult, scenario)
    n = len(mult)
    return {
        "baseline_profit_per_1000": 1000.0 * baseline / n,
        "policy_profit_per_1000": 1000.0 * policy / n,
        "uplift_per_1000": 1000.0 * (policy - baseline) / n,
        "uplift_pct": 100.0 * (policy - baseline) / abs(baseline) if baseline != 0 else float("nan"),
        "mean_multiplier": float(mult.mean()),
        "mean_demand_factor": float(demand_factor(mult, scenario).mean()),
    }


def choose_alpha(
    base_fare: np.ndarray,
    driver_cost: np.ndarray,
    pressure: np.ndarray,
    alphas: list[float],
    scenarios: list[dict],
    lower: float,
    upper: float,
) -> tuple[float, pd.DataFrame]:
    """Select alpha maximising the mean uplift across demand scenarios (training months only)."""
    rows = []
    for alpha in alphas:
        mult = multiplier(pressure, alpha, lower, upper)
        for scenario in scenarios:
            up = policy_uplift(base_fare, driver_cost, mult, scenario)
            rows.append({"alpha": alpha, "scenario": scenario["name"], **up})
    table = pd.DataFrame(rows)
    mean_by_alpha = table.groupby("alpha")["uplift_per_1000"].mean()
    best = float(mean_by_alpha.index[int(np.argmax(mean_by_alpha.to_numpy()))])
    table["selected"] = table["alpha"] == best
    return best, table
