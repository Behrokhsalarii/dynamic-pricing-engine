"""Profit simulator under explicitly assumed demand responses.

Demand is NOT estimated here. The scenarios are assumptions; the data cannot identify
price elasticity (see elasticity_audit.py). Per trip:

    profit_i(m) = (F_i * m - c_i) * D(m)

F_i is the no-surge fare predicted by the fare model. c_i is the observed driver pay
for that trip, held fixed when the multiplier changes (an assumption, tested against
a proportional-cost alternative in the docs). D(m) is the demand factor relative to
m = 1, so D(1) = 1 for every scenario.

Analytic facts used in tests (constant elasticity e, grid-free):
* If c = 0 and e > -1, profit is strictly increasing in m, so the optimum is the upper edge.
* If c > 0 and e < -1, the unique interior optimum is m* = e*C / (F*(1+e)), with
  F = sum F_i and C = sum c_i.
* If c > 0 and -1 <= e <= 0, profit is increasing, so the optimum is the upper edge.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def demand_factor(mult: np.ndarray | float, scenario: dict[str, Any]) -> np.ndarray:
    """Relative demand D(m) with D(1) = 1 under the scenario."""
    m = np.asarray(mult, dtype=np.float64)
    if scenario["type"] == "constant":
        return np.power(m, float(scenario["elasticity"]))
    if scenario["type"] == "logistic":
        slope = float(scenario["slope"])
        midpoint = float(scenario["midpoint"])
        return (1.0 + np.exp(slope * (1.0 - midpoint))) / (1.0 + np.exp(slope * (m - midpoint)))
    raise ValueError(f"unknown scenario type {scenario['type']!r}")


def profit_per_trip_sum(
    base_fare: np.ndarray, driver_cost: np.ndarray, mult: np.ndarray, scenario: dict[str, Any]
) -> float:
    """Sum over trips of (F_i m_i - c_i) * D(m_i). Works for per-trip or scalar multipliers."""
    m = np.broadcast_to(np.asarray(mult, dtype=np.float64), np.shape(base_fare))
    return float(np.sum((np.asarray(base_fare) * m - np.asarray(driver_cost)) * demand_factor(m, scenario)))


def multiplier_grid(lower: float, upper: float, step: float) -> np.ndarray:
    """Evenly spaced candidate multipliers, endpoints included."""
    if step <= 0 or upper <= lower:
        raise ValueError("invalid grid")
    count = int(round((upper - lower) / step)) + 1
    return np.linspace(lower, upper, count)


def optimal_multiplier(
    base_fare: np.ndarray,
    driver_cost: np.ndarray,
    grid: np.ndarray,
    scenario: dict[str, Any],
) -> dict[str, Any]:
    """Grid argmax of total profit for one segment, with an explicit boundary flag.

    An optimum on the first or last grid point is flagged, never silently reported as a
    market optimum: it means the grid is too narrow or the objective is monotone.
    """
    F = float(np.sum(base_fare))
    C = float(np.sum(driver_cost))
    n = len(base_fare)
    profits = np.array([(F * m - C) * float(demand_factor(m, scenario)) for m in grid])
    idx = int(np.argmax(profits))
    at_edge = idx == 0 or idx == len(grid) - 1
    baseline = (F - C) * 1.0
    best = float(profits[idx])
    return {
        "scenario": scenario["name"],
        "m_star": float(grid[idx]),
        "boundary_flag": "boundary: grid too narrow or objective monotone" if at_edge else "interior",
        "is_boundary": bool(at_edge),
        "demand_change_at_m_star": float(demand_factor(grid[idx], scenario)) - 1.0,
        "uplift_per_1000": 1000.0 * (best - baseline) / n,
        "uplift_pct": 100.0 * (best - baseline) / abs(baseline) if baseline != 0 else float("nan"),
    }


def analytic_constant_elasticity_optimum(elasticity: float, sum_fare: float, sum_cost: float) -> float | None:
    """Closed-form interior optimum for constant elasticity; None when no interior optimum exists."""
    if elasticity < -1.0 and sum_cost > 0 and sum_fare > 0:
        return float(elasticity * sum_cost / (sum_fare * (1.0 + elasticity)))
    return None


def sweep_table(
    frame: pd.DataFrame,
    segment_cols: list[str],
    scenarios: list[dict[str, Any]],
    grid: np.ndarray,
    fare_col: str,
    cost_col: str,
) -> pd.DataFrame:
    """Optimal multiplier per segment and scenario (population sweep, not sampled rides)."""
    rows = []
    for keys, part in frame.groupby(segment_cols, observed=True):
        keys_tuple = keys if isinstance(keys, tuple) else (keys,)
        for scenario in scenarios:
            result = optimal_multiplier(part[fare_col].to_numpy(), part[cost_col].to_numpy(), grid, scenario)
            row = dict(zip(segment_cols, keys_tuple, strict=True))
            row.update(result)
            row["trips"] = int(len(part))
            rows.append(row)
    return pd.DataFrame(rows)
