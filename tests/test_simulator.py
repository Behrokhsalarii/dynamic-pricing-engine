"""Profit simulator: formula, degeneracy invariant, and closed-form agreement."""

from __future__ import annotations

import numpy as np
import pytest

from pricing.simulator import (
    analytic_constant_elasticity_optimum,
    demand_factor,
    multiplier_grid,
    optimal_multiplier,
    profit_per_trip_sum,
)


def _const(e: float) -> dict:
    return {"name": f"constant_e={e}", "type": "constant", "elasticity": e}


def test_profit_formula_matches_definition() -> None:
    fare = np.array([10.0, 20.0])
    cost = np.array([4.0, 8.0])
    mult = np.array([1.2, 1.2])
    scenario = _const(-1.5)
    expected = float(np.sum((fare * mult - cost) * np.power(mult, -1.5)))
    assert profit_per_trip_sum(fare, cost, mult, scenario) == pytest.approx(expected)


def test_demand_is_one_at_no_surge_for_both_scenario_types() -> None:
    assert float(demand_factor(1.0, _const(-0.8))) == pytest.approx(1.0)
    logistic = {"name": "l", "type": "logistic", "slope": 4.0, "midpoint": 1.2}
    assert float(demand_factor(1.0, logistic)) == pytest.approx(1.0, rel=1e-9)


def test_degeneracy_zero_cost_and_elastic_demand_gives_boundary() -> None:
    """Invariant: with c = 0 and -1 < e < 0 revenue rises with price, so the argmax sits on the grid edge."""
    fare = np.linspace(5.0, 40.0, 200)
    cost = np.zeros_like(fare)
    grid = multiplier_grid(0.7, 2.5, 0.01)
    for e in (-0.3, -0.8):
        result = optimal_multiplier(fare, cost, grid, _const(e))
        assert result["is_boundary"] is True
        assert result["m_star"] == pytest.approx(2.5)


def test_interior_optimum_matches_closed_form_for_inelastic_demand() -> None:
    fare = np.full(1000, 20.0)
    cost = np.full(1000, 12.0)
    e = -2.0
    closed = analytic_constant_elasticity_optimum(e, float(fare.sum()), float(cost.sum()))
    assert closed == pytest.approx(e * 12.0 / (20.0 * (1.0 + e)))  # 1.2 / 1 = 1.2
    grid = multiplier_grid(0.7, 2.5, 0.001)
    result = optimal_multiplier(fare, cost, grid, _const(e))
    assert result["is_boundary"] is False
    assert result["m_star"] == pytest.approx(closed, abs=0.002)


def test_no_closed_form_when_demand_is_not_elastic_enough() -> None:
    assert analytic_constant_elasticity_optimum(-0.8, 100.0, 50.0) is None


def test_multiplier_grid_includes_endpoints_and_rejects_bad_steps() -> None:
    grid = multiplier_grid(0.8, 1.5, 0.1)
    assert grid[0] == pytest.approx(0.8) and grid[-1] == pytest.approx(1.5)
    with pytest.raises(ValueError):
        multiplier_grid(0.8, 1.5, 0.0)
