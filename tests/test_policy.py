"""Rule-based policy: bounds, mutually exclusive branches, and alpha selection on training data only."""

from __future__ import annotations

import numpy as np
import pytest

from pricing.policy import branch_labels, choose_alpha, multiplier, trigger_rates

SCENARIOS = [
    {"name": "constant_e=-0.8", "type": "constant", "elasticity": -0.8},
    {"name": "constant_e=-2.0", "type": "constant", "elasticity": -2.0},
]


def test_multiplier_is_neutral_at_unit_pressure_and_bounded() -> None:
    pressure = np.array([0.0, 0.5, 1.0, 2.0, 10.0])
    mult = multiplier(pressure, alpha=0.3, lower=0.8, upper=1.5)
    assert np.all((mult >= 0.8) & (mult <= 1.5))
    assert mult[2] == 1.0
    assert mult[0] == 0.8 and mult[-1] == 1.5


def test_alpha_zero_is_the_no_surge_policy() -> None:
    mult = multiplier(np.array([0.2, 3.0]), alpha=0.0, lower=0.8, upper=1.5)
    assert np.all(mult == 1.0)


@pytest.mark.parametrize(
    ("alpha", "lower", "upper"),
    [(-0.1, 0.8, 1.5), (0.3, 1.2, 1.5), (0.3, 0.8, 0.9)],
)
def test_invalid_policy_parameters_raise(alpha: float, lower: float, upper: float) -> None:
    with pytest.raises(ValueError):
        multiplier(np.array([1.0]), alpha=alpha, lower=lower, upper=upper)


def test_branches_are_exclusive_and_sum_to_all_trips() -> None:
    mult = np.array([0.8, 0.9, 1.0, 1.2, 1.5, 1.5, 0.8])
    labels = branch_labels(mult, lower=0.8, upper=1.5)
    assert list(labels) == [
        "floored_discount",
        "discount",
        "neutral",
        "surge",
        "capped_surge",
        "capped_surge",
        "floored_discount",
    ]
    table = trigger_rates(mult, lower=0.8, upper=1.5)
    assert abs(table["share"].sum() - 1.0) < 1e-12


def test_inactive_branch_is_reported_with_zero_share() -> None:
    table = trigger_rates(np.array([1.0, 1.2, 0.9]), lower=0.8, upper=1.5)
    floored = table.loc[table["branch"] == "floored_discount"].iloc[0]
    assert floored["trips"] == 0 and floored["share"] == 0.0


def test_choose_alpha_returns_a_grid_member_and_flags_it() -> None:
    rng = np.random.default_rng(1)
    base = rng.uniform(5, 40, 500)
    cost = 0.8 * base
    pressure = rng.uniform(0.5, 2.0, 500)
    alphas = [0.0, 0.1, 0.2, 0.3]
    best, table = choose_alpha(base, cost, pressure, alphas, SCENARIOS, lower=0.8, upper=1.5)
    assert best in alphas
    assert table.loc[table["selected"], "alpha"].unique().tolist() == [best]
