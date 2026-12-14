"""Closed-form and numerical stochastic-control tests."""
from __future__ import annotations

import numpy as np
import pytest

from mmlab.stochastic_control.avellaneda_stoikov import (fill_intensity,
                                                          inventory_skew_table,
                                                          optimal_quotes,
                                                          optimal_total_spread,
                                                          reservation_price)
from mmlab.stochastic_control.hjb import (compare_with_avellaneda,
                                           convergence_check, solve_hjb)


def test_reservation_price_identity():
    assert reservation_price(40_000.0, 0.0, 0.0003, 2.0, 600.0) == pytest.approx(40_000.0)
    long = reservation_price(40_000.0, 1.0, 0.0003, 2.0, 600.0)
    assert long < 40_000.0
    short = reservation_price(40_000.0, -1.0, 0.0003, 2.0, 600.0)
    assert short > 40_000.0


def test_total_spread_increases_with_risk_aversion_and_horizon():
    base = optimal_total_spread(0.0003, 2.0, 600.0, 0.5)
    assert optimal_total_spread(0.001, 2.0, 600.0, 0.5) > base
    assert optimal_total_spread(0.0003, 2.0, 1_200.0, 0.5) > base
    assert optimal_total_spread(0.0003, 4.0, 600.0, 0.5) > base


def test_total_spread_positive_and_finite():
    for gamma in (1e-5, 3e-4, 5e-3):
        for sigma in (0.5, 2.0, 6.0):
            spread = optimal_total_spread(gamma, sigma, 600.0, 0.5)
            assert np.isfinite(spread)
            assert spread > 0


def test_optimal_quotes_are_symmetric_at_zero_inventory():
    bid, ask, reservation, spread = optimal_quotes(40_000.0, 0.0, 0.0003, 2.0, 600.0, 0.5)
    assert reservation == pytest.approx(40_000.0)
    assert spread > 0
    assert (bid + ask) / 2 == pytest.approx(40_000.0)


def test_optimal_quotes_shift_with_inventory():
    bid_long, ask_long, _, _ = optimal_quotes(40_000.0, 1.0, 0.0003, 2.0, 600.0, 0.5)
    bid_flat, ask_flat, _, _ = optimal_quotes(40_000.0, 0.0, 0.0003, 2.0, 600.0, 0.5)
    assert (bid_long + ask_long) / 2 < (bid_flat + ask_flat) / 2


def test_fill_intensity_decreases_with_distance():
    assert fill_intensity(0.0, 1.0, 0.5) > fill_intensity(2.0, 1.0, 0.5)
    assert fill_intensity(100.0, 1.0, 0.5) < 1e-6


def test_inventory_skew_table_structure():
    table = inventory_skew_table(0.0003, 2.0, 600.0, [-2.0, -1.0, 0.0, 1.0, 2.0])
    assert len(table) == 5
    assert table[2]["inventory"] == pytest.approx(0.0)
    assert table[0]["skew"] > 0 > table[-1]["skew"]


def test_hjb_value_function_is_bounded():
    h = solve_hjb(gamma=0.0003, sigma=2.0, T=300.0, Q=4, n_t=60, n_delta=15)
    assert h.converged
    assert np.all(np.isfinite(h.value))
    assert np.max(np.abs(h.value)) < 1e6
    assert h.value.shape == (61, 9)
    assert h.bid_distance.shape == (60, 9)


def test_hjb_policy_positive_and_on_grid():
    h = solve_hjb(gamma=0.0003, sigma=2.0, T=300.0, Q=4, n_t=60, n_delta=15)
    assert np.all(h.bid_distance >= 0)
    assert np.all(h.ask_distance >= 0)
    assert np.all(h.bid_distance <= h.deltas[-1] + 1e-9)
    assert np.all(np.diff(h.deltas) > 0)


def test_hjb_skews_against_inventory():
    h = solve_hjb(gamma=0.0005, sigma=2.0, T=600.0, Q=6, n_t=120, n_delta=20,
                  risk_penalty=0.005, terminal_penalty=0.5)
    bid = h.bid_distance[0]
    ask = h.ask_distance[0]
    skew = (ask - bid) / 2
    qi_neg = 0
    qi_zero = len(h.q_grid) // 2
    qi_pos = len(h.q_grid) - 1
    assert skew[qi_neg] > 0
    assert abs(skew[qi_zero]) < 1e-9
    assert skew[qi_pos] < 0


def test_hjb_compares_to_closed_form():
    h = solve_hjb(gamma=0.0003, sigma=2.0, T=600.0, Q=4, n_t=100, n_delta=20)
    comp = compare_with_avellaneda(h, 0.0003, 2.0, 600.0, 0.5)
    assert len(comp) == len(h.q_grid)
    center = next(r for r in comp if abs(r["inventory"]) < 1e-9)
    assert center["hjb_total_spread"] > 0
    assert center["avellaneda_total_spread"] > 0


def test_convergence_check_reports_gap():
    conv = convergence_check(gamma=0.0003, sigma=2.0, T=300.0, Q=4)
    assert conv["coarse_converged"] and conv["fine_converged"]
    assert conv["absolute_difference"] >= 0
    assert np.isfinite(conv["relative_difference"])


def test_hjb_rejects_degenerate_grid():
    with pytest.raises(ValueError):
        solve_hjb(Q=0)
    with pytest.raises(ValueError):
        solve_hjb(n_t=1)
