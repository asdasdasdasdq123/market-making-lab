"""Execution policy and market-impact tests."""
from __future__ import annotations

import numpy as np
import pytest

from mmlab.execution.almgren_chriss import (ExecutionConfig, ac_schedule,
                                            compare_policies, immediate_schedule,
                                            make_schedule, simulate_execution,
                                            twap_schedule)
from mmlab.market_impact.models import (adverse_selection, permanent_impact,
                                        square_root_impact, temporary_impact)


@pytest.fixture()
def cfg():
    return ExecutionConfig()


def test_all_schedules_liquidate(cfg):
    for policy in ("immediate", "twap", "vwap", "pov", "almgren_chriss", "adaptive"):
        s = make_schedule(policy, cfg)
        assert s.trades.sum() == pytest.approx(cfg.X)
        assert np.all(s.trades >= -1e-9)
        assert s.holdings[0] == pytest.approx(cfg.X)
        assert s.holdings[-1] == pytest.approx(0.0, abs=1e-6)


def test_unknown_policy_rejected(cfg):
    with pytest.raises(KeyError):
        make_schedule("magic", cfg)


def test_twap_is_uniform(cfg):
    s = twap_schedule(cfg)
    assert np.allclose(s.trades, cfg.X / cfg.N)


def test_immediate_is_one_bin(cfg):
    s = immediate_schedule(cfg)
    assert s.trades[0] == pytest.approx(cfg.X)
    assert np.allclose(s.trades[1:], 0.0)


def test_ac_is_front_loaded(cfg):
    s = ac_schedule(cfg)
    assert s.trades[0] > s.trades[-1]
    assert np.all(np.diff(s.trades) <= 1e-9)


def test_ac_faster_with_higher_risk_aversion(cfg):
    low = ac_schedule(ExecutionConfig(lam=1e-6))
    high = ac_schedule(ExecutionConfig(lam=1e-3))
    assert high.trades[0] > low.trades[0]


def test_ac_slower_with_higher_impact(cfg):
    cheap = ac_schedule(ExecutionConfig(eta=0.05))
    expensive = ac_schedule(ExecutionConfig(eta=5.0))
    assert cheap.trades[0] > expensive.trades[0]


def test_simulation_accounting(cfg):
    for policy in ("immediate", "twap", "almgren_chriss"):
        r = simulate_execution(policy, cfg, seed=1)
        assert r["impact_dollars"] >= 0
        assert r["residual"] == pytest.approx(0.0, abs=1e-6)
        assert np.isfinite(r["is_bps"])
        assert r["avg_price"] > 0


def test_immediate_costs_more_than_twap(cfg):
    imm = simulate_execution("immediate", cfg, seed=1)
    twap = simulate_execution("twap", cfg, seed=1)
    assert imm["impact_dollars"] > twap["impact_dollars"]


def test_execution_is_reproducible(cfg):
    a = simulate_execution("twap", cfg, seed=5)
    b = simulate_execution("twap", cfg, seed=5)
    assert a["is_bps"] == pytest.approx(b["is_bps"])
    c = simulate_execution("twap", cfg, seed=6)
    assert a["is_bps"] != pytest.approx(c["is_bps"])


def test_compare_policies_contract(cfg):
    res = compare_policies(cfg, ["twap", "almgren_chriss"], n_paths=25)
    assert len(res) == 2
    for r in res:
        assert r["n_paths"] == 25
        assert len(r["distribution_bps"]) == 25
        assert r["cvar95_bps"] >= 0
        assert r["ci95_low"] <= r["mean_is_bps"] <= r["ci95_high"]


def test_zero_risk_aversion_matches_twap_shape():
    s = ac_schedule(ExecutionConfig(lam=1e-12))
    t = twap_schedule(ExecutionConfig(lam=1e-12))
    assert np.allclose(s.trades, t.trades, rtol=1e-3, atol=1e-6)


def test_linear_impact_monotone():
    assert temporary_impact(10.0, 0.1, 1.0) < temporary_impact(20.0, 0.1, 1.0)
    assert temporary_impact(0.0, 0.1, 1.0) == 0.0
    assert permanent_impact(20.0, 0.01) == pytest.approx(0.2)


def test_square_root_impact_concave():
    a = square_root_impact(10.0, 1_000.0)
    b = square_root_impact(40.0, 1_000.0)
    assert b > a
    assert b < 4.0 * a


def test_adverse_selection_sign():
    # Bought at 100, mid was 100.1, future mid 99.9: spread capture positive,
    # markout negative, so the net adverse-selection term is negative.
    value = adverse_selection(100.0, 99.9, 100.1, 1.0, "buy")
    assert value < 0
