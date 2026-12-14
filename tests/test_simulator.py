"""Simulator and market-making engine tests."""
from __future__ import annotations

import numpy as np
import pytest

from mmlab.config import MarketConfig, StrategyConfig, regime_config
from mmlab.simulator.engine import run_market_making
from mmlab.simulator.market import SimulatedMarket


@pytest.fixture(scope="module")
def short_run():
    return run_market_making("fixed", "low_vol", seed=7, duration=120.0)


def test_market_produces_orders_and_trades():
    m = SimulatedMarket(MarketConfig(duration=120.0, seed=5))
    m.run(120.0)
    assert m.market_orders > 0
    assert len(m.ts_hist) > 0
    assert all(x > 0 for x in m.mid_hist)
    assert m.book.best_bid() is None or m.book.best_ask() is None or m.book.best_bid() < m.book.best_ask()


def test_market_is_deterministic_for_same_seed():
    a = SimulatedMarket(MarketConfig(duration=60.0, seed=11))
    b = SimulatedMarket(MarketConfig(duration=60.0, seed=11))
    a.run(60.0)
    b.run(60.0)
    assert a.market_orders == b.market_orders
    assert np.allclose(a.mid_hist, b.mid_hist)


def test_different_seeds_differ():
    a = SimulatedMarket(MarketConfig(duration=60.0, seed=11))
    b = SimulatedMarket(MarketConfig(duration=60.0, seed=12))
    a.run(60.0)
    b.run(60.0)
    assert not np.allclose(a.mid_hist[:len(b.mid_hist)], b.mid_hist[:len(a.mid_hist)])


def test_engine_result_contract(short_run):
    for key in ("strategy", "regime", "seed", "metrics", "market", "curves", "fills"):
        assert key in short_run
    m = short_run["metrics"]
    for key in ("net_pnl", "gross_pnl", "fees", "n_fills", "fill_rate", "max_drawdown",
                "var_95", "cvar_95", "mean_abs_inventory", "adverse_selection"):
        assert key in m
    assert m["n_fills"] >= 0
    assert 0.0 <= m["fill_rate"] <= 1.5
    assert m["max_drawdown"] <= 0.0
    assert m["cvar_95"] >= m["var_95"] - 1e-9


def test_engine_is_reproducible():
    a = run_market_making("inventory", "low_vol", seed=3, duration=90.0)
    b = run_market_making("inventory", "low_vol", seed=3, duration=90.0)
    assert a["metrics"]["net_pnl"] == pytest.approx(b["metrics"]["net_pnl"])
    assert a["metrics"]["n_fills"] == b["metrics"]["n_fills"]


def test_inventory_limit_respected():
    res = run_market_making("avellaneda", "high_vol", seed=4, duration=180.0,
                            strategy_overrides={"max_inventory": 0.5})
    inv = np.asarray(res["curves"]["inventory"])
    assert np.max(np.abs(inv)) <= 0.5 + 1e-6


def test_curves_have_consistent_lengths(short_run):
    c = short_run["curves"]
    lengths = {len(c[k]) for k in ("ts", "mid", "inventory", "equity", "bid", "ask")}
    assert len(lengths) == 1
    assert lengths.pop() > 0


def test_quotes_are_inside_book_or_cross_within_tick(short_run):
    c = short_run["curves"]
    bid = np.asarray(c["bid"], dtype=float)
    ask = np.asarray(c["ask"], dtype=float)
    both = np.isfinite(bid) & np.isfinite(ask)
    assert both.sum() > 0
    assert np.all(ask[both] > bid[both])


def test_fills_only_from_market_orders(short_run):
    assert len(short_run["fills"]) == short_run["metrics"]["n_fills"]
    for f in short_run["fills"]:
        assert f["qty"] > 0
        assert f["side"] in ("buy", "sell")


def test_regime_override_changes_volatility():
    low = regime_config("low_vol", seed=2, duration=60.0)
    high = regime_config("high_vol", seed=2, duration=60.0)
    assert high.sigma > low.sigma
    sim_low = SimulatedMarket(low)
    sim_high = SimulatedMarket(high)
    sim_low.run(60.0)
    sim_high.run(60.0)
    assert np.std(np.diff(sim_high.mid_hist)) >= np.std(np.diff(sim_low.mid_hist))


def test_shock_moves_price():
    cfg = MarketConfig(duration=120.0, seed=9, shock_time=60.0, shock_size=-300.0,
                       liquidity_mult=0.4)
    m = SimulatedMarket(cfg)
    m.run(120.0)
    ts = np.asarray(m.ts_hist)
    before = np.mean([v for t, v in zip(ts, m.mid_hist) if 50 <= t <= 59])
    after = np.mean([v for t, v in zip(ts, m.mid_hist) if 62 <= t <= 71])
    assert after < before - 100.0


def test_unknown_strategy_raises():
    with pytest.raises(KeyError):
        run_market_making("nope", "low_vol", seed=1, duration=10.0)


def test_unknown_market_override_raises():
    with pytest.raises(KeyError):
        run_market_making("fixed", "low_vol", seed=1, duration=10.0,
                          market_overrides={"not_a_field": 1})
