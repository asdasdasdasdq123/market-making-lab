"""Strategy policy tests: behaviour, not PnL."""
from __future__ import annotations

import pytest

from mmlab.config import STRATEGY_NAMES, StrategyConfig
from mmlab.simulator.market import MarketState
from mmlab.strategies.policies import make_strategy


def _state(**overrides) -> MarketState:
    base = dict(ts=0.0, mid=40_000.0, best_bid=39_999.0, best_ask=40_001.0,
                inventory=0.0, cash=0.0, sigma=2.0, ofi=0.0, tfi=0.0,
                hawkes=1.0, remaining=600.0, spread=2.0,
                depth_bid=5.0, depth_ask=5.0)
    base.update(overrides)
    return MarketState(**base)


@pytest.mark.parametrize("name", STRATEGY_NAMES)
def test_every_strategy_quotes_around_mid(name):
    s = make_strategy(name, StrategyConfig(name=name))
    plan = s.quote(_state(), tick=0.5)
    assert plan is not None
    assert plan.bid_price < plan.ask_price
    assert plan.bid_size >= 0 and plan.ask_size >= 0
    assert abs(plan.bid_price - 40_000.0) < 50
    assert abs(plan.ask_price - 40_000.0) < 50


@pytest.mark.parametrize("name", STRATEGY_NAMES)
def test_size_never_exceeds_configured(name):
    cfg = StrategyConfig(name=name, max_inventory=0.4, size=0.15)
    s = make_strategy(name, cfg)
    plan = s.quote(_state(inventory=0.35), tick=0.5)
    assert plan.bid_size <= 0.15 + 1e-9
    assert plan.ask_size <= 0.15 + 1e-9


def test_inventory_strategy_skews_down_when_long():
    cfg = StrategyConfig(name="inventory", half_spread=1.5, skew=0.6)
    strat = make_strategy("inventory", cfg)
    flat = strat.quote(_state(inventory=0.0), tick=0.5)
    long = strat.quote(_state(inventory=1.0), tick=0.5)
    assert long.bid_price < flat.bid_price
    assert long.ask_price < flat.ask_price


def test_inventory_strategy_skews_up_when_short():
    cfg = StrategyConfig(name="inventory", half_spread=1.5)
    strat = make_strategy("inventory", cfg)
    short = strat.quote(_state(inventory=-1.0), tick=0.5)
    flat = strat.quote(_state(inventory=0.0), tick=0.5)
    assert short.bid_price > flat.bid_price
    assert short.ask_price > flat.ask_price


def test_fixed_spread_is_independent_of_inventory():
    strat = make_strategy("fixed", StrategyConfig(name="fixed", half_spread=1.5))
    a = strat.quote(_state(inventory=0.0), tick=0.5)
    b = strat.quote(_state(inventory=1.5), tick=0.5)
    assert a.bid_price == pytest.approx(b.bid_price)
    assert a.ask_price == pytest.approx(b.ask_price)


def test_volatility_strategy_widens_with_volatility():
    strat = make_strategy("volatility", StrategyConfig(name="volatility", half_spread=1.5))
    low = strat.quote(_state(sigma=0.5), tick=0.5)
    high = strat.quote(_state(sigma=6.0), tick=0.5)
    assert (high.ask_price - high.bid_price) > (low.ask_price - low.bid_price)


def test_avellaneda_widens_with_horizon_and_risk_aversion():
    cfg = StrategyConfig(name="avellaneda", gamma=0.0005)
    strat = make_strategy("avellaneda", cfg)
    early = strat.quote(_state(remaining=600.0), tick=0.5)
    late = strat.quote(_state(remaining=30.0), tick=0.5)
    assert (early.ask_price - early.bid_price) > (late.ask_price - late.bid_price)


def test_avellaneda_skews_against_inventory():
    strat = make_strategy("avellaneda", StrategyConfig(name="avellaneda", gamma=0.0005))
    long = strat.quote(_state(inventory=1.5), tick=0.5)
    flat = strat.quote(_state(inventory=0.0), tick=0.5)
    assert (long.bid_price + long.ask_price) / 2 < (flat.bid_price + flat.ask_price) / 2


def test_flow_strategy_reacts_to_imbalance():
    strat = make_strategy("flow", StrategyConfig(name="flow", half_spread=1.5))
    neutral = strat.quote(_state(ofi=0.0, tfi=0.0), tick=0.5)
    toxic = strat.quote(_state(ofi=0.9, tfi=0.9), tick=0.5)
    assert (toxic.ask_price - toxic.bid_price) >= (neutral.ask_price - neutral.bid_price)


def test_hawkes_strategy_widens_when_intensity_high():
    strat = make_strategy("hawkes", StrategyConfig(name="hawkes", half_spread=1.5))
    calm = strat.quote(_state(hawkes=0.8), tick=0.5)
    excited = strat.quote(_state(hawkes=4.0), tick=0.5)
    assert (excited.ask_price - excited.bid_price) > (calm.ask_price - calm.bid_price)


def test_adaptive_shrinks_size_under_stress():
    strat = make_strategy("adaptive", StrategyConfig(name="adaptive", half_spread=1.5))
    calm = strat.quote(_state(inventory=0.0, ofi=0.0, sigma=1.0), tick=0.5)
    stress = strat.quote(_state(inventory=1.9, ofi=0.9, tfi=0.9, sigma=6.0), tick=0.5)
    assert stress.bid_size <= calm.bid_size
    assert (stress.ask_price - stress.bid_price) > (calm.ask_price - calm.bid_price)


def test_quotes_are_on_tick_grid():
    for name in STRATEGY_NAMES:
        strat = make_strategy(name, StrategyConfig(name=name))
        plan = strat.quote(_state(), tick=0.5)
        for price in (plan.bid_price, plan.ask_price):
            assert abs(price / 0.5 - round(price / 0.5)) < 1e-6


def test_unknown_strategy_rejected():
    with pytest.raises(KeyError):
        make_strategy("does-not-exist")
