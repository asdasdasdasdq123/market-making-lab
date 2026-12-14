"""Market-making strategies operating on the simulated book.

All strategies share one interface and receive only information available at the
decision timestamp.  No strategy is allowed to peek at future mid-prices.
"""
from __future__ import annotations

import math

from ..config import StrategyConfig
from ..simulator.market import MarketState, QuotePlan


class Strategy:
    name = "base"

    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg

    def _round(self, price: float, tick: float) -> float:
        return round(price / tick) * tick

    def _size(self, state: MarketState) -> float:
        ratio = abs(state.inventory) / max(1e-9, self.cfg.max_inventory)
        return max(0.0, self.cfg.size * (1.0 - 0.75 * min(1.0, ratio)))

    def quote(self, state: MarketState, tick: float) -> QuotePlan | None:
        raise NotImplementedError

    def _plan(self, state: MarketState, bid: float, ask: float, tick: float) -> QuotePlan:
        size = self._size(state)
        bid = self._round(bid, tick)
        ask = self._round(ask, tick)
        if bid >= ask:
            mid = self._round(state.mid, tick)
            bid, ask = mid - tick, mid + tick
        return QuotePlan(bid, ask, size, size)


class FixedSpread(Strategy):
    name = "fixed"

    def quote(self, state: MarketState, tick: float) -> QuotePlan:
        h = max(tick, self.cfg.half_spread)
        return self._plan(state, state.mid - h, state.mid + h, tick)


class InventoryAware(Strategy):
    name = "inventory"

    def quote(self, state: MarketState, tick: float) -> QuotePlan:
        h = max(tick, self.cfg.half_spread)
        skew = -state.inventory * self.cfg.skew
        # Asymmetric sizes: lean against inventory.
        size = self._size(state)
        bid_size = size * max(0.0, 1.0 - max(0.0, state.inventory) / self.cfg.max_inventory)
        ask_size = size * max(0.0, 1.0 - max(0.0, -state.inventory) / self.cfg.max_inventory)
        plan = self._plan(state, state.mid - h + skew, state.mid + h + skew, tick)
        plan.bid_size, plan.ask_size = bid_size, ask_size
        return plan


class AvellanedaStoikov(Strategy):
    name = "avellaneda"

    def quote(self, state: MarketState, tick: float) -> QuotePlan:
        g = self.cfg.gamma
        sigma = max(1e-6, state.sigma)
        tau = max(1.0, state.remaining)
        # Reservation price and the standard exponential-intensity spread.
        reservation = state.mid - state.inventory * g * sigma ** 2 * tau
        spread = g * sigma ** 2 * tau + (2.0 / g) * math.log(1.0 + g / self.cfg.kappa)
        half = max(tick, spread / 2.0)
        half = min(half, 20.0 * max(tick, 1.0))
        return self._plan(state, reservation - half, reservation + half, tick)


class VolatilityAdaptive(Strategy):
    name = "volatility"

    def quote(self, state: MarketState, tick: float) -> QuotePlan:
        ratio = max(0.1, state.sigma / max(1e-9, self.cfg.vol_ref))
        h = self.cfg.half_spread * ratio ** self.cfg.vol_power
        h = min(max(tick, h), 20.0)
        skew = -state.inventory * 0.25
        return self._plan(state, state.mid - h + skew, state.mid + h + skew, tick)


class FlowAware(Strategy):
    name = "flow"

    def quote(self, state: MarketState, tick: float) -> QuotePlan:
        toxicity = min(3.0, abs(state.ofi) + 0.5 * abs(state.tfi))
        h = self.cfg.half_spread * (1.0 + 0.35 * toxicity)
        h = min(max(tick, h), 20.0)
        skew = self.cfg.ofi_scale * state.ofi + 0.4 * state.tfi
        skew = max(-5.0, min(5.0, skew))
        return self._plan(state, state.mid - h + skew, state.mid + h + skew, tick)


class HawkesAware(Strategy):
    name = "hawkes"

    def quote(self, state: MarketState, tick: float) -> QuotePlan:
        ratio = max(0.0, state.hawkes / max(1e-9, 1.0))
        h = self.cfg.half_spread * (1.0 + self.cfg.hawkes_widen * max(0.0, ratio - 1.0))
        h = min(max(tick, h), 20.0)
        skew = 0.5 * state.tfi - 0.3 * state.inventory
        return self._plan(state, state.mid - h + skew, state.mid + h + skew, tick)


class Adaptive(Strategy):
    name = "adaptive"

    def quote(self, state: MarketState, tick: float) -> QuotePlan:
        vol_ratio = max(0.2, state.sigma / max(1e-9, self.cfg.vol_ref))
        toxicity = min(3.0, abs(state.ofi) + 0.4 * abs(state.tfi))
        hawkes_ratio = max(0.0, state.hawkes / max(1e-9, 1.0) - 1.0)
        h = self.cfg.half_spread * (0.7 + 0.45 * vol_ratio + 0.18 * toxicity
                                    + 0.15 * hawkes_ratio)
        h = min(max(tick, h), 20.0)
        skew = (-0.45 * state.inventory + 0.35 * state.ofi + 0.25 * state.tfi)
        skew = max(-5.0, min(5.0, skew))
        plan = self._plan(state, state.mid - h + skew, state.mid + h + skew, tick)
        # Reduce size when inventory and toxicity are high.
        scale = max(0.15, 1.0 - 0.45 * abs(state.inventory) / self.cfg.max_inventory
                    - 0.1 * toxicity)
        plan.bid_size *= scale
        plan.ask_size *= scale
        return plan


_REGISTRY = {
    "fixed": FixedSpread,
    "inventory": InventoryAware,
    "avellaneda": AvellanedaStoikov,
    "volatility": VolatilityAdaptive,
    "flow": FlowAware,
    "hawkes": HawkesAware,
    "adaptive": Adaptive,
}


def make_strategy(name: str, cfg: StrategyConfig | None = None) -> Strategy:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown strategy '{name}'. Choose from {sorted(_REGISTRY)}")
    cfg = cfg or StrategyConfig(name=name)
    cfg.name = name
    return _REGISTRY[name](cfg)
