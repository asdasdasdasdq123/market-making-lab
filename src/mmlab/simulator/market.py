"""Event-driven synthetic market built around the limit order book.

The market is deliberately explicit: a latent efficient price, a background
liquidity provider, Poisson market-order arrivals, cancellations, replenishment
and optional shocks.  The simulator is *not* a replica of Binance.  Every
simplification is documented in docs/METHODOLOGY.md.
"""
from __future__ import annotations

import math
import random
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config import MarketConfig
from ..orderbook.book import Order, OrderBook


@dataclass
class MarketState:
    ts: float
    mid: float
    best_bid: float
    best_ask: float
    spread: float
    sigma: float
    ofi: float
    tfi: float
    depth_bid: float
    depth_ask: float
    hawkes: float
    inventory: float = 0.0
    cash: float = 0.0
    remaining: float = 0.0
    market_orders: int = 0
    n_trades: int = 0


@dataclass
class QuotePlan:
    bid_price: float
    ask_price: float
    bid_size: float
    ask_size: float


class SimulatedMarket:
    """One reproducible event-driven market path."""

    def __init__(self, cfg: MarketConfig) -> None:
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.np_rng = np.random.default_rng(cfg.seed + 1)
        self.book = OrderBook(tick=cfg.tick, queue_mode=cfg.queue_mode, rng=self.rng)
        self.s = float(cfg.s0)
        self.t = 0.0
        self.ofi = 0.0
        self.tfi = 0.0
        self.hawkes = float(cfg.market_order_rate)
        self.mu = max(1e-6, float(cfg.market_order_rate))
        self.alpha = 0.8
        self.beta = 2.0
        self.market_orders = 0
        self.trades_count = 0
        self.volume = 0.0
        self.buy_volume = 0.0
        self.sell_volume = 0.0
        self.returns: deque[float] = deque(maxlen=max(30, int(60 / cfg.dt)))
        self.mid_hist: list[float] = []
        self.ts_hist: list[float] = []
        self.inv_hist: list[float] = []
        self.equity_hist: list[float] = []
        self.spread_hist: list[float] = []
        self._shock_applied = False
        self._last_s = self.s
        self._seed_book()

    # ------------------------------------------------------------------ setup
    def _round(self, price: float) -> float:
        return round(price / self.cfg.tick) * self.cfg.tick

    def _seed_book(self) -> None:
        for k in range(self.cfg.levels):
            size = self.cfg.level_size * (0.7 + 0.6 * self.rng.random())
            for side, price in (("buy", self.s - self.cfg.half_spread - k * self.cfg.tick),
                                ("sell", self.s + self.cfg.half_spread + k * self.cfg.tick)):
                self.book.submit(Order(next(self.book._ids), side, self._round(price),
                                       size, 0.0))

    # --------------------------------------------------------------- mechanics
    def _cancel_stale(self) -> None:
        """Remove background liquidity that has drifted inside the target spread.

        Without this, old quotes left behind by a moving latent price would
        artificially compress the spread and make every strategy look worse
        than the market it is quoting into.
        """
        max_dist = self.cfg.half_spread + (self.cfg.levels + 2) * self.cfg.tick
        inner_bid = self.s - self.cfg.half_spread + self.cfg.tick * 0.25
        inner_ask = self.s + self.cfg.half_spread - self.cfg.tick * 0.25
        for oid, order in list(self.book.orders.items()):
            if order.is_mm:
                continue
            inside = (order.side == "buy" and order.price > inner_bid) or \
                     (order.side == "sell" and order.price < inner_ask)
            if inside or abs(order.price - self.s) > max_dist:
                self.book.cancel(oid)
        # random background cancellations
        n_cancel = 0
        for oid, order in list(self.book.orders.items()):
            if order.is_mm:
                continue
            if self.rng.random() < self.cfg.cancel_prob * 0.1:
                self.book.cancel(oid)
                n_cancel += 1
                if n_cancel >= 3:
                    break

    def _replenish(self) -> None:
        liq = max(0.15, self.cfg.liquidity_mult)
        for k in range(self.cfg.levels):
            for side, target in (("buy", self.s - self.cfg.half_spread - k * self.cfg.tick),
                                 ("sell", self.s + self.cfg.half_spread + k * self.cfg.tick)):
                price = self._round(target)
                levels = self.book.bids if side == "buy" else self.book.asks
                if price in levels:
                    continue
                if self.rng.random() < self.cfg.replenish_prob * liq:
                    size = self.cfg.level_size * liq * (0.6 + 0.8 * self.rng.random())
                    self.book.submit(Order(next(self.book._ids), side, price, size, self.t))
        # Guarantee a two-sided book even after a shock.
        if self.book.best_bid() is None:
            self.book.submit(Order(next(self.book._ids), "buy",
                                   self._round(self.s - self.cfg.half_spread),
                                   self.cfg.level_size * liq, self.t))
        if self.book.best_ask() is None:
            self.book.submit(Order(next(self.book._ids), "sell",
                                   self._round(self.s + self.cfg.half_spread),
                                   self.cfg.level_size * liq, self.t))

    def _arrivals(self) -> None:
        activity = 1.0
        if self.cfg.clustered:
            activity = min(5.0, max(0.15, self.hawkes / self.mu))
        n = int(self.np_rng.poisson(max(0.0, self.cfg.market_order_rate * self.cfg.dt * activity)))
        if n <= 0:
            return
        for _ in range(n):
            side = "buy" if self.rng.random() < 0.5 + self.cfg.flow_bias else "sell"
            size = self.cfg.market_order_size * math.exp(self.np_rng.normal(0.0, 0.45))
            size = max(0.001, round(size, 3))
            fills = self.book.market(side, size, self.t)
            self.market_orders += 1
            self.trades_count += len(fills)
            signed = sum(f.qty for f in fills) * (1 if side == "buy" else -1)
            self.volume += abs(signed)
            if side == "buy":
                self.buy_volume += abs(signed)
            else:
                self.sell_volume += abs(signed)
            # A small state-dependent impact; most price movement comes from
            # the latent diffusion, not from this term.
            self.s += self.cfg.impact_coef * signed / max(1e-9, self.cfg.level_size) * self.cfg.tick
            self.tfi = 0.9 * self.tfi + signed / max(1e-9, self.cfg.level_size)
        self.hawkes = (self.mu + (self.hawkes - self.mu) * math.exp(-self.beta * self.cfg.dt)
                       + self.alpha * n)

    def _update_estimates(self) -> None:
        mid = self.book.mid() or self.s
        if self._last_s > 0 and mid > 0:
            self.returns.append(math.log(mid / self._last_s))
        self._last_s = mid
        if len(self.returns) >= 5:
            sigma = float(np.std(self.returns)) / math.sqrt(max(1e-9, self.cfg.dt)) * mid
            self.sigma_est = min(25.0, max(0.2, sigma))
        else:
            self.sigma_est = self.cfg.sigma

    def step(self) -> MarketState:
        self.t += self.cfg.dt
        self.s += self.cfg.sigma * math.sqrt(self.cfg.dt) * self.rng.gauss(0.0, 1.0)
        if (self.cfg.shock_time is not None and not self._shock_applied
                and self.t >= self.cfg.shock_time):
            self.s += self.cfg.shock_size
            self.liquidity_mult = self.cfg.liquidity_mult
            self._shock_applied = True

        prev_bid, prev_ask = self.book.best_bid(), self.book.best_ask()
        prev_bq = self.book.depth("buy", 1)[0][1] if prev_bid is not None else 0.0
        prev_aq = self.book.depth("sell", 1)[0][1] if prev_ask is not None else 0.0

        self._cancel_stale()
        self._replenish()
        self._arrivals()
        self._update_estimates()

        bid, ask = self.book.best_bid(), self.book.best_ask()
        mid = self.book.mid() or self.s
        bq = self.book.depth("buy", 1)[0][1] if bid is not None else 0.0
        aq = self.book.depth("sell", 1)[0][1] if ask is not None else 0.0
        if bid is not None and prev_bid is not None:
            if bid > prev_bid:
                d_bid = bq
            elif bid == prev_bid:
                d_bid = bq - prev_bq
            else:
                d_bid = -prev_bq
        else:
            d_bid = bq
        if ask is not None and prev_ask is not None:
            if ask < prev_ask:
                d_ask = aq
            elif ask == prev_ask:
                d_ask = aq - prev_aq
            else:
                d_ask = -prev_aq
        else:
            d_ask = aq
        self.ofi = 0.9 * self.ofi + (d_bid - d_ask) / max(1e-9, self.cfg.level_size)

        self.mid_hist.append(mid)
        self.ts_hist.append(self.t)
        self.spread_hist.append((ask - bid) if bid is not None and ask is not None else 0.0)
        return self.state()

    def state(self, inventory: float = 0.0, cash: float = 0.0,
              remaining: float = 0.0) -> MarketState:
        bid, ask = self.book.best_bid(), self.book.best_ask()
        mid = self.book.mid() or self.s
        return MarketState(
            ts=self.t,
            mid=mid,
            best_bid=bid if bid is not None else mid - self.cfg.half_spread,
            best_ask=ask if ask is not None else mid + self.cfg.half_spread,
            spread=(ask - bid) if bid is not None and ask is not None else 2 * self.cfg.half_spread,
            sigma=self.sigma_est,
            ofi=self.ofi,
            tfi=self.tfi,
            depth_bid=self.book.total_depth("buy", 5),
            depth_ask=self.book.total_depth("sell", 5),
            hawkes=self.hawkes,
            inventory=inventory,
            cash=cash,
            remaining=remaining,
            market_orders=self.market_orders,
            n_trades=self.trades_count,
        )

    def mid_at(self, ts: float) -> float:
        if not self.ts_hist:
            return self.book.mid() or self.s
        i = bisect_left(self.ts_hist, ts)
        if i >= len(self.mid_hist):
            return self.mid_hist[-1]
        return self.mid_hist[i]

    def run(self, duration: float | None = None) -> "SimulatedMarket":
        end = duration if duration is not None else self.cfg.duration
        while self.t < end - 1e-9:
            self.step()
        return self


def market_summary(market: SimulatedMarket) -> dict[str, Any]:
    mid = np.asarray(market.mid_hist, dtype=float)
    rets = np.diff(np.log(np.maximum(mid, 1e-9))) if len(mid) > 1 else np.array([0.0])
    return {
        "steps": len(market.mid_hist),
        "market_orders": market.market_orders,
        "trades": market.trades_count,
        "volume": market.volume,
        "buy_volume": market.buy_volume,
        "sell_volume": market.sell_volume,
        "mean_spread": float(np.mean(market.spread_hist)) if market.spread_hist else None,
        "realized_vol_bps": float(np.std(rets) * 1e4) if len(rets) else None,
        "final_mid": float(mid[-1]) if len(mid) else market.s,
        "ofi": market.ofi,
        "tfi": market.tfi,
        "hawkes": market.hawkes,
        "book": market.book.snapshot(5),
    }
