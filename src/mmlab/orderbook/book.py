"""Limit order book with explicit price-time priority.

This is a research simulator, not an exchange replica.  It supports limit and
marketable orders, cancellations, partial fills, FIFO matching and three
clearly-labelled queue placement modes.  No hidden fill assumptions are made:
an order only trades when the simulated matching engine reaches it.
"""
from __future__ import annotations

import itertools
import random
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Order:
    id: int
    side: str                 # "buy" or "sell"
    price: float
    qty: float
    ts: float
    is_mm: bool = False
    strategy: str = ""
    queue_ahead: float = 0.0
    remaining: float = field(init=False)

    def __post_init__(self) -> None:
        if self.side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        if self.qty <= 0:
            raise ValueError("qty must be positive")
        self.remaining = float(self.qty)


@dataclass
class Fill:
    ts: float
    price: float
    qty: float
    aggressor: str
    maker_id: int
    taker_id: int
    maker_is_mm: bool
    maker_side: str
    maker_strategy: str
    queue_ahead: float


class OrderBook:
    """Price-time priority book.

    Bids are kept in ascending price order (best = last) and asks ascending
    (best = first).  Each price level is a FIFO deque of orders.
    """

    def __init__(self, tick: float = 0.5, queue_mode: str = "fifo",
                 rng: random.Random | None = None) -> None:
        if queue_mode not in ("fifo", "optimistic", "intermediate"):
            raise ValueError("queue_mode must be fifo, optimistic or intermediate")
        self.tick = float(tick)
        self.queue_mode = queue_mode
        self.rng = rng or random.Random(0)
        self.bids: dict[float, deque[Order]] = {}
        self.asks: dict[float, deque[Order]] = {}
        self._bid_prices: list[float] = []
        self._ask_prices: list[float] = []
        self.orders: dict[int, Order] = {}
        self._ids = itertools.count(1)
        self.trades: list[Fill] = []

    # ------------------------------------------------------------------ levels
    def _prices(self, side: str) -> list[float]:
        return self._bid_prices if side == "buy" else self._ask_prices

    def _levels(self, side: str) -> dict[float, deque[Order]]:
        return self.bids if side == "buy" else self.asks

    def _insert_price(self, side: str, price: float) -> None:
        arr = self._prices(side)
        i = bisect_left(arr, price)
        if i == len(arr) or arr[i] != price:
            arr.insert(i, price)

    def _remove_price(self, side: str, price: float) -> None:
        arr = self._prices(side)
        i = bisect_left(arr, price)
        if i < len(arr) and arr[i] == price:
            arr.pop(i)

    def _add_order(self, order: Order) -> None:
        levels = self._levels(order.side)
        if order.price not in levels:
            levels[order.price] = deque()
            self._insert_price(order.side, order.price)
        dq = levels[order.price]
        if order.is_mm:
            if self.queue_mode == "optimistic":
                order.queue_ahead = 0.0
                dq.appendleft(order)
            elif self.queue_mode == "intermediate":
                pos = self.rng.randrange(len(dq) + 1)
                order.queue_ahead = sum(o.remaining for o in list(dq)[:pos])
                dq.insert(pos, order)
            else:
                order.queue_ahead = sum(o.remaining for o in dq)
                dq.append(order)
        else:
            dq.append(order)
        self.orders[order.id] = order

    def best_bid(self) -> float | None:
        return self._bid_prices[-1] if self._bid_prices else None

    def best_ask(self) -> float | None:
        return self._ask_prices[0] if self._ask_prices else None

    def mid(self) -> float | None:
        bb, ba = self.best_bid(), self.best_ask()
        return (bb + ba) / 2.0 if bb is not None and ba is not None else None

    def spread(self) -> float | None:
        bb, ba = self.best_bid(), self.best_ask()
        return ba - bb if bb is not None and ba is not None else None

    def depth(self, side: str, levels: int = 5) -> list[tuple[float, float, int]]:
        arr = self._prices(side)
        out: list[tuple[float, float, int]] = []
        prices = list(reversed(arr)) if side == "buy" else list(arr)
        for price in prices[:levels]:
            dq = self._levels(side)[price]
            out.append((price, sum(o.remaining for o in dq), len(dq)))
        return out

    def total_depth(self, side: str, levels: int = 5) -> float:
        return sum(q for _, q, _ in self.depth(side, levels))

    # ------------------------------------------------------------------ orders
    def submit(self, order: Order) -> list[Fill]:
        """Submit a limit order.  Marketable quantity executes immediately."""
        fills: list[Fill] = []
        if order.side == "buy":
            while order.remaining > 1e-12 and self._ask_prices and \
                    self._ask_prices[0] <= order.price + 1e-12:
                fills.extend(self._match_level("sell", self._ask_prices[0], order))
        else:
            while order.remaining > 1e-12 and self._bid_prices and \
                    self._bid_prices[-1] >= order.price - 1e-12:
                fills.extend(self._match_level("buy", self._bid_prices[-1], order))
        if order.remaining > 1e-12:
            self._add_order(order)
        return fills

    def _match_level(self, maker_side: str, price: float, taker: Order) -> list[Fill]:
        dq = self._levels(maker_side).get(price)
        fills: list[Fill] = []
        if not dq:
            return fills
        while taker.remaining > 1e-12 and dq:
            maker = dq[0]
            qty = min(maker.remaining, taker.remaining)
            if qty <= 1e-12:
                break
            maker.remaining -= qty
            taker.remaining -= qty
            fill = Fill(
                ts=taker.ts,
                price=price,
                qty=qty,
                aggressor=taker.side,
                maker_id=maker.id,
                taker_id=taker.id,
                maker_is_mm=maker.is_mm,
                maker_side=maker.side,
                maker_strategy=maker.strategy,
                queue_ahead=maker.queue_ahead,
            )
            self.trades.append(fill)
            fills.append(fill)
            if maker.remaining <= 1e-12:
                dq.popleft()
                self.orders.pop(maker.id, None)
        if not dq:
            self._levels(maker_side).pop(price, None)
            self._remove_price(maker_side, price)
        return fills

    def market(self, side: str, qty: float, ts: float, taker_id: int = 0) -> list[Fill]:
        """Execute a marketable order and discard any residual (no resting)."""
        taker = Order(next(self._ids), side, float("inf") if side == "buy" else -float("inf"),
                      qty, ts)
        fills: list[Fill] = []
        if side == "buy":
            while taker.remaining > 1e-12 and self._ask_prices:
                fills.extend(self._match_level("sell", self._ask_prices[0], taker))
        else:
            while taker.remaining > 1e-12 and self._bid_prices:
                fills.extend(self._match_level("buy", self._bid_prices[-1], taker))
        return fills

    def cancel(self, order_id: int) -> bool:
        order = self.orders.pop(order_id, None)
        if order is None:
            return False
        dq = self._levels(order.side).get(order.price)
        if dq is not None:
            try:
                dq.remove(order)
            except ValueError:
                return False
            if not dq:
                self._levels(order.side).pop(order.price, None)
                self._remove_price(order.side, order.price)
        return True

    def cancel_all(self, is_mm: bool | None = None) -> int:
        n = 0
        for oid, order in list(self.orders.items()):
            if is_mm is None or order.is_mm == is_mm:
                n += int(self.cancel(oid))
        return n

    def snapshot(self, levels: int = 5) -> dict:
        return {
            "bids": self.depth("buy", levels),
            "asks": self.depth("sell", levels),
            "best_bid": self.best_bid(),
            "best_ask": self.best_ask(),
            "mid": self.mid(),
            "spread": self.spread(),
        }
