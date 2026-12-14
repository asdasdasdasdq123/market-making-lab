"""Order book and matching-engine tests."""
from __future__ import annotations

import pytest

from mmlab.orderbook.book import Order, OrderBook


def _order(book: OrderBook, side: str, price: float, qty: float, ts: float = 0.0,
           is_mm: bool = False, strategy: str = "") -> Order:
    return Order(next(book._ids), side, price, qty, ts, is_mm=is_mm, strategy=strategy)


def test_price_time_priority_fifo():
    book = OrderBook(tick=0.5)
    first = _order(book, "sell", 100.5, 1.0, ts=1.0)
    second = _order(book, "sell", 100.5, 1.0, ts=2.0)
    book.submit(first)
    book.submit(second)
    fills = book.market("buy", 1.0, ts=3.0)
    assert len(fills) == 1
    assert fills[0].maker_id == first.id
    assert second.remaining == 1.0


def test_better_price_has_priority():
    book = OrderBook(tick=0.5)
    worse = _order(book, "sell", 101.0, 1.0, ts=1.0)
    better = _order(book, "sell", 100.5, 1.0, ts=2.0)
    book.submit(worse)
    book.submit(better)
    fills = book.market("buy", 0.5, ts=3.0)
    assert fills[0].maker_id == better.id


def test_partial_fill_and_residual():
    book = OrderBook(tick=0.5)
    maker = _order(book, "sell", 100.0, 2.0)
    book.submit(maker)
    fills = book.market("buy", 0.75, ts=1.0)
    assert len(fills) == 1
    assert fills[0].qty == pytest.approx(0.75)
    assert maker.remaining == pytest.approx(1.25)
    assert book.best_ask() == pytest.approx(100.0)


def test_marketable_limit_crosses_and_fills():
    book = OrderBook(tick=0.5)
    book.submit(_order(book, "sell", 100.0, 1.0))
    taker = _order(book, "buy", 101.0, 1.0)
    fills = book.submit(taker)
    assert len(fills) == 1
    assert fills[0].price == pytest.approx(100.0)
    assert book.best_ask() is None


def test_cancel_removes_order():
    book = OrderBook(tick=0.5)
    o = _order(book, "buy", 99.0, 1.0)
    book.submit(o)
    assert book.cancel(o.id) is True
    assert book.best_bid() is None
    assert book.cancel(o.id) is False


def test_cancel_all_mm_only():
    book = OrderBook(tick=0.5)
    book.submit(_order(book, "buy", 99.0, 1.0))
    book.submit(_order(book, "buy", 98.5, 1.0, is_mm=True))
    cancelled = book.cancel_all(is_mm=True)
    assert cancelled == 1
    assert book.best_bid() == pytest.approx(99.0)


def test_mid_and_spread():
    book = OrderBook(tick=0.5)
    book.submit(_order(book, "buy", 99.5, 1.0))
    book.submit(_order(book, "sell", 100.5, 1.0))
    assert book.mid() == pytest.approx(100.0)
    assert book.spread() == pytest.approx(1.0)


def test_queue_ahead_is_recorded_in_fill():
    book = OrderBook(tick=0.5)
    other = _order(book, "sell", 100.0, 0.5)
    mm = _order(book, "sell", 100.0, 0.5, is_mm=True, strategy="fixed")
    book.submit(other)
    book.submit(mm)
    fills = book.market("buy", 1.0, ts=5.0)
    mm_fill = [f for f in fills if f.maker_id == mm.id][0]
    assert mm_fill.queue_ahead >= 0.5


def test_unknown_queue_mode_rejected():
    with pytest.raises(ValueError):
        OrderBook(queue_mode="magic")


def test_snapshot_structure():
    book = OrderBook(tick=0.5)
    book.submit(_order(book, "buy", 99.0, 1.0))
    book.submit(_order(book, "sell", 101.0, 2.0))
    snap = book.snapshot(4)
    assert snap["bids"][0][0] == pytest.approx(99.0)
    assert snap["asks"][0][1] == pytest.approx(2.0)
    assert len(snap["bids"][0]) == 3
