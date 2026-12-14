"""Market-making simulation engine: quotes, fills, accounting and metrics."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..config import MarketConfig, StrategyConfig, merge_dataclass, regime_config
from ..orderbook.book import Fill, Order
from ..strategies.policies import make_strategy
from ..utils import jsonable
from .market import SimulatedMarket, market_summary


def _apply_fill(fill: Fill, cash: float, inventory: float, maker: bool,
                cfg: MarketConfig) -> tuple[float, float, float]:
    """Return (cash, inventory, fee) after a fill."""
    notional = fill.price * fill.qty
    fee_bps = cfg.maker_fee_bps if maker else cfg.taker_fee_bps
    fee = notional * fee_bps / 1e4
    if maker:
        side = fill.maker_side
    else:
        side = fill.aggressor
    if side == "buy":
        inventory += fill.qty
        cash -= notional + fee
    else:
        inventory -= fill.qty
        cash += notional - fee
    return cash, inventory, fee


def _clamp_quote(price: float, side: str, mid: float, best_bid: float | None,
                 best_ask: float | None, tick: float) -> float:
    price = round(price / tick) * tick
    if side == "buy":
        cap = (best_ask - tick) if best_ask is not None else mid - tick
        price = min(price, cap)
    else:
        floor = (best_bid + tick) if best_bid is not None else mid + tick
        price = max(price, floor)
    return round(price / tick) * tick


def run_market_making(strategy_name: str, regime: str = "low_vol", seed: int = 20240102,
                      duration: float | None = None,
                      market_overrides: dict[str, Any] | None = None,
                      strategy_overrides: dict[str, Any] | None = None,
                      keep_curves: bool = True) -> dict[str, Any]:
    """Run one strategy against one synthetic market path.

    The same seed and regime produce exactly the same market path for every
    strategy, which is what makes the comparison controlled.
    """
    mcfg = regime_config(regime, seed=seed, duration=duration)
    if market_overrides:
        mcfg = merge_dataclass(mcfg, market_overrides)
    scfg = StrategyConfig(name=strategy_name)
    if strategy_overrides:
        scfg = merge_dataclass(scfg, strategy_overrides)
    strategy = make_strategy(strategy_name, scfg)

    market = SimulatedMarket(mcfg)
    end = mcfg.duration
    cash, inventory, fees, liq_cost = 0.0, 0.0, 0.0, 0.0
    quotes: dict[str, Order | None] = {"buy": None, "sell": None}
    fills: list[dict[str, Any]] = []
    trade_cursor = 0
    quote_steps = 0
    steps = 0
    time_at_limit = 0
    ts_curve: list[float] = []
    mid_curve: list[float] = []
    inv_curve: list[float] = []
    cash_curve: list[float] = []
    equity_curve: list[float] = []
    bid_curve: list[float] = []
    ask_curve: list[float] = []

    def record_fill(fill: Fill, maker: bool) -> None:
        nonlocal cash, inventory, fees
        cash, inventory, fee = _apply_fill(fill, cash, inventory, maker, mcfg)
        fees += fee
        side = fill.maker_side if maker else fill.aggressor
        fills.append({
            "ts": fill.ts, "side": side, "price": fill.price, "qty": fill.qty,
            "fee": fee, "maker": maker, "queue_ahead": fill.queue_ahead,
            "mid": market.mid_at(fill.ts),
        })

    while market.t < end - 1e-9:
        state = market.step()
        # Process fills caused by this step's market orders.
        new_trades = market.book.trades[trade_cursor:]
        trade_cursor = len(market.book.trades)
        for fill in new_trades:
            if fill.maker_is_mm and fill.maker_strategy == strategy.name:
                record_fill(fill, maker=True)

        state.inventory = inventory
        state.cash = cash
        state.remaining = max(0.0, end - market.t)
        plan = strategy.quote(state, mcfg.tick)

        if plan is None:
            for side in ("buy", "sell"):
                if quotes[side] is not None:
                    market.book.cancel(quotes[side].id)  # type: ignore[union-attr]
                    quotes[side] = None
        else:
            bid_price = _clamp_quote(plan.bid_price, "buy", state.mid,
                                     state.best_bid, state.best_ask, mcfg.tick)
            ask_price = _clamp_quote(plan.ask_price, "sell", state.mid,
                                     state.best_bid, state.best_ask, mcfg.tick)
            if bid_price >= ask_price:
                bid_price = round((state.mid - mcfg.tick) / mcfg.tick) * mcfg.tick
                ask_price = round((state.mid + mcfg.tick) / mcfg.tick) * mcfg.tick

            bid_size = max(0.0, plan.bid_size)
            ask_size = max(0.0, plan.ask_size)
            if inventory >= scfg.max_inventory - 1e-9:
                bid_size = 0.0
            if inventory <= -scfg.max_inventory + 1e-9:
                ask_size = 0.0
            bid_size = min(bid_size, max(0.0, scfg.max_inventory - inventory))
            ask_size = min(ask_size, max(0.0, scfg.max_inventory + inventory))
            bid_size = round(bid_size, 3)
            ask_size = round(ask_size, 3)

            for side, price, size in (("buy", bid_price, bid_size),
                                      ("sell", ask_price, ask_size)):
                current = quotes[side]
                stale = (current is None or current.id not in market.book.orders
                         or abs(current.price - price) > mcfg.tick * 0.51
                         or abs(current.remaining - size) > max(0.005, 0.2 * size))
                if stale:
                    if current is not None and current.id in market.book.orders:
                        market.book.cancel(current.id)
                    quotes[side] = None
                    if size >= 0.001:
                        order = Order(next(market.book._ids), side, price, size,
                                      market.t, is_mm=True, strategy=strategy.name)
                        immediate = market.book.submit(order)
                        quotes[side] = order
                        for fill in immediate:
                            record_fill(fill, maker=False)

        if quotes["buy"] is not None and quotes["sell"] is not None:
            quote_steps += 1
        if abs(inventory) >= scfg.max_inventory - 1e-6:
            time_at_limit += 1
        steps += 1
        equity = cash + inventory * state.mid
        ts_curve.append(market.t)
        mid_curve.append(state.mid)
        inv_curve.append(inventory)
        cash_curve.append(cash)
        equity_curve.append(equity)
        bid_curve.append(quotes["buy"].price if quotes["buy"] is not None else float("nan"))
        ask_curve.append(quotes["sell"].price if quotes["sell"] is not None else float("nan"))

    terminal_inventory = inventory
    mid_end = market.mid_hist[-1] if market.mid_hist else mcfg.s0
    liq_cost = abs(inventory) * mid_end * scfg.terminal_liquidation_bps / 1e4
    cash += inventory * mid_end - liq_cost
    inventory = 0.0

    # Markouts and spread capture.
    spread_capture = 0.0
    markout_5s = 0.0
    for f in fills:
        mid_fill = f["mid"]
        future = market.mid_at(f["ts"] + 5.0)
        if f["side"] == "buy":
            spread_capture += (mid_fill - f["price"]) * f["qty"]
            markout_5s += (future - f["price"]) * f["qty"]
        else:
            spread_capture += (f["price"] - mid_fill) * f["qty"]
            markout_5s += (f["price"] - future) * f["qty"]

    eq = np.asarray(equity_curve, dtype=float)
    if len(eq) > 1:
        peak = np.maximum.accumulate(eq)
        drawdown = float(np.min(eq - peak))
        pnl_steps = np.diff(eq)
        sharpe = (float(np.mean(pnl_steps) / np.std(pnl_steps) * math.sqrt(len(pnl_steps)))
                  if np.std(pnl_steps) > 0 else 0.0)
        q05 = float(np.quantile(pnl_steps, 0.05))
        var95 = -q05
        tail = pnl_steps[pnl_steps <= q05]
        cvar95 = float(-np.mean(tail)) if len(tail) else var95
    else:
        drawdown, sharpe, var95, cvar95 = 0.0, 0.0, 0.0, 0.0

    n_fills = len(fills)
    volume = sum(f["qty"] for f in fills)
    quoted = np.asarray(ask_curve, dtype=float) - np.asarray(bid_curve, dtype=float)
    quoted_valid = quoted[np.isfinite(quoted)]
    mean_quoted_spread = float(np.mean(quoted_valid)) if len(quoted_valid) else None
    metrics = {
        "net_pnl": float(cash),
        "gross_pnl": float(cash + fees + liq_cost),
        "fees": float(fees),
        "liquidation_cost": float(liq_cost),
        "n_fills": n_fills,
        "volume": float(volume),
        "fill_rate": float(n_fills / max(1, market.market_orders)),
        "quote_uptime": float(quote_steps / max(1, steps)),
        "mean_abs_inventory": float(np.mean(np.abs(inv_curve))) if inv_curve else 0.0,
        "max_abs_inventory": float(np.max(np.abs(inv_curve))) if inv_curve else 0.0,
        "inventory_std": float(np.std(inv_curve)) if inv_curve else 0.0,
        "time_at_limit": float(time_at_limit / max(1, steps)),
        "max_drawdown": drawdown,
        "sharpe_per_run": sharpe,
        "var_95": var95,
        "cvar_95": cvar95,
        "spread_capture": float(spread_capture),
        "markout_5s": float(markout_5s),
        "adverse_selection": float(markout_5s - spread_capture),
        "pnl_per_fill": float(cash / n_fills) if n_fills else 0.0,
        "terminal_inventory": float(terminal_inventory),
        "mean_quoted_spread": mean_quoted_spread,
        "market_orders": market.market_orders,
        "steps": steps,
    }

    result: dict[str, Any] = {
        "strategy": strategy_name,
        "regime": regime,
        "seed": seed,
        "market_config": mcfg.to_dict(),
        "strategy_config": scfg.to_dict(),
        "market": market_summary(market),
        "metrics": metrics,
    }
    if keep_curves:
        result["curves"] = {
            "ts": ts_curve, "mid": mid_curve, "inventory": inv_curve,
            "cash": cash_curve, "equity": equity_curve,
            "bid": bid_curve, "ask": ask_curve,
        }
        result["fills"] = fills
    return jsonable(result)
