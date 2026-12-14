"""Market impact, spread and adverse-selection measurements."""
from __future__ import annotations

import math

import numpy as np


def temporary_impact(qty: float, eta: float, dt: float) -> float:
    if dt <= 0:
        raise ValueError("dt must be positive")
    return eta * qty / dt


def permanent_impact(qty: float, gamma: float) -> float:
    return gamma * qty


def square_root_impact(qty: float, daily_volume: float, coef: float = 0.5,
                       sigma: float = 0.02) -> float:
    """Square-root impact in price units (fraction of price)."""
    if daily_volume <= 0:
        raise ValueError("daily_volume must be positive")
    participation = max(0.0, qty) / daily_volume
    return coef * sigma * math.sqrt(participation)


def effective_spread(price: float, mid: float, side: str) -> float:
    return 2.0 * (price - mid) * (1.0 if side == "buy" else -1.0)


def realized_spread(fill_price: float, future_mid: float, side: str) -> float:
    return 2.0 * (future_mid - fill_price) * (1.0 if side == "buy" else -1.0)


def markout(fill_price: float, future_mid: float, side: str) -> float:
    return (future_mid - fill_price) * (1.0 if side == "buy" else -1.0)


def spread_capture(fill_price: float, mid: float, qty: float, side: str) -> float:
    return (mid - fill_price) * qty * (1.0 if side == "buy" else -1.0)


def adverse_selection(fill_price: float, future_mid: float, mid: float,
                      qty: float, side: str) -> float:
    """Markout PnL minus the spread captured at the fill."""
    return (markout(fill_price, future_mid, side) - spread_capture(fill_price, mid, qty, side) / qty) * qty


def impact_curve(qtys: list[float], eta: float, dt: float) -> list[dict[str, float]]:
    return [{"qty": q, "temporary_impact": temporary_impact(q, eta, dt)} for q in qtys]


def summarize_markouts(markouts: np.ndarray, horizon: float) -> dict[str, float]:
    x = np.asarray(markouts, dtype=float)
    return {
        "horizon_sec": horizon,
        "n": int(len(x)),
        "mean": float(np.mean(x)) if len(x) else 0.0,
        "std": float(np.std(x)) if len(x) else 0.0,
        "median": float(np.median(x)) if len(x) else 0.0,
        "frac_negative": float(np.mean(x < 0)) if len(x) else 0.0,
    }
