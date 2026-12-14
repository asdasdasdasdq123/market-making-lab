"""Avellaneda-Stoikov market-making formulas.

Reference: Avellaneda, M. and Stoikov, S. (2008), "High-frequency trading in a
limit order book", Quantitative Finance 8(3), 217-224.

The closed form below uses the exponential fill-intensity specification
lambda(delta) = A exp(-kappa delta) and a finite horizon T.  It is a model, not
a truth: it assumes diffusive mid-price, independent Poisson fills, no queue
position and no adverse selection beyond the modelled price diffusion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def reservation_price(mid: float, inventory: float, gamma: float,
                      sigma: float, tau: float) -> float:
    """r = S - q * gamma * sigma^2 * (T - t)."""
    return mid - inventory * gamma * sigma ** 2 * max(0.0, tau)


def optimal_total_spread(gamma: float, sigma: float, tau: float, kappa: float) -> float:
    """gamma sigma^2 (T-t) + (2/gamma) ln(1 + gamma/kappa)."""
    if gamma <= 0 or kappa <= 0:
        raise ValueError("gamma and kappa must be positive")
    return gamma * sigma ** 2 * max(0.0, tau) + (2.0 / gamma) * math.log(1.0 + gamma / kappa)


def optimal_quotes(mid: float, inventory: float, gamma: float, sigma: float,
                   tau: float, kappa: float) -> tuple[float, float, float, float]:
    """Return (bid, ask, reservation, total_spread)."""
    r = reservation_price(mid, inventory, gamma, sigma, tau)
    spread = optimal_total_spread(gamma, sigma, tau, kappa)
    half = spread / 2.0
    return r - half, r + half, r, spread


def fill_intensity(distance: float, A: float, kappa: float) -> float:
    """lambda(delta) = A exp(-kappa delta), delta >= 0."""
    return A * math.exp(-kappa * max(0.0, distance))


def inventory_skew_table(gamma: float, sigma: float, tau: float,
                         inventories: list[float]) -> list[dict[str, float]]:
    rows = []
    for q in inventories:
        rows.append({
            "inventory": q,
            "reservation": reservation_price(0.0, q, gamma, sigma, tau),
            "skew": -q * gamma * sigma ** 2 * tau,
        })
    return rows


@dataclass
class ASParams:
    gamma: float = 0.0003
    sigma: float = 2.0
    tau: float = 600.0
    kappa: float = 0.5
    A: float = 1.0
    mid: float = 40_000.0

    def quotes(self, inventory: float) -> tuple[float, float, float, float]:
        return optimal_quotes(self.mid, inventory, self.gamma, self.sigma,
                              self.tau, self.kappa)
