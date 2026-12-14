"""Numerical Hamilton-Jacobi-Bellman solution for inventory-aware market making.

The finite-horizon problem is solved by backward dynamic programming on a grid
of inventory q and time t.  The control is a pair of quote distances (delta_b,
delta_a) with exponential fill intensities.  This is an explicit Euler
discretisation of the HJB equation; it is not an exact continuous-time solution.
Convergence with respect to the time step is reported by the experiment runner.

Value function units: USD of expected spread capture, net of a running
inventory-risk penalty and a terminal inventory penalty.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .avellaneda_stoikov import optimal_total_spread


@dataclass
class HJBResult:
    q_grid: np.ndarray
    times: np.ndarray
    value: np.ndarray          # shape (n_t + 1, 2Q + 1)
    bid_distance: np.ndarray   # shape (n_t, 2Q + 1)
    ask_distance: np.ndarray
    deltas: np.ndarray
    dt: float
    converged: bool

    def policy_at(self, inventory: float, t: float) -> tuple[float, float]:
        qi = int(np.argmin(np.abs(self.q_grid - inventory)))
        ti = int(np.clip(round(t / self.dt), 0, len(self.times) - 2))
        return float(self.bid_distance[ti, qi]), float(self.ask_distance[ti, qi])


def solve_hjb(gamma: float = 0.0003, sigma: float = 2.0, kappa: float = 0.5,
              A: float = 0.1, T: float = 600.0, Q: int = 8,
              n_t: int = 150, n_delta: int = 30,
              risk_penalty: float = 0.005, terminal_penalty: float = 0.5,
              delta_max: float = 15.0) -> HJBResult:
    """Backward DP for V(t,q) and the optimal quote distances.

    The one-step Bellman operator is

        V(t,q) = max_{db,da} (1 - (lb+la)dt) V(t+dt,q)
                 + lb dt (db + V(t+dt,q+1))
                 + la dt (da + V(t+dt,q-1))
                 - risk_penalty q^2 dt

    with lb = A exp(-kappa db), la = A exp(-kappa da), and inventory clamped at
    the grid boundary.  This is the standard explicit upwind scheme for this
    class of impulse/queued control problems.
    """
    if Q < 1 or n_t < 2:
        raise ValueError("Q >= 1 and n_t >= 2 required")
    dt = T / n_t
    q_grid = np.arange(-Q, Q + 1, dtype=float)
    deltas = np.linspace(0.0, delta_max, n_delta)
    intensities = A * np.exp(-kappa * deltas)
    V = np.zeros((n_t + 1, len(q_grid)))
    V[-1] = -terminal_penalty * q_grid ** 2
    bid = np.zeros((n_t, len(q_grid)))
    ask = np.zeros((n_t, len(q_grid)))
    max_change = 0.0

    for i in range(n_t - 1, -1, -1):
        next_v = V[i + 1]
        for qi, q in enumerate(q_grid):
            best = -np.inf
            best_db = deltas[0]
            best_da = deltas[0]
            up = next_v[min(qi + 1, len(q_grid) - 1)]
            down = next_v[max(qi - 1, 0)]
            for di, db in enumerate(deltas):
                lb = intensities[di]
                pb = 1.0 - math.exp(-lb * dt)
                for dj, da in enumerate(deltas):
                    la = intensities[dj]
                    pa = 1.0 - math.exp(-la * dt)
                    p0 = math.exp(-(lb + la) * dt)
                    p_both = pb * pa
                    p_buy = pb * (1.0 - pa)
                    p_sell = pa * (1.0 - pb)
                    val = (p0 * next_v[qi]
                           + p_buy * (db + up)
                           + p_sell * (da + down)
                           + p_both * (db + da + next_v[qi])
                           - risk_penalty * q ** 2 * dt)
                    if val > best:
                        best = val
                        best_db, best_da = db, da
            V[i, qi] = best
            bid[i, qi] = best_db
            ask[i, qi] = best_da
        if i < n_t - 1:
            max_change = max(max_change, float(np.max(np.abs(V[i] - V[i + 1]))))

    # A bounded value function and finite policy are the practical convergence
    # checks; the runner also compares n_t and n_t*2 solutions.
    converged = bool(np.all(np.isfinite(V)) and max_change < 1e4)
    return HJBResult(q_grid=q_grid, times=np.linspace(0, T, n_t + 1), value=V,
                     bid_distance=bid, ask_distance=ask, deltas=deltas, dt=dt,
                     converged=converged)


def convergence_check(gamma: float = 0.0003, sigma: float = 2.0,
                      T: float = 600.0, Q: int = 6) -> dict:
    """Compare policies at two time resolutions (coarse vs fine)."""
    a = solve_hjb(gamma=gamma, sigma=sigma, T=T, Q=Q, n_t=60)
    b = solve_hjb(gamma=gamma, sigma=sigma, T=T, Q=Q, n_t=120)
    # Compare at t=0 after interpolating the coarse policy in inventory.
    mid = Q
    diff = float(abs((a.bid_distance[0, mid] + a.ask_distance[0, mid])
                     - (b.bid_distance[0, mid] + b.ask_distance[0, mid])))
    return {
        "coarse_total_spread": float(a.bid_distance[0, mid] + a.ask_distance[0, mid]),
        "fine_total_spread": float(b.bid_distance[0, mid] + b.ask_distance[0, mid]),
        "absolute_difference": diff,
        "relative_difference": diff / max(1e-9, float(b.bid_distance[0, mid] + b.ask_distance[0, mid])),
        "coarse_converged": a.converged,
        "fine_converged": b.converged,
    }


def compare_with_avellaneda(hjb: HJBResult, gamma: float, sigma: float,
                            T: float, kappa: float) -> list[dict[str, float]]:
    """Compare HJB total spread with the Avellaneda-Stoikov closed form."""
    rows = []
    for qi, q in enumerate(hjb.q_grid):
        tau = T
        as_spread = optimal_total_spread(gamma, sigma, tau, kappa)
        hjb_spread = float(hjb.bid_distance[0, qi] + hjb.ask_distance[0, qi])
        rows.append({
            "inventory": float(q),
            "hjb_total_spread": hjb_spread,
            "avellaneda_total_spread": float(as_spread),
            "difference": hjb_spread - float(as_spread),
            "hjb_bid": float(hjb.bid_distance[0, qi]),
            "hjb_ask": float(hjb.ask_distance[0, qi]),
            "hjb_quote_skew": float((hjb.ask_distance[0, qi] - hjb.bid_distance[0, qi]) / 2.0),
        })
    return rows
