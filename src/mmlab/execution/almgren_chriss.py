"""Almgren-Chriss optimal execution and competing execution schedules.

Reference: Almgren, R. and Chriss, N. (2001), "Optimal execution of portfolio
transactions", Journal of Risk 3(2), 5-39.

The implementation separates the deterministic optimal schedule from the
stochastic cost simulation.  All results are model-conditional.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np


@dataclass
class ExecutionConfig:
    X: float = 1_000.0
    T: float = 600.0
    N: int = 50
    s0: float = 40_000.0
    sigma: float = 5.0
    eta: float = 0.5
    gamma: float = 0.005
    lam: float = 2e-5
    participation: float = 0.10
    side: str = "sell"
    seed: int = 20240102
    antithetic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Schedule:
    policy: str
    times: np.ndarray
    holdings: np.ndarray
    trades: np.ndarray
    expected_cost: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "times": self.times.tolist(),
            "holdings": self.holdings.tolist(),
            "trades": self.trades.tolist(),
            "expected_cost": self.expected_cost,
        }


def _holdings_from_trades(trades: np.ndarray, X: float) -> np.ndarray:
    holdings = np.concatenate([[X], X - np.cumsum(trades)])
    holdings[-1] = max(0.0, holdings[-1])
    return holdings


def ac_schedule(cfg: ExecutionConfig) -> Schedule:
    """Almgren-Chriss hyperbolic-sine liquidation schedule."""
    T, N, X = cfg.T, cfg.N, cfg.X
    t = np.linspace(0.0, T, N + 1)
    if cfg.lam <= 0 or cfg.eta <= 0 or cfg.sigma <= 0:
        holdings = X * (1.0 - t / T)
    else:
        kappa = math.sqrt(cfg.lam * cfg.sigma ** 2 / cfg.eta)
        if kappa * T < 1e-8:
            holdings = X * (1.0 - t / T)
        else:
            holdings = X * np.sinh(kappa * (T - t)) / math.sinh(kappa * T)
    holdings[0], holdings[-1] = X, 0.0
    trades = -np.diff(holdings)
    # Expected implementation shortfall under the AC model.
    dt = T / N
    expected = 0.5 * cfg.gamma * X ** 2 + cfg.eta * float(np.sum(trades ** 2)) / dt
    return Schedule("almgren_chriss", t, holdings, trades, float(expected))


def twap_schedule(cfg: ExecutionConfig) -> Schedule:
    t = np.linspace(0.0, cfg.T, cfg.N + 1)
    trades = np.full(cfg.N, cfg.X / cfg.N)
    holdings = _holdings_from_trades(trades, cfg.X)
    return Schedule("twap", t, holdings, trades)


def immediate_schedule(cfg: ExecutionConfig) -> Schedule:
    t = np.linspace(0.0, cfg.T, cfg.N + 1)
    trades = np.zeros(cfg.N)
    trades[0] = cfg.X
    holdings = _holdings_from_trades(trades, cfg.X)
    return Schedule("immediate", t, holdings, trades)


def vwap_schedule(cfg: ExecutionConfig) -> Schedule:
    """U-shaped volume profile (no proprietary volume data are used)."""
    t = np.linspace(0.0, cfg.T, cfg.N + 1)
    centres = (np.arange(cfg.N) + 0.5) / cfg.N
    weights = 1.0 + 0.9 * (2.0 * centres - 1.0) ** 2
    trades = cfg.X * weights / weights.sum()
    holdings = _holdings_from_trades(trades, cfg.X)
    return Schedule("vwap", t, holdings, trades)


def pov_schedule(cfg: ExecutionConfig) -> Schedule:
    """Participate at a fixed fraction of a synthetic U-shaped volume profile."""
    t = np.linspace(0.0, cfg.T, cfg.N + 1)
    centres = (np.arange(cfg.N) + 0.5) / cfg.N
    volume = 500.0 * (1.0 + 0.6 * (2.0 * centres - 1.0) ** 2)
    trades = np.zeros(cfg.N)
    remaining = cfg.X
    for j in range(cfg.N):
        qty = min(remaining, cfg.participation * volume[j])
        trades[j] = qty
        remaining -= qty
    if remaining > 1e-9:
        trades[-1] += remaining
    holdings = _holdings_from_trades(trades, cfg.X)
    return Schedule("pov", t, holdings, trades)


def adaptive_schedule(cfg: ExecutionConfig) -> Schedule:
    """Risk-averse front-loading: AC with a higher risk-aversion parameter."""
    cfg2 = ExecutionConfig(**{**asdict(cfg), "lam": max(1e-8, cfg.lam * 4.0)})
    sched = ac_schedule(cfg2)
    sched.policy = "adaptive"
    return sched


SCHEDULES = {
    "immediate": immediate_schedule,
    "twap": twap_schedule,
    "vwap": vwap_schedule,
    "pov": pov_schedule,
    "almgren_chriss": ac_schedule,
    "adaptive": adaptive_schedule,
}


def make_schedule(policy: str, cfg: ExecutionConfig) -> Schedule:
    if policy not in SCHEDULES:
        raise KeyError(f"Unknown execution policy '{policy}'")
    return SCHEDULES[policy](cfg)


def simulate_execution(policy: str, cfg: ExecutionConfig,
                       seed: int | None = None) -> dict[str, Any]:
    """One stochastic execution path with temporary and permanent impact."""
    sched = make_schedule(policy, cfg)
    path_seed = cfg.seed if seed is None else seed
    dt = cfg.T / cfg.N
    n = sched.trades
    # Arithmetic Brownian mid-price at the start of each bin.  Consecutive
    # seeds form antithetic pairs: (2k, 2k+1) share one shock vector and the
    # odd member flips its sign.  The pair therefore has exactly zero average
    # drift.  This is variance reduction, not a change to the dynamics.
    draw_seed = path_seed
    flip = False
    if cfg.antithetic:
        draw_seed = path_seed if path_seed % 2 == 0 else path_seed - 1
        flip = path_seed % 2 == 1
    rng = np.random.default_rng(draw_seed)
    shocks = rng.normal(0.0, cfg.sigma * math.sqrt(dt), cfg.N)
    if flip:
        shocks = -shocks
    mid = cfg.s0 + np.cumsum(shocks)
    mid = np.concatenate([[cfg.s0], mid])[:-1]
    permanent = 0.0
    proceeds = 0.0
    impact = 0.0
    exec_prices = np.zeros(cfg.N)
    sign = 1.0 if cfg.side == "buy" else -1.0
    for j in range(cfg.N):
        if n[j] <= 1e-12:
            exec_prices[j] = np.nan
            continue
        temp = cfg.eta * n[j] / dt
        price = mid[j] + sign * (temp + permanent)
        exec_prices[j] = price
        proceeds += n[j] * price
        impact += n[j] * (temp + permanent)
        permanent += cfg.gamma * n[j]
    executed = float(n.sum())
    residual = max(0.0, cfg.X - executed)
    if residual > 1e-9:
        price = mid[-1] + sign * (cfg.eta * residual / dt + permanent)
        proceeds += residual * price
        impact += residual * (cfg.eta * residual / dt + permanent)
    if cfg.side == "sell":
        is_dollars = cfg.X * cfg.s0 - proceeds
        avg_price = proceeds / cfg.X
    else:
        is_dollars = proceeds - cfg.X * cfg.s0
        avg_price = proceeds / cfg.X
    active = np.where(n > 1e-12)[0]
    duration = float((active[-1] + 1) * dt) if len(active) else 0.0
    volume = 500.0 * (1.0 + 0.6 * (2.0 * (np.arange(cfg.N) + 0.5) / cfg.N - 1.0) ** 2)
    participation = float(np.max(n / np.maximum(1e-9, volume)))
    return {
        "policy": policy,
        "seed": int(path_seed),
        "is_dollars": float(is_dollars),
        "is_bps": float(is_dollars / (cfg.X * cfg.s0) * 1e4),
        "avg_price": float(avg_price),
        "impact_dollars": float(impact),
        "residual": float(residual),
        "duration": duration,
        "participation": participation,
        "schedule": sched.to_dict(),
        "exec_prices": [None if not np.isfinite(p) else float(p) for p in exec_prices],
        "mid": mid.tolist(),
    }


def run_execution_policy(policy: str, cfg: ExecutionConfig,
                         n_paths: int = 200) -> dict[str, Any]:
    runs = [simulate_execution(policy, cfg, seed=cfg.seed + i) for i in range(n_paths)]
    is_bps = np.array([r["is_bps"] for r in runs], dtype=float)
    is_dollars = np.array([r["is_dollars"] for r in runs], dtype=float)
    impact = np.array([r["impact_dollars"] for r in runs], dtype=float)
    avg_price = np.array([r["avg_price"] for r in runs], dtype=float)
    # Cost tail: the worst execution outcomes are the *highest* shortfalls.
    q95 = float(np.quantile(is_bps, 0.95))
    tail = is_bps[is_bps >= q95]
    sched = make_schedule(policy, cfg)
    return {
        "policy": policy,
        "n_paths": n_paths,
        "mean_is_bps": float(np.mean(is_bps)),
        "std_is_bps": float(np.std(is_bps)),
        "ci95_low": float(np.mean(is_bps) - 1.96 * np.std(is_bps) / math.sqrt(n_paths)),
        "ci95_high": float(np.mean(is_bps) + 1.96 * np.std(is_bps) / math.sqrt(n_paths)),
        "mean_is_dollars": float(np.mean(is_dollars)),
        "mean_impact_dollars": float(np.mean(impact)),
        "mean_avg_price": float(np.mean(avg_price)),
        "var95_bps": q95,
        "cvar95_bps": float(np.mean(tail)) if len(tail) else q95,
        "mean_duration": float(np.mean([r["duration"] for r in runs])),
        "mean_residual": float(np.mean([r["residual"] for r in runs])),
        "mean_participation": float(np.mean([r["participation"] for r in runs])),
        "schedule": sched.to_dict(),
        "distribution_bps": is_bps.tolist(),
    }


def compare_policies(cfg: ExecutionConfig, policies: list[str] | None = None,
                     n_paths: int = 200) -> list[dict[str, Any]]:
    policies = policies or list(SCHEDULES)
    return [run_execution_policy(p, cfg, n_paths=n_paths) for p in policies]


def sensitivity(cfg: ExecutionConfig, policy: str = "almgren_chriss",
                parameter: str = "sigma", values: list[float] | None = None,
                n_paths: int = 100) -> list[dict[str, Any]]:
    values = values or [0.5, 1.0, 2.0, 4.0]
    out = []
    for val in values:
        c = ExecutionConfig(**{**asdict(cfg), parameter: val})
        res = run_execution_policy(policy, c, n_paths=n_paths)
        out.append({"parameter": parameter, "value": val,
                    "mean_is_bps": res["mean_is_bps"],
                    "cvar95_bps": res["cvar95_bps"],
                    "mean_impact_dollars": res["mean_impact_dollars"]})
    return out
