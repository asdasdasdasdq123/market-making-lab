"""Risk metrics and stress-test helpers."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def var_cvar(pnl: np.ndarray, alpha: float = 0.95) -> tuple[float, float]:
    """Historical VaR/CVaR of losses (positive numbers are losses)."""
    x = np.asarray(pnl, dtype=float)
    if len(x) == 0:
        return 0.0, 0.0
    q = float(np.quantile(x, 1.0 - alpha))
    tail = x[x <= q]
    var = -q
    cvar = float(-np.mean(tail)) if len(tail) else var
    return float(var), float(cvar)


def max_drawdown(equity: np.ndarray) -> float:
    e = np.asarray(equity, dtype=float)
    if len(e) == 0:
        return 0.0
    peak = np.maximum.accumulate(e)
    return float(np.min(e - peak))


def drawdown_series(equity: np.ndarray) -> np.ndarray:
    e = np.asarray(equity, dtype=float)
    peak = np.maximum.accumulate(e)
    return e - peak


def stress_multipliers() -> dict[str, dict[str, float]]:
    """Adversarial scenarios applied to the market-making simulator."""
    return {
        "base": {},
        "double_vol": {"sigma": 2.0},
        "half_liquidity": {"level_size": 3.5, "replenish_prob": 0.30},
        "higher_fees": {"maker_fee_bps": 0.8},
        "adverse_flow": {"flow_bias": 0.30, "sigma": 1.5},
        "slow_replenishment": {"replenish_prob": 0.15, "cancel_prob": 0.06},
        "shock": {"shock_time": 300.0, "shock_size": -250.0,
                  "liquidity_mult": 0.35, "sigma": 2.0},
    }


def summarize_risk(equity: np.ndarray, pnl_steps: np.ndarray | None = None,
                   alpha: float = 0.95) -> dict[str, Any]:
    e = np.asarray(equity, dtype=float)
    p = np.diff(e) if pnl_steps is None else np.asarray(pnl_steps, dtype=float)
    var, cvar = var_cvar(p, alpha)
    return {
        "max_drawdown": max_drawdown(e),
        "var_95": var,
        "cvar_95": cvar,
        "pnl_mean": float(np.mean(p)) if len(p) else 0.0,
        "pnl_std": float(np.std(p)) if len(p) else 0.0,
        "pnl_skew": float(_skew(p)),
        "pnl_kurtosis": float(_kurtosis(p)),
        "worst_step": float(np.min(p)) if len(p) else 0.0,
        "best_step": float(np.max(p)) if len(p) else 0.0,
    }


def _skew(x: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0:
        return 0.0
    return float(np.mean(((x - np.mean(x)) / np.std(x)) ** 3))


def _kurtosis(x: np.ndarray) -> float:
    if len(x) < 4 or np.std(x) == 0:
        return 0.0
    return float(np.mean(((x - np.mean(x)) / np.std(x)) ** 4) - 3.0)


def risk_verdict(metrics: dict[str, Any], stress: list[dict[str, Any]] | None = None) -> tuple[str, str]:
    """Deterministic, explainable verdict from net PnL and stress survival."""
    net = float(metrics.get("net_pnl", metrics.get("mean_net_pnl", 0.0)))
    ci_low = metrics.get("ci95_low", metrics.get("ci_low"))
    stress = stress or []
    negative_stress = [s for s in stress if s.get("net_pnl", 0.0) < 0]
    if net <= 0:
        return "Rejected", "Base net PnL is non-positive after simulated costs."
    if ci_low is not None and ci_low <= 0:
        return "Weak evidence", "Base net PnL is positive but the 95% interval includes zero."
    if stress and len(negative_stress) == len(stress):
        return "Unstable", "Profitable in the base case but negative in every stress scenario."
    if negative_stress:
        return "Sensitive to assumptions", (
            f"Profitable in the base case but negative in {len(negative_stress)}/{len(stress)} "
            "stress scenarios.")
    return "Robust under tested assumptions", (
        "Positive base PnL and non-negative across the tested stress scenarios; this is not a "
        "claim about live profitability.")
