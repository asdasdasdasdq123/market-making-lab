"""Hawkes self-exciting point-process simulation, estimation and comparison.

The exponential-kernel Hawkes process is simulated exactly by branching
(immigrants + Poisson offspring with exponential delays) and estimated by
maximum likelihood.  The branching ratio alpha/beta must be below one for
stationarity; the code enforces that.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import minimize


@dataclass
class HawkesParams:
    mu: float
    alpha: float
    beta: float

    @property
    def branching(self) -> float:
        return self.alpha / self.beta

    @property
    def half_life(self) -> float:
        return math.log(2.0) / self.beta

    def to_dict(self) -> dict[str, float]:
        return {**asdict(self), "branching_ratio": self.branching,
                "half_life_sec": self.half_life}


def simulate_hawkes(mu: float, alpha: float, beta: float, T: float,
                    seed: int = 1, max_events: int = 200_000) -> np.ndarray:
    """Exact branching simulation of an exponential-kernel Hawkes process."""
    if mu <= 0 or alpha < 0 or beta <= 0:
        raise ValueError("mu > 0, alpha >= 0, beta > 0 required")
    if alpha >= beta:
        raise ValueError("stationarity requires alpha < beta (branching ratio < 1)")
    rng = np.random.default_rng(seed)
    n_immigrants = int(rng.poisson(mu * T))
    events = list(rng.uniform(0.0, T, size=n_immigrants))
    queue = list(events)
    while queue:
        t = queue.pop()
        n_off = int(rng.poisson(alpha / beta))
        for _ in range(n_off):
            child = t + float(rng.exponential(1.0 / beta))
            if child < T:
                events.append(child)
                queue.append(child)
        if len(events) > max_events:
            raise RuntimeError("event cap exceeded; reduce T or branching ratio")
    return np.sort(np.asarray(events, dtype=float))


def _neg_loglik(params: np.ndarray, events: np.ndarray, T: float) -> float:
    if not np.all(np.isfinite(params)):
        return 1e12
    if params[0] > 12 or params[2] > 8 or params[2] < -6:
        return 1e12
    mu = math.exp(float(np.clip(params[0], -20.0, 12.0)))
    beta = math.exp(float(np.clip(params[2], -6.0, 8.0)))
    branching = 1.0 / (1.0 + math.exp(-float(np.clip(params[1], -30.0, 30.0))))
    alpha = beta * branching
    if alpha >= beta or mu <= 0:
        return 1e12
    R = 0.0
    last = 0.0
    ll = 0.0
    for t in events:
        R *= math.exp(-beta * max(0.0, t - last))
        lam = mu + alpha * R
        if lam <= 0:
            return 1e12
        ll += math.log(lam)
        R += 1.0
        last = t
    ll -= mu * T
    exponents = np.clip(-beta * np.maximum(0.0, T - events), -700.0, 0.0)
    ll -= (alpha / beta) * float(np.sum(1.0 - np.exp(exponents)))
    return -ll


def estimate_hawkes(events: np.ndarray, T: float,
                    n_starts: int = 3) -> dict:
    """Maximum-likelihood estimate with a stationarity-preserving parameterisation."""
    events = np.sort(np.asarray(events, dtype=float))
    n = len(events)
    if n < 10:
        raise ValueError("at least 10 events are required for Hawkes estimation")
    rate = n / T
    best = None
    for branching0 in (0.2, 0.5, 0.75, 0.9)[:n_starts]:
        x0 = np.array([math.log(max(1e-6, rate * (1.0 - branching0))),
                       math.log(branching0 / (1.0 - branching0)),
                       math.log(2.0)])
        res = minimize(_neg_loglik, x0, args=(events, T), method="Nelder-Mead",
                       options={"maxiter": 700, "xatol": 1e-6, "fatol": 1e-6})
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    mu = math.exp(best.x[0])
    beta = math.exp(best.x[2])
    branching = 1.0 / (1.0 + math.exp(-best.x[1]))
    alpha = beta * branching
    params = HawkesParams(mu=mu, alpha=alpha, beta=beta)
    ll = -float(best.fun)
    k = 3
    return {
        **params.to_dict(),
        "log_likelihood": ll,
        "aic": 2 * k - 2 * ll,
        "bic": k * math.log(n) - 2 * ll,
        "n_events": n,
        "T": T,
        "converged": bool(best.success),
    }


def poisson_fit(events: np.ndarray, T: float) -> dict:
    events = np.asarray(events, dtype=float)
    n = len(events)
    if n < 1:
        raise ValueError("events required")
    mu = n / T
    # Ordered point-process likelihood: n log(mu) - mu T.  The same convention
    # is used for the Hawkes likelihood, so AIC differences are comparable.
    ll = float(n * math.log(mu) - mu * T)
    return {"mu": mu, "log_likelihood": ll, "aic": 2 - 2 * ll,
            "bic": math.log(max(1, n)) - 2 * ll, "n_events": n, "T": T}


def intensity_series(events: np.ndarray, mu: float, alpha: float, beta: float,
                     T: float, grid_size: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """Exponential-kernel intensity on a uniform grid."""
    events = np.sort(np.asarray(events, dtype=float))
    grid = np.linspace(0.0, T, grid_size)
    intensity = np.full(grid_size, mu, dtype=float)
    # For each grid point, add the contribution of past events.  Vectorised by
    # event and accumulated on the grid for reasonable sizes.
    for t in events:
        idx = int(np.searchsorted(grid, t))
        if idx >= grid_size:
            continue
        dt = grid[idx:] - t
        intensity[idx:] += alpha * np.exp(-beta * dt)
    return grid, intensity


def compare_models(events: np.ndarray, T: float) -> dict:
    hawkes = estimate_hawkes(events, T)
    poisson = poisson_fit(events, T)
    return {
        "hawkes": hawkes,
        "poisson": poisson,
        "delta_aic": poisson["aic"] - hawkes["aic"],
        "hawkes_better": hawkes["aic"] < poisson["aic"],
    }
