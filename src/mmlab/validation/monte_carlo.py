"""Monte Carlo summaries, confidence intervals and paired comparisons."""
from __future__ import annotations

import math

import numpy as np


def summarize(values: list[float] | np.ndarray, confidence: float = 0.95) -> dict[str, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0,
                "min": 0.0, "max": 0.0, "median": 0.0}
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 1 else 0.0
    z = 1.96 if confidence == 0.95 else 1.645
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "se": se,
        "ci_low": mean - z * se,
        "ci_high": mean + z * se,
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "median": float(np.median(x)),
    }


def paired_difference(a: list[float], b: list[float]) -> dict[str, float]:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if len(x) != len(y):
        raise ValueError("paired samples must have equal length")
    d = x - y
    n = len(d)
    mean = float(np.mean(d)) if n else 0.0
    std = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 1 else 0.0
    t_stat = mean / se if se > 0 else 0.0
    return {"n": n, "mean_difference": mean, "std_difference": std,
            "t_stat": t_stat, "ci_low": mean - 1.96 * se, "ci_high": mean + 1.96 * se}


def bootstrap_ci(values: list[float], n_boot: int = 2_000, seed: int = 7,
                 confidence: float = 0.95) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return (float(np.mean(x)) if len(x) else 0.0,) * 2
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo = (1.0 - confidence) / 2.0
    return float(np.quantile(means, lo)), float(np.quantile(means, 1.0 - lo))


def stability(values: list[float]) -> dict[str, float]:
    s = summarize(values)
    s["positive_fraction"] = float(np.mean(np.asarray(values) > 0)) if len(values) else 0.0
    s["sign_consistent"] = bool(s["min"] > 0 or s["max"] < 0) if len(values) else False
    return s
