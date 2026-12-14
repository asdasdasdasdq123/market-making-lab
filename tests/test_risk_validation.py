"""Risk metrics, Monte Carlo inference and validation tests."""
from __future__ import annotations

import numpy as np
import pytest

from mmlab.risk.metrics import (drawdown_series, max_drawdown, risk_verdict,
                                stress_multipliers, summarize_risk, var_cvar)
from mmlab.validation.monte_carlo import (bootstrap_ci, paired_difference,
                                          stability, summarize)


def test_var_cvar_ordering():
    rng = np.random.default_rng(1)
    pnl = rng.normal(0.0, 1.0, 5_000)
    var, cvar = var_cvar(pnl, 0.95)
    assert cvar >= var > 0
    assert var == pytest.approx(-np.quantile(pnl, 0.05), rel=1e-6)


def test_var_cvar_empty():
    assert var_cvar(np.array([])) == (0.0, 0.0)


def test_max_drawdown_is_negative_and_known():
    equity = np.array([100.0, 120.0, 90.0, 130.0])
    assert max_drawdown(equity) == pytest.approx(-30.0)
    dd = drawdown_series(equity)
    assert dd.min() == pytest.approx(-30.0)
    assert dd[1] == 0.0


def test_summarize_risk_keys():
    equity = np.cumsum(np.random.default_rng(2).normal(0, 1, 500))
    out = summarize_risk(equity)
    for k in ("max_drawdown", "var_95", "cvar_95", "pnl_std", "worst_step"):
        assert k in out
    assert out["max_drawdown"] <= 0
    assert out["worst_step"] <= out["best_step"]


def test_stress_multipliers_are_valid_and_include_base():
    scenarios = stress_multipliers()
    assert "base" in scenarios
    assert scenarios["base"] == {}
    assert len(scenarios) >= 5
    assert all(isinstance(v, dict) for v in scenarios.values())


def test_risk_verdict_rejects_negative():
    verdict, reason = risk_verdict({"net_pnl": -1.0})
    assert verdict == "Rejected"
    assert "non-positive" in reason


def test_risk_verdict_weak_when_ci_includes_zero():
    verdict, _ = risk_verdict({"net_pnl": 5.0, "ci95_low": -1.0})
    assert verdict == "Weak evidence"


def test_risk_verdict_unstable_when_all_stress_negative():
    stress = [{"net_pnl": -1.0}, {"net_pnl": -2.0}]
    verdict, reason = risk_verdict({"net_pnl": 5.0, "ci95_low": 1.0}, stress)
    assert verdict == "Unstable"


def test_risk_verdict_sensitive_when_some_stress_negative():
    stress = [{"net_pnl": -1.0}, {"net_pnl": 2.0}]
    verdict, _ = risk_verdict({"net_pnl": 5.0, "ci95_low": 1.0}, stress)
    assert verdict == "Sensitive to assumptions"


def test_risk_verdict_robust_with_clean_stress():
    stress = [{"net_pnl": 1.0}, {"net_pnl": 2.0}]
    verdict, _ = risk_verdict({"net_pnl": 5.0, "ci95_low": 1.0}, stress)
    assert verdict == "Robust under tested assumptions"


def test_summarize_matches_manual():
    x = [1.0, 2.0, 3.0, 4.0]
    s = summarize(x)
    assert s["n"] == 4
    assert s["mean"] == pytest.approx(2.5)
    assert s["median"] == pytest.approx(2.5)
    assert s["ci_low"] <= s["mean"] <= s["ci_high"]
    assert s["std"] == pytest.approx(np.std(x, ddof=1))


def test_summarize_empty():
    s = summarize([])
    assert s["n"] == 0
    assert s["mean"] == 0.0


def test_paired_difference_detects_shift():
    a = [10.0, 11.5, 12.0, 13.5]
    b = [8.0, 9.0, 10.3, 11.2]
    out = paired_difference(a, b)
    assert out["mean_difference"] == pytest.approx(2.125)
    assert out["n"] == 4
    assert out["t_stat"] > 0


def test_paired_difference_length_mismatch():
    with pytest.raises(ValueError):
        paired_difference([1.0, 2.0], [1.0])


def test_bootstrap_ci_brackets_mean():
    rng = np.random.default_rng(4)
    values = rng.normal(5.0, 1.0, 200).tolist()
    low, high = bootstrap_ci(values)
    assert low < np.mean(values) < high
    assert low < 5.0 < high


def test_stability_reports_spread():
    rng = np.random.default_rng(5)
    stable = stability(rng.normal(0, 0.01, 100).tolist())
    noisy = stability(rng.normal(0, 10.0, 100).tolist())
    assert noisy["std"] > stable["std"]
