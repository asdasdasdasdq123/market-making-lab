"""Persistence, configuration and report-building tests."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from mmlab.config import REGIMES, STRATEGY_NAMES, MarketConfig, StrategyConfig, regime_config
from mmlab.reporting.report import build_markdown, md_table
from mmlab.utils import fmt, jsonable, load_json, pct, rel, save_json, year_now


def test_jsonable_handles_numpy_and_nan():
    payload = {"a": np.float64(1.5), "b": np.int64(3), "c": float("nan"),
               "d": np.array([1.0, 2.0]), "e": {"f": np.float32(0.5)}}
    out = jsonable(payload)
    assert out["a"] == 1.5
    assert out["b"] == 3
    assert out["c"] is None
    assert out["d"] == [1.0, 2.0]
    assert out["e"]["f"] == pytest.approx(0.5)
    json.dumps(out)  # must not raise


def test_save_and_load_json_roundtrip(tmp_path: Path):
    p = tmp_path / "x.json"
    save_json(p, {"x": 1, "y": [1, 2], "z": float("inf")})
    loaded = load_json(p)
    assert loaded["x"] == 1
    assert loaded["z"] is None


def test_load_json_missing_returns_default(tmp_path: Path):
    assert load_json(tmp_path / "absent.json", {"d": 1}) == {"d": 1}


def test_format_helpers():
    assert fmt(None) == "—"
    assert fmt(1.2345, 2) == "1.23"
    assert pct(0.1234, 1) == "12.3%"
    assert pct(None) == "—"
    assert rel(Path.cwd()) in (".", "")


def test_year_now_is_year_string():
    value = year_now()
    assert isinstance(value, str)
    assert re.fullmatch(r"\d{4}", value)


def test_market_config_defaults_and_regimes():
    cfg = MarketConfig()
    assert cfg.s0 == 40_000.0
    assert cfg.maker_fee_bps < 1.0  # explicit competitive assumption
    for regime in REGIMES:
        rc = regime_config(regime, seed=1, duration=100.0)
        assert rc.duration == 100.0
        assert rc.seed == 1
        assert rc.sigma > 0


def test_regime_override_is_not_shared_state():
    a = regime_config("high_vol", seed=1)
    b = regime_config("low_vol", seed=1)
    assert a.sigma != b.sigma


def test_strategy_config_has_all_names():
    assert len(STRATEGY_NAMES) == 7
    assert StrategyConfig().max_inventory > 0


def test_md_table_renders():
    table = md_table(["A", "B"], [[1, 2], [3, None]])
    assert table.splitlines()[0] == "| A | B |"
    assert "| 3 |  |" in table


def _minimal_latest() -> dict:
    mm_rows = [{
        "strategy": "avellaneda", "n": 3, "mean_net_pnl": 12.5, "ci_low": 1.0,
        "ci_high": 24.0, "mean_sharpe": 0.8, "mean_fill_rate": 0.6,
        "mean_spread_capture": 10.0, "mean_adverse_selection": -4.0,
        "mean_inventory": 0.2, "mean_drawdown": -5.0,
        "positive_regime_fraction": 0.7,
    }, {
        "strategy": "fixed", "n": 3, "mean_net_pnl": -3.0, "ci_low": -9.0,
        "ci_high": 3.0, "mean_sharpe": -0.2, "mean_fill_rate": 0.7,
        "mean_spread_capture": 6.0, "mean_adverse_selection": 1.0,
        "mean_inventory": 0.4, "mean_drawdown": -8.0,
        "positive_regime_fraction": 0.3,
    }]
    return {
        "created_at": "2026",
        "market_making": {"by_strategy": mm_rows, "by_regime": [
            {"strategy": "avellaneda", "regime": "low_vol", "mean_net_pnl": 20.0},
            {"strategy": "fixed", "regime": "low_vol", "mean_net_pnl": -5.0},
        ], "best_strategy": "avellaneda", "best_by_worst_regime": "fixed",
            "n_runs": 6, "duration": 600.0, "seeds": [1, 2, 3]},
        "execution": {"best_policy_by_mean_is": "twap", "policies": [{
            "policy": "twap", "mean_is_bps": 0.9, "std_is_bps": 15.0,
            "ci95_low": -0.2, "ci95_high": 2.0, "cvar95_bps": 33.0,
            "mean_impact_dollars": 3000.0, "mean_duration": 600.0,
            "mean_residual": 0.0}]},
        "hawkes": {"simulated": {"estimated": {"mu": 0.8, "alpha": 0.5,
                                               "beta": 2.0, "branching_ratio": 0.25,
                                               "half_life_sec": 0.35},
                                 "delta_aic": 100.0}},
        "stochastic_control": {"comparison": [], "convergence": {
            "coarse_total_spread": 5.0, "fine_total_spread": 4.5,
            "absolute_difference": 0.5, "relative_difference": 0.1}},
        "stress": {"scenarios": [{"scenario": "base", "mean_net_pnl": 10.0,
                                  "ci_low": 2.0, "ci_high": 18.0, "mean_fills": 100.0,
                                  "mean_adverse_selection": -2.0}],
                   "verdict": "Weak evidence", "reason": "CI includes zero."},
        "historical_calibration": None,
    }


def test_markdown_report_uses_actual_numbers():
    latest = _minimal_latest()
    figures = [{"id": "mm_strategy_pnl", "path": "results/figures/x.png",
                "title": "t", "caption": "c"}]
    md = build_markdown(latest, figures)
    assert "# Market Making & Optimal Execution Lab" in md
    assert "12.50" in md
    assert "twap" in md
    assert "0.250" in md
    assert "Weak evidence" in md
    assert "not a track record" in md.lower()
    assert re.search(r"\bnan\b", md.lower()) is None


def test_markdown_is_deterministic():
    latest = _minimal_latest()
    figs = [{"id": "mm_strategy_pnl", "path": "x.png", "title": "", "caption": ""}]
    assert build_markdown(latest, figs) == build_markdown(latest, figs)
