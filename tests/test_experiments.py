"""Integration tests for the experiment runner and persistence layer."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from mmlab.config import RESULTS
from mmlab.experiments import runner


def test_mm_summary_shape():
    import pandas as pd
    df = pd.DataFrame([
        {"strategy": "a", "regime": "low_vol", "net_pnl": 10.0, "sharpe_per_run": 1.0,
         "fill_rate": 0.5, "spread_capture": 5.0, "adverse_selection": -2.0,
         "mean_abs_inventory": 0.2, "max_drawdown": -3.0, "fees": 1.0, "n_fills": 10},
        {"strategy": "a", "regime": "high_vol", "net_pnl": -4.0, "sharpe_per_run": -0.5,
         "fill_rate": 0.6, "spread_capture": 4.0, "adverse_selection": -3.0,
         "mean_abs_inventory": 0.3, "max_drawdown": -8.0, "fees": 1.5, "n_fills": 12},
        {"strategy": "b", "regime": "low_vol", "net_pnl": 1.0, "sharpe_per_run": 0.1,
         "fill_rate": 0.4, "spread_capture": 3.0, "adverse_selection": 0.0,
         "mean_abs_inventory": 0.1, "max_drawdown": -2.0, "fees": 0.5, "n_fills": 8},
    ])
    out = runner._mm_summary(df)
    assert out["best_strategy"] == "a"
    assert out["best_by_worst_regime"] == "b"
    assert len(out["by_strategy"]) == 2
    assert len(out["by_regime"]) == 3
    a = next(r for r in out["by_strategy"] if r["strategy"] == "a")
    assert a["positive_regime_fraction"] == pytest.approx(0.5)
    assert a["worst_regime"] == "high_vol"
    assert a["best_regime"] == "low_vol"


def test_persist_writes_sqlite(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(runner, "DB_PATH", tmp_path / "lab.sqlite")
    exp_id = runner.persist("unit_test", {"a": 1}, {"ok": True},
                            [{"label": "r1", "x": 2}])
    assert exp_id >= 1
    conn = sqlite3.connect(tmp_path / "lab.sqlite")
    rows = conn.execute("SELECT kind, config_json FROM experiments").fetchall()
    runs = conn.execute("SELECT label FROM runs").fetchall()
    conn.close()
    assert rows[0][0] == "unit_test"
    assert runs == [("r1",)]


def test_runner_constants_point_inside_results():
    assert runner.DB_PATH.parent == RESULTS
    assert runner.LATEST.parent == RESULTS / "experiments"


@pytest.mark.slow
def test_small_market_making_grid_roundtrip(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(runner, "TABLE_DIR", tmp_path)
    monkeypatch.setattr(runner, "DB_PATH", tmp_path / "lab.sqlite")
    monkeypatch.setattr(runner, "MM_LATEST", tmp_path / "mm.json")
    out = runner.run_market_making_grid(strategies=["fixed", "avellaneda"],
                                        regimes=["low_vol"], seeds=[1],
                                        duration=60.0)
    assert out["n_runs"] == 2
    assert (tmp_path / "mm_runs.parquet").exists()
    assert (tmp_path / "mm.json").exists()
    assert out["best_strategy"] in ("fixed", "avellaneda")
