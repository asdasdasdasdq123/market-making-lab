"""Optional adapter to the independent MICROSTRUCTURE LAB project.

The first project is treated as read-only.  If its processed one-second bars are
available locally we use them to calibrate volatility, spread and trade
intensity, and to estimate a Hawkes model on historical trade counts.  If not,
the lab still runs on synthetic markets and labels that fact explicitly.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ROOT
from ..execution.almgren_chriss import ExecutionConfig


def find_microstructure_lab() -> Path | None:
    candidates = []
    env = os.environ.get("MICROSTRUCTURE_LAB_DIR")
    if env:
        candidates.append(Path(env))
    candidates.extend([ROOT.parent / "microstructure_lab", ROOT.parent.parent / "microstructure_lab"])
    for p in candidates:
        if (p / "data" / "processed").is_dir():
            return p
    return None


def load_bars(limit_files: int = 1) -> pd.DataFrame | None:
    project = find_microstructure_lab()
    if project is None:
        return None
    files = sorted(glob.glob(str(project / "data" / "processed" / "bars_BTCUSDT_*.parquet")))
    if not files:
        return None
    frames = [pd.read_parquet(f) for f in files[:limit_files]]
    return pd.concat(frames, ignore_index=True)


def calibration_summary() -> dict[str, Any] | None:
    df = load_bars()
    if df is None or df.empty or "mid" not in df:
        return None
    mid = pd.to_numeric(df["mid"], errors="coerce").dropna()
    if len(mid) < 100:
        return None
    logret = np.diff(np.log(mid.to_numpy()))
    sigma = float(np.std(logret) * float(mid.mean()))  # one-second bars
    spread_col = "spread" if "spread" in df else None
    spread = float(pd.to_numeric(df[spread_col], errors="coerce").mean()) if spread_col else 0.0
    trades = float(pd.to_numeric(df.get("n_trades", pd.Series([0.0])), errors="coerce").mean())
    depth = float(pd.to_numeric(df.get("bid_depth_1", pd.Series([0.0])), errors="coerce").mean())
    return {
        "source": "MICROSTRUCTURE LAB processed Binance BTCUSDT perpetual bars",
        "path": "microstructure_lab/data/processed (adjacent project, not bundled)",
        "rows": int(len(df)),
        "mean_mid": float(mid.mean()),
        "sigma_usd_per_sqrt_sec": sigma,
        "mean_spread_usd": spread,
        "mean_trades_per_sec": trades,
        "mean_best_bid_depth": depth,
        "resolution": "1 second, top of book plus 30s banded depth snapshots",
        "limitations": ("Top-of-book only; no order-level queue data; one-second aggregation "
                        "smooths sub-second arrivals and spread dynamics."),
    }


def historical_execution_config(base: ExecutionConfig | None = None) -> ExecutionConfig | None:
    cal = calibration_summary()
    if cal is None:
        return None
    cfg = base or ExecutionConfig()
    return ExecutionConfig(**{**cfg.__dict__,
                              "s0": float(cal["mean_mid"]),
                              "sigma": float(max(0.2, cal["sigma_usd_per_sqrt_sec"]))})


def historical_hawkes_events(max_seconds: float = 300.0,
                             max_events: int = 4_000) -> dict[str, Any] | None:
    """Expand one-second trade counts into event times for Hawkes estimation.

    This is a coarse approximation: sub-second ordering is unknown, so event
    times are drawn uniformly inside each second.  The returned T is scaled when
    events are subsampled to preserve the event rate, and the limitation is
    recorded in the result.
    """
    df = load_bars()
    if df is None or "n_trades" not in df:
        return None
    n = pd.to_numeric(df["n_trades"], errors="coerce").fillna(0).astype(int).to_numpy()
    n = n[: int(max_seconds)]
    if n.sum() < 10:
        return None
    rng = np.random.default_rng(7)
    events = []
    for sec, count in enumerate(n):
        for _ in range(int(count)):
            events.append(sec + float(rng.random()))
    events = np.sort(np.asarray(events))
    total = len(events)
    if total > max_events:
        idx = np.linspace(0, total - 1, max_events).astype(int)
        events = events[idx]
        T = float(max_seconds) * (len(events) / total)
    else:
        T = float(len(n))
    return {
        "events": events,
        "T": T,
        "source": "MICROSTRUCTURE LAB one-second n_trades",
        "resolution": "event times approximated uniformly within each second",
        "n_events_used": int(len(events)),
        "n_events_original": int(total),
        "limitations": ("Sub-second ordering is unavailable. Hawkes estimates describe "
                        "second-level clustering, not true message-level clustering."),
    }


def historical_market_regime() -> dict[str, Any] | None:
    """A deliberately tight-spread regime calibrated from the historical bars."""
    cal = calibration_summary()
    if cal is None:
        return None
    spread = max(0.05, float(cal["mean_spread_usd"]))
    return {
        "sigma": float(max(0.2, cal["sigma_usd_per_sqrt_sec"])),
        "half_spread": spread / 2.0,
        "tick": max(0.01, min(0.5, spread / 10.0)),
        "market_order_rate": float(np.clip(cal["mean_trades_per_sec"], 0.5, 5.0)),
        "level_size": max(0.5, float(cal["mean_best_bid_depth"]) / 10.0),
        "calibration": cal,
    }
