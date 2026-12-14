"""Configuration objects for MARKET MAKING & OPTIMAL EXECUTION LAB.

Every experiment stores the effective configuration with its results.  Defaults
are deliberately conservative: a BTCUSDT-like price level, a 0.5 USD tick and
one-second decision granularity.  Nothing here is calibrated to imply profit.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "figures"
TABLE_DIR = RESULTS / "tables"
REPORT_DIR = RESULTS / "reports"
EXP_DIR = RESULTS / "experiments"
LOG_DIR = ROOT / "logs"
DATA_DIR = ROOT / "data"
for _p in (RESULTS, FIG_DIR, TABLE_DIR, REPORT_DIR, EXP_DIR, LOG_DIR, DATA_DIR):
    _p.mkdir(parents=True, exist_ok=True)


@dataclass
class MarketConfig:
    """Configuration of the synthetic event-driven market.

    sigma is in USD per sqrt(second).  A value of 2.0 at a 40,000 USD price is
    roughly 5 bps per sqrt(second), which is high for BTC but useful for
    stress-testing inventory risk.
    """

    s0: float = 40_000.0
    tick: float = 0.5
    sigma: float = 2.0
    duration: float = 1_200.0
    dt: float = 0.5
    half_spread: float = 3.0
    level_size: float = 5.0
    levels: int = 6
    market_order_rate: float = 1.0
    market_order_size: float = 0.05
    flow_bias: float = 0.0
    cancel_prob: float = 0.02
    replenish_prob: float = 0.55
    impact_coef: float = 0.15
    shock_time: float | None = None
    shock_size: float = 0.0
    liquidity_mult: float = 1.0
    clustered: bool = False
    queue_mode: str = "fifo"
    maker_fee_bps: float = 0.2
    taker_fee_bps: float = 0.5
    seed: int = 20240102

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StrategyConfig:
    name: str = "fixed"
    size: float = 0.10
    max_inventory: float = 2.0
    half_spread: float = 1.5
    gamma: float = 0.0003
    kappa: float = 0.5
    skew: float = 0.6
    vol_ref: float = 2.0
    vol_power: float = 0.7
    ofi_scale: float = 0.6
    hawkes_widen: float = 1.2
    terminal_liquidation_bps: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Market regimes used by the controlled experiments.  Each override is applied
# on top of MarketConfig; every strategy sees exactly the same regime.
REGIMES: dict[str, dict[str, Any]] = {
    "low_vol": dict(sigma=1.0, half_spread=2.5, market_order_rate=0.8, level_size=7.0),
    "high_vol": dict(sigma=4.0, half_spread=4.0, market_order_rate=1.2, level_size=4.0),
    "high_liquidity": dict(sigma=2.0, half_spread=2.0, level_size=12.0, market_order_rate=1.6),
    "low_liquidity": dict(sigma=2.5, half_spread=5.0, level_size=1.5, market_order_rate=0.6),
    "one_sided": dict(sigma=2.5, flow_bias=0.22, market_order_rate=1.1),
    "clustered": dict(sigma=2.5, clustered=True, market_order_rate=1.0),
    "stress": dict(sigma=4.5, half_spread=5.0, level_size=3.0, market_order_rate=1.8,
                   shock_time=600.0, shock_size=-180.0, liquidity_mult=0.45),
}

STRATEGY_NAMES = ["fixed", "inventory", "avellaneda", "volatility",
                  "flow", "hawkes", "adaptive"]


def regime_config(regime: str, seed: int = 20240102, duration: float | None = None) -> MarketConfig:
    cfg = MarketConfig(seed=seed)
    for key, val in REGIMES.get(regime, {}).items():
        setattr(cfg, key, val)
    if duration is not None:
        cfg.duration = duration
    return cfg


def merge_dataclass(obj: Any, overrides: dict[str, Any]) -> Any:
    """Return a copy of a dataclass with validated overrides."""
    valid = {f.name for f in fields(obj)}
    bad = set(overrides) - valid
    if bad:
        raise KeyError(f"Unknown configuration keys: {sorted(bad)}")
    return obj.__class__(**{**asdict(obj), **overrides})
