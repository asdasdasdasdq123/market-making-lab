"""Reproducible experiment orchestration and local persistence.

Results are written to Parquet, JSON and SQLite.  The dashboard and the report
read only these files (or rerun the same code live), never hardcoded numbers.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import (EXP_DIR, FIG_DIR, REGIMES, RESULTS, ROOT, STRATEGY_NAMES,
                      TABLE_DIR, MarketConfig, StrategyConfig, regime_config)
from ..data.historical import (calibration_summary, historical_execution_config,
                               historical_hawkes_events, historical_market_regime)
from ..execution.almgren_chriss import (ExecutionConfig, compare_policies,
                                        sensitivity)
from ..hawkes.process import compare_models, intensity_series, simulate_hawkes
from ..risk.metrics import risk_verdict, stress_multipliers
from ..simulator.engine import run_market_making
from ..stochastic_control.avellaneda_stoikov import optimal_total_spread
from ..stochastic_control.hjb import compare_with_avellaneda, convergence_check, solve_hjb
from ..utils import jsonable, rel, save_json, year_now
from ..validation.monte_carlo import paired_difference, summarize

DB_PATH = RESULTS / "lab.sqlite"
MM_LATEST = EXP_DIR / "mm_latest.json"
EXEC_LATEST = EXP_DIR / "execution_latest.json"
HAWKES_LATEST = EXP_DIR / "hawkes_latest.json"
CONTROL_LATEST = EXP_DIR / "control_latest.json"
STRESS_LATEST = EXP_DIR / "stress_latest.json"
LATEST = EXP_DIR / "latest.json"
INDEX = EXP_DIR / "index.json"


def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS experiments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        kind TEXT NOT NULL,
        config_json TEXT NOT NULL,
        summary_json TEXT NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        experiment_id INTEGER NOT NULL,
        label TEXT,
        payload_json TEXT NOT NULL)""")
    conn.commit()
    return conn


def persist(kind: str, config: dict, summary: dict,
            runs: list[dict] | None = None) -> int:
    conn = _db()
    cur = conn.execute(
        "INSERT INTO experiments(created_at, kind, config_json, summary_json) VALUES (?,?,?,?)",
        (year_now(), kind, json.dumps(jsonable(config)), json.dumps(jsonable(summary))))
    exp_id = int(cur.lastrowid)
    for r in runs or []:
        conn.execute("INSERT INTO runs(experiment_id, label, payload_json) VALUES (?,?,?)",
                     (exp_id, str(r.get("label", "")), json.dumps(jsonable(r))))
    conn.commit()
    conn.close()
    return exp_id


def _mm_summary(df: pd.DataFrame) -> dict[str, Any]:
    group_rows = []
    for (strategy, regime), g in df.groupby(["strategy", "regime"]):
        s = summarize(g["net_pnl"].tolist())
        group_rows.append({
            "strategy": strategy, "regime": regime, "n": int(len(g)),
            "mean_net_pnl": s["mean"], "std_net_pnl": s["std"],
            "ci_low": s["ci_low"], "ci_high": s["ci_high"],
            "mean_sharpe": float(g["sharpe_per_run"].mean()),
            "mean_fill_rate": float(g["fill_rate"].mean()),
            "mean_spread_capture": float(g["spread_capture"].mean()),
            "mean_adverse_selection": float(g["adverse_selection"].mean()),
            "mean_inventory": float(g["mean_abs_inventory"].mean()),
            "mean_drawdown": float(g["max_drawdown"].mean()),
            "mean_fees": float(g["fees"].mean()),
            "mean_fills": float(g["n_fills"].mean()),
        })
    by_strategy = []
    for strategy, g in df.groupby("strategy"):
        s = summarize(g["net_pnl"].tolist())
        regime_means = g.groupby("regime")["net_pnl"].mean()
        by_strategy.append({
            "strategy": strategy, "n": int(len(g)),
            "mean_net_pnl": s["mean"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
            "median_net_pnl": s["median"],
            "mean_sharpe": float(g["sharpe_per_run"].mean()),
            "mean_fill_rate": float(g["fill_rate"].mean()),
            "mean_spread_capture": float(g["spread_capture"].mean()),
            "mean_adverse_selection": float(g["adverse_selection"].mean()),
            "mean_inventory": float(g["mean_abs_inventory"].mean()),
            "mean_drawdown": float(g["max_drawdown"].mean()),
            "positive_regime_fraction": float((regime_means > 0).mean()),
            "median_regime_net": float(regime_means.median()),
            "worst_regime_net": float(regime_means.min()),
            "best_regime_net": float(regime_means.max()),
            "worst_regime": str(regime_means.idxmin()),
            "best_regime": str(regime_means.idxmax()),
        })
    by_strategy.sort(key=lambda r: r["mean_net_pnl"], reverse=True)
    by_worst = sorted(by_strategy, key=lambda r: r["worst_regime_net"], reverse=True)
    return {"by_strategy": by_strategy, "by_regime": group_rows,
            "best_strategy": by_strategy[0]["strategy"] if by_strategy else None,
            "best_by_average": by_strategy[0]["strategy"] if by_strategy else None,
            "best_by_worst_regime": by_worst[0]["strategy"] if by_worst else None}


def run_market_making_grid(strategies: list[str] | None = None,
                           regimes: list[str] | None = None,
                           seeds: list[int] | None = None,
                           duration: float = 600.0) -> dict[str, Any]:
    strategies = strategies or STRATEGY_NAMES
    regimes = regimes or list(REGIMES)
    seeds = seeds or [20240102, 20240103, 20240104]
    rows: list[dict] = []
    reps: dict[str, Any] = {}
    for regime in regimes:
        for seed in seeds:
            for strategy in strategies:
                res = run_market_making(strategy, regime, seed=seed,
                                        duration=duration, keep_curves=True)
                m = res["metrics"]
                rows.append({
                    "strategy": strategy, "regime": regime, "seed": seed,
                    "duration": duration, **{k: v for k, v in m.items()},
                    "final_mid": res["market"]["final_mid"],
                    "market_orders": res["market"]["market_orders"],
                })
                if seed == seeds[0] and regime == regimes[0]:
                    reps[strategy] = {
                        "curves": res["curves"], "fills": res["fills"][:300],
                        "metrics": m, "strategy_config": res["strategy_config"],
                    }
    df = pd.DataFrame(rows)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(TABLE_DIR / "mm_runs.parquet", index=False)
    summary = _mm_summary(df)
    summary["n_runs"] = int(len(df))
    summary["strategies"] = strategies
    summary["regimes"] = regimes
    summary["seeds"] = seeds
    summary["duration"] = duration
    summary["representative"] = reps
    summary["config"] = {"duration": duration, "seeds": seeds,
                         "strategies": strategies, "regimes": regimes}
    exp_id = persist("market_making", summary["config"], summary, rows)
    summary["experiment_id"] = exp_id
    save_json(MM_LATEST, summary)
    return summary


def run_execution_experiment(n_paths: int = 200) -> dict[str, Any]:
    cfg = ExecutionConfig()
    policies = ["immediate", "twap", "vwap", "pov", "almgren_chriss", "adaptive"]
    results = compare_policies(cfg, policies, n_paths=n_paths)
    sens_sigma = sensitivity(cfg, "almgren_chriss", "sigma", [0.5, 1.0, 2.0, 4.0], n_paths=100)
    sens_eta = sensitivity(cfg, "almgren_chriss", "eta", [0.0005, 0.001, 0.002, 0.004], n_paths=100)
    historical = None
    hcfg = historical_execution_config(cfg)
    if hcfg is not None:
        historical = {
            "config": hcfg.to_dict(),
            "policies": compare_policies(hcfg, ["twap", "almgren_chriss", "pov"], n_paths=100),
        }
    summary = {
        "config": cfg.to_dict(),
        "policies": results,
        "sensitivity_sigma": sens_sigma,
        "sensitivity_eta": sens_eta,
        "historical_calibrated": historical,
        "best_policy_by_mean_is": min(results, key=lambda r: r["mean_is_bps"])["policy"],
    }
    exp_id = persist("execution", cfg.to_dict(), summary)
    summary["experiment_id"] = exp_id
    save_json(EXEC_LATEST, summary)
    return summary


def run_hawkes_experiment() -> dict[str, Any]:
    T, seed = 1_200.0, 11
    events = simulate_hawkes(mu=0.8, alpha=0.5, beta=2.0, T=T, seed=seed)
    comp = compare_models(events, T)
    grid, intensity = intensity_series(events, comp["hawkes"]["mu"],
                                       comp["hawkes"]["alpha"], comp["hawkes"]["beta"],
                                       T, grid_size=600)
    historical = None
    hist = historical_hawkes_events()
    if hist is not None:
        try:
            hcomp = compare_models(hist["events"], hist["T"])
            hgrid, hint = intensity_series(hist["events"], hcomp["hawkes"]["mu"],
                                           hcomp["hawkes"]["alpha"],
                                           hcomp["hawkes"]["beta"], hist["T"], 600)
            historical = {
                "source": hist["source"], "resolution": hist["resolution"],
                "n_events": hist["n_events_used"], "T": hist["T"],
                "comparison": hcomp,
                "intensity": {"grid": hgrid.tolist(), "values": hint.tolist()},
                "limitations": hist["limitations"],
            }
        except Exception as exc:  # estimation can fail on degenerate samples
            historical = {"error": str(exc), "source": hist.get("source")}
    summary = {
        "simulated": {
            "true_params": {"mu": 0.8, "alpha": 0.5, "beta": 2.0,
                            "branching_ratio": 0.25, "half_life_sec": np.log(2) / 2.0},
            "n_events": int(len(events)), "T": T, "seed": seed,
            "estimated": comp["hawkes"], "poisson": comp["poisson"],
            "delta_aic": comp["delta_aic"], "hawkes_better": comp["hawkes_better"],
            "intensity": {"grid": grid.tolist(), "values": intensity.tolist()},
        },
        "historical_calibrated": historical,
        "conclusion": ("Hawkes improves AIC over a constant Poisson model on the simulated "
                       "self-exciting path." if comp["hawkes_better"] else
                       "The Poisson model is preferred on this path; clustering is weak."),
    }
    exp_id = persist("hawkes", {"T": T, "seed": seed}, summary)
    summary["experiment_id"] = exp_id
    save_json(HAWKES_LATEST, summary)
    return summary


def run_control_experiment() -> dict[str, Any]:
    gamma, sigma, T, kappa = 0.0003, 2.0, 600.0, 0.5
    hjb = solve_hjb(gamma=gamma, sigma=sigma, T=T, kappa=kappa, Q=8, n_t=100)
    conv = convergence_check(gamma=gamma, sigma=sigma, T=T, Q=6)
    comparison = compare_with_avellaneda(hjb, gamma, sigma, T, kappa)
    sens = []
    for g in (0.0001, 0.0003, 0.001):
        for s in (1.0, 2.0, 4.0):
            h = solve_hjb(gamma=g, sigma=s, T=T, kappa=kappa, Q=6, n_t=60)
            qi = int(np.argmin(np.abs(h.q_grid)))
            sens.append({
                "gamma": g, "sigma": s,
                "hjb_total_spread": float(h.bid_distance[0, qi] + h.ask_distance[0, qi]),
                "avellaneda_total_spread": float(optimal_total_spread(g, s, T, kappa)),
            })
    summary = {
        "model": {"gamma": gamma, "sigma": sigma, "T": T, "kappa": kappa, "Q": 8, "n_t": 100},
        "value_function": {"q_grid": hjb.q_grid.tolist(),
                           "times": hjb.times.tolist(),
                           "value": hjb.value.tolist()},
        "policy": {"bid_distance": hjb.bid_distance.tolist(),
                   "ask_distance": hjb.ask_distance.tolist()},
        "comparison": comparison,
        "convergence": conv,
        "sensitivity": sens,
        "converged": hjb.converged,
        "interpretation": ("The HJB quote midpoint skews against inventory: positive "
                           "inventory lowers both quotes to encourage selling, negative "
                           "inventory raises them. At zero inventory the total spread is "
                           "close to the Avellaneda-Stoikov closed form, but not identical "
                           "because of the discrete grid, the running inventory penalty and "
                           "the terminal condition."),
    }
    exp_id = persist("stochastic_control", summary["model"], summary)
    summary["experiment_id"] = exp_id
    save_json(CONTROL_LATEST, summary)
    return summary


def run_stress_experiment(strategy: str = "avellaneda",
                          seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds or [20240102, 20240103, 20240104]
    scenarios = stress_multipliers()
    rows = []
    for name, overrides in scenarios.items():
        for seed in seeds:
            res = run_market_making(strategy, "low_vol", seed=seed, duration=600.0,
                                    market_overrides=overrides, keep_curves=False)
            m = res["metrics"]
            rows.append({"scenario": name, "seed": seed, "net_pnl": m["net_pnl"],
                         "sharpe": m["sharpe_per_run"], "fills": m["n_fills"],
                         "adverse_selection": m["adverse_selection"],
                         "max_drawdown": m["max_drawdown"]})
    df = pd.DataFrame(rows)
    df.to_parquet(TABLE_DIR / "stress_runs.parquet", index=False)
    summary_rows = []
    for scenario, g in df.groupby("scenario"):
        s = summarize(g["net_pnl"].tolist())
        summary_rows.append({"scenario": scenario, "mean_net_pnl": s["mean"],
                             "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                             "mean_sharpe": float(g["sharpe"].mean()),
                             "mean_fills": float(g["fills"].mean()),
                             "mean_adverse_selection": float(g["adverse_selection"].mean()),
                             "mean_drawdown": float(g["max_drawdown"].mean())})
    base = next(r for r in summary_rows if r["scenario"] == "base")
    verdict, reason = risk_verdict(base, [r for r in summary_rows if r["scenario"] != "base"])
    summary = {"strategy": strategy, "seeds": seeds, "scenarios": summary_rows,
               "verdict": verdict, "reason": reason, "runs": rows}
    exp_id = persist("stress", {"strategy": strategy, "seeds": seeds}, summary, rows)
    summary["experiment_id"] = exp_id
    save_json(STRESS_LATEST, summary)
    return summary


def run_all(mm_duration: float = 600.0, seeds: list[int] | None = None,
            n_paths: int = 200) -> dict[str, Any]:
    seeds = seeds or [20240102, 20240103, 20240104]
    mm = run_market_making_grid(seeds=seeds, duration=mm_duration)
    best = mm.get("best_strategy") or "avellaneda"
    execution = run_execution_experiment(n_paths=n_paths)
    hawkes = run_hawkes_experiment()
    control = run_control_experiment()
    stress = run_stress_experiment(best, seeds=seeds)
    calibration = calibration_summary()
    latest = {
        "created_at": year_now(),
        "kind": "full_research_suite",
        "market_making": {k: mm[k] for k in ("by_strategy", "by_regime", "best_strategy",
                                             "best_by_worst_regime", "n_runs", "duration",
                                             "seeds", "experiment_id")},
        "execution": {k: execution[k] for k in ("policies", "sensitivity_sigma",
                                                "sensitivity_eta", "best_policy_by_mean_is",
                                                "historical_calibrated", "experiment_id")},
        "hawkes": hawkes,
        "stochastic_control": {k: control[k] for k in ("model", "comparison", "convergence",
                                                       "sensitivity", "converged",
                                                       "interpretation", "experiment_id")},
        "stress": stress,
        "historical_calibration": calibration,
        "files": {
            "mm_runs": rel(TABLE_DIR / "mm_runs.parquet"),
            "stress_runs": rel(TABLE_DIR / "stress_runs.parquet"),
            "database": rel(DB_PATH),
            "mm": rel(MM_LATEST), "execution": rel(EXEC_LATEST),
            "hawkes": rel(HAWKES_LATEST), "control": rel(CONTROL_LATEST),
            "stress": rel(STRESS_LATEST),
        },
    }
    save_json(LATEST, latest)
    index = json.loads(INDEX.read_text()) if INDEX.exists() else []
    index.append({"created_at": latest["created_at"], "mm_experiment_id": mm["experiment_id"],
                  "n_runs": mm["n_runs"], "best_strategy": best,
                  "best_net_pnl": next((r["mean_net_pnl"] for r in mm["by_strategy"]
                                        if r["strategy"] == best), None)})
    save_json(INDEX, index)
    return latest
