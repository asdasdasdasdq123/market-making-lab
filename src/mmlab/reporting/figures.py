"""Figure generation from persisted experiment artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..config import FIG_DIR, ROOT
from ..utils import load_json

BG = "#0d1117"
PANEL = "#161b22"
FG = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#58a6ff"
GREEN = "#3fb950"
RED = "#f85149"
AMBER = "#d29922"
PURPLE = "#bc8cff"
GRID = "#30363d"


def _style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=FG, fontsize=11, loc="left", pad=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(color=GRID, alpha=0.35, linewidth=0.6)


def _save(fig, name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    fig.savefig(p, facecolor=BG, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return p.resolve().relative_to(ROOT).as_posix()


def _empty(name: str, title: str) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.2), facecolor=BG)
    ax.set_facecolor(PANEL)
    ax.text(0.5, 0.5, "No data", ha="center", va="center", color=MUTED)
    ax.set_title(title, color=FG)
    ax.axis("off")
    return _save(fig, name)


def build_figures(latest: dict[str, Any]) -> list[dict[str, str]]:
    figs: list[dict[str, str]] = []
    mm = latest.get("market_making", {})
    by_strategy = mm.get("by_strategy") or []
    by_regime = mm.get("by_regime") or []
    mm_latest = load_json(ROOT / "results" / "experiments" / "mm_latest.json", {}) or {}
    reps = mm_latest.get("representative", {})

    # 1. Strategy PnL with confidence intervals.
    if by_strategy:
        names = [r["strategy"] for r in by_strategy][::-1]
        means = [r["mean_net_pnl"] for r in by_strategy][::-1]
        lo = [r["mean_net_pnl"] - r["ci_low"] for r in by_strategy][::-1]
        hi = [r["ci_high"] - r["mean_net_pnl"] for r in by_strategy][::-1]
        fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=BG)
        colors = [GREEN if m >= 0 else RED for m in means]
        ax.barh(names, means, color=colors, alpha=0.85, edgecolor="none")
        ax.errorbar(means, names, xerr=[lo, hi], fmt="none", ecolor=MUTED,
                    elinewidth=1, capsize=3)
        ax.axvline(0, color=FG, linewidth=0.8)
        _style(ax, "Mean net PnL by strategy (all regimes, 95% CI)", "USD", "")
        figs.append({"id": "mm_strategy_pnl", "path": _save(fig, "fig_mm_strategy_pnl.png"),
                     "title": "Net PnL by market-making strategy",
                     "caption": "Mean simulated net PnL across seven regimes and three seeds; "
                                "bars are 95% normal-approximation intervals."})

    # 2. Regime heatmap.
    if by_regime:
        strategies = sorted({r["strategy"] for r in by_regime})
        regimes = sorted({r["regime"] for r in by_regime})
        mat = np.full((len(strategies), len(regimes)), np.nan)
        for r in by_regime:
            mat[strategies.index(r["strategy"]), regimes.index(r["regime"])] = r["mean_net_pnl"]
        fig, ax = plt.subplots(figsize=(9.2, 4.4), facecolor=BG)
        vmax = np.nanmax(np.abs(mat)) if np.isfinite(mat).any() else 1.0
        im = ax.imshow(mat, cmap="RdYlGn", aspect="auto", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(regimes)), regimes, rotation=30, ha="right", color=MUTED)
        ax.set_yticks(range(len(strategies)), strategies, color=MUTED)
        for i in range(len(strategies)):
            for j in range(len(regimes)):
                val = mat[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                            color="black" if abs(val) < 0.6 * vmax else "white", fontsize=8)
        ax.set_title("Mean net PnL by strategy and market regime", color=FG, loc="left", pad=10)
        ax.tick_params(colors=MUTED, labelsize=8)
        cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cbar.ax.tick_params(colors=MUTED, labelsize=8)
        figs.append({"id": "mm_regime_heatmap", "path": _save(fig, "fig_mm_regime_heatmap.png"),
                     "title": "Strategy x regime heatmap",
                     "caption": "The ranking is regime-dependent; no strategy is uniformly best."})

    # 3. Representative quotes and inventory.
    rep = reps.get("avellaneda") or next(iter(reps.values()), None)
    if rep and rep.get("curves"):
        c = rep["curves"]
        ts = np.asarray(c["ts"]) / 60.0
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                       gridspec_kw={"height_ratios": [2, 1]}, facecolor=BG)
        ax1.plot(ts, c["mid"], color=FG, linewidth=1.0, label="mid")
        ax1.plot(ts, c["bid"], color=GREEN, linewidth=0.8, alpha=0.8, label="bid quote")
        ax1.plot(ts, c["ask"], color=RED, linewidth=0.8, alpha=0.8, label="ask quote")
        _style(ax1, "Avellaneda-Stoikov quotes vs mid-price", "", "Price (USD)")
        ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)
        ax2.plot(ts, c["inventory"], color=BLUE, linewidth=1.0)
        ax2.axhline(0, color=MUTED, linewidth=0.6)
        _style(ax2, "Inventory path", "Minutes", "BTC")
        fig.tight_layout()
        figs.append({"id": "mm_quotes", "path": _save(fig, "fig_mm_quotes.png"),
                     "title": "Quotes and inventory",
                     "caption": "One representative low-volatility path; the strategy is "
                                "inventory-aware but does not know future prices."})

    # 4. Execution schedules.
    execu = latest.get("execution", {})
    policies = execu.get("policies") or []
    if policies:
        fig, ax = plt.subplots(figsize=(8.5, 4.2), facecolor=BG)
        colors = [BLUE, GREEN, AMBER, PURPLE, RED, MUTED]
        for i, p in enumerate(policies):
            s = p["schedule"]
            ax.plot(np.asarray(s["times"]) / 60.0, s["holdings"],
                    label=p["policy"].replace("_", " "), color=colors[i % len(colors)],
                    linewidth=1.5)
        _style(ax, "Execution schedules: remaining quantity", "Minutes", "BTC remaining")
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)
        figs.append({"id": "exec_schedules", "path": _save(fig, "fig_exec_schedules.png"),
                     "title": "Execution schedules",
                     "caption": "Immediate, TWAP, VWAP-style, POV, Almgren-Chriss and a "
                                "front-loaded adaptive policy."})

        fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor=BG)
        x = [p["std_is_bps"] for p in policies]
        y = [p["mean_is_bps"] for p in policies]
        for i, p in enumerate(policies):
            ax.scatter(x[i], y[i], s=70, color=colors[i % len(colors)], zorder=3)
            ax.annotate(p["policy"].replace("_", " "), (x[i], y[i]),
                        textcoords="offset points", xytext=(6, 5), color=FG, fontsize=8)
        _style(ax, "Risk-cost trade-off across execution policies",
               "Std. implementation shortfall (bps)", "Mean implementation shortfall (bps)")
        figs.append({"id": "exec_risk_cost", "path": _save(fig, "fig_exec_risk_cost.png"),
                     "title": "Execution risk-cost frontier",
                     "caption": "Almgren-Chriss and adaptive schedules buy lower cost "
                                "dispersion with a higher expected impact cost."})

        fig, ax = plt.subplots(figsize=(8, 4), facecolor=BG)
        for i, p in enumerate(policies[:5]):
            ax.hist(p["distribution_bps"], bins=30, alpha=0.35, color=colors[i % len(colors)],
                    label=p["policy"].replace("_", " "))
        _style(ax, "Distribution of implementation shortfall", "IS (bps)", "Paths")
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)
        figs.append({"id": "exec_distribution", "path": _save(fig, "fig_exec_distribution.png"),
                     "title": "Execution cost distributions",
                     "caption": "Monte Carlo distribution of implementation shortfall."})

    # 5. Hawkes intensity.
    hawkes = latest.get("hawkes", {})
    sim = hawkes.get("simulated", {})
    if sim.get("intensity"):
        grid = np.asarray(sim["intensity"]["grid"])
        vals = np.asarray(sim["intensity"]["values"])
        fig, ax = plt.subplots(figsize=(9, 3.8), facecolor=BG)
        ax.plot(grid / 60.0, vals, color=PURPLE, linewidth=1.0)
        ax.axhline(sim["estimated"]["mu"], color=AMBER, linewidth=1.0, linestyle="--",
                   label=f"baseline mu = {sim['estimated']['mu']:.2f}")
        _style(ax, "Estimated Hawkes intensity on a simulated self-exciting path",
               "Minutes", "Events / second")
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)
        figs.append({"id": "hawkes_intensity", "path": _save(fig, "fig_hawkes_intensity.png"),
                     "title": "Hawkes intensity",
                     "caption": "Clusters decay with the estimated exponential kernel; the "
                                "branching ratio is below one."})

    # 6. HJB policy comparison.
    ctrl = latest.get("stochastic_control", {})
    comp = ctrl.get("comparison") or []
    if comp:
        q = np.asarray([r["inventory"] for r in comp])
        hjb = np.asarray([r["hjb_total_spread"] for r in comp])
        as_spread = np.asarray([r["avellaneda_total_spread"] for r in comp])
        skew = np.asarray([r.get("hjb_quote_skew", 0.0) for r in comp])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8), facecolor=BG)
        ax1.plot(q, hjb, marker="o", color=BLUE, label="HJB")
        ax1.plot(q, as_spread, color=AMBER, linestyle="--", label="Avellaneda-Stoikov")
        _style(ax1, "Total quote spread", "Inventory (BTC)", "USD")
        ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8)
        ax2.bar(q, skew, color=[GREEN if s < 0 else RED for s in skew], alpha=0.85)
        ax2.axhline(0, color=FG, linewidth=0.7)
        _style(ax2, "HJB quote-midpoint skew", "Inventory (BTC)", "USD")
        fig.tight_layout()
        figs.append({"id": "control_policy", "path": _save(fig, "fig_control_policy.png"),
                     "title": "HJB vs closed-form policy",
                     "caption": "The numerical policy skews against inventory; at zero "
                                "inventory it is close to the closed form."})

    # 7. Stress scenarios.
    stress = latest.get("stress", {})
    scenarios = stress.get("scenarios") or []
    if scenarios:
        names = [s["scenario"].replace("_", " ") for s in scenarios]
        vals = [s["mean_net_pnl"] for s in scenarios]
        fig, ax = plt.subplots(figsize=(8.5, 4), facecolor=BG)
        ax.bar(names, vals, color=[GREEN if v >= 0 else RED for v in vals], alpha=0.85)
        ax.axhline(0, color=FG, linewidth=0.8)
        ax.tick_params(axis="x", rotation=25)
        _style(ax, f"Stress scenarios: {stress.get('strategy', '')} strategy", "", "Mean net PnL (USD)")
        figs.append({"id": "stress", "path": _save(fig, "fig_stress.png"),
                     "title": "Adversarial stress scenarios",
                     "caption": "Each scenario changes one market assumption; the verdict is "
                                "shown in the report."})

    # 8. Representative equity curve.
    if rep and rep.get("curves"):
        c = rep["curves"]
        fig, ax = plt.subplots(figsize=(8.5, 3.6), facecolor=BG)
        ax.plot(np.asarray(c["ts"]) / 60.0, c["equity"], color=BLUE, linewidth=1.2)
        ax.axhline(0, color=MUTED, linewidth=0.7)
        _style(ax, "Representative equity path", "Minutes", "USD")
        figs.append({"id": "mm_equity", "path": _save(fig, "fig_mm_equity.png"),
                     "title": "Representative equity path",
                     "caption": "A single path is shown for inspection; inference uses the "
                                "Monte Carlo distribution, not this path."})

    if not figs:
        figs.append({"id": "empty", "path": _empty("fig_empty.png", "No results"),
                     "title": "No results", "caption": "Run the experiment suite."})
    return figs
