"""Page 8: full-grid strategy comparison from the persisted artifacts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (AMBER, BLUE, GREEN, MUTED, PURPLE, RED, REGIMES, fmt, hero, mm_latest,
                    mm_runs, setup, style_fig)

setup("Strategy Comparison")
hero("MONTE CARLO EVIDENCE", "Strategy Comparison",
     "The full strategy x regime x seed grid, with confidence intervals, fill statistics, " \
     "adverse selection and a paired comparison of the same exogenous paths.")

doc = mm_latest()
by_strategy = doc.get("by_strategy") or []
by_regime = doc.get("by_regime") or []
runs = mm_runs()

if not by_strategy:
    st.warning("No market-making artifacts found. Run `python scripts/run_all.py`.")
    st.stop()

c = st.columns(5)
c[0].metric("Runs", f"{doc.get('n_runs', 0):,}")
c[1].metric("Strategies", str(len(doc.get("strategies") or by_strategy)))
c[2].metric("Regimes", str(len(doc.get("regimes") or REGIMES)))
c[3].metric("Best average", str(doc.get("best_strategy", "—")).title())
c[4].metric("Best worst-regime", str(doc.get("best_by_worst_regime", "—")).title())

st.markdown("### Mean net PnL with 95% intervals")
ordered = sorted(by_strategy, key=lambda r: r["mean_net_pnl"], reverse=True)
names = [r["strategy"] for r in ordered]
vals = [r["mean_net_pnl"] for r in ordered]
lo = [r["mean_net_pnl"] - r["ci_low"] for r in ordered]
hi = [r["ci_high"] - r["mean_net_pnl"] for r in ordered]
fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[GREEN if v >= 0 else RED for v in vals],
                       error_y=dict(type="data", symmetric=False, array=hi, arrayminus=lo,
                                    color=MUTED)))
fig.add_hline(y=0, line_color="#e6edf3", line_width=0.8)
fig.update_layout(yaxis_title="Mean net PnL (USD)")
st.plotly_chart(style_fig(fig, 380), width="stretch")

st.markdown("### Summary table")
rows = []
for r in ordered:
    rows.append({
        "Strategy": r["strategy"],
        "Mean net PnL": round(r["mean_net_pnl"], 2),
        "Median": round(r.get("median_net_pnl", 0.0), 2),
        "95% CI": f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]",
        "Sharpe / run": round(r["mean_sharpe"], 2),
        "Fill rate": round(r["mean_fill_rate"], 2),
        "Spread capture": round(r["mean_spread_capture"], 2),
        "Adverse selection": round(r["mean_adverse_selection"], 2),
        "Mean |inv|": round(r["mean_inventory"], 2),
        "Max drawdown": round(r["mean_drawdown"], 2),
        "Positive regimes": f"{r['positive_regime_fraction'] * 100:.0f}%",
        "Worst regime": f"{r['worst_regime']} ({r['worst_regime_net']:.1f})",
    })
st.dataframe(rows, width="stretch", hide_index=True)
st.caption("Net PnL is simulated USD. The interval is a normal approximation over runs; "
           "it is not a live confidence statement.")

st.markdown("### Regime heatmap")
strategies = sorted({r["strategy"] for r in by_regime})
regimes = sorted({r["regime"] for r in by_regime},
                 key=lambda x: [r["mean_net_pnl"] for r in by_regime
                                if r["regime"] == x][0])
mat = np.full((len(strategies), len(regimes)), np.nan)
for r in by_regime:
    mat[strategies.index(r["strategy"]), regimes.index(r["regime"])] = r["mean_net_pnl"]
vmax = np.nanmax(np.abs(mat)) if np.isfinite(mat).any() else 1.0
fig = go.Figure(go.Heatmap(z=mat, x=regimes, y=strategies, colorscale="RdYlGn",
                           zmin=-vmax, zmax=vmax, text=np.round(mat, 1),
                           texttemplate="%{text}", colorbar=dict(title="Net PnL")))
st.plotly_chart(style_fig(fig, 440), width="stretch")
st.caption("Each cell is the mean over seeds. No strategy is uniformly green: the ranking "
           "depends on the market regime.")

st.markdown("### Fill rate vs adverse selection")
fig = go.Figure()
colors = [BLUE, GREEN, AMBER, PURPLE, RED, MUTED, "#79c0ff"]
for i, r in enumerate(by_strategy):
    fig.add_trace(go.Scatter(
        x=[r["mean_fill_rate"]], y=[r["mean_adverse_selection"]],
        mode="markers+text", text=[r["strategy"]], textposition="top center",
        marker=dict(size=13, color=colors[i % len(colors)]), name=r["strategy"]))
fig.add_hline(y=0, line_color=MUTED, line_width=0.8)
fig.update_layout(xaxis_title="Fill rate (fills / market order)",
                  yaxis_title="Adverse selection (USD)")
st.plotly_chart(style_fig(fig, 380), width="stretch")
st.caption("Adverse selection is 5-second markout PnL minus spread capture: negative values "
           "mean fills were followed by unfavourable price moves.")

st.markdown("### Distribution across runs")
if not runs.empty:
    metric = st.selectbox("Metric", ["net_pnl", "sharpe_per_run", "fill_rate",
                                     "adverse_selection", "max_drawdown"])
    fig = go.Figure()
    for i, name in enumerate(sorted(runs["strategy"].unique())):
        sub = runs[runs["strategy"] == name]
        fig.add_trace(go.Box(y=sub[metric], name=name, marker_color=colors[i % len(colors)]))
    fig.update_layout(yaxis_title=metric.replace("_", " "), showlegend=False)
    st.plotly_chart(style_fig(fig, 430), width="stretch")
    st.caption("Each box aggregates runs across regimes and seeds; the spread is the "
               "regime-dependence, not sampling noise alone.")

    st.markdown("### Run-level data")
    st.dataframe(runs.sort_values(["regime", "strategy", "seed"]),
                 width="stretch", hide_index=True, height=320)
else:
    st.info("Run-level Parquet artifact is missing.")

with st.expander("What is and is not controlled"):
    st.markdown("""
- Every strategy in a (regime, seed) cell receives the same exogenous seed: latent price path,
  background-order random draws and market-order timing draws.
- Market-making quotes change the book, so fills and subsequent prices become endogenous. Paths
  are therefore *not* identical after the first strategy-specific fill. Comparisons are
  controlled, not paired at the level of every event.
- Three seeds per cell is enough to detect large effects and not enough for precise tail
  inference. The intervals are reported so this is visible rather than hidden.
- The best average strategy and the best worst-regime strategy can differ. Both are reported.
""")
