"""Page 5: optimal execution with Almgren-Chriss and competing schedules."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (AMBER, BLUE, GREEN, MUTED, PURPLE, RED, cached_execution,
                    cached_sensitivity, calibration, fmt, hero, setup, style_fig)

setup("Optimal Execution")
hero("EXECUTION", "Optimal Execution",
     "Compare immediate, TWAP, VWAP-style, POV, Almgren-Chriss and adaptive schedules under "
     "temporary impact, permanent impact and price uncertainty.")

with st.sidebar:
    st.markdown("### Order and market")
    X = st.number_input("Order size X (BTC)", 10.0, 20_000.0, 1_000.0, 10.0)
    T = st.slider("Horizon T (s)", 120, 3_600, 600, 60)
    N = st.slider("Execution bins", 10, 120, 50, 5)
    sigma = st.slider("Volatility σ (USD/√s)", 0.2, 15.0, 5.0, 0.1)
    eta = st.number_input("Temporary impact η", 0.0001, 5.0, 0.5, 0.0001, format="%.4f")
    gamma = st.number_input("Permanent impact γ", 0.00001, 0.05, 0.005, 0.00001, format="%.5f")
    lam = st.number_input("Risk aversion λ", 1e-8, 1.0, 2e-5, 1e-6, format="%.6f")
    n_paths = st.slider("Monte Carlo paths", 30, 500, 200, 10)
    policies = st.multiselect("Policies", ["immediate", "twap", "vwap", "pov",
                                           "almgren_chriss", "adaptive"],
                              default=["immediate", "twap", "vwap", "pov",
                                       "almgren_chriss", "adaptive"])
    run = st.button("Run execution study", width="stretch", type="primary")

config = {"X": float(X), "T": float(T), "N": int(N), "s0": 40_000.0,
          "sigma": float(sigma), "eta": float(eta), "gamma": float(gamma),
          "lam": float(lam), "participation": 0.10, "side": "sell",
          "seed": 20240102}

if run or "exec_run" not in st.session_state:
    st.session_state["exec_run"] = cached_execution(config, tuple(policies), int(n_paths))
    st.session_state["exec_params"] = config

res = st.session_state["exec_run"]
if not res:
    st.info("Select at least one policy.")
    st.stop()

best = min(res, key=lambda p: p["mean_is_bps"])
risk = min(res, key=lambda p: p["cvar95_bps"])
c = st.columns(5)
c[0].metric("Lowest mean IS", str(best["policy"]).replace("_", " ").title())
c[1].metric("Mean IS", f"{best['mean_is_bps']:.3f} bps")
c[2].metric("Lowest CVaR", str(risk["policy"]).replace("_", " ").title())
c[3].metric("CVaR 95%", f"{risk['cvar95_bps']:.3f} bps")
c[4].metric("Paths", f"{int(n_paths):,}")

st.markdown("### Policy comparison")
rows = [{
    "Policy": p["policy"].replace("_", " "),
    "Mean IS (bps)": round(p["mean_is_bps"], 3),
    "Std IS (bps)": round(p["std_is_bps"], 3),
    "95% CI": f"[{p['ci95_low']:.3f}, {p['ci95_high']:.3f}]",
    "CVaR 95% (bps)": round(p["cvar95_bps"], 3),
    "Impact (USD)": round(p["mean_impact_dollars"], 0),
    "Duration (s)": round(p["mean_duration"], 0),
    "Residual": round(p["mean_residual"], 1),
} for p in res]
st.dataframe(rows, width="stretch", hide_index=True)

colors = [BLUE, GREEN, AMBER, PURPLE, RED, MUTED]
fig = go.Figure()
for i, p in enumerate(res):
    s = p["schedule"]
    fig.add_trace(go.Scatter(x=np.asarray(s["times"]) / 60.0, y=s["holdings"],
                             name=p["policy"].replace("_", " "),
                             line=dict(color=colors[i % len(colors)], width=1.6)))
fig.update_layout(xaxis_title="Minutes", yaxis_title="BTC remaining")
st.plotly_chart(style_fig(fig, 380, "Execution schedules"), width="stretch")

left, right = st.columns(2)
with left:
    fig = go.Figure()
    for i, p in enumerate(res):
        fig.add_trace(go.Scatter(x=[p["std_is_bps"]], y=[p["mean_is_bps"]], mode="markers+text",
                                 text=[p["policy"].replace("_", " ")], textposition="top center",
                                 marker=dict(size=12, color=colors[i % len(colors)]),
                                 name=p["policy"]))
    fig.update_layout(xaxis_title="Std IS (bps)", yaxis_title="Mean IS (bps)")
    st.plotly_chart(style_fig(fig, 380, "Risk-cost trade-off"), width="stretch")
with right:
    fig = go.Figure()
    for i, p in enumerate(res[:4]):
        fig.add_trace(go.Histogram(x=p["distribution_bps"], name=p["policy"].replace("_", " "),
                                   opacity=0.45, marker_color=colors[i % len(colors)], nbinsx=35))
    fig.update_layout(barmode="overlay", xaxis_title="Implementation shortfall (bps)",
                      yaxis_title="Paths")
    st.plotly_chart(style_fig(fig, 380, "IS distribution"), width="stretch")

st.markdown("### Sensitivity")
param = st.radio("Parameter", ["sigma", "eta"], horizontal=True)
values = [0.5, 1.0, 2.0, 4.0] if param == "sigma" else [0.0005, 0.001, 0.002, 0.004]
sens = cached_sensitivity(config, param, tuple(values))
fig = go.Figure(go.Scatter(x=[s["value"] for s in sens], y=[s["mean_is_bps"] for s in sens],
                           mode="lines+markers", line=dict(color=BLUE, width=1.8)))
fig.update_layout(xaxis_title=param, yaxis_title="Mean IS (bps)")
st.plotly_chart(style_fig(fig, 330, f"Almgren-Chriss sensitivity to {param}"), width="stretch")

cal = calibration()
if cal:
    st.markdown("### Historical calibration check")
    st.markdown(f"The independent MICROSTRUCTURE LAB project contributes "
                f"**{cal['rows']:,}** one-second bars with calibrated volatility "
                f"**{cal['sigma_usd_per_sqrt_sec']:.2f} USD/√s** and mean spread "
                f"**{cal['mean_spread_usd']:.4f} USD**. The headline execution study above "
                "remains a controlled synthetic experiment because impact parameters are not "
                "identified from top-of-book data. The adapter is available for a separate "
                "calibrated run.")
    st.caption(cal["limitations"])

with st.expander("Model assumptions"):
    st.markdown("""
- Almgren-Chriss assumes a mean-variance objective, linear temporary and permanent impact,
  arithmetic Brownian prices and a fixed horizon.
- The simulated execution price includes temporary impact η·n/Δt and accumulated permanent
  impact γ·(X − x_j).
- Immediate execution has no price risk but the largest impact. TWAP/VWAP spread the order
  over time and accept price risk. Almgren-Chriss and adaptive policies trade expected cost
  for lower cost dispersion.
- These are model-conditional results. The impact coefficients are inputs, not estimates of
  the lab's own market impact.
""")
