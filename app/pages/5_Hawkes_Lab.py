"""Page 6: Hawkes point-process laboratory."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from common import (AMBER, BLUE, GREEN, MUTED, PURPLE, RED, cached_hawkes, fmt, hawkes_latest,
                    hero, setup, style_fig)

setup("Hawkes Process Lab")
hero("POINT PROCESSES", "Hawkes Process Lab",
     "Simulate a self-exciting arrival process, estimate it by maximum likelihood and compare "
     "it with a constant Poisson benchmark.")

with st.sidebar:
    st.markdown("### True process")
    mu = st.number_input("Baseline μ (events/s)", 0.01, 20.0, 0.8, 0.05)
    alpha = st.number_input("Excitation α", 0.01, 10.0, 0.5, 0.05)
    beta = st.number_input("Decay β", 0.05, 20.0, 2.0, 0.05)
    T = st.slider("Horizon T (s)", 120, 3_600, 1_200, 60)
    seed = st.number_input("Seed", 1, 99_999_999, 11, 1)
    run = st.button("Simulate and estimate", width="stretch", type="primary")

if alpha >= beta:
    st.error("Stationarity requires α < β (branching ratio < 1). Lower α or raise β.")
    st.stop()

if run or "hawkes_run" not in st.session_state:
    st.session_state["hawkes_run"] = cached_hawkes(float(mu), float(alpha), float(beta),
                                                   float(T), int(seed))
    st.session_state["hawkes_params"] = {"mu": mu, "alpha": alpha, "beta": beta, "T": T, "seed": seed}

data = st.session_state["hawkes_run"]
comp = data["comparison"]
h = comp["hawkes"]
p = comp["poisson"]
c = st.columns(6)
c[0].metric("Events", f"{data['n_events']:,}")
c[1].metric("Branching ratio", f"{h['branching_ratio']:.3f}")
c[2].metric("Half-life", f"{h['half_life_sec']:.2f} s")
c[3].metric("Estimated μ", f"{h['mu']:.3f}")
c[4].metric("Estimated β", f"{h['beta']:.3f}")
c[5].metric("ΔAIC vs Poisson", f"{p['aic'] - h['aic']:.1f}")

st.markdown("### Intensity")
grid = np.asarray(data["intensity"]["grid"])
vals = np.asarray(data["intensity"]["values"])
fig = go.Figure()
fig.add_trace(go.Scatter(x=grid / 60.0, y=vals, name="Hawkes intensity",
                         line=dict(color=PURPLE, width=1.1)))
fig.add_hline(y=h["mu"], line_color=AMBER, line_dash="dash",
              annotation_text=f"baseline μ = {h['mu']:.2f}", annotation_position="top left")
st.plotly_chart(style_fig(fig, 380, "Estimated conditional intensity"), width="stretch")

left, right = st.columns(2)
with left:
    events = np.asarray(data["events"])
    fig = go.Figure(go.Histogram(x=np.diff(events), nbinsx=60, marker_color=BLUE, opacity=0.8))
    fig.update_layout(xaxis_title="Inter-event time (s)", yaxis_title="Count")
    st.plotly_chart(style_fig(fig, 320, "Inter-arrival distribution"), width="stretch")
with right:
    bins = np.linspace(0, T, 80)
    counts, _ = np.histogram(events, bins=bins)
    fig = go.Figure(go.Bar(x=bins[:-1] / 60.0, y=counts, marker_color=GREEN, opacity=0.8))
    fig.update_layout(xaxis_title="Minutes", yaxis_title="Events per bin")
    st.plotly_chart(style_fig(fig, 320, "Event clustering"), width="stretch")

st.markdown("### Model comparison")
st.dataframe([
    {"Model": "Hawkes", "Parameters": 3, "Log-likelihood": round(h["log_likelihood"], 2),
     "AIC": round(h["aic"], 2), "BIC": round(h["bic"], 2)},
    {"Model": "Poisson", "Parameters": 1, "Log-likelihood": round(p["log_likelihood"], 2),
     "AIC": round(p["aic"], 2), "BIC": round(p["bic"], 2)},
], width="stretch", hide_index=True)
st.caption(f"True parameters: μ={mu}, α={alpha}, β={beta}, branching ratio "
           f"{alpha / beta:.3f}. The MLE is a finite-sample estimate; recovery is not exact.")

latest = hawkes_latest()
hist = latest.get("historical_calibrated")
if hist and "comparison" in hist:
    st.markdown("### Historical-count check")
    hc = hist["comparison"]
    st.markdown(f"Independent MICROSTRUCTURE LAB bars, **{hist['n_events']:,}** events over "
                f"**{hist['T']:.0f} s**. Estimated branching ratio "
                f"**{hc['hawkes']['branching_ratio']:.3f}**, half-life "
                f"**{hc['hawkes']['half_life_sec']:.2f} s**, ΔAIC vs Poisson "
                f"**{hc['delta_aic']:.1f}**.")
    st.caption(hist.get("limitations", ""))

with st.expander("Why Hawkes?"):
    st.markdown("""
- A Poisson process has a constant intensity. Real order flow clusters: a trade raises the
  short-run probability of another trade.
- The Hawkes intensity λ(t) = μ + α Σ exp(−β(t − t_i)) captures that memory. The branching
  ratio α/β measures the fraction of events that are endogenously triggered; it must be
  below one for stationarity.
- The simulator uses a branching construction that is exact for the exponential kernel. The
  MLE uses the same exponential kernel and a stationarity-preserving parameterisation.
- Historical event times are only known at one-second resolution, so the historical check is
  evidence of second-level clustering, not a message-level reconstruction.
""")
