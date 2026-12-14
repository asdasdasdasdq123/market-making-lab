"""Page 4: stochastic control and the Avellaneda-Stoikov / HJB comparison."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from common import (AMBER, BLUE, GREEN, GRID, MUTED, RED, cached_hjb, fmt, hero, setup,
                    style_fig)

setup("Stochastic Control")
hero("MATHEMATICS", "Stochastic Control",
     "Reservation prices, inventory-dependent quote distances, a numerical HJB value "
     "function and a direct comparison with the Avellaneda-Stoikov closed form.")

with st.sidebar:
    st.markdown("### Model parameters")
    gamma = st.number_input("Risk aversion γ", 0.00001, 0.01, 0.0003, 0.00001, format="%.5f")
    sigma = st.slider("Volatility σ (USD/√s)", 0.2, 10.0, 2.0, 0.1)
    T = st.slider("Horizon T (s)", 120, 1_800, 600, 60)
    Q = st.slider("Inventory grid half-width", 2, 14, 8)
    kappa = st.slider("Fill-intensity κ", 0.05, 2.0, 0.5, 0.05)
    run = st.button("Solve control problem", width="stretch", type="primary")

if run or "hjb_run" not in st.session_state:
    st.session_state["hjb_run"] = cached_hjb(float(gamma), float(sigma), float(T), int(Q), float(kappa))
    st.session_state["hjb_params"] = {"gamma": gamma, "sigma": sigma, "T": T, "Q": Q, "kappa": kappa}

data = st.session_state["hjb_run"]
comp = data["comparison"]
center = next(r for r in comp if abs(r["inventory"]) < 1e-9)
conv = data["convergence"]

c = st.columns(5)
c[0].metric("HJB spread at q = 0", f"{center['hjb_total_spread']:.2f} USD")
c[1].metric("Closed-form spread", f"{center['avellaneda_total_spread']:.2f} USD")
c[2].metric("Difference", f"{center['hjb_total_spread'] - center['avellaneda_total_spread']:+.2f} USD")
c[3].metric("Convergence gap", f"{conv['absolute_difference']:.3f} USD")
c[4].metric("Value function", "finite" if data["converged"] else "check")

st.markdown("### Model")
st.latex(r"r(t,q) = S_t - q\,\gamma\,\sigma^2\,(T-t)")
st.latex(r"\delta_b+\delta_a = \gamma\sigma^2(T-t) + \frac{2}{\gamma}"
         r"\ln\left(1+\frac{\gamma}{\kappa}\right)")
st.latex(r"V(t,q)=\max_{\delta_b,\delta_a}\left[(1-p_b-p_a)V(t+\Delta t,q)"
         r"+p_b(\delta_b+V(t+\Delta t,q+1))+p_a(\delta_a+V(t+\Delta t,q-1))"
         r"-c\,q^2\Delta t\right]")
st.caption("The HJB equation is solved by backward induction on a (time, inventory) grid. "
           "It is an explicit numerical approximation, not an exact continuous-time solution.")

q = np.asarray([r["inventory"] for r in comp])
hjb = np.asarray([r["hjb_total_spread"] for r in comp])
as_spread = np.asarray([r["avellaneda_total_spread"] for r in comp])
skew = np.asarray([r["hjb_quote_skew"] for r in comp])

left, right = st.columns(2)
with left:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=q, y=hjb, mode="lines+markers", name="HJB",
                             line=dict(color=BLUE, width=1.6)))
    fig.add_trace(go.Scatter(x=q, y=as_spread, name="Avellaneda-Stoikov",
                             line=dict(color=AMBER, width=1.3, dash="dash")))
    st.plotly_chart(style_fig(fig, 340, "Total quote spread vs inventory"), width="stretch")
with right:
    fig = go.Figure(go.Bar(x=q, y=skew, marker_color=[GREEN if s < 0 else RED for s in skew]))
    fig.add_hline(y=0, line_color=MUTED, line_width=0.8)
    st.plotly_chart(style_fig(fig, 340, "Quote-midpoint skew vs inventory"), width="stretch")

st.markdown("### Value function")
value = np.asarray(data["value"])
qgrid = np.asarray(data["q_grid"])
times = np.linspace(0.0, T, value.shape[0])
fig = go.Figure(go.Heatmap(z=value, x=qgrid, y=times, colorscale="Viridis",
                           colorbar=dict(title="V (USD)")))
fig.update_layout(xaxis_title="Inventory q (BTC)", yaxis_title="Time t (s)")
st.plotly_chart(style_fig(fig, 430, "Numerical value function V(t, q)"), width="stretch")
st.caption("The value function is the expected spread capture net of the running inventory "
           "penalty and terminal inventory penalty. It is computed on a finite grid; values "
           "near the boundary are approximations.")

st.markdown("### Policy table at t = 0")
rows = [{
    "Inventory": r["inventory"],
    "HJB bid distance": round(r["hjb_bid"], 2),
    "HJB ask distance": round(r["hjb_ask"], 2),
    "HJB total spread": round(r["hjb_total_spread"], 2),
    "Closed-form spread": round(r["avellaneda_total_spread"], 2),
    "Quote skew": round(r["hjb_quote_skew"], 2),
} for r in comp]
st.dataframe(rows, width="stretch", hide_index=True)
st.caption(f"Time-step convergence check: coarse {conv['coarse_total_spread']:.3f}, "
           f"fine {conv['fine_total_spread']:.3f}, "
           f"relative gap {conv['relative_difference'] * 100:.1f}%.")

with st.expander("Interpretation and assumptions"):
    st.markdown("""
- Positive inventory lowers both quotes: the ask becomes more attractive to buyers and the
  bid becomes less attractive to sellers, encouraging inventory reduction.
- Negative inventory raises both quotes.
- At zero inventory the numerical policy is close to the closed form, but not identical: the
  HJB uses a finite grid, a running quadratic inventory penalty and a terminal penalty.
- The closed form assumes exponential fill intensity, diffusive prices, independent Poisson
  fills and no queue position. Those assumptions are not true of the simulator, so this is a
  policy comparison, not a proof that either policy is optimal in the market.
""")
