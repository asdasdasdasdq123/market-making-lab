"""Page 3: market-making strategy laboratory."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (AMBER, BLUE, GREEN, MUTED, RED, cached_mm, cached_mm_params, fmt, hero,
                    setup, style_fig, STRATEGY_NAMES, REGIMES)

setup("Market Making Lab")
hero("STRATEGY LAB", "Market Making Lab",
     "Run any of the seven quoting policies on the same event-driven market and inspect "
     "quotes, fills, inventory, cash and risk.")

with st.sidebar:
    st.markdown("### Strategy")
    strategy = st.selectbox("Policy", STRATEGY_NAMES, index=2)
    regime = st.selectbox("Market regime", list(REGIMES), index=0)
    seed = st.number_input("Seed", 1, 99_999_999, 20240102, 1)
    duration = st.slider("Duration (s)", 120, 1_800, 600, 60)
    with st.expander("Strategy parameters", expanded=False):
        size = st.slider("Quote size (BTC)", 0.01, 0.5, 0.10, 0.01)
        max_inv = st.slider("Inventory limit (BTC)", 0.1, 5.0, 2.0, 0.1)
        half = st.slider("Base half-spread (USD)", 0.5, 10.0, 1.5, 0.1)
        gamma = st.number_input("Risk aversion gamma", 0.00001, 0.01, 0.0003, 0.00001, format="%.5f")
        kappa = st.slider("Fill-intensity kappa", 0.05, 2.0, 0.5, 0.05)
    run = st.button("Run strategy", width="stretch", type="primary")

params = {"size": float(size), "max_inventory": float(max_inv), "half_spread": float(half),
          "gamma": float(gamma), "kappa": float(kappa)}

if run or "mm_run" not in st.session_state:
    st.session_state["mm_run"] = cached_mm_params(strategy, regime, int(seed), float(duration), params)
    st.session_state["mm_params"] = {"strategy": strategy, "regime": regime, "seed": int(seed),
                                     "duration": float(duration), **params}

res = st.session_state["mm_run"]
m = res["metrics"]
c = st.columns(7)
c[0].metric("Net PnL", f"${m['net_pnl']:,.2f}")
c[1].metric("Gross PnL", f"${m['gross_pnl']:,.2f}")
c[2].metric("Fills", f"{m['n_fills']:,}")
c[3].metric("Fill rate", f"{m['fill_rate']:.2f}")
c[4].metric("Mean inventory", f"{m['mean_abs_inventory']:.2f} BTC")
c[5].metric("Max drawdown", f"${m['max_drawdown']:,.2f}")
c[6].metric("Adverse selection", f"${m['adverse_selection']:,.2f}")

st.caption(f"Quoted spread {fmt(m.get('mean_quoted_spread'), 2)} USD · "
           f"spread capture ${fmt(m.get('spread_capture'), 2)} · "
           f"fees ${fmt(m.get('fees'), 2)} · terminal inventory "
           f"{fmt(m.get('terminal_inventory'), 2)} BTC · per-run Sharpe "
           f"{fmt(m.get('sharpe_per_run'), 2)}")

curves = res["curves"]
fig = go.Figure()
fig.add_trace(go.Scatter(x=curves["ts"], y=curves["mid"], name="mid",
                         line=dict(color="#e6edf3", width=1.0)))
fig.add_trace(go.Scatter(x=curves["ts"], y=curves["bid"], name="bid quote",
                         line=dict(color=GREEN, width=0.9)))
fig.add_trace(go.Scatter(x=curves["ts"], y=curves["ask"], name="ask quote",
                         line=dict(color=RED, width=0.9)))
fig.update_layout(yaxis=dict(title="Price (USD)"))
st.plotly_chart(style_fig(fig, 400, "Quotes vs mid-price"), width="stretch")

left, right = st.columns(2)
with left:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curves["ts"], y=curves["inventory"], name="inventory",
                             line=dict(color=BLUE, width=1.2)))
    fig.add_hline(y=0, line_color=MUTED, line_width=0.7)
    st.plotly_chart(style_fig(fig, 320, "Inventory (BTC)"), width="stretch")
with right:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curves["ts"], y=curves["equity"], name="equity",
                             line=dict(color=GREEN, width=1.2)))
    fig.add_hline(y=0, line_color=MUTED, line_width=0.7)
    st.plotly_chart(style_fig(fig, 320, "Equity (USD)"), width="stretch")

st.markdown("### Fills")
fills = pd.DataFrame(res.get("fills", []))
if fills.empty:
    st.info("This policy did not trade on this path. Try a lower half-spread or a more active regime.")
else:
    show = fills.copy()
    show["ts"] = show["ts"].round(1)
    st.dataframe(show[["ts", "side", "price", "qty", "fee", "queue_ahead"]].tail(60).iloc[::-1],
                 width="stretch", hide_index=True, height=260)

st.markdown("### Compare all policies in this regime")
if st.button("Run seven-policy comparison", width="stretch"):
    rows = []
    for s in STRATEGY_NAMES:
        r = cached_mm(s, regime, int(seed), float(duration))
        mm = r["metrics"]
        rows.append({"strategy": s, "net_pnl": mm["net_pnl"], "fills": mm["n_fills"],
                     "fill_rate": mm["fill_rate"], "inventory": mm["mean_abs_inventory"],
                     "adverse": mm["adverse_selection"], "drawdown": mm["max_drawdown"]})
    st.session_state["mm_compare"] = rows

rows = st.session_state.get("mm_compare")
if rows:
    df = pd.DataFrame(rows).sort_values("net_pnl", ascending=False)
    st.dataframe(df, width="stretch", hide_index=True)
    fig = go.Figure(go.Bar(x=df["strategy"], y=df["net_pnl"],
                           marker_color=[GREEN if v >= 0 else RED for v in df["net_pnl"]]))
    st.plotly_chart(style_fig(fig, 330, f"Net PnL by policy · {regime} · seed {seed}"), width="stretch")
    st.caption("A single seed is shown here for interactive inspection; the headline "
               "comparison in Strategy Comparison uses three seeds and seven regimes.")

with st.expander("Policy definitions"):
    st.markdown("""
- **fixed** — constant half-spread around the mid.
- **inventory** — shifts both quotes against inventory and reduces the risky side's size.
- **avellaneda** — reservation price and optimal spread from the Avellaneda-Stoikov model.
- **volatility** — scales the half-spread with realized volatility.
- **flow** — widens and skews with order-flow imbalance and trade-flow imbalance.
- **hawkes** — widens when the filtered arrival intensity is above baseline.
- **adaptive** — blends volatility, flow, Hawkes intensity and inventory, and shrinks size
  when inventory or toxicity is high.
""")
