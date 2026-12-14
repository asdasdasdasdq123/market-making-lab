"""Page 2: interactive event-driven exchange simulator."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (AMBER, BLUE, GREEN, MUTED, PANEL, RED, cached_market, cached_mm_config,
                    fig_depth, fig_mid_spread, fmt, hero, setup, style_fig)

setup("Exchange Simulator")
hero("SIMULATION", "Exchange Simulator",
     "Configure a synthetic market, run it event by event and inspect the book, trades and "
     "the inventory of an optional fixed-spread participant.")

with st.sidebar:
    st.markdown("### Market configuration")
    s0 = st.number_input("Initial price", 1_000.0, 200_000.0, 40_000.0, 100.0)
    sigma = st.slider("Volatility (USD/√s)", 0.1, 12.0, 2.0, 0.1)
    half_spread = st.slider("Background half-spread (USD)", 0.1, 15.0, 3.0, 0.1)
    level_size = st.slider("Liquidity per level (BTC)", 0.2, 30.0, 5.0, 0.2)
    rate = st.slider("Market orders / second", 0.05, 8.0, 1.0, 0.05)
    duration = st.slider("Duration (seconds)", 60, 1_800, 600, 60)
    seed = st.number_input("Random seed", 1, 99_999_999, 20240102, 1)
    queue_mode = st.selectbox("Queue assumption", ["fifo", "intermediate", "optimistic"], 0)
    clustered = st.checkbox("Clustered arrivals (Hawkes-like)", False)
    shock = st.checkbox("Add a liquidity/price shock", False)
    shock_time = st.slider("Shock time (s)", 30, max(60, duration - 30), min(300, duration // 2)) if shock else None
    shock_size = st.slider("Shock size (USD)", -500.0, 500.0, -180.0, 10.0) if shock else 0.0
    with st.expander("Participant", expanded=False):
        include_mm = st.checkbox("Run a fixed-spread participant", True)
        mm_size = st.slider("Quote size (BTC)", 0.01, 1.0, 0.10, 0.01)
        mm_half = st.slider("Quote half-spread (USD)", 0.5, 10.0, 1.5, 0.1)
    run = st.button("Run simulation", width="stretch", type="primary")

config = {
    "s0": float(s0), "tick": 0.5, "sigma": float(sigma), "duration": float(duration),
    "dt": 0.5, "half_spread": float(half_spread), "level_size": float(level_size),
    "levels": 6, "market_order_rate": float(rate), "market_order_size": 0.05,
    "flow_bias": 0.0, "cancel_prob": 0.02, "replenish_prob": 0.55, "impact_coef": 0.15,
    "shock_time": float(shock_time) if shock_time is not None else None,
    "shock_size": float(shock_size), "liquidity_mult": 0.45 if shock else 1.0,
    "clustered": bool(clustered), "queue_mode": queue_mode,
    "maker_fee_bps": 0.2, "taker_fee_bps": 0.5, "seed": int(seed),
}

if run or "market_run" not in st.session_state:
    st.session_state["market_run"] = cached_market(config, float(duration))
    st.session_state["market_config"] = config
    if include_mm:
        st.session_state["market_mm"] = cached_mm_config(config, "fixed", int(seed), float(duration))
    else:
        st.session_state.pop("market_mm", None)

data = st.session_state["market_run"]
summary = data["summary"]
mm = st.session_state.get("market_mm")

c = st.columns(6)
c[0].metric("Market orders", f"{summary['market_orders']:,}")
c[1].metric("Trades", f"{summary['trades']:,}")
c[2].metric("Volume", f"{summary['volume']:,.2f} BTC")
c[3].metric("Mean spread", f"{fmt(summary['mean_spread'], 3)} USD")
c[4].metric("Realized vol", f"{fmt(summary['realized_vol_bps'], 2)} bps/step")
c[5].metric("Final mid", f"${summary['final_mid']:,.2f}")

st.plotly_chart(fig_mid_spread(data["ts"], data["mid"], data["spread"]), width="stretch")

left, right = st.columns([1.2, 1])
with left:
    st.plotly_chart(fig_depth(data["book"]), width="stretch")
with right:
    st.markdown("#### Final book")
    bids = pd.DataFrame(data["book"]["bids"], columns=["price", "qty", "orders"])
    asks = pd.DataFrame(data["book"]["asks"], columns=["price", "qty", "orders"])
    st.dataframe(pd.concat([bids.assign(side="bid"), asks.assign(side="ask")],
                           ignore_index=True)[["side", "price", "qty", "orders"]],
                 width="stretch", hide_index=True, height=300)

st.markdown("### Recent trades")
trades = pd.DataFrame(data.get("trades", []))
if trades.empty:
    st.info("No trades in this path.")
else:
    st.dataframe(trades.tail(30).iloc[::-1], width="stretch", hide_index=True, height=260)

if mm:
    st.markdown("### Fixed-spread participant")
    m = mm["metrics"]
    c = st.columns(6)
    c[0].metric("Net PnL", f"${m['net_pnl']:,.2f}")
    c[1].metric("Fills", f"{m['n_fills']:,}")
    c[2].metric("Fill rate", f"{m['fill_rate']:.2f}")
    c[3].metric("Mean inventory", f"{m['mean_abs_inventory']:.2f} BTC")
    c[4].metric("Max drawdown", f"${m['max_drawdown']:,.2f}")
    c[5].metric("Adverse selection", f"${m['adverse_selection']:,.2f}")
    curves = mm["curves"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curves["ts"], y=curves["inventory"], name="inventory",
                             line=dict(color=BLUE, width=1.2)))
    fig.add_trace(go.Scatter(x=curves["ts"], y=curves["equity"], name="equity",
                             yaxis="y2", line=dict(color=GREEN, width=1.2)))
    fig.update_layout(yaxis=dict(title="Inventory (BTC)"),
                      yaxis2=dict(title="Equity (USD)", overlaying="y", side="right",
                                  gridcolor="rgba(0,0,0,0)"))
    st.plotly_chart(style_fig(fig, 360, "Participant inventory and equity"), width="stretch")
    st.caption("The participant quotes a fixed half-spread, is filled only by the matching "
               "engine, and is liquidated at the end at mid minus a 1 bp cost.")

with st.expander("How this simulator works"):
    st.markdown("""
- A latent efficient price follows an arithmetic Brownian motion with the chosen volatility.
- Background limit orders are replenished around the latent price; stale inside quotes are cancelled.
- Market orders arrive as a Poisson process (or a self-exciting filter when clustering is enabled)
  and execute against the book under price-time priority.
- The matching engine supports partial fills, cancellations and FIFO/optimistic/intermediate
  queue placement. It is a research abstraction, not an exchange replica.
- The optional participant quotes a fixed spread; its fills, cash, inventory, fees and terminal
  liquidation are computed fill by fill.
""")
