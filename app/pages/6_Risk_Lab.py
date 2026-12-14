"""Page 7: risk laboratory and adversarial stress scenarios."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (AMBER, BLUE, GREEN, MUTED, RED, cached_mm_overrides, fmt, hero, setup,
                    stress_latest, stress_runs, style_fig)

setup("Risk Laboratory")
hero("RISK & ADVERSARIAL VALIDATION", "Risk Laboratory",
     "Inventory exposure, VaR/CVaR, drawdown and controlled stress scenarios. The point is " \
     "not to find a winning backtest but to see what breaks it.")

latest = stress_latest()
runs = stress_runs()

SCENARIO_OVERRIDES = {
    "base": {},
    "double_vol": {"sigma": 2.0},
    "half_liquidity": {"level_size": 3.5, "replenish_prob": 0.30},
    "higher_fees": {"maker_fee_bps": 0.8},
    "adverse_flow": {"flow_bias": 0.30, "sigma": 1.5},
    "slow_replenishment": {"replenish_prob": 0.15, "cancel_prob": 0.06},
    "shock": {"shock_time": 300.0, "shock_size": -250.0, "liquidity_mult": 0.35, "sigma": 2.0},
}

with st.sidebar:
    st.markdown("### Interactive stress run")
    strategies = ["fixed", "inventory", "avellaneda", "volatility", "flow", "hawkes", "adaptive"]
    strategy = st.selectbox("Strategy", strategies, index=2)
    scenario_names = ["base"] + [k for k in SCENARIO_OVERRIDES if k != "base"]
    scenario = st.selectbox("Scenario", scenario_names, index=0)
    seed = st.number_input("Seed", 1, 99_999_999, 20240102, 1)
    duration = st.slider("Duration (s)", 120, 1_800, 600, 60)
    run = st.button("Run scenario", width="stretch", type="primary")

if run or "risk_run" not in st.session_state:
    overrides = SCENARIO_OVERRIDES.get(scenario, {})
    res = cached_mm_overrides(strategy, "low_vol", int(seed), float(duration), overrides)
    st.session_state["risk_run"] = res
    st.session_state["risk_params"] = {"strategy": strategy, "scenario": scenario,
                                       "seed": int(seed), "duration": float(duration)}

res = st.session_state["risk_run"]
m = res["metrics"]
curves = res["curves"]

st.markdown("### Headline risk")
c = st.columns(6)
c[0].metric("Net PnL", f"${m['net_pnl']:,.2f}")
c[1].metric("VaR 95% (step)", f"${m['var_95']:,.2f}")
c[2].metric("CVaR 95% (step)", f"${m['cvar_95']:,.2f}")
c[3].metric("Max drawdown", f"${m['max_drawdown']:,.2f}")
c[4].metric("Max |inventory|", f"{m['max_abs_inventory']:.2f} BTC")
c[5].metric("Time at limit", f"{m['time_at_limit'] * 100:.1f}%")

left, right = st.columns(2)
with left:
    eq = np.asarray(curves["equity"], dtype=float)
    peak = np.maximum.accumulate(eq)
    dd = eq - peak
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curves["ts"], y=eq, name="equity", line=dict(color=BLUE, width=1.2)))
    fig.add_trace(go.Scatter(x=curves["ts"], y=dd, name="drawdown", fill="tozeroy",
                             line=dict(color=RED, width=0.8), fillcolor="rgba(248,81,73,0.25)"))
    fig.update_layout(yaxis_title="USD")
    st.plotly_chart(style_fig(fig, 340, "Equity and drawdown"), width="stretch")
with right:
    pnl_steps = np.diff(eq)
    fig = go.Figure(go.Histogram(x=pnl_steps, nbinsx=50, marker_color=BLUE, opacity=0.8))
    fig.add_vline(x=-m["var_95"], line_color=AMBER, line_dash="dash",
                  annotation_text="VaR 95%", annotation_position="top left")
    fig.add_vline(x=-m["cvar_95"], line_color=RED, line_dash="dot",
                  annotation_text="CVaR 95%", annotation_position="bottom right")
    fig.update_layout(xaxis_title="Step PnL (USD)", yaxis_title="Steps")
    st.plotly_chart(style_fig(fig, 340, "Step PnL distribution"), width="stretch")

st.markdown("### Inventory and exposure")
fig = go.Figure()
fig.add_trace(go.Scatter(x=curves["ts"], y=curves["inventory"], name="inventory",
                         line=dict(color=GREEN, width=1.1)))
fig.add_trace(go.Scatter(x=curves["ts"], y=curves["bid"], name="bid quote",
                         line=dict(color=GREEN, width=0.6, dash="dot"), yaxis="y2"))
fig.add_trace(go.Scatter(x=curves["ts"], y=curves["ask"], name="ask quote",
                         line=dict(color=RED, width=0.6, dash="dot"), yaxis="y2"))
fig.update_layout(yaxis=dict(title="Inventory (BTC)"),
                  yaxis2=dict(title="Quote price (USD)", overlaying="y", side="right",
                              gridcolor="rgba(0,0,0,0)"))
st.plotly_chart(style_fig(fig, 360, "Inventory and quotes"), width="stretch")

st.markdown("### Stress suite")
scenarios = latest.get("scenarios") or []
if not scenarios:
    st.info("Run `python scripts/run_all.py` to populate the stress suite.")
else:
    best = latest.get("strategy", "")
    st.caption(f"Headline stress suite runs the **{best}** strategy across "
               f"{len(scenarios)} scenarios and {len(latest.get('seeds', []))} seeds.")
    df = pd.DataFrame(scenarios)
    df["mean_net_pnl"] = df["mean_net_pnl"].round(2)
    df["ci"] = df.apply(lambda r: f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]", axis=1)
    st.dataframe(df[["scenario", "mean_net_pnl", "ci", "mean_sharpe", "mean_fills",
                     "mean_adverse_selection", "mean_drawdown"]],
                 width="stretch", hide_index=True)

    names = [s["scenario"].replace("_", " ") for s in scenarios]
    vals = [s["mean_net_pnl"] for s in scenarios]
    lo = [s["mean_net_pnl"] - s["ci_low"] for s in scenarios]
    hi = [s["ci_high"] - s["mean_net_pnl"] for s in scenarios]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[GREEN if v >= 0 else RED for v in vals],
                           error_y=dict(type="data", symmetric=False, array=hi, arrayminus=lo,
                                        color=MUTED)))
    fig.add_hline(y=0, line_color="#e6edf3", line_width=0.8)
    fig.update_layout(xaxis_title="", yaxis_title="Mean net PnL (USD)")
    st.plotly_chart(style_fig(fig, 370, "Stress scenarios with 95% intervals"), width="stretch")

    verdict = latest.get("verdict", "")
    reason = latest.get("reason", "")
    kind = "good" if "robust" in str(verdict).lower() else "bad"
    st.markdown(f"#### Verdict: {verdict}")
    st.markdown(reason)

    if not runs.empty:
        st.markdown("### Per-run detail")
        st.dataframe(runs.tail(60).iloc[::-1], width="stretch", hide_index=True, height=300)

with st.expander("What each scenario changes"):
    st.markdown("""
- **base** — the calibrated low-volatility regime.
- **double_vol** — doubles volatility; inventory risk rises quadratically in the spread formula.
- **half_liquidity** — smaller background size and slower replenishment; fewer, more toxic fills.
- **higher_fees** — raises the maker fee from 0.2 bps to 0.8 bps. A retail VIP0 fee would be
  several times higher and would make short-horizon market making much worse.
- **adverse_flow** — biased, higher-volatility market orders; the classic adverse-selection test.
- **slow_replenishment** — background liquidity rebuilds more slowly after being consumed.
- **shock** — a price drop with a liquidity withdrawal; a one-sided inventory test.

All scenarios are simulated. A scenario passing here is not evidence that the strategy would
survive the same event live.
""")
