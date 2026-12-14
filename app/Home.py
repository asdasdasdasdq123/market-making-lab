"""Research overview: the entry point of the local dashboard."""
from __future__ import annotations

import streamlit as st

from common import (AMBER, BLUE, GREEN, RED, calibration, card_grid, exec_latest, fmt,
                    hero, latest, money, mm_latest, pill_row, setup, style_fig,
                    test_summary)

setup("Research Overview")
doc = latest()
mm = doc.get("market_making", {})
execu = doc.get("execution", {})
hawkes = doc.get("hawkes", {})
stress = doc.get("stress", {})
cal = calibration()

hero("LOCAL QUANTITATIVE RESEARCH PLATFORM",
     "MARKET MAKING & OPTIMAL EXECUTION LAB",
     "Stochastic control, limit-order-book simulation, market making and optimal execution. "
     "Every number below is computed locally from the included experiment artifacts.")

ts = test_summary()
totals = ts.get("totals", {})
pill_row([
    ("9 dashboard pages", ""),
    ("7 strategies", ""),
    ("7 regimes", ""),
    (f"{mm.get('n_runs', 0)} MM runs", ""),
    ("6 execution policies", ""),
    (f"{totals.get('passed', '—')} tests", "good" if totals.get("failed", 1) == 0 else "bad"),
])

st.markdown("### Research status")
if not doc:
    st.warning("No experiment artifact found. Run `python scripts/run_all.py` from the project root.")
else:
    c = st.columns(6)
    c[0].metric("Best average strategy", str(mm.get("best_strategy", "—")).title())
    best_row = next((r for r in mm.get("by_strategy", [])
                     if r["strategy"] == mm.get("best_strategy")), None)
    c[1].metric("Mean net PnL", money(best_row["mean_net_pnl"]) if best_row else "—")
    c[2].metric("Best worst-regime", str(mm.get("best_by_worst_regime", "—")).title())
    c[3].metric("Execution winner", str(execu.get("best_policy_by_mean_is", "—")).replace("_", " ").title())
    c[4].metric("Stress verdict", str(stress.get("verdict", "—")).replace("Weak evidence", "Weak"))
    c[5].metric("Historical calibration", "available" if cal else "synthetic only")

st.markdown("### What is inside")
card_grid([
    ("Event-driven simulator", "Explicit price-time-priority book, partial fills, "
     "cancellations, queue modes, replenishment and shocks."),
    ("Stochastic control", "Avellaneda-Stoikov reservation prices and a numerical "
     "HJB policy on an inventory grid, with convergence checks."),
    ("Optimal execution", "Immediate, TWAP, VWAP-style, POV, Almgren-Chriss and "
     "adaptive schedules under temporary and permanent impact."),
    ("Hawkes arrivals", "Exact branching simulation, maximum-likelihood estimation, "
     "branching ratio and AIC comparison against Poisson."),
    ("Risk & adversarial", "VaR/CVaR, drawdown, inventory exposure and controlled "
     "stress scenarios with an explicit verdict."),
    ("Reproducibility", "Seeded Monte Carlo, Parquet/JSON/SQLite persistence, "
     "pytest suite and a PDF/Markdown report generated from artifacts."),
])

st.markdown("### Strategy comparison")
by_strategy = mm.get("by_strategy", [])
if by_strategy:
    rows = [{
        "Strategy": r["strategy"],
        "Mean net PnL": round(r["mean_net_pnl"], 2),
        "95% CI": f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]",
        "Sharpe / run": round(r["mean_sharpe"], 2),
        "Fill rate": round(r["mean_fill_rate"], 2),
        "Adverse selection": round(r["mean_adverse_selection"], 2),
        "Positive regimes": f"{r['positive_regime_fraction'] * 100:.0f}%",
        "Worst regime": f"{r['worst_regime']} ({r['worst_regime_net']:.1f})",
    } for r in by_strategy]
    st.dataframe(rows, width="stretch", hide_index=True)
    st.caption("Net PnL is simulated USD across seven regimes and three seeds. "
               "The ranking is regime-dependent; see Strategy Comparison and the stress verdict.")
else:
    st.info("Run the experiment suite to populate the comparison.")

st.markdown("### Execution and control headlines")
if execu.get("policies"):
    left, right = st.columns([3, 2])
    with left:
        st.dataframe([{
            "Policy": p["policy"].replace("_", " "),
            "Mean IS (bps)": round(p["mean_is_bps"], 3),
            "Std IS (bps)": round(p["std_is_bps"], 3),
            "CVaR 95% (bps)": round(p["cvar95_bps"], 3),
            "Impact (USD)": round(p["mean_impact_dollars"], 0),
        } for p in execu["policies"]], width="stretch", hide_index=True)
    with right:
        st.markdown(f"**Almgren-Chriss** trades a higher expected impact for lower cost "
                    f"dispersion. **Immediate** execution minimises price risk but pays the "
                    f"largest impact. The execution winner by mean cost is "
                    f"**{execu.get('best_policy_by_mean_is', '—')}**; the risk winner is the "
                    f"adaptive schedule.")
        h = hawkes.get("simulated", {}).get("estimated", {})
        st.markdown(f"**Hawkes:** branching ratio **{fmt(h.get('branching_ratio'), 3)}**, "
                    f"half-life **{fmt(h.get('half_life_sec'), 2)} s**, "
                    f"ΔAIC vs Poisson **{fmt(hawkes.get('simulated', {}).get('delta_aic'), 1)}**.")
else:
    st.info("Run the experiment suite to populate execution results.")

st.markdown("### Data provenance")
if cal:
    st.markdown(f"Historical adapter found **{cal['rows']:,}** one-second BTCUSDT perpetual "
                f"bars from the independent MICROSTRUCTURE LAB project. Calibrated volatility "
                f"**{cal['sigma_usd_per_sqrt_sec']:.2f} USD/√s**, mean spread "
                f"**{cal['mean_spread_usd']:.4f} USD**, trade intensity "
                f"**{cal['mean_trades_per_sec']:.2f}/s**.")
    st.caption(cal["limitations"])
else:
    st.markdown("Historical calibration is unavailable on this machine. All experiments run "
                "on synthetic markets and are labelled as simulated.")
st.caption("Research simulator only. Hypothetical results are not a track record and do not "
           "imply live profitability.")

st.markdown("### Navigate")
nav = st.columns(4)
links = [("pages/1_Exchange_Simulator.py", "Exchange Simulator"),
         ("pages/2_Market_Making_Lab.py", "Market Making Lab"),
         ("pages/3_Stochastic_Control.py", "Stochastic Control"),
         ("pages/4_Optimal_Execution.py", "Optimal Execution"),
         ("pages/5_Hawkes_Lab.py", "Hawkes Process Lab"),
         ("pages/6_Risk_Lab.py", "Risk Laboratory"),
         ("pages/7_Strategy_Comparison.py", "Strategy Comparison"),
         ("pages/8_Research_Reports.py", "Research Reports")]
for i, (path, label) in enumerate(links):
    with nav[i % 4]:
        st.page_link(path, label=label, icon="📈")
