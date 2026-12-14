"""Shared dashboard helpers: theme, cached computations, formatting and charts."""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mmlab.config import (MarketConfig, StrategyConfig, regime_config, REGIMES,
                          STRATEGY_NAMES, RESULTS, EXP_DIR)
from mmlab.data.historical import calibration_summary, historical_execution_config
from mmlab.execution.almgren_chriss import ExecutionConfig, compare_policies, sensitivity
from mmlab.hawkes.process import compare_models, intensity_series, simulate_hawkes
from mmlab.simulator.engine import run_market_making
from mmlab.simulator.market import SimulatedMarket, market_summary
from mmlab.stochastic_control.avellaneda_stoikov import optimal_quotes, optimal_total_spread
from mmlab.stochastic_control.hjb import convergence_check, solve_hjb
from mmlab.utils import fmt, load_json, pct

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

LATEST = EXP_DIR / "latest.json"
MM_LATEST = EXP_DIR / "mm_latest.json"
EXEC_LATEST = EXP_DIR / "execution_latest.json"
HAWKES_LATEST = EXP_DIR / "hawkes_latest.json"
CONTROL_LATEST = EXP_DIR / "control_latest.json"
STRESS_LATEST = EXP_DIR / "stress_latest.json"
MM_RUNS = RESULTS / "tables" / "mm_runs.parquet"
STRESS_RUNS = RESULTS / "tables" / "stress_runs.parquet"
TEST_SUMMARY = ROOT / "results" / "tests" / "test_summary.json"


def setup(title: str) -> None:
    st.set_page_config(page_title=f"{title} · MARKET MAKING LAB", page_icon="◈",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown(f"""
<style>
:root {{ --bg:{BG}; --panel:{PANEL}; --fg:{FG}; --muted:{MUTED}; --accent:{BLUE}; }}
html, body, [class*="css"] {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; }}
.stApp {{ background: radial-gradient(1100px 560px at 12% -10%, #17283b 0%, {BG} 46%, {BG} 100%); color:{FG}; }}
[data-testid="stHeader"] {{ background: {BG}ee; border-bottom: 1px solid transparent; backdrop-filter: blur(6px); }}
[data-testid="stAppDeployButton"], #MainMenu, footer,
[data-testid="stSkillsNudgeAnchor"], [data-testid="stSkillsNudge"] {{ display:none !important; }}
[data-testid="stToolbar"] {{ background: transparent; }}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] {{
    visibility: visible !important; opacity: 1 !important; }}
[data-testid="stExpandSidebarButton"] button, [data-testid="stSidebarCollapseButton"] button {{ color:{FG} !important; }}
[data-testid="stSidebar"], [data-testid="stSidebarContent"], [data-testid="stSidebarUserContent"] {{
    background: linear-gradient(180deg, #0d1520 0%, #0a1017 100%) !important;
    border-right: 1px solid {GRID}; }}
[data-testid="stSidebarHeader"] {{ position: sticky; top: 0; z-index: 10; background:#0d1520 !important; padding-bottom:4px; }}
[data-testid="stSidebar"] * {{ color:{FG}; }}
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="input"] > div,
[data-testid="stSidebar"] [data-baseweb="base-input"] {{
    background-color:#0f1924 !important; border-color:{GRID} !important; color:{FG} !important; }}
[data-testid="stSidebar"] input, [data-testid="stSidebar"] textarea {{
    background-color:#0f1924 !important; color:{FG} !important;
    border:1px solid {GRID} !important; border-radius:8px !important; }}
[data-testid="stSidebar"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-baseweb="base-input"],
[data-testid="stSidebar"] [data-baseweb="select"] > div {{
    background-color:#0f1924 !important; border-color:{GRID} !important; }}
[data-testid="stSidebar"] [data-testid="stNumberInput"] button {{
    background-color:#0f1924 !important; color:{FG} !important; border-color:{GRID} !important; }}
[data-testid="stSidebar"] [data-testid="stNumberInput"] button:hover {{
    background-color:#16202c !important; }}
[data-testid="stSidebar"] [data-testid="stSelectbox"] div,
[data-testid="stSidebar"] [data-testid="stSelectbox"] input {{
    background-color:#0f1924 !important; border-color:{GRID} !important; color:{FG} !important; }}
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg {{
    fill:{MUTED} !important; color:{MUTED} !important; }}
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] {{
    background-color:#0f1924 !important; border-color:{GRID} !important; }}
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] div {{
    background-color:#0f1924 !important; color:{FG} !important; }}
.stApp [data-testid="stBaseButton-secondary"],
.stApp [data-testid="stDownloadButton"] button {{
    background-color:{PANEL} !important; color:{FG} !important;
    border:1px solid {GRID} !important; }}
.stApp [data-testid="stBaseButton-secondary"]:hover,
.stApp [data-testid="stDownloadButton"] button:hover {{
    border-color:{BLUE} !important; color:{FG} !important; }}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{ border-right: 0 !important; }}
[data-testid="stSidebar"] [data-stale="true"] {{ opacity: 1 !important; }}
[data-testid="stSidebar"] [data-stale="true"] > * {{ opacity: 1 !important; }}
.block-container {{ padding-top: 4.2rem; padding-bottom: 2.5rem; max-width: 1500px; }}
h1, h2, h3 {{ color:{FG}; letter-spacing:-.02em; }}
.mlab-hero {{ background: linear-gradient(120deg, #10233a 0%, #0d1826 60%, #0b121b 100%);
    border: 1px solid {GRID}; border-radius: 16px; padding: 26px 28px; margin-bottom: 14px; }}
.mlab-kicker {{ color:{BLUE}; font-size:.72rem; letter-spacing:.18em; text-transform:uppercase; font-weight:700; }}
.mlab-title {{ color:{FG}; font-size:2.1rem; font-weight:800; line-height:1.1; margin:4px 0 6px; }}
.mlab-sub {{ color:{MUTED}; font-size:.95rem; }}
.mlab-card {{ background:{PANEL}; border:1px solid {GRID}; border-radius:12px; padding:14px 16px; height:100%; }}
.mlab-card h4 {{ margin:0 0 4px; font-size:.95rem; color:{FG}; }}
.mlab-card p {{ margin:0; color:{MUTED}; font-size:.82rem; line-height:1.35; }}
.mlab-card-grid {{ display:grid; grid-template-columns:repeat(3, 1fr);
    gap:14px; margin:2px 0 6px; }}
.mlab-card-grid .mlab-card {{ height:100%; }}
.mlab-pill-row {{ display:flex; flex-wrap:wrap; gap:8px; margin:2px 0 8px; }}
.mlab-pill {{ display:inline-block; padding:3px 9px; border-radius:999px; font-size:.72rem;
    border:1px solid {GRID}; color:{MUTED}; background:#0f1924; }}
.mlab-pill.good {{ color:{GREEN}; border-color:#1f6f3a; }}
.mlab-pill.bad {{ color:{RED}; border-color:#7a2a2a; }}
[data-testid="stMetric"] {{ background:{PANEL}; border:1px solid {GRID}; border-radius:12px; padding:12px 14px; }}
[data-testid="stMetricLabel"] {{ color:{MUTED}; }}
[data-testid="stMetricValue"] {{ color:{FG}; font-weight:750;
    font-size:clamp(1.15rem, 1.55vw, 1.5rem) !important; line-height:1.15; overflow-wrap:anywhere; }}
[data-testid="stMetricLabel"] p {{ white-space:normal !important; line-height:1.25 !important; }}
[data-testid="stDataFrame"] {{ border:1px solid {GRID}; border-radius:10px; }}
.stImage img {{ width:100% !important; height:auto !important; border-radius:10px; }}
.stImage figcaption {{ color:{MUTED} !important; font-size:.78rem !important; }}
@media (max-width: 1250px) {{
  [data-testid="stSidebar"] {{ width:250px !important; min-width:250px !important; }}
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{ flex-wrap:wrap !important; gap:10px !important; }}
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {{
    flex:1 1 150px !important; width:auto !important; min-width:150px !important; }}
}}
@media (max-width: 1100px) {{
  .mlab-card-grid {{ grid-template-columns:repeat(2, 1fr); }}
}}
@media (max-width: 1000px) {{
  [data-testid="stSidebar"] {{ width:220px !important; min-width:220px !important; }}
}}
@media (max-width: 900px) {{
  .block-container {{ padding-top:4.0rem !important; padding-left:1rem !important; padding-right:1rem !important; }}
  .mlab-title {{ font-size:1.65rem; }}
  .mlab-hero {{ padding:18px; }}
  .mlab-card-grid {{ grid-template-columns:1fr; }}
}}
</style>""", unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("### ◈ MARKET MAKING")
        st.caption("Stochastic control · LOB simulation · execution")
        st.markdown("---")


def hero(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(f'<div class="mlab-hero"><div class="mlab-kicker">{kicker}</div>'
                f'<div class="mlab-title">{title}</div>'
                f'<div class="mlab-sub">{subtitle}</div></div>', unsafe_allow_html=True)


def card(title: str, text: str) -> None:
    st.markdown(f'<div class="mlab-card"><h4>{title}</h4><p>{text}</p></div>',
                unsafe_allow_html=True)


def pill(text: str, kind: str = "") -> None:
    st.markdown(f'<span class="mlab-pill {kind}">{html.escape(text)}</span>', unsafe_allow_html=True)


def pill_row(items: list[tuple[str, str]]) -> None:
    body = "".join(f'<span class="mlab-pill {kind}">{html.escape(text)}</span>'
                   for text, kind in items)
    st.markdown(f'<div class="mlab-pill-row">{body}</div>', unsafe_allow_html=True)


def card_grid(cards: list[tuple[str, str]]) -> None:
    body = "".join(f'<div class="mlab-card"><h4>{html.escape(title)}</h4>'
                   f'<p>{html.escape(text)}</p></div>' for title, text in cards)
    st.markdown(f'<div class="mlab-card-grid">{body}</div>', unsafe_allow_html=True)


def money(v: Any, digits: int = 2) -> str:
    if v is None:
        return "—"
    return f"${float(v):,.{digits}f}"


def style_fig(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=PANEL,
                      font=dict(color=FG, size=11), height=height,
                      margin=dict(l=10, r=10, t=40 if title else 18, b=10),
                      legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
                      title=title)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, color=MUTED)
    return fig


@st.cache_data(show_spinner=False)
def latest() -> dict:
    return load_json(LATEST, {}) or {}


@st.cache_data(show_spinner=False)
def mm_latest() -> dict:
    return load_json(MM_LATEST, {}) or {}


@st.cache_data(show_spinner=False)
def exec_latest() -> dict:
    return load_json(EXEC_LATEST, {}) or {}


@st.cache_data(show_spinner=False)
def hawkes_latest() -> dict:
    return load_json(HAWKES_LATEST, {}) or {}


@st.cache_data(show_spinner=False)
def control_latest() -> dict:
    return load_json(CONTROL_LATEST, {}) or {}


@st.cache_data(show_spinner=False)
def stress_latest() -> dict:
    return load_json(STRESS_LATEST, {}) or {}


@st.cache_data(show_spinner=False)
def test_summary() -> dict:
    return load_json(TEST_SUMMARY, {}) or {}


@st.cache_data(show_spinner=False)
def mm_runs() -> pd.DataFrame:
    return pd.read_parquet(MM_RUNS) if MM_RUNS.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def stress_runs() -> pd.DataFrame:
    return pd.read_parquet(STRESS_RUNS) if STRESS_RUNS.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def calibration() -> dict | None:
    return calibration_summary()


@st.cache_data(show_spinner=False)
def cached_mm(strategy: str, regime: str, seed: int, duration: float) -> dict:
    return run_market_making(strategy, regime, seed=seed, duration=duration, keep_curves=True)


@st.cache_data(show_spinner=False)
def cached_mm_config(config: dict, strategy: str, seed: int, duration: float) -> dict:
    return run_market_making(strategy, "low_vol", seed=seed, duration=duration,
                             market_overrides=config, keep_curves=True)


@st.cache_data(show_spinner=False)
def cached_mm_overrides(strategy: str, regime: str, seed: int, duration: float,
                        overrides: dict) -> dict:
    return run_market_making(strategy, regime, seed=seed, duration=duration,
                             market_overrides=overrides, keep_curves=True)


@st.cache_data(show_spinner=False)
def cached_mm_params(strategy: str, regime: str, seed: int, duration: float,
                     params: dict) -> dict:
    return run_market_making(strategy, regime, seed=seed, duration=duration,
                             strategy_overrides=params, keep_curves=True)


@st.cache_data(show_spinner=False)
def cached_market(config: dict, duration: float) -> dict:
    cfg = MarketConfig(**config)
    m = SimulatedMarket(cfg)
    m.run(duration)
    trades = [{"ts": f.ts, "price": f.price, "qty": f.qty, "side": f.aggressor}
              for f in m.book.trades[-80:]]
    return {"summary": market_summary(m), "mid": m.mid_hist, "ts": m.ts_hist,
            "spread": m.spread_hist, "book": m.book.snapshot(8),
            "volume": m.volume, "market_orders": m.market_orders, "trades": trades}


@st.cache_data(show_spinner=False)
def cached_execution(config: dict, policies: tuple[str, ...], n_paths: int) -> list[dict]:
    return compare_policies(ExecutionConfig(**config), list(policies), n_paths=n_paths)


@st.cache_data(show_spinner=False)
def cached_sensitivity(config: dict, parameter: str, values: tuple[float, ...]) -> list[dict]:
    return sensitivity(ExecutionConfig(**config), "almgren_chriss", parameter, list(values), 80)


@st.cache_data(show_spinner=False)
def cached_hawkes(mu: float, alpha: float, beta: float, T: float, seed: int) -> dict:
    events = simulate_hawkes(mu, alpha, beta, T, seed=seed)
    comp = compare_models(events, T)
    grid, intensity = intensity_series(events, comp["hawkes"]["mu"],
                                       comp["hawkes"]["alpha"], comp["hawkes"]["beta"], T, 700)
    return {"events": events.tolist(), "comparison": comp,
            "intensity": {"grid": grid.tolist(), "values": intensity.tolist()},
            "n_events": int(len(events))}


@st.cache_data(show_spinner=False)
def cached_hjb(gamma: float, sigma: float, T: float, Q: int, kappa: float) -> dict:
    h = solve_hjb(gamma=gamma, sigma=sigma, T=T, Q=Q, kappa=kappa, n_t=120, n_delta=25)
    comp = []
    for qi, q in enumerate(h.q_grid):
        comp.append({
            "inventory": float(q),
            "hjb_total_spread": float(h.bid_distance[0, qi] + h.ask_distance[0, qi]),
            "avellaneda_total_spread": float(optimal_total_spread(gamma, sigma, T, kappa)),
            "hjb_bid": float(h.bid_distance[0, qi]),
            "hjb_ask": float(h.ask_distance[0, qi]),
            "hjb_quote_skew": float((h.ask_distance[0, qi] - h.bid_distance[0, qi]) / 2),
        })
    return {"comparison": comp, "value": h.value.tolist(), "q_grid": h.q_grid.tolist(),
            "convergence": convergence_check(gamma=gamma, sigma=sigma, T=T, Q=min(Q, 6)),
            "converged": h.converged}


def fig_mid_spread(ts: list[float], mid: list[float], spread: list[float]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=mid, name="mid", line=dict(color=FG, width=1.2)))
    fig.add_trace(go.Scatter(x=ts, y=spread, name="spread", yaxis="y2",
                             line=dict(color=AMBER, width=0.8)))
    fig.update_layout(yaxis=dict(title="Mid (USD)"),
                      yaxis2=dict(title="Spread (USD)", overlaying="y", side="right",
                                  gridcolor="rgba(0,0,0,0)"))
    return style_fig(fig, 380, "Mid-price and quoted spread")


def fig_depth(book: dict) -> go.Figure:
    fig = go.Figure()
    bids = book.get("bids") or []
    asks = book.get("asks") or []
    if bids:
        fig.add_trace(go.Bar(x=[p for p, q, n in bids], y=[q for p, q, n in bids],
                             name="bids", marker_color=GREEN, opacity=0.8))
    if asks:
        fig.add_trace(go.Bar(x=[p for p, q, n in asks], y=[q for p, q, n in asks],
                             name="asks", marker_color=RED, opacity=0.8))
    return style_fig(fig, 330, "Top-of-book depth")
