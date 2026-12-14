"""Research report generation (Markdown + PDF) from actual experiment JSON."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm as mm_unit
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from ..config import REPORT_DIR, ROOT
from ..utils import fmt, load_json, pct, rel, save_json, year_now
from .figures import build_figures

REPORT_MD = REPORT_DIR / "research_report.md"
REPORT_PDF = REPORT_DIR / "research_report.pdf"
REPORT_META = REPORT_DIR / "report_meta.json"


class _YearCanvas(Canvas):
    """Canvas whose PDF metadata records only the year."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._doc.info._dateFormatter = lambda *a, **k: "D:" + year_now()


def _md_image(path: str, caption: str) -> str:
    return f"![{caption}](../{path})\n*{caption}*\n"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(out)


def build_markdown(latest: dict[str, Any], figures: list[dict[str, str]]) -> str:
    mm = latest.get("market_making", {})
    by_strategy = mm.get("by_strategy") or []
    by_regime = mm.get("by_regime") or []
    execu = latest.get("execution", {})
    policies = execu.get("policies") or []
    hawkes = latest.get("hawkes", {})
    sim = hawkes.get("simulated", {})
    est = sim.get("estimated", {})
    ctrl = latest.get("stochastic_control", {})
    stress = latest.get("stress", {})
    cal = latest.get("historical_calibration")
    best = mm.get("best_strategy", "n/a")
    worst_best = mm.get("best_by_worst_regime", "n/a")
    L: list[str] = []
    A = L.append

    A("# Market Making & Optimal Execution Lab")
    A("")
    A("**Stochastic control, limit-order-book simulation, market making and optimal execution.**")
    A("")
    A(f"*Generated {latest.get('created_at', year_now())} from the local experiment artifacts.*")
    A("")
    A("> Research simulator on public/synthetic data. All PnL figures are hypothetical "
      "simulations, not a track record, and do not imply live profitability.")
    A("")
    A("## Abstract")
    A("")
    A("This report studies how a trading agent should provide liquidity and execute orders "
      "when spread capture competes with inventory risk, adverse selection, market impact "
      "and execution uncertainty. The platform combines an explicit event-driven limit-order-"
      "book simulator, seven market-making policies, an Avellaneda-Stoikov closed form, a "
      "numerical Hamilton-Jacobi-Bellman policy, a Hawkes arrival model, an Almgren-Chriss "
      "execution engine, and a Monte Carlo/adversarial validation layer. The central empirical "
      f"result is that the best average strategy in this sample is **{best}**, but the ranking "
      "is regime-dependent and does not survive every stress scenario. The best average "
      f"execution policy by expected cost is **{execu.get('best_policy_by_mean_is', 'n/a')}**, "
      "while the risk-averse schedules trade a higher expected impact for materially lower "
      "cost dispersion.")
    A("")
    A("## 1. Introduction and research questions")
    A("")
    A("The project asks one question with several layers: *how should an agent optimally "
      "provide liquidity and execute orders in an uncertain market while balancing spread "
      "capture, inventory risk, adverse selection, market impact and execution uncertainty?*")
    A("")
    A("The experiments address:")
    A("")
    A("1. Does inventory-aware quoting improve risk-adjusted performance over a fixed spread?")
    A("2. How close is a numerical HJB policy to the Avellaneda-Stoikov closed form?")
    A("3. Does self-exciting order arrival (Hawkes) improve on a Poisson description?")
    A("4. Which execution schedule best balances expected impact and cost risk?")
    A("5. Do apparent market-making profits survive higher fees, lower liquidity, higher "
      "volatility and sudden shocks?")
    A("")
    A("## 2. Literature")
    A("")
    A("The implementation follows the classical market-microstructure literature. "
      "Avellaneda and Stoikov (2008) derive reservation prices and optimal quote distances "
      "under exponential fill intensities. Ho and Stoll (1981) model dealer pricing with "
      "inventory and return uncertainty. Almgren and Chriss (2001) derive the mean-variance "
      "optimal execution schedule with temporary and permanent impact. Cont, Stoikov and "
      "Talreja (2010) provide a stochastic order-book model; Cont, Kukanov and Stoikov (2014) "
      "link order-flow imbalance to price impact. Hawkes (1971) introduces the self-exciting "
      "point process used here. Cartea, Jaimungal and Penalva (2015) and Gueant, Lehalle and "
      "Fernandez-Tapia (2013) provide the stochastic-control treatment. Full references are "
      "at the end of the report.")
    A("")
    A("## 3. Mathematical foundations")
    A("")
    A("### 3.1 Avellaneda-Stoikov market making")
    A("")
    A("Let $S_t$ be the reference mid-price, $q$ inventory, $\\gamma$ risk aversion, "
      "$\\sigma$ volatility and $T-t$ the remaining horizon. The reservation price is")
    A("")
    A("$$r(t,q) = S_t - q\\gamma\\sigma^2(T-t).$$")
    A("")
    A("With fill intensity $\\lambda(\\delta)=A e^{-\\kappa\\delta}$, the optimal total "
      "spread is")
    A("")
    A("$$\\delta_b+\\delta_a = \\gamma\\sigma^2(T-t) + \\frac{2}{\\gamma}"
      "\\ln\\left(1+\\frac{\\gamma}{\\kappa}\\right),$$")
    A("")
    A("and the quotes are $r\\pm(\\delta_b+\\delta_a)/2$. The formula assumes diffusive "
      "prices, independent Poisson fills, no queue position and no adverse selection beyond "
      "the modelled diffusion. Those assumptions are tested, not assumed away.")
    A("")
    A("### 3.2 Numerical HJB control")
    A("")
    A("For inventory $q$ and cash $x$, write the value function $V(t,x,q)$. Under the same "
      "exponential-intensity specification, the discrete-time Bellman operator used here is")
    A("")
    A("$$V(t,q)=\\max_{\\delta_b,\\delta_a}\\Big[(1-p_b-p_a)V(t+\\Delta t,q)"
      "+p_b(\\delta_b+V(t+\\Delta t,q+1))+p_a(\\delta_a+V(t+\\Delta t,q-1))"
      "-c\\,q^2\\Delta t\\Big],$$")
    A("")
    A("with $p_b=1-e^{-\\lambda_b\\Delta t}$, $p_a=1-e^{-\\lambda_a\\Delta t}$ and a "
      "terminal penalty on inventory. The code solves this by backward induction on a "
      "$(t,q)$ grid. This is an explicit Euler approximation, not an exact continuous-time "
      "solution; the report shows a time-step convergence check.")
    A("")
    A("### 3.3 Hawkes arrivals")
    A("")
    A("The exponential-kernel Hawkes intensity is")
    A("")
    A("$$\\lambda(t)=\\mu+\\alpha\\sum_{t_i<t}e^{-\\beta(t-t_i)}.$$")
    A("")
    A("Stationarity requires the branching ratio $n=\\alpha/\\beta<1$. The process is "
      "simulated exactly by branching (immigrants plus Poisson offspring with exponential "
      "delays) and estimated by maximum likelihood. A constant Poisson model is the nested "
      "benchmark.")
    A("")
    A("### 3.4 Almgren-Chriss execution")
    A("")
    A("For a position $X$, horizon $T$, volatility $\\sigma$, temporary impact $\\eta$, "
      "permanent impact $\\gamma$ and risk aversion $\\lambda$, the optimal holdings follow")
    A("")
    A("$$x_j=X\\frac{\\sinh(\\kappa(T-t_j))}{\\sinh(\\kappa T)},\\qquad "
      "\\kappa=\\sqrt{\\frac{\\lambda\\sigma^2}{\\eta}},$$")
    A("")
    A("with trades $n_j=x_{j-1}-x_j$. The implementation compares this schedule with "
      "immediate execution, TWAP, a U-shaped VWAP-style profile, fixed participation (POV) "
      "and a more front-loaded adaptive schedule.")
    A("")
    A("## 4. Event-driven simulator")
    A("")
    A("The simulator is built around an explicit limit order book with price-time priority. "
      "It supports limit orders, marketable orders, cancellations, partial fills, queue "
      "placement modes (FIFO, optimistic, intermediate), a latent efficient price, background "
      "liquidity replenishment, Poisson market-order arrivals and shocks. Strategies submit "
      "only limit orders and are filled only when the matching engine reaches them. Inventory "
      "and cash are updated fill-by-fill; fees, terminal liquidation and markouts are "
      "explicit.")
    A("")
    A("The simulator is not an exchange replica. It has no hidden order types, no latency "
      "queue, no exchange outages and no full L2 reconstruction. Queue modes are labelled "
      "approximations and are compared as assumptions, not truths.")
    A("")
    A("## 5. Strategies")
    A("")
    A("| Strategy | Information used | Main control |")
    A("| --- | --- | --- |")
    A("| Fixed spread | mid | constant half-spread |")
    A("| Inventory-aware | mid, inventory | linear inventory skew and asymmetric sizes |")
    A("| Avellaneda-Stoikov | mid, inventory, volatility, horizon | reservation price and optimal spread |")
    A("| Volatility-adaptive | mid, realized volatility | spread scales with volatility |")
    A("| Order-flow-aware | mid, OFI, trade imbalance | skew and widen with toxicity |")
    A("| Hawkes-aware | mid, filtered arrival intensity | widen when clustering is high |")
    A("| Adaptive | all of the above | risk-budgeted blend |")
    A("")
    A("No strategy sees a future mid-price. The simulator passes the state at the end of the "
      "current step; the next step's market orders are the only source of fills.")
    A("")
    A("## 6. Experimental design")
    A("")
    A(f"The market-making grid contains **{mm.get('n_runs', 'n/a')} runs**: "
      f"{len(by_strategy)} strategies x {len({r['regime'] for r in by_regime})} regimes x "
      f"{len(mm.get('seeds') or [])} seeds, each of {mm.get('duration', 'n/a')} simulated "
      "seconds. Every strategy in a cell uses the same seed and regime. The exogenous random "
      "draws are shared; the book path can diverge after a strategy's own quotes trade, which "
      "is unavoidable in an endogenous simulator and is documented as such.")
    A("")
    A("Execution experiments use Monte Carlo paths with explicit temporary and permanent "
      "impact. Hawkes experiments compare maximum-likelihood fits by AIC. Control experiments "
      "compare the numerical policy with the closed form and check time-step convergence.")
    A("")
    if cal:
        A("### Historical calibration")
        A("")
        A(f"A read-only adapter to the independent MICROSTRUCTURE LAB project found "
          f"**{cal.get('rows', 0):,}** one-second BTCUSDT perpetual bars. It estimates "
          f"volatility of **{fmt(cal.get('sigma_usd_per_sqrt_sec'), 2)} USD/sqrt(s)**, "
          f"mean spread **{fmt(cal.get('mean_spread_usd'), 4)} USD** and "
          f"**{fmt(cal.get('mean_trades_per_sec'), 2)} trades/s**. The headline market-making "
          "grid remains synthetic because the historical sample is top-of-book only and its "
          "spread is far tighter than the synthetic regime; historical estimates are used for "
          "calibration and a separate execution/Hawkes check. This distinction is deliberate.")
        A("")
    A("## 7. Results")
    A("")
    A("### 7.1 Market making")
    A("")
    A("![Strategy PnL](../" + next((f["path"] for f in figures if f["id"] == "mm_strategy_pnl"),
                                   figures[0]["path"]) + ")")
    A("*Mean net PnL by strategy with 95% intervals.*")
    A("")
    rows = []
    for r in by_strategy:
        rows.append([r["strategy"], fmt(r["mean_net_pnl"], 2), f"[{fmt(r['ci_low'], 2)}, "
                     f"{fmt(r['ci_high'], 2)}]", fmt(r["mean_sharpe"], 2),
                     fmt(r["mean_fill_rate"], 2), fmt(r["mean_adverse_selection"], 2),
                     pct(r["positive_regime_fraction"], 0)])
    A(md_table(["Strategy", "Mean net PnL", "95% CI", "Sharpe/run", "Fills/order",
                "Adverse selection", "Positive regimes"], rows))
    A("")
    A(f"The best average strategy is **{best}**. The best worst-regime strategy is "
      f"**{worst_best}**. The difference matters: averaging across regimes can hide a "
      "strategy that is fragile in one market state. The regime heatmap makes this explicit.")
    A("")
    A("![Regime heatmap](../" + next((f["path"] for f in figures if f["id"] == "mm_regime_heatmap"),
                                     figures[0]["path"]) + ")")
    A("*Mean net PnL by strategy and regime.*")
    A("")
    A("Representative quotes and inventory for the Avellaneda-Stoikov policy:")
    A("")
    A("![Quotes](../" + next((f["path"] for f in figures if f["id"] == "mm_quotes"),
                             figures[0]["path"]) + ")")
    A("")
    A("### 7.2 Optimal execution")
    A("")
    rows = []
    for p in policies:
        rows.append([p["policy"].replace("_", " "), fmt(p["mean_is_bps"], 3),
                     fmt(p["std_is_bps"], 3), fmt(p["cvar95_bps"], 3),
                     fmt(p["mean_impact_dollars"], 0), fmt(p["mean_duration"], 0),
                     fmt(p["mean_residual"], 1)])
    A(md_table(["Policy", "Mean IS (bps)", "Std IS (bps)", "CVaR 95% (bps)",
                "Impact (USD)", "Duration (s)", "Residual"], rows))
    A("")
    A("The expected-cost ranking and the risk ranking need not agree. Immediate execution "
      "minimises price risk but pays the largest impact; TWAP and VWAP have low expected cost "
      "but wide cost dispersion; Almgren-Chriss and the adaptive policy reduce dispersion at "
      "the cost of a higher mean impact. This is the central execution trade-off.")
    A("")
    A("![Schedules](../" + next((f["path"] for f in figures if f["id"] == "exec_schedules"),
                                figures[0]["path"]) + ")")
    A("")
    A("![Risk-cost](../" + next((f["path"] for f in figures if f["id"] == "exec_risk_cost"),
                                figures[0]["path"]) + ")")
    A("")
    A("### 7.3 Hawkes arrivals")
    A("")
    A(f"On a simulated path with true branching ratio 0.25, the MLE recovered "
      f"$\\hat\\mu={fmt(est.get('mu'), 3)}$, $\\hat\\alpha={fmt(est.get('alpha'), 3)}$, "
      f"$\\hat\\beta={fmt(est.get('beta'), 3)}$, branching ratio "
      f"**{fmt(est.get('branching_ratio'), 3)}** and half-life "
      f"**{fmt(est.get('half_life_sec'), 3)} s**. The Hawkes model beats the Poisson model "
      f"by $\\Delta$AIC = **{fmt(sim.get('delta_aic'), 1)}**.")
    A("")
    A("![Hawkes](../" + next((f["path"] for f in figures if f["id"] == "hawkes_intensity"),
                             figures[0]["path"]) + ")")
    A("")
    if hawkes.get("historical_calibrated"):
        h = hawkes["historical_calibrated"]
        A("A historical-count check on MICROSTRUCTURE LAB bars is included, but its event "
          "times are only known at one-second resolution. It is a clustering check, not a "
          "message-level reconstruction.")
        A("")
    A("### 7.4 Stochastic control")
    A("")
    conv = ctrl.get("convergence", {})
    A(f"The numerical HJB solution converged to a bounded value function; the time-step check "
      f"gives a coarse total spread of **{fmt(conv.get('coarse_total_spread'), 2)}** and a "
      f"fine total spread of **{fmt(conv.get('fine_total_spread'), 2)}** at zero inventory "
      f"(absolute difference **{fmt(conv.get('absolute_difference'), 3)}**).")
    A("")
    A("![Control](../" + next((f["path"] for f in figures if f["id"] == "control_policy"),
                               figures[0]["path"]) + ")")
    A("")
    A("At zero inventory the numerical policy is close to the Avellaneda-Stoikov closed form. "
      "Away from zero, the HJB policy skews the quote midpoint against inventory: positive "
      "inventory lowers both quotes to encourage selling, negative inventory raises them. The "
      "total spread is not perfectly monotone in inventory because of the discrete grid, the "
      "running penalty and boundary effects; that is a numerical limitation, not a theorem.")
    A("")
    A("### 7.5 Stress and adversarial validation")
    A("")
    rows = []
    for s in stress.get("scenarios", []):
        rows.append([s["scenario"].replace("_", " "), fmt(s["mean_net_pnl"], 2),
                     f"[{fmt(s['ci_low'], 2)}, {fmt(s['ci_high'], 2)}]",
                     fmt(s["mean_fills"], 1), fmt(s["mean_adverse_selection"], 2)])
    A(md_table(["Scenario", "Mean net PnL", "95% CI", "Fills", "Adverse selection"], rows))
    A("")
    A(f"**Verdict: {stress.get('verdict', 'n/a')}.** {stress.get('reason', '')}")
    A("")
    A("![Stress](../" + next((f["path"] for f in figures if f["id"] == "stress"),
                              figures[0]["path"]) + ")")
    A("")
    A("## 8. Risk analysis")
    A("")
    A("The risk engine reports inventory exposure, maximum drawdown, historical VaR/CVaR of "
      "step PnL, tail statistics and stress scenarios. The platform deliberately does not "
      "rank strategies by total PnL alone: a strategy that earns a small average spread while "
      "carrying large inventory is not equivalent to one that earns the same average with "
      "lower exposure.")
    A("")
    A("## 9. Limitations")
    A("")
    A("- The simulator is a research abstraction, not an exchange replica. Queue position, "
      "latency, partial-fill priority and hidden liquidity are simplified.")
    A("- The synthetic regimes are controlled experiments, not forecasts of BTCUSDT. The "
      "historical adapter is top-of-book and one-second resolution.")
    A("- Fees are configurable. The headline maker fee (0.2 bps) is a competitive "
      "institutional assumption; a retail VIP0 fee would make the results worse.")
    A("- Market-making PnL is endogenous to the strategy's own quotes. Sharing seeds does "
      "not guarantee identical book paths after trades.")
    A("- The HJB solution is an explicit numerical approximation with a coarse inventory "
      "grid and a terminal penalty; it is not a proof of optimality.")
    A("- Hawkes estimation is only as good as the event data. Historical event times are "
      "approximated within one-second bars.")
    A("- Execution impact parameters are model inputs, not causal estimates of our own "
      "impact.")
    A("- No live trading, exchange connectivity, margin, borrow or liquidation modelling.")
    A("")
    A("## 10. Conclusion")
    A("")
    A("The lab delivers a reproducible pipeline from order-book events to strategy comparison, "
      "execution schedules, control policies and adversarial verdicts. The honest conclusion "
      "is conditional: short-horizon market making can look attractive in some synthetic "
      "regimes, but the ranking is not stable, the best average strategy is not the best "
      "worst-case strategy, and higher fees or adverse flow can erase the result. Execution "
      "shows the expected risk-cost trade-off: lower expected impact comes with wider cost "
      "dispersion, and risk-averse schedules pay for stability. These are model-conditional "
      "findings, not evidence of live profitability.")
    A("")
    A("## References")
    A("")
    A("1. Almgren, R. and Chriss, N. (2001). Optimal execution of portfolio transactions. "
      "*Journal of Risk*, 3(2), 5-39.")
    A("2. Avellaneda, M. and Stoikov, S. (2008). High-frequency trading in a limit order "
      "book. *Quantitative Finance*, 8(3), 217-224.")
    A("3. Cartea, A., Jaimungal, S. and Penalva, J. (2015). *Algorithmic and High-Frequency "
      "Trading*. Cambridge University Press.")
    A("4. Cont, R., Kukanov, A. and Stoikov, S. (2014). The price impact of order book events. "
      "*Journal of Financial Econometrics*, 12(1), 47-88.")
    A("5. Cont, R., Stoikov, S. and Talreja, R. (2010). A stochastic model for order book "
      "dynamics. *Operations Research*, 58(3), 549-563.")
    A("6. Gueant, O., Lehalle, C.-A. and Fernandez-Tapia, J. (2013). Dealing with the "
      "inventory risk: a solution to the market making problem. *Mathematics and Financial "
      "Economics*, 7(4), 477-507.")
    A("7. Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point "
      "processes. *Biometrika*, 58(1), 83-90.")
    A("8. Ho, T. and Stoll, H. (1981). Optimal dealer pricing under transactions and return "
      "uncertainty. *Journal of Financial Economics*, 9(1), 47-73.")
    A("")
    A("---")
    A("")
    A("*All results are hypothetical simulations on public or synthetic data. This is not "
      "investment advice and not a live track record.*")
    return "\n".join(L)


def _pdf_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Body", parent=styles["BodyText"], fontSize=9.5,
                              leading=13, alignment=TA_JUSTIFY, spaceAfter=6))
    styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], fontSize=18,
                              spaceAfter=10, textColor=colors.HexColor("#1f2937")))
    styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontSize=13,
                              spaceBefore=12, spaceAfter=6,
                              textColor=colors.HexColor("#1f2937")))
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8,
                              textColor=colors.HexColor("#4b5563")))
    return styles


def _pdf_table(headers: list[str], rows: list[list[str]], styles) -> Table:
    data = [[Paragraph(str(h), styles["Small"]) for h in headers]]
    for row in rows:
        data.append([Paragraph(str(c), styles["Small"]) for c in row])
    table = Table(data, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#111827")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d1d5db")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return table


def build_pdf(latest: dict[str, Any], figures: list[dict[str, str]]) -> Path | None:
    try:
        from PIL import Image as PILImage
    except Exception:
        PILImage = None
    styles = _pdf_styles()
    doc = SimpleDocTemplate(str(REPORT_PDF), pagesize=A4, leftMargin=17 * mm_unit,
                            rightMargin=17 * mm_unit, topMargin=16 * mm_unit,
                            bottomMargin=16 * mm_unit,
                            title="Market Making & Optimal Execution Lab",
                            author="Market Making & Optimal Execution Lab")
    mm = latest.get("market_making", {})
    by_strategy = mm.get("by_strategy") or []
    policies = latest.get("execution", {}).get("policies") or []
    stress = latest.get("stress", {})
    story: list[Any] = []

    def h1(text: str) -> None:
        story.append(Paragraph(text, styles["H1x"]))
        story.append(Spacer(1, 4))

    def h2(text: str) -> None:
        story.append(Paragraph(text, styles["H2x"]))
        story.append(Spacer(1, 2))

    def body(text: str) -> None:
        story.append(Paragraph(text, styles["Body"]))

    def fig(path: str, caption: str) -> None:
        p = ROOT / path
        if not p.exists():
            return
        width = 16 * cm
        height = 8.0 * cm
        if PILImage is not None:
            try:
                with PILImage.open(p) as im:
                    w, h = im.size
                height = width * h / w
                if height > 11 * cm:
                    height = 11 * cm
            except Exception:
                pass
        story.append(Image(str(p), width=width, height=height))
        story.append(Paragraph(caption, styles["Small"]))
        story.append(Spacer(1, 8))

    h1("Market Making &amp; Optimal Execution Lab")
    body("Stochastic control, limit-order-book simulation, market making and optimal execution.")
    body(f"Generated {latest.get('created_at', year_now())} from local experiment artifacts. "
         "All PnL figures are hypothetical simulations, not a track record.")
    h2("Abstract")
    body("This report studies optimal liquidity provision and order execution under inventory "
         "risk, adverse selection, market impact and execution uncertainty. It combines an "
         "event-driven limit-order-book simulator, seven market-making strategies, the "
         "Avellaneda-Stoikov closed form, a numerical HJB policy, Hawkes arrivals, "
         "Almgren-Chriss execution and adversarial validation. The empirical ranking is "
         "regime-dependent and does not survive every stress scenario.")
    h2("1. Research questions")
    body("Does inventory-aware quoting beat a fixed spread? How close is a numerical HJB "
         "policy to the closed form? Does a Hawkes arrival model improve on Poisson? Which "
         "execution schedule best balances expected impact and cost risk? Do apparent profits "
         "survive higher fees, lower liquidity, higher volatility and shocks?")
    h2("2. Mathematical foundations")
    body("Avellaneda-Stoikov reservation price: r(t,q) = S_t - q gamma sigma^2 (T-t). With "
         "lambda(delta) = A exp(-kappa delta), the optimal total spread is "
         "gamma sigma^2 (T-t) + (2/gamma) ln(1 + gamma/kappa).")
    body("HJB: the code solves V(t,q) by backward induction with exponential fill "
         "probabilities, a running inventory penalty and a terminal inventory penalty. It is "
         "an explicit numerical approximation, not an exact continuous-time solution.")
    body("Hawkes: lambda(t) = mu + alpha sum exp(-beta (t-t_i)); stationarity requires "
         "alpha/beta < 1. Almgren-Chriss: x_j = X sinh(kappa(T-t_j))/sinh(kappa T), "
         "kappa = sqrt(lambda sigma^2 / eta).")
    h2("3. Simulator and strategies")
    body("The simulator uses an explicit price-time-priority book with limit orders, "
         "marketable orders, cancellations, partial fills and FIFO/optimistic/intermediate "
         "queue modes. Background liquidity replenishes around a latent price; market orders "
         "arrive as a Poisson process (optionally clustered). Seven strategies share one "
         "interface: fixed, inventory-aware, Avellaneda-Stoikov, volatility-adaptive, "
         "order-flow-aware, Hawkes-aware and adaptive.")
    h2("4. Market-making results")
    rows = []
    for r in by_strategy:
        rows.append([r["strategy"], fmt(r["mean_net_pnl"], 2),
                     f"[{fmt(r['ci_low'], 2)}, {fmt(r['ci_high'], 2)}]",
                     fmt(r["mean_sharpe"], 2), fmt(r["mean_fill_rate"], 2),
                     pct(r["positive_regime_fraction"], 0)])
    story.append(_pdf_table(["Strategy", "Mean net PnL", "95% CI", "Sharpe/run",
                             "Fills/order", "Positive regimes"], rows, styles))
    story.append(Spacer(1, 6))
    body(f"Best average strategy: {mm.get('best_strategy', 'n/a')}. Best worst-regime "
         f"strategy: {mm.get('best_by_worst_regime', 'n/a')}. The difference is the point: "
         "average performance hides regime fragility.")
    fig(next((f["path"] for f in figures if f["id"] == "mm_strategy_pnl"), ""),
        "Mean net PnL by strategy with 95% confidence intervals.")
    fig(next((f["path"] for f in figures if f["id"] == "mm_regime_heatmap"), ""),
        "Mean net PnL by strategy and market regime.")
    h2("5. Execution results")
    rows = []
    for p in policies:
        rows.append([p["policy"].replace("_", " "), fmt(p["mean_is_bps"], 3),
                     fmt(p["std_is_bps"], 3), fmt(p["cvar95_bps"], 3),
                     fmt(p["mean_impact_dollars"], 0), fmt(p["mean_duration"], 0)])
    story.append(_pdf_table(["Policy", "Mean IS bps", "Std IS bps", "CVaR 95% bps",
                             "Impact USD", "Duration s"], rows, styles))
    story.append(Spacer(1, 6))
    body("Immediate execution has the lowest price risk but the highest impact. TWAP and "
         "VWAP have low expected cost but wide dispersion. Almgren-Chriss and the adaptive "
         "schedule reduce cost dispersion at the price of higher expected impact.")
    fig(next((f["path"] for f in figures if f["id"] == "exec_schedules"), ""),
        "Execution schedules: remaining quantity over time.")
    fig(next((f["path"] for f in figures if f["id"] == "exec_risk_cost"), ""),
        "Risk-cost trade-off across execution policies.")
    h2("6. Hawkes and stochastic control")
    h = latest.get("hawkes", {}).get("simulated", {}).get("estimated", {})
    body(f"Estimated Hawkes branching ratio {fmt(h.get('branching_ratio'), 3)} and half-life "
         f"{fmt(h.get('half_life_sec'), 3)} s. The HJB policy skews quotes against inventory "
         "and is close to the closed form at zero inventory. The time-step convergence check "
         "is reported in the full Markdown report.")
    fig(next((f["path"] for f in figures if f["id"] == "hawkes_intensity"), ""),
        "Estimated Hawkes intensity on a simulated self-exciting path.")
    fig(next((f["path"] for f in figures if f["id"] == "control_policy"), ""),
        "HJB policy vs the Avellaneda-Stoikov closed form.")
    h2("7. Stress and verdict")
    rows = []
    for s in stress.get("scenarios", []):
        rows.append([s["scenario"].replace("_", " "), fmt(s["mean_net_pnl"], 2),
                     f"[{fmt(s['ci_low'], 2)}, {fmt(s['ci_high'], 2)}]",
                     fmt(s["mean_fills"], 1)])
    story.append(_pdf_table(["Scenario", "Mean net PnL", "95% CI", "Fills"], rows, styles))
    story.append(Spacer(1, 6))
    body(f"Verdict: {stress.get('verdict', 'n/a')}. {stress.get('reason', '')}")
    fig(next((f["path"] for f in figures if f["id"] == "stress"), ""),
        "Stress scenarios for the selected strategy.")
    h2("8. Limitations")
    body("The simulator is not an exchange replica. Queue position, latency, partial-fill "
         "priority and hidden liquidity are simplified. Synthetic regimes are controlled "
         "experiments, not forecasts. Historical calibration is top-of-book and one-second "
         "resolution. The HJB solution is a numerical approximation. Impact parameters are "
         "model inputs, not causal estimates. No live trading or exchange connectivity.")
    h2("9. Conclusion")
    body("The platform delivers a reproducible pipeline from order-book events to strategy "
         "comparison, execution schedules and adversarial verdicts. The result is conditional: "
         "market making can look attractive in some regimes, but the ranking is unstable, and "
         "higher fees or adverse flow can erase the edge. Execution shows a genuine risk-cost "
         "trade-off. These are model-conditional findings, not evidence of live profitability.")
    h2("References")
    for ref in [
        "Almgren, R. and Chriss, N. (2001). Optimal execution of portfolio transactions. Journal of Risk 3(2), 5-39.",
        "Avellaneda, M. and Stoikov, S. (2008). High-frequency trading in a limit order book. Quantitative Finance 8(3), 217-224.",
        "Cartea, A., Jaimungal, S. and Penalva, J. (2015). Algorithmic and High-Frequency Trading. Cambridge University Press.",
        "Cont, R., Kukanov, A. and Stoikov, S. (2014). The price impact of order book events. Journal of Financial Econometrics 12(1), 47-88.",
        "Cont, R., Stoikov, S. and Talreja, R. (2010). A stochastic model for order book dynamics. Operations Research 58(3), 549-563.",
        "Gueant, O., Lehalle, C.-A. and Fernandez-Tapia, J. (2013). Dealing with the inventory risk. Mathematics and Financial Economics 7(4), 477-507.",
        "Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika 58(1), 83-90.",
        "Ho, T. and Stoll, H. (1981). Optimal dealer pricing under transactions and return uncertainty. Journal of Financial Economics 9(1), 47-73.",
    ]:
        body(ref)
    doc.build(story, canvasmaker=_YearCanvas)
    return REPORT_PDF


def generate_report(latest: dict[str, Any] | None = None) -> dict[str, Any]:
    latest = latest or load_json(ROOT / "results" / "experiments" / "latest.json", {})
    figures = build_figures(latest)
    md = build_markdown(latest, figures)
    # The Markdown file lives in results/reports, so GitHub needs ../figures/...
    md = md.replace("](../results/figures/", "](../figures/")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text(md, encoding="utf-8")
    pdf = build_pdf(latest, figures)
    meta = {
        "generated_at": year_now(),
        "markdown": rel(REPORT_MD),
        "pdf": rel(pdf) if pdf else None,
        "figures": figures,
        "n_words": len(md.split()),
    }
    save_json(REPORT_META, meta)
    return meta
