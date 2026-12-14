# MARKET MAKING & OPTIMAL EXECUTION LAB

**An independent research platform for limit-order-book simulation, market making,
stochastic control and optimal execution.**

![Python](https://img.shields.io/badge/python-3.13-6ea8fe)
![Tests](https://img.shields.io/badge/tests-118%20passed-5ec4a2)
[![CI](https://github.com/salomon-m/market-making-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/salomon-m/market-making-lab/actions/workflows/tests.yml)
![Dashboard](https://img.shields.io/badge/dashboard-9%20pages-f4a261)
![Data](https://img.shields.io/badge/data-synthetic%20%2B%20optional%20calibration-b28dff)
![License](https://img.shields.io/badge/license-MIT-8b949e)

![MARKET MAKING & OPTIMAL EXECUTION LAB — research overview](docs/assets/01_overview.png)

> **Project in one paragraph.** I built an event-driven limit-order-book simulator,
> seven market-making policies, an Avellaneda–Stoikov closed form, a numerical
> Hamilton–Jacobi–Bellman policy, a Hawkes arrival model, six execution schedules,
> a Monte Carlo and adversarial validation layer, and a nine-page local dashboard.
> The question is not “what is the Sharpe ratio” but “which decisions survive
> inventory risk, adverse selection, fees and execution uncertainty”. The answer
> in this sample is deliberately conditional: the best average market-making policy
> earns **+34.52 USD per 600 s run**, but the stress verdict is **weak evidence**,
> and the best execution schedule depends on whether you care about expected cost
> or tail risk.

**Start here:** [PDF research report](results/reports/research_report.pdf) ·
[methodology](docs/METHODOLOGY.md) · [full results](docs/RESULTS.md) ·
[screenshots](docs/screenshots.md) · [architecture](docs/ARCHITECTURE.md) ·
[testing](docs/TESTING.md).

---

## Project brief

I built this as a second, independent portfolio project after
[MICROSTRUCTURE LAB](https://github.com/salomon-m/microstructure-lab).
The first project studies whether order flow predicts short-horizon returns. This
one studies the other half of the problem: how a liquidity provider should quote,
and how an agent should execute a large order, once those decisions have real
inventory, impact and tail risk.

**The question.** How should an agent optimally provide liquidity and execute
orders when spread capture competes with inventory risk, adverse selection, market
impact and execution uncertainty?

**My hypotheses.**

| # | Hypothesis | Result in this sample |
| --- | --- | --- |
| **H1** | Inventory-aware quoting improves risk-adjusted performance over a fixed spread. | **Mixed.** Inventory skew alone loses (−38.81 USD); the broader `hawkes` and `adaptive` policies do better, but the ranking is regime-dependent. |
| **H2** | A numerical HJB policy agrees with the Avellaneda–Stoikov closed form at zero inventory. | **Supported within tolerance.** Total spread 5.17 vs 4.72 ticks; the gap is a discretisation/boundary effect, not an exact proof. |
| **H3** | Order arrivals are self-exciting rather than Poisson. | **Supported on the synthetic path.** Estimated branching ratio 0.247 vs true 0.25; ΔAIC ≈ 102.7 in favour of Hawkes. |
| **H4** | Execution has a genuine risk–cost frontier: lower expected impact costs more tail risk. | **Supported.** TWAP has the lowest mean IS (0.821 bps) but CVaR 31.2 bps; adaptive has the lowest CVaR (9.1 bps) at 4.172 bps mean. |
| **H5** | Apparent market-making profits survive higher fees, lower liquidity, higher volatility and shocks. | **Not robustly.** Stress base is +2.55 USD with a 95 % CI that includes zero; higher fees turn it negative. Verdict: **weak evidence**. |

**Where I built it.** Entirely locally on my Mac in Python 3.13, using only NumPy,
pandas, SciPy, matplotlib, Plotly, Streamlit and ReportLab. No cloud service,
external database, paid data feed or private API key is required.

**How I built it.** A modular research stack: a matching engine with explicit
price–time priority; an event-driven synthetic market with latent price, background
liquidity, Poisson/Hawkes arrivals, cancellations, replenishment and shocks; seven
quoting policies; a closed-form and a numerical stochastic-control layer; an
Almgren–Chriss execution engine with antithetic Monte Carlo; risk and adversarial
validation; Parquet/JSON/SQLite persistence; a nine-page Streamlit dashboard; and a
Markdown/PDF report generated from the artifacts. An offline pytest suite protects
the accounting, quote and estimation invariants.

**What it is for.** It is a portfolio-grade demonstration of quantitative research
engineering: translating microstructure theory into a tested simulator, running
controlled experiments, reporting uncertainty honestly, and building a product that
lets a reviewer inspect every number.

---

## Why this problem is hard

A market maker faces two losses at once. The first is **adverse selection**: the
fills you get are disproportionately the ones you did not want, because the market
was about to move against you. The second is **inventory risk**: every fill leaves
you with a position whose mark-to-market can move before you unwind it.

Quoting wider reduces both problems per fill but loses volume. Quoting tighter wins
volume but attracts toxic flow. Skewing quotes against inventory helps, but a
one-sided market can keep pushing the same way. A static spread cannot adapt; a
purely reactive policy can arrive after the damage is done.

Execution has the same shape. Trading immediately eliminates price risk but pays
the full impact. Trading slowly reduces impact but exposes the order to volatility.
The Almgren–Chriss schedule makes the trade-off explicit, but its parameters are
model inputs, not causal estimates. The lab is built to show both the theory and
the places where the theory’s assumptions stop holding.

---

## What is inside

| Layer | What it does |
| --- | --- |
| **Matching engine** | Explicit price–time priority, FIFO levels, partial fills, cancellations, marketable orders walking the book, three labelled queue modes |
| **Synthetic market** | Latent arithmetic random walk, background liquidity, Poisson arrivals with an optional self-exciting intensity, cancellation and replenishment, volatility/liquidity shocks, seven regimes |
| **Market making** | Fixed, inventory-aware, Avellaneda–Stoikov, volatility-adaptive, flow-aware, Hawkes-aware and composite adaptive policies |
| **Stochastic control** | Closed-form reservation price and optimal spread; HJB backward DP on an inventory grid with convergence checks |
| **Execution** | Immediate, TWAP, VWAP-style, POV, Almgren–Chriss and adaptive schedules; temporary/permanent impact; antithetic Monte Carlo; CVaR |
| **Hawkes** | Exact branching simulation, maximum-likelihood estimation, branching ratio, half-life, AIC/BIC against Poisson |
| **Risk** | Historical VaR/CVaR, drawdown, inventory exposure, fill statistics, adverse-selection markouts |
| **Adversarial validation** | Higher fees, half liquidity, double volatility, adverse flow, slow replenishment, price/liquidity shock; explicit verdict |
| **Product** | Nine-page Streamlit dashboard, PDF/Markdown report, screenshot pipeline, local launcher |
| **Reproducibility** | Seeded runs, effective config in every artifact, Parquet/JSON/SQLite persistence, 118 offline tests |

---

## Key results from the included run

**Sample:** 7 policies × 7 regimes × 3 seeds = **147 market-making runs**, 600 s
each, plus **200 execution paths**. All figures are hypothetical simulations.

### 1. Market making: a winner, but not a stable edge

| Strategy | Mean net PnL | 95 % CI | Median | Positive runs | Sharpe/run | Fill rate | Positive regimes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **hawkes** | **+34.52** | [5.44, 63.60] | 12.86 | 71 % | 1.14 | 0.28 | 86 % |
| adaptive | −10.65 | [−24.46, 3.16] | −5.89 | 33 % | −0.46 | 0.62 | 43 % |
| avellaneda | −18.21 | [−42.92, 6.51] | −11.33 | 38 % | 0.23 | 0.70 | 43 % |
| volatility | −21.56 | [−47.54, 4.41] | −17.08 | 29 % | −0.61 | 0.81 | 14 % |
| inventory | −38.81 | [−60.20, −17.41] | −24.24 | 19 % | −1.20 | 0.82 | 14 % |
| fixed | −51.67 | [−117.19, 13.86] | −26.00 | 19 % | −0.24 | 0.79 | 29 % |
| flow | −74.64 | [−123.40, −25.88] | −45.98 | 19 % | −0.87 | 0.68 | 0 % |

![Net PnL by market-making strategy](results/figures/fig_mm_strategy_pnl.png)

The `hawkes` policy quotes much wider (10.11 vs 3.00 USD for `fixed`) and fills
less often (0.28 vs 0.79). That is the trade-off: fewer, less toxic fills versus
volume.

**Why I do not call this a robust edge.** The mean is right-skewed: median +12.86
versus mean +34.52. The `stress` regime alone contributes +148.7 USD, and the six
non-stress regime means average +15.49. More importantly, the dedicated stress run
of the same policy gives a base result of **+2.55 USD with 95 % CI [−0.46, 5.57]**.
That interval includes zero. The ranking is regime-dependent, not a universal law.

![Strategy × regime heatmap](results/figures/fig_mm_regime_heatmap.png)

### 2. Execution: expected cost and tail risk disagree

| Policy | Mean IS (bps) | Std IS (bps) | CVaR 95 % (bps) | Impact (USD) | Duration (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| immediate | 10.417 | 0.000 | 10.417 | 41,667 | 12 |
| **twap** | **0.821** | 14.868 | 31.236 | 3,283 | 600 |
| vwap | 0.829 | 14.668 | 30.787 | 3,317 | 600 |
| pov | 1.267 | 8.491 | 18.252 | 5,069 | 192 |
| almgren_chriss | 2.461 | 4.410 | 11.692 | 9,843 | 600 |
| adaptive | 4.172 | 2.466 | **9.066** | 16,688 | 540 |

![Execution risk–cost frontier](results/figures/fig_exec_risk_cost.png)

TWAP minimises expected implementation shortfall but has a 14.9 bps standard
deviation and 31.2 bps CVaR. The adaptive schedule pays 4.172 bps in expectation
but cuts CVaR to 9.1 bps. Almgren–Chriss sits between them. There is no single
“best” schedule without a risk preference.

### 3. Hawkes arrivals: clustering is real in the synthetic path

| Quantity | True | Estimated |
| --- | ---: | ---: |
| Baseline μ | 0.800 | 0.757 |
| Excitation α | 0.500 | 0.597 |
| Decay β | 2.000 | 2.418 |
| Branching ratio | 0.250 | **0.247** |
| Half-life | 0.347 s | **0.287 s** |

ΔAIC versus homogeneous Poisson: **102.7** in favour of Hawkes. The branching ratio
is below one, so the process is stationary.

![Hawkes intensity](results/figures/fig_hawkes_intensity.png)

### 4. Stochastic control: close at zero inventory, with caveats

| Quantity | Value |
| --- | ---: |
| HJB total spread at q = 0 | 5.172 ticks |
| Avellaneda–Stoikov total spread at q = 0 | 4.719 ticks |
| Difference | 0.454 ticks |
| Coarse vs fine grid | 5.172 vs 5.172 |

![Control policy](results/figures/fig_control_policy.png)

The numerical policy skews against inventory as expected, but the surface is not
perfectly monotone: the inventory grid, running penalty and boundary clamping all
matter. The lab reports the approximation rather than claiming an exact solution.

### 5. Stress: the honest verdict is “weak evidence”

The best average policy is re-run under controlled perturbations:

| Scenario | Mean net PnL | 95 % CI | Fills | Adverse selection |
| --- | ---: | ---: | ---: | ---: |
| adverse_flow | 1.08 | [−11.42, 13.58] | 57.7 | −1.26 |
| base | 2.55 | [−0.46, 5.57] | 28.0 | −0.33 |
| double_vol | 3.63 | [−12.33, 19.60] | 99.3 | −4.67 |
| half_liquidity | 3.07 | [0.11, 6.03] | 40.3 | −0.39 |
| higher_fees | −1.20 | [−3.72, 1.32] | 28.0 | −0.33 |
| shock | 11.12 | [−65.04, 87.28] | 157.7 | −19.68 |
| slow_replenishment | 4.51 | [−1.71, 10.74] | 87.0 | −3.11 |

**Verdict: Weak evidence.** The base interval includes zero, higher fees flip the
sign, and the shock scenario has a very wide interval with severe adverse selection.

![Stress scenarios](results/figures/fig_stress.png)

---

## Dashboard

Nine pages, all reading the same local artifacts or re-running the same library
code behind Streamlit caches:

1. **Home** — research status, headline metrics, capability cards, strategy table.
2. **Exchange Simulator** — step a synthetic market, inspect the book and trades.
3. **Market Making Lab** — one policy × regime × seed, quotes, inventory, equity, fills.
4. **Stochastic Control** — Avellaneda–Stoikov, HJB surface, convergence, comparison.
5. **Optimal Execution** — schedules, cost distributions, frontier, sensitivity.
6. **Hawkes Lab** — simulation, fitted intensity, MLE, Poisson comparison.
7. **Risk Lab** — VaR/CVaR, drawdown, inventory, stress scenarios.
8. **Strategy Comparison** — full grid, intervals, heatmap, paired differences.
9. **Research Reports** — PDF/Markdown, figures, test manifest, artifact inventory.

![Market making lab](docs/assets/03_market_making_lab.png)
![Optimal execution](docs/assets/05_optimal_execution.png)

More: [`docs/screenshots.md`](docs/screenshots.md).

---

## Quick start

The repository includes the latest experiment artifacts, figures and report, so the
dashboard opens immediately.

```bash
# macOS / Linux
./run.sh            # creates .venv if needed, starts Streamlit at :8502

# Windows
run.bat
```

Manual launch:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/Home.py --server.port 8502
```

Use `MMLAB_PORT=8600 ./run.sh` to change the port.

### Reproduce the research

```bash
.venv/bin/python scripts/run_all.py       # 147 MM runs + execution/Hawkes/control/stress
.venv/bin/python scripts/make_report.py   # 10 figures + Markdown + PDF
.venv/bin/python scripts/run_tests.py     # pytest + machine-readable manifest
```

The full suite takes about **22 s** on a laptop; tests take about **5 s**.

### Optional historical calibration

If the first project is present at `../microstructure_lab` (or
`$MICROSTRUCTURE_LAB_DIR`), the adapter reads its processed one-second bars for
volatility/spread/trade-rate calibration. It is read-only and labelled. Without it,
the dashboard states *synthetic only*; nothing is downloaded.

---

## Repository map

```text
market_making_lab/
├── run.sh / run.bat              one-command local launcher
├── requirements.txt
├── app/
│   ├── Home.py                   research overview
│   ├── common.py                 theme, caches, chart helpers
│   └── pages/                    eight additional dashboard pages
├── src/mmlab/
│   ├── config.py                 market/strategy configs and regimes
│   ├── orderbook/book.py         price–time priority matching engine
│   ├── simulator/                synthetic market + market-making engine
│   ├── strategies/policies.py    seven quoting policies
│   ├── stochastic_control/       Avellaneda–Stoikov + numerical HJB
│   ├── execution/                schedules, impact, Monte Carlo, CVaR
│   ├── hawkes/                   simulation, MLE, model comparison
│   ├── market_impact/            impact and markout measurements
│   ├── risk/                     VaR/CVaR, drawdown, stress verdict
│   ├── validation/               intervals, paired tests, bootstrap
│   ├── data/                     optional historical adapter
│   ├── experiments/              grid runner and persistence
│   └── reporting/                figures, Markdown, PDF
├── scripts/                      run_all, make_report, run_tests, screenshots
├── tests/                        118 offline pytest tests
├── results/                      committed artifacts
└── docs/                         methodology, results, testing, data, screenshots
```

---

## Engineering highlights

- **Explicit, testable matching:** an order fills only when the engine reaches it;
  price–time priority, partial fills and queue-ahead are tested.
- **Controlled experiments:** every strategy sees the same exogenous path for a
  given seed/regime; the limits of that control are stated rather than hidden.
- **Theory and numerics side by side:** Avellaneda–Stoikov closed form, HJB
  backward DP and a convergence check in one place.
- **Execution as a frontier, not a leaderboard:** mean IS, dispersion and CVaR are
  reported together, with antithetic variance reduction.
- **Honest inference:** normal-approximation intervals across seeds/regimes,
  right-skew diagnostics, stress scenarios and a conservative verdict rule.
- **No hand-typed results:** figures and the PDF/Markdown report are generated from
  the JSON artifacts; the report tests assert that.
- **Persistence with three formats:** JSON summaries, Parquet run tables and a
  SQLite history.
- **A tested UI contract:** the test manifest is rendered in the dashboard; pages
  fail loudly if artifacts are missing instead of inventing numbers.

---

## Tests

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python scripts/run_tests.py        # writes results/tests/test_summary.json
```

**118 tests, all offline, ~5 s.** Coverage includes order-book invariants,
simulator determinism and accounting, every strategy’s quote validity and sign
behaviour, the reservation-price identity, HJB convergence and AS comparison,
execution identities and frontier properties, Hawkes simulation/MLE/stationarity,
risk-verdict branches, persistence and report generation.

See [`docs/TESTING.md`](docs/TESTING.md).

---

## Limitations and scope

- **This is a simulator, not an exchange.** Queue position, latency, partial-fill
  priority, hidden liquidity and exchange outages are simplified.
- **Synthetic regimes are controlled experiments, not BTCUSDT forecasts.** The
  historical adapter is top-of-book and one-second resolution; it cannot reconstruct
  message-level flow.
- **Fees matter.** The headline maker fee is **0.2 bps**, a competitive/institutional
  assumption. Retail VIP0 fees are much higher; the `higher_fees` stress case turns
  the base result negative.
- **Market-making PnL is endogenous.** Sharing seeds controls exogenous draws, but a
  strategy’s own fills change the book and later fills. The comparison is not a
  perfect paired experiment.
- **HJB is an approximation.** Explicit Euler, a coarse inventory grid and a
  terminal penalty; it is not a proof of optimality.
- **Execution impact parameters are inputs, not causal estimates.** The schedules
  illustrate a risk–cost trade-off under a model.
- **No live trading.** No exchange connectivity, margin, borrow or liquidation
  modelling, and no claim of live profitability.
- **Short horizons.** Results are per 600 s run, not annualised, and should not be
  extrapolated to a fund track record.

Everything here is a research simulation on synthetic data plus optional historical
calibration. It is not investment advice and not an actual track record.

---

## Data and compliance

- **Synthetic data** are generated locally and labelled as synthetic.
- **Historical calibration** is optional, read-only and labelled with its
  resolution and limitations. The first project is never modified.
- **No paid data, cloud service, external database, API key or private endpoint**
  is required to run the platform.
- Raw exchange archives are not committed; generated artifacts are included so a
  reviewer can open the dashboard immediately.

---

## License

MIT — see [`LICENSE`](LICENSE).

If you use or adapt this work, a link back to the repository is appreciated.
