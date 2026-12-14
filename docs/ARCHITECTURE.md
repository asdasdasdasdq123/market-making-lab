# Architecture

The repository is a small research platform, not a notebook dump. It separates
market simulation, strategy logic, execution, estimation, validation, persistence
and presentation so each layer can be tested independently.

```text
market_making_lab/
├── run.sh / run.bat              one-command local launcher (Streamlit :8502)
├── requirements.txt
├── app/
│   ├── Home.py                   research overview
│   ├── common.py                 theme, caches, chart helpers, artifact loaders
│   └── pages/                    eight additional pages
├── src/mmlab/
│   ├── config.py                 dataclass configs, regimes, paths
│   ├── orderbook/book.py         price–time priority matching engine
│   ├── simulator/
│   │   ├── market.py             synthetic event-driven market
│   │   └── engine.py             market-making run loop and accounting
│   ├── strategies/policies.py    seven quoting policies
│   ├── stochastic_control/
│   │   ├── avellaneda_stoikov.py closed-form quotes and spreads
│   │   └── hjb.py                backward DP on an inventory grid
│   ├── execution/almgren_chriss.py schedules, Monte Carlo, CVaR
│   ├── hawkes/process.py         exact simulation, MLE, AIC/BIC
│   ├── market_impact/models.py   temporary/permanent impact, markouts
│   ├── risk/metrics.py           VaR/CVaR, drawdown, stress verdict
│   ├── validation/monte_carlo.py intervals, paired tests, bootstrap
│   ├── data/historical.py        optional adapter to MICROSTRUCTURE LAB
│   ├── experiments/runner.py     full grid, persistence, summaries
│   └── reporting/                figures, Markdown and PDF report
├── scripts/
│   ├── run_all.py                full experiment suite
│   ├── make_report.py            rebuild figures + report
│   ├── run_tests.py              pytest + machine-readable manifest
│   └── capture_screenshots.py    headless Chrome CDP screenshots
├── tests/                        118 offline pytest tests
├── results/                      committed artifacts (JSON/Parquet/SQLite/PDF/PNG)
└── docs/                         methodology, results, testing, data, screenshots
```

---

## 1. Control flow

### Market-making grid

```text
run_all.py
  └── runner.run_all()
       ├── run_market_making_grid()
       │     for regime × seed:
       │       for strategy:
       │         engine.run_market_making()
       │           ├── SimulatedMarket(seed, regime)
       │           ├── strategy.quote(state)
       │           ├── OrderBook matching / fills
       │           └── accounting + metrics
       ├── run_execution_experiment()
       ├── run_hawkes_experiment()
       ├── run_control_experiment()
       ├── run_stress_experiment(best_strategy)
       └── persist JSON / Parquet / SQLite
```

`run_market_making` is deliberately self-contained: it creates a market, quotes,
cancels, records fills, marks inventory to the final mid and returns a flat dict
of metrics and optional curves. The experiment runner only aggregates; it does not
reimplement accounting.

### Dashboard

The Streamlit app either loads persisted artifacts (`results/experiments/*.json`,
`results/tables/*.parquet`) or reruns the same library functions behind
`st.cache_data` for interactive pages (exchange simulator, strategy lab, HJB,
execution, Hawkes, risk). No page hardcodes a headline number.

| Page | Reads / computes |
| --- | --- |
| Home | latest suite summary, test manifest, historical calibration |
| Exchange Simulator | live synthetic market, depth, trades, optional fixed-spread participant |
| Market Making Lab | one strategy × regime × seed, quotes, inventory, equity, fills |
| Stochastic Control | HJB solve, policy surface, convergence, AS comparison |
| Optimal Execution | schedules, Monte Carlo costs, CVaR, sensitivity |
| Hawkes Lab | simulation, fitted intensity, MLE, Poisson comparison |
| Risk Lab | VaR/CVaR, drawdown, stress scenarios |
| Strategy Comparison | full grid, intervals, heatmap, paired differences |
| Research Reports | Markdown/PDF download, figure gallery, test manifest, file list |

---

## 2. Persistence

Every suite run writes:

| Artifact | Content |
| --- | --- |
| `results/experiments/latest.json` | combined summary used by the dashboard |
| `results/experiments/mm_latest.json` | strategy and regime aggregates |
| `results/experiments/execution_latest.json` | policy costs, schedules, sensitivity |
| `results/experiments/hawkes_latest.json` | simulated/estimated parameters, AIC |
| `results/experiments/control_latest.json` | HJB grid, comparison, convergence |
| `results/experiments/stress_latest.json` | scenarios and verdict |
| `results/tables/mm_runs.parquet` | one row per strategy × regime × seed |
| `results/tables/stress_runs.parquet` | one row per stress run |
| `results/lab.sqlite` | experiment and run history |
| `results/figures/fig_*.png` | ten report figures |
| `results/reports/research_report.md/.pdf` | generated report |
| `results/tests/test_summary.json` | pytest manifest for the UI |

The report is generated from the same JSON as the dashboard. If the suite is
rerun, the report must be regenerated; `scripts/make_report.py` does that in one
step.

---

## 3. Determinism

- `MarketConfig.seed` drives `random.Random(seed)` for discrete choices and
  `numpy.random.default_rng(seed + 1)` for Poisson/normal draws.
- The same seed and regime produce the same exogenous path for every strategy.
- Strategy PnL is still endogenous: after the first fill, the strategy's own
  orders change the book and therefore later fills. This is why the dashboard
  reports intervals across seeds and regimes rather than a single "paired" claim.
- Execution uses antithetic seeds `(2k, 2k+1)`; the odd path flips the shock
  vector, so each pair has zero average drift.

---

## 4. Testing strategy

Tests are offline, deterministic and fast (~5 s). They target invariants rather
than snapshots:

- **Order book:** price–time priority, partial fills, cancellation, no crossed
  book, marketable orders walking levels, queue modes.
- **Simulator:** reproducibility, positive spread, inventory accounting, fee
  identity, no look-ahead in `MarketState`.
- **Strategies:** each policy returns a valid non-crossed quote; inventory skew
  has the right sign; size scaling respects limits.
- **Control:** reservation-price identity, spread positivity, HJB convergence
  shape, AS/HJB agreement at zero inventory within tolerance.
- **Execution:** holdings sum to the order size, non-negative trades, AC limits
  (TWAP at λ→0), cost identities, CVaR ≥ VaR, antithetic drift.
- **Hawkes:** simulated branching ratio, MLE recovery on a long sample, Poisson
  comparison, stationarity rejection.
- **Risk/validation:** VaR/CVaR identities, drawdown, interval coverage,
  paired-difference behaviour, bootstrap sanity.
- **Experiments/reporting:** persistence round-trip, config validation, report
  sections, figure manifest, no placeholders.

See [`TESTING.md`](TESTING.md) for the full breakdown.

---

## 5. Design constraints

- **No external services.** No cloud, paid API, database server or private key.
- **No fabricated data.** Synthetic paths are labelled synthetic; historical
  calibration is optional and labelled with its resolution.
- **No silent assumptions.** Fees, queue mode and impact parameters are explicit
  configuration values and appear in every stored run.
- **No profitability claim.** The report and README state the conditional,
  model-dependent nature of every result.
