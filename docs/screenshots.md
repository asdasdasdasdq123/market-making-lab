# Dashboard screenshots

Nine pages, captured from the local Streamlit app at `http://127.0.0.1:8502` with
headless Chrome. The screenshots use the committed artifacts; changing the seed or
duration in the sidebar recomputes the page live.

---

## 1. Research overview

The entry point: headline strategy and execution results, the stress verdict,
historical calibration status, and the six capability cards.

![Research overview](assets/01_overview.png)

---

## 2. Exchange simulator

A synthetic market stepped event by event: latent mid, quoted spread, top-of-book
depth, the final book and recent trades. The sidebar exposes price, volatility,
half-spread, level size, order rate, duration, seed and queue mode.

![Exchange simulator](assets/02_exchange_simulator.png)

---

## 3. Market making lab

One policy on one regime and seed: quotes against the mid, inventory, equity,
fills and per-run metrics (net PnL, gross, fill rate, mean inventory, drawdown,
adverse selection). This is the page for inspecting *how* a policy behaves, not
just its average.

![Market making lab](assets/03_market_making_lab.png)

---

## 4. Stochastic control

The Avellaneda–Stoikov closed form and the numerical HJB policy: reservation
price, optimal spread, the value function and the inventory-dependent quote
surface. The page reports the convergence check and the AS/HJB difference rather
than hiding the approximation.

![Stochastic control](assets/04_stochastic_control.png)

---

## 5. Optimal execution

Execution schedules, the risk–cost frontier, the implementation-shortfall
distribution and parameter sensitivity. The central visual is the trade-off:
TWAP has the lowest mean cost, while Almgren–Chriss and the adaptive schedule buy
lower tail risk with a higher expected impact.

![Optimal execution](assets/05_optimal_execution.png)

---

## 6. Hawkes lab

A self-exciting arrival process: simulated events, fitted intensity, estimated
parameters, branching ratio, half-life and the AIC comparison against Poisson.

![Hawkes lab](assets/06_hawkes_lab.png)

---

## 7. Risk lab

Historical VaR/CVaR, drawdown, inventory exposure and adversarial scenarios. The
scenario selector includes higher fees, half liquidity, adverse flow, slow
replenishment and a price/liquidity shock.

![Risk lab](assets/07_risk_lab.png)

---

## 8. Strategy comparison

The full 147-run grid: mean net PnL with intervals, the strategy × regime heatmap,
fill statistics, adverse selection and a paired comparison of the same exogenous
paths. This is where the instability of the ranking is visible.

![Strategy comparison](assets/08_strategy_comparison.png)

---

## 9. Research reports

The generated Markdown/PDF report, the ten figures, the pytest manifest, the
artifact inventory and the reproduction commands. The report is built from the
same JSON as the dashboard; no number is typed twice.

![Research reports](assets/09_research_reports.png)

---

## Capturing them again

```bash
# 1. start the dashboard
.venv/bin/streamlit run app/Home.py --server.port 8502

# 2. in another terminal
.venv/bin/python scripts/capture_screenshots.py
```

The script drives Chrome through the DevTools protocol, waits for Streamlit to
finish each rerun, and writes `docs/assets/01_*.png` through `09_*.png`.
