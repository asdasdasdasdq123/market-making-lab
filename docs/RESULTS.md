# Results

All numbers below come from `results/experiments/latest.json`,
`results/tables/mm_runs.parquet` and the generated report. They are
**hypothetical simulations**, not a track record.

**Included run:** 147 market-making runs (7 policies × 7 regimes × 3 seeds,
600 s each), 200 execution paths, 2,226-word report, 118 passing tests.

---

## Headline verdict

| Question | Answer in this sample |
| --- | --- |
| Best average market-making policy | `hawkes` (+34.52 USD/run, 95 % CI [5.44, 63.60]) |
| Best worst-regime policy | `hawkes` (worst regime `low_liquidity`, −2.56) |
| Is the market-making edge robust? | **No strong evidence.** Stress base is +2.55 USD with CI [−0.46, 5.57]; the verdict is *weak evidence*. |
| Cheapest execution by expected IS | `twap` (0.821 bps) |
| Lowest execution tail risk | `adaptive` (CVaR 9.066 bps) |
| Does Hawkes beat Poisson? | Yes on this synthetic path: ΔAIC ≈ 102.7 |
| Does numerical HJB match Avellaneda–Stoikov? | Close at zero inventory (5.17 vs 4.72 ticks), with grid/boundary caveats |

The honest summary is conditional: short-horizon quoting can look profitable in
some synthetic regimes, but the ranking is unstable, fees and adverse flow can
erase it, and the best average policy is not reliably profitable in the stress
suite.

---

## 1. Market making

### 1.1 Strategy summary

| Strategy | Mean net PnL | 95 % CI | Median | Positive runs | Sharpe/run | Fill rate | Adverse selection | Positive regimes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hawkes | **34.52** | [5.44, 63.60] | 12.86 | 71 % | 1.14 | 0.28 | −4.91 | 86 % |
| adaptive | −10.65 | [−24.46, 3.16] | −5.89 | 33 % | −0.46 | 0.62 | −4.92 | 43 % |
| avellaneda | −18.21 | [−42.92, 6.51] | −11.33 | 38 % | 0.23 | 0.70 | −10.99 | 43 % |
| volatility | −21.56 | [−47.54, 4.41] | −17.08 | 29 % | −0.61 | 0.81 | −1.02 | 14 % |
| inventory | −38.81 | [−60.20, −17.41] | −24.24 | 19 % | −1.20 | 0.82 | −5.95 | 14 % |
| fixed | −51.67 | [−117.19, 13.86] | −26.00 | 19 % | −0.24 | 0.79 | 3.91 | 29 % |
| flow | −74.64 | [−123.40, −25.88] | −45.98 | 19 % | −0.87 | 0.68 | 0.80 | 0 % |

![Net PnL by strategy](../results/figures/fig_mm_strategy_pnl.png)
*Mean net PnL with 95 % normal-approximation intervals across 21 runs per strategy.*

**Reading the table.** The `hawkes` policy has the highest mean, but the interval
is wide and the distribution is right-skewed: median +12.86 versus mean +34.52.
That gap is a warning. The mean is helped by a small number of strong paths,
including the stress regime.

### 1.2 Strategy × regime

Mean net PnL (USD per 600 s run):

| Strategy | clustered | high_liquidity | high_vol | low_liquidity | low_vol | one_sided | stress |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hawkes | 24.0 | 0.2 | 21.2 | −2.6 | 2.6 | 47.5 | 148.7 |
| adaptive | 31.4 | −13.5 | −36.5 | −26.4 | 3.2 | −48.5 | 15.8 |
| avellaneda | 10.8 | 0.3 | −23.5 | −13.4 | 9.8 | −48.5 | −63.0 |
| volatility | −24.6 | −33.8 | −10.9 | 0.2 | −11.2 | −52.8 | −17.9 |
| inventory | −23.2 | −15.2 | −121.5 | −7.5 | 1.8 | −14.3 | −91.8 |
| fixed | −8.5 | −50.2 | −51.8 | −43.9 | 0.0 | 89.9 | −297.3 |
| flow | −81.8 | −32.1 | −150.5 | −21.6 | −14.1 | −75.3 | −147.0 |

![Regime heatmap](../results/figures/fig_mm_regime_heatmap.png)

No strategy is uniformly best. `hawkes` is positive in six of seven regimes and
loses only 2.6 USD in `low_liquidity`. `adaptive` is positive in three regimes but
loses 48.5 in `one_sided`. `fixed` earns 89.9 in `one_sided` and loses 297.3 in
`stress`, which is exactly the fragility a single-regime backtest would hide.

**Important caveat.** The `stress` regime contains a −180 USD shock. The `hawkes`
mean of +34.52 is materially influenced by that path. Averaging the six
non-stress regime means gives +15.49 for `hawkes`; positive, but smaller. This is
not a stable edge estimate.

### 1.3 Fill behaviour

| Strategy | Fill rate | Mean quoted spread | Adverse selection |
| --- | ---: | ---: | ---: |
| hawkes | 0.28 | 10.11 | −4.91 |
| adaptive | 0.62 | 5.21 | −4.92 |
| avellaneda | 0.70 | 4.49 | −10.99 |
| volatility | 0.81 | 3.25 | −1.02 |
| inventory | 0.82 | 3.00 | −5.95 |
| fixed | 0.79 | 3.00 | 3.91 |
| flow | 0.68 | 4.23 | 0.80 |

The `hawkes` policy quotes much wider (10.11 vs 3.00 for `fixed`) and fills less
often: 0.28 fill rate versus 0.79. Wider quotes reduce adverse selection per fill
but also reduce volume. That is the central market-making trade-off in this
sample.

![Quotes and inventory](../results/figures/fig_mm_quotes.png)
*One representative path: quotes around the mid, inventory and equity. The strategy
does not know future prices.*

---

## 2. Optimal execution

200 Monte Carlo paths, selling 1,000 BTC over 600 s, with temporary impact
η = 0.5 and permanent impact γ = 0.005.

| Policy | Mean IS (bps) | Std IS (bps) | CVaR 95 % (bps) | Impact (USD) | Duration (s) | Participation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| immediate | 10.417 | 0.000 | 10.417 | 41,667 | 12 | 1.269 |
| twap | **0.821** | 14.868 | 31.236 | 3,283 | 600 | 0.040 |
| vwap | 0.829 | 14.668 | 30.787 | 3,317 | 600 | 0.036 |
| pov | 1.267 | 8.491 | 18.252 | 5,069 | 192 | 0.100 |
| almgren_chriss | 2.461 | 4.410 | 11.692 | 9,843 | 600 | 0.401 |
| adaptive | 4.172 | 2.466 | **9.066** | 16,688 | 540 | 0.675 |

![Execution risk-cost frontier](../results/figures/fig_exec_risk_cost.png)

**The trade-off is the result.** TWAP has the lowest expected implementation
shortfall (0.821 bps) but a standard deviation of 14.9 bps and CVaR of 31.2 bps.
The adaptive schedule pays 4.172 bps in expectation but cuts CVaR to 9.1 bps.
Immediate execution has zero dispersion and the largest cost (10.4 bps,
41,667 USD impact).

Almgren–Chriss sits between them: 2.461 bps mean and 11.692 bps CVaR. Its value is
not "lowest cost" but an explicit, risk-averse point on the frontier.

![Schedules](../results/figures/fig_exec_schedules.png)
![Cost distributions](../results/figures/fig_exec_distribution.png)

**Antithetic variates.** Each pair of seeds shares a shock vector with opposite
sign, so the pair has zero average mid drift. This reduces Monte Carlo noise in
the mean; it does not change the cost distribution's economics. The sample mean
IS is therefore not contaminated by a lucky drift.

---

## 3. Hawkes arrivals

| Quantity | True | Estimated |
| --- | ---: | ---: |
| Baseline μ | 0.800 | 0.757 |
| Excitation α | 0.500 | 0.597 |
| Decay β | 2.000 | 2.418 |
| Branching ratio α/β | 0.250 | **0.247** |
| Half-life (s) | 0.347 | **0.287** |
| Events | — | 1,206 |

The Hawkes model has AIC 2,299.3 versus 2,402.0 for homogeneous Poisson:
**ΔAIC = 102.7** in favour of self-excitation. The branching ratio is below one,
so the process is stationary.

![Hawkes intensity](../results/figures/fig_hawkes_intensity.png)

This is a recovery test on a synthetic path with known parameters, and a
historical-count check at one-second resolution. It is not a message-level
reconstruction of BTCUSDT order flow.

---

## 4. Stochastic control

| Quantity | Value |
| --- | ---: |
| HJB total spread at q = 0 | 5.172 ticks |
| Avellaneda–Stoikov total spread at q = 0 | 4.719 ticks |
| Difference | 0.454 ticks |
| Coarse-grid total spread | 5.172 |
| Fine-grid total spread | 5.172 |
| Convergence difference | 0.000 |

The numerical policy converges on the tested time grids and is close to the closed
form at zero inventory. Away from zero it skews quotes against inventory, as
expected, but the surface is not perfectly monotone because of the discrete grid,
the running penalty and boundary clamping. The lab reports the approximation; it
does not claim a proof.

![Control policy](../results/figures/fig_control_policy.png)

---

## 5. Stress and adversarial validation

The best average policy (`hawkes`) is re-run under controlled perturbations of its
base `low_vol` market.

| Scenario | Mean net PnL | 95 % CI | Fills | Adverse selection |
| --- | ---: | ---: | ---: | ---: |
| adverse_flow | 1.08 | [−11.42, 13.58] | 57.7 | −1.26 |
| base | 2.55 | [−0.46, 5.57] | 28.0 | −0.33 |
| double_vol | 3.63 | [−12.33, 19.60] | 99.3 | −4.67 |
| half_liquidity | 3.07 | [0.11, 6.03] | 40.3 | −0.39 |
| higher_fees | −1.20 | [−3.72, 1.32] | 28.0 | −0.33 |
| shock | 11.12 | [−65.04, 87.28] | 157.7 | −19.68 |
| slow_replenishment | 4.51 | [−1.71, 10.74] | 87.0 | −3.11 |

**Verdict: weak evidence.** The base mean is positive, but its 95 % interval
includes zero. Higher fees flip the sign. The shock scenario has a huge interval
and severe adverse selection (−19.68), despite a positive point estimate.

![Stress scenarios](../results/figures/fig_stress.png)

This is the most important table in the project. It prevents the +34.52 headline
from being read as a robust trading result.

---

## 6. Historical calibration (optional)

When the adjacent `microstructure_lab` project is present, the adapter reads its
processed parquet bars:

| Quantity | Value |
| --- | ---: |
| Source | MICROSTRUCTURE LAB processed Binance BTCUSDT perpetual bars |
| Rows | 27,615 |
| Mean mid | 36,366 USD |
| Volatility | 4.94 USD/√s |
| Mean quoted spread | 0.113 USD |
| Mean trades/s | 22.3 |
| Resolution | 1 s, top of book + 30 s banded depth |

The adapter is used for a calibration summary and a separate historical Hawkes
count check, not for the headline synthetic grid. The data are top-of-book, so
queue position and sub-second arrivals are not observable. If the first project is
absent, the dashboard states *synthetic only*; nothing is downloaded.

---

## 7. What did not work

- **Naive inventory skew alone.** The `inventory` policy loses −38.81 USD and has
  the worst high-volatility regime (−121.5). Skewing without widening is not enough.
- **Flow-reactive quoting.** The `flow` policy is the worst average (−74.64) and
  is not positive in any regime. Reacting to toxicity after the fact is expensive.
- **Fixed spreads.** Positive in `one_sided` but catastrophic in `stress`
  (−297.3): a fixed quote cannot adapt to a liquidity shock.
- **Using average PnL as the only criterion.** The best average is not the best
  worst-case, and the stress verdict is weak. The lab surfaces both.
- **Claiming execution "alpha".** The schedules produce different cost/risk
  profiles, not free money. TWAP's low mean cost is paid for with high dispersion.

---

## 8. Interpretation

The simulator produces the qualitative tensions the theory predicts:

1. **Spread capture versus adverse selection.** Wider, less frequent quotes earn
   more per fill but fill less; tighter quotes fill more but are picked off.
2. **Inventory risk.** Uncontrolled inventory creates large drawdowns in volatile
   and one-sided regimes.
3. **Execution risk aversion.** Lower expected cost and lower tail risk are
   distinct objectives; the frontier makes the price of stability explicit.
4. **Model risk.** The ranking changes with fees, liquidity and shocks. A single
   backtest would overstate confidence.

These are model-conditional findings. They are useful as a research and
engineering demonstration, not as evidence of live profitability.
