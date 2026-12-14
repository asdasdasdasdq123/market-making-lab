# Market Making & Optimal Execution Lab

**Stochastic control, limit-order-book simulation, market making and optimal execution.**

*Generated 2026 from the local experiment artifacts.*

> Research simulator on public/synthetic data. All PnL figures are hypothetical simulations, not a track record, and do not imply live profitability.

## Abstract

This report studies how a trading agent should provide liquidity and execute orders when spread capture competes with inventory risk, adverse selection, market impact and execution uncertainty. The platform combines an explicit event-driven limit-order-book simulator, seven market-making policies, an Avellaneda-Stoikov closed form, a numerical Hamilton-Jacobi-Bellman policy, a Hawkes arrival model, an Almgren-Chriss execution engine, and a Monte Carlo/adversarial validation layer. The central empirical result is that the best average strategy in this sample is **hawkes**, but the ranking is regime-dependent and does not survive every stress scenario. The best average execution policy by expected cost is **twap**, while the risk-averse schedules trade a higher expected impact for materially lower cost dispersion.

## 1. Introduction and research questions

The project asks one question with several layers: *how should an agent optimally provide liquidity and execute orders in an uncertain market while balancing spread capture, inventory risk, adverse selection, market impact and execution uncertainty?*

The experiments address:

1. Does inventory-aware quoting improve risk-adjusted performance over a fixed spread?
2. How close is a numerical HJB policy to the Avellaneda-Stoikov closed form?
3. Does self-exciting order arrival (Hawkes) improve on a Poisson description?
4. Which execution schedule best balances expected impact and cost risk?
5. Do apparent market-making profits survive higher fees, lower liquidity, higher volatility and sudden shocks?

## 2. Literature

The implementation follows the classical market-microstructure literature. Avellaneda and Stoikov (2008) derive reservation prices and optimal quote distances under exponential fill intensities. Ho and Stoll (1981) model dealer pricing with inventory and return uncertainty. Almgren and Chriss (2001) derive the mean-variance optimal execution schedule with temporary and permanent impact. Cont, Stoikov and Talreja (2010) provide a stochastic order-book model; Cont, Kukanov and Stoikov (2014) link order-flow imbalance to price impact. Hawkes (1971) introduces the self-exciting point process used here. Cartea, Jaimungal and Penalva (2015) and Gueant, Lehalle and Fernandez-Tapia (2013) provide the stochastic-control treatment. Full references are at the end of the report.

## 3. Mathematical foundations

### 3.1 Avellaneda-Stoikov market making

Let $S_t$ be the reference mid-price, $q$ inventory, $\gamma$ risk aversion, $\sigma$ volatility and $T-t$ the remaining horizon. The reservation price is

$$r(t,q) = S_t - q\gamma\sigma^2(T-t).$$

With fill intensity $\lambda(\delta)=A e^{-\kappa\delta}$, the optimal total spread is

$$\delta_b+\delta_a = \gamma\sigma^2(T-t) + \frac{2}{\gamma}\ln\left(1+\frac{\gamma}{\kappa}\right),$$

and the quotes are $r\pm(\delta_b+\delta_a)/2$. The formula assumes diffusive prices, independent Poisson fills, no queue position and no adverse selection beyond the modelled diffusion. Those assumptions are tested, not assumed away.

### 3.2 Numerical HJB control

For inventory $q$ and cash $x$, write the value function $V(t,x,q)$. Under the same exponential-intensity specification, the discrete-time Bellman operator used here is

$$V(t,q)=\max_{\delta_b,\delta_a}\Big[(1-p_b-p_a)V(t+\Delta t,q)+p_b(\delta_b+V(t+\Delta t,q+1))+p_a(\delta_a+V(t+\Delta t,q-1))-c\,q^2\Delta t\Big],$$

with $p_b=1-e^{-\lambda_b\Delta t}$, $p_a=1-e^{-\lambda_a\Delta t}$ and a terminal penalty on inventory. The code solves this by backward induction on a $(t,q)$ grid. This is an explicit Euler approximation, not an exact continuous-time solution; the report shows a time-step convergence check.

### 3.3 Hawkes arrivals

The exponential-kernel Hawkes intensity is

$$\lambda(t)=\mu+\alpha\sum_{t_i<t}e^{-\beta(t-t_i)}.$$

Stationarity requires the branching ratio $n=\alpha/\beta<1$. The process is simulated exactly by branching (immigrants plus Poisson offspring with exponential delays) and estimated by maximum likelihood. A constant Poisson model is the nested benchmark.

### 3.4 Almgren-Chriss execution

For a position $X$, horizon $T$, volatility $\sigma$, temporary impact $\eta$, permanent impact $\gamma$ and risk aversion $\lambda$, the optimal holdings follow

$$x_j=X\frac{\sinh(\kappa(T-t_j))}{\sinh(\kappa T)},\qquad \kappa=\sqrt{\frac{\lambda\sigma^2}{\eta}},$$

with trades $n_j=x_{j-1}-x_j$. The implementation compares this schedule with immediate execution, TWAP, a U-shaped VWAP-style profile, fixed participation (POV) and a more front-loaded adaptive schedule.

## 4. Event-driven simulator

The simulator is built around an explicit limit order book with price-time priority. It supports limit orders, marketable orders, cancellations, partial fills, queue placement modes (FIFO, optimistic, intermediate), a latent efficient price, background liquidity replenishment, Poisson market-order arrivals and shocks. Strategies submit only limit orders and are filled only when the matching engine reaches them. Inventory and cash are updated fill-by-fill; fees, terminal liquidation and markouts are explicit.

The simulator is not an exchange replica. It has no hidden order types, no latency queue, no exchange outages and no full L2 reconstruction. Queue modes are labelled approximations and are compared as assumptions, not truths.

## 5. Strategies

| Strategy | Information used | Main control |
| --- | --- | --- |
| Fixed spread | mid | constant half-spread |
| Inventory-aware | mid, inventory | linear inventory skew and asymmetric sizes |
| Avellaneda-Stoikov | mid, inventory, volatility, horizon | reservation price and optimal spread |
| Volatility-adaptive | mid, realized volatility | spread scales with volatility |
| Order-flow-aware | mid, OFI, trade imbalance | skew and widen with toxicity |
| Hawkes-aware | mid, filtered arrival intensity | widen when clustering is high |
| Adaptive | all of the above | risk-budgeted blend |

No strategy sees a future mid-price. The simulator passes the state at the end of the current step; the next step's market orders are the only source of fills.

## 6. Experimental design

The market-making grid contains **147 runs**: 7 strategies x 7 regimes x 3 seeds, each of 600.0 simulated seconds. Every strategy in a cell uses the same seed and regime. The exogenous random draws are shared; the book path can diverge after a strategy's own quotes trade, which is unavoidable in an endogenous simulator and is documented as such.

Execution experiments use Monte Carlo paths with explicit temporary and permanent impact. Hawkes experiments compare maximum-likelihood fits by AIC. Control experiments compare the numerical policy with the closed form and check time-step convergence.

### Historical calibration

A read-only adapter to the independent MICROSTRUCTURE LAB project found **27,615** one-second BTCUSDT perpetual bars. It estimates volatility of **4.94 USD/sqrt(s)**, mean spread **0.1127 USD** and **22.26 trades/s**. The headline market-making grid remains synthetic because the historical sample is top-of-book only and its spread is far tighter than the synthetic regime; historical estimates are used for calibration and a separate execution/Hawkes check. This distinction is deliberate.

## 7. Results

### 7.1 Market making

![Strategy PnL](../figures/fig_mm_strategy_pnl.png)
*Mean net PnL by strategy with 95% intervals.*

| Strategy | Mean net PnL | 95% CI | Sharpe/run | Fills/order | Adverse selection | Positive regimes |
| --- | --- | --- | --- | --- | --- | --- |
| hawkes | 34.52 | [5.44, 63.60] | 1.14 | 0.28 | -4.91 | 86% |
| adaptive | -10.65 | [-24.46, 3.16] | -0.46 | 0.62 | -4.92 | 43% |
| avellaneda | -18.21 | [-42.92, 6.51] | 0.23 | 0.70 | -10.99 | 43% |
| volatility | -21.56 | [-47.54, 4.41] | -0.61 | 0.81 | -1.02 | 14% |
| inventory | -38.81 | [-60.20, -17.41] | -1.20 | 0.82 | -5.95 | 14% |
| fixed | -51.67 | [-117.19, 13.86] | -0.24 | 0.79 | 3.91 | 29% |
| flow | -74.64 | [-123.40, -25.88] | -0.87 | 0.68 | 0.80 | 0% |

The best average strategy is **hawkes**. The best worst-regime strategy is **hawkes**. The difference matters: averaging across regimes can hide a strategy that is fragile in one market state. The regime heatmap makes this explicit.

![Regime heatmap](../figures/fig_mm_regime_heatmap.png)
*Mean net PnL by strategy and regime.*

Representative quotes and inventory for the Avellaneda-Stoikov policy:

![Quotes](../figures/fig_mm_quotes.png)

### 7.2 Optimal execution

| Policy | Mean IS (bps) | Std IS (bps) | CVaR 95% (bps) | Impact (USD) | Duration (s) | Residual |
| --- | --- | --- | --- | --- | --- | --- |
| immediate | 10.417 | 0.000 | 10.417 | 41,667 | 12 | 0.0 |
| twap | 0.821 | 14.868 | 31.236 | 3,283 | 600 | 0.0 |
| vwap | 0.829 | 14.668 | 30.787 | 3,317 | 600 | 0.0 |
| pov | 1.267 | 8.491 | 18.252 | 5,069 | 192 | 0.0 |
| almgren chriss | 2.461 | 4.410 | 11.692 | 9,843 | 600 | 0.0 |
| adaptive | 4.172 | 2.466 | 9.066 | 16,688 | 540 | 0.0 |

The expected-cost ranking and the risk ranking need not agree. Immediate execution minimises price risk but pays the largest impact; TWAP and VWAP have low expected cost but wide cost dispersion; Almgren-Chriss and the adaptive policy reduce dispersion at the cost of a higher mean impact. This is the central execution trade-off.

![Schedules](../figures/fig_exec_schedules.png)

![Risk-cost](../figures/fig_exec_risk_cost.png)

### 7.3 Hawkes arrivals

On a simulated path with true branching ratio 0.25, the MLE recovered $\hat\mu=0.757$, $\hat\alpha=0.597$, $\hat\beta=2.418$, branching ratio **0.247** and half-life **0.287 s**. The Hawkes model beats the Poisson model by $\Delta$AIC = **102.7**.

![Hawkes](../figures/fig_hawkes_intensity.png)

A historical-count check on MICROSTRUCTURE LAB bars is included, but its event times are only known at one-second resolution. It is a clustering check, not a message-level reconstruction.

### 7.4 Stochastic control

The numerical HJB solution converged to a bounded value function; the time-step check gives a coarse total spread of **5.17** and a fine total spread of **5.17** at zero inventory (absolute difference **0.000**).

![Control](../figures/fig_control_policy.png)

At zero inventory the numerical policy is close to the Avellaneda-Stoikov closed form. Away from zero, the HJB policy skews the quote midpoint against inventory: positive inventory lowers both quotes to encourage selling, negative inventory raises them. The total spread is not perfectly monotone in inventory because of the discrete grid, the running penalty and boundary effects; that is a numerical limitation, not a theorem.

### 7.5 Stress and adversarial validation

| Scenario | Mean net PnL | 95% CI | Fills | Adverse selection |
| --- | --- | --- | --- | --- |
| adverse flow | 1.08 | [-11.42, 13.58] | 57.7 | -1.26 |
| base | 2.55 | [-0.46, 5.57] | 28.0 | -0.33 |
| double vol | 3.63 | [-12.33, 19.60] | 99.3 | -4.67 |
| half liquidity | 3.07 | [0.11, 6.03] | 40.3 | -0.39 |
| higher fees | -1.20 | [-3.72, 1.32] | 28.0 | -0.33 |
| shock | 11.12 | [-65.04, 87.28] | 157.7 | -19.68 |
| slow replenishment | 4.51 | [-1.71, 10.74] | 87.0 | -3.11 |

**Verdict: Weak evidence.** Base net PnL is positive but the 95% interval includes zero.

![Stress](../figures/fig_stress.png)

## 8. Risk analysis

The risk engine reports inventory exposure, maximum drawdown, historical VaR/CVaR of step PnL, tail statistics and stress scenarios. The platform deliberately does not rank strategies by total PnL alone: a strategy that earns a small average spread while carrying large inventory is not equivalent to one that earns the same average with lower exposure.

## 9. Limitations

- The simulator is a research abstraction, not an exchange replica. Queue position, latency, partial-fill priority and hidden liquidity are simplified.
- The synthetic regimes are controlled experiments, not forecasts of BTCUSDT. The historical adapter is top-of-book and one-second resolution.
- Fees are configurable. The headline maker fee (0.2 bps) is a competitive institutional assumption; a retail VIP0 fee would make the results worse.
- Market-making PnL is endogenous to the strategy's own quotes. Sharing seeds does not guarantee identical book paths after trades.
- The HJB solution is an explicit numerical approximation with a coarse inventory grid and a terminal penalty; it is not a proof of optimality.
- Hawkes estimation is only as good as the event data. Historical event times are approximated within one-second bars.
- Execution impact parameters are model inputs, not causal estimates of our own impact.
- No live trading, exchange connectivity, margin, borrow or liquidation modelling.

## 10. Conclusion

The lab delivers a reproducible pipeline from order-book events to strategy comparison, execution schedules, control policies and adversarial verdicts. The honest conclusion is conditional: short-horizon market making can look attractive in some synthetic regimes, but the ranking is not stable, the best average strategy is not the best worst-case strategy, and higher fees or adverse flow can erase the result. Execution shows the expected risk-cost trade-off: lower expected impact comes with wider cost dispersion, and risk-averse schedules pay for stability. These are model-conditional findings, not evidence of live profitability.

## References

1. Almgren, R. and Chriss, N. (2001). Optimal execution of portfolio transactions. *Journal of Risk*, 3(2), 5-39.
2. Avellaneda, M. and Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*, 8(3), 217-224.
3. Cartea, A., Jaimungal, S. and Penalva, J. (2015). *Algorithmic and High-Frequency Trading*. Cambridge University Press.
4. Cont, R., Kukanov, A. and Stoikov, S. (2014). The price impact of order book events. *Journal of Financial Econometrics*, 12(1), 47-88.
5. Cont, R., Stoikov, S. and Talreja, R. (2010). A stochastic model for order book dynamics. *Operations Research*, 58(3), 549-563.
6. Gueant, O., Lehalle, C.-A. and Fernandez-Tapia, J. (2013). Dealing with the inventory risk: a solution to the market making problem. *Mathematics and Financial Economics*, 7(4), 477-507.
7. Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika*, 58(1), 83-90.
8. Ho, T. and Stoll, H. (1981). Optimal dealer pricing under transactions and return uncertainty. *Journal of Financial Economics*, 9(1), 47-73.

---

*All results are hypothetical simulations on public or synthetic data. This is not investment advice and not a live track record.*