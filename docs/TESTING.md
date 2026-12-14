# Testing

The suite is offline, deterministic and fast. It protects the invariants that make
the research results meaningful rather than snapshotting charts.

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python scripts/run_tests.py     # also writes results/tests/test_summary.json
```

**Latest run: 118 passed, 0 failed, 0 skipped in ~5 s.**

The manifest is rendered on the Home page and on *Research Reports*, including a
per-test table with duration.

---

## What is covered

| Module | Tests | Focus |
| --- | ---: | --- |
| `test_strategies.py` | 25 | Every policy quotes around the mid without crossing; sizes respect the limit; inventory, volatility, flow and Hawkes reactions have the right sign; tick grid; unknown policy rejected |
| `test_risk_validation.py` | 16 | VaR/CVaR ordering and empty samples, drawdown, risk-verdict branches, interval summaries, paired differences, bootstrap, stability |
| `test_execution.py` | 15 | All schedules liquidate; TWAP uniformity; immediate one-bin; AC front-loading and comparative statics; cost accounting; reproducibility; impact curves; markout sign |
| `test_control.py` | 13 | Reservation-price identity; spread monotonicity/positivity; quote symmetry and inventory shift; fill intensity decay; HJB boundedness, grid validity and inventory skew; AS comparison; convergence gap |
| `test_simulator.py` | 13 | Market determinism; seed separation; engine contract and reproducibility; inventory limit; curve lengths; quote validity; fills only from market orders; regime and shock effects; config errors |
| `test_hawkes.py` | 11 | Derived quantities; reproducibility; sorted in-range events; rate sanity; stationarity enforcement; MLE branching recovery; Poisson rate; model comparison; clustering; intensity jumps; empty input |
| `test_reporting.py` | 11 | JSON serialisation and round-trip; defaults; formatting; config/regime isolation; Markdown table; report uses actual numbers; deterministic report |
| `test_orderbook.py` | 10 | FIFO and price priority; partial fill; marketable limit; cancellation; MM-only cancel; mid/spread; queue-ahead; queue-mode validation; snapshot |
| `test_experiments.py` | 4 | Summary shape; SQLite persistence; runner paths inside `results/`; small grid round-trip |

---

## Key invariants

### Order book

- Better price has priority; at the same price, earlier orders fill first.
- A partial fill reduces `remaining` exactly; a filled order leaves the book.
- Cancelling an order removes it from the level and does not affect other orders.
- Marketable limit orders cross and fill against resting liquidity.
- Queue-ahead is recorded in the fill.
- Unknown queue modes are rejected.

### Simulator and accounting

- The same config and seed reproduce the same market path and the same run metrics.
- Different seeds produce different paths.
- The engine result contract is stable (metrics, curves, fills, config).
- Inventory never exceeds the configured limit.
- Curves have consistent lengths.
- Quotes are valid and inside the book (or cross by at most one tick during a
  market move).
- Fills come only from market orders, not from fabricated matching.
- Regime overrides change volatility; a shock moves the price.
- Unknown strategies or config keys raise clear errors.

### Strategies

- Every policy returns `bid < ask`, on the tick grid, around the mid.
- Sizes never exceed the configured maximum.
- Inventory strategies skew down when long and up when short.
- The fixed policy ignores inventory.
- Volatility, flow and Hawkes policies widen in the intended direction.
- The adaptive policy shrinks size under stress.
- An unknown policy name raises a clear error.

### Stochastic control

- The reservation price equals `mid − qγσ²τ` at the tested points.
- The optimal total spread is positive, finite and increases with risk aversion
  and horizon.
- Quotes are symmetric at zero inventory and shift with inventory.
- Fill intensity decreases with quote distance.
- The HJB value function is bounded; policy distances are positive and on the grid.
- HJB skews against inventory and is close to the closed form at zero inventory.
- The convergence check reports a real gap between coarse and fine grids.
- Degenerate grids are rejected.

### Execution

- Holdings start at `X` and end at zero; trades are non-negative and sum to `X`.
- TWAP is uniform; immediate is one bin; AC is front-loaded.
- AC trades faster with higher risk aversion and slower with higher impact.
- The simulated cost accounting is recomputed.
- Immediate costs more than TWAP under the tested parameters.
- Execution is reproducible.
- As λ → 0, the AC shape approaches TWAP.
- Linear impact is monotone; square-root impact is concave.
- Adverse-selection sign is correct.

### Hawkes

- `α ≥ β` is rejected (non-stationary).
- Simulation is reproducible, events are sorted and inside `[0,T]`.
- The realised rate is reasonable for the parameters.
- MLE recovers the branching ratio on a large sample within tolerance.
- The Poisson fit matches the event rate.
- Model comparison returns the expected structure; Hawkes beats Poisson on a
  clustered path.
- Intensity jumps after events and stays non-negative.
- Empty input is rejected.

### Risk and validation

- `CVaR ≥ VaR`; empty samples return zeros.
- Maximum drawdown is non-positive and matches a known path.
- Summaries match manual mean/std calculations.
- Risk verdicts distinguish negative, weak, unstable, sensitive and robust cases.
- Paired differences detect a shift and reject length mismatch.
- Bootstrap intervals bracket the sample mean.
- Stability reports spread and sign consistency.

### Reporting and persistence

- JSON serialisation handles NumPy types and NaN.
- Save/load round-trips.
- Regime overrides do not mutate shared state.
- The Markdown report uses the numbers from the supplied artifact, includes all
  required sections and contains no `nan`.
- Report generation is deterministic for the same input.
- SQLite persistence writes the experiment and run rows.
- The small grid round-trip produces summary and table artifacts.

---

## What the tests deliberately do not claim

- They do not prove the strategies are profitable.
- They do not validate the synthetic market against a real exchange.
- They do not prove HJB optimality; they check numerical consistency.
- They do not test live connectivity, margin, borrow or liquidation.
- They do not assert exact PnL values, which would make the suite brittle and
  would hide changes in the simulator.
- They do not replace manual inspection of the dashboard screenshots.

The goal is to make silent breakage loud: accounting errors, invalid quotes,
non-stationary Hawkes parameters and report mismatches should fail the suite.
