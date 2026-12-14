# Data

The lab is deliberately self-contained. It does not download anything, does not
need an API key and does not depend on a cloud database.

There are two clearly separated data sources:

1. **Synthetic market simulation** — used for the headline 147-run grid.
2. **Optional historical calibration** — read-only adapter to the independent
   MICROSTRUCTURE LAB project, if it is present locally.

Nothing in the repository pretends that synthetic paths are historical BTCUSDT
data.

---

## 1. Synthetic market

The simulator is configured in `src/mmlab/config.py`. Defaults:

| Parameter | Value | Meaning |
| --- | ---: | --- |
| `s0` | 40,000 | Initial latent price (USD) |
| `tick` | 0.5 | Price grid |
| `sigma` | 2.0 | USD per √second (≈ 5 bps/√s) |
| `half_spread` | 3.0 | Background half-spread (USD) |
| `level_size` | 5.0 | BTC per background level |
| `levels` | 6 | Levels per side |
| `market_order_rate` | 1.0 | Poisson market orders per second |
| `market_order_size` | 0.05 | Mean BTC per market order |
| `cancel_prob` | 0.02 | Background cancellation probability |
| `replenish_prob` | 0.55 | Level replenishment probability |
| `impact_coef` | 0.15 | State-dependent impact scale |
| `dt` | 0.5 | Decision/event step (s) |
| `maker_fee_bps` | 0.2 | Competitive/institutional maker fee |
| `taker_fee_bps` | 0.5 | Taker fee |
| `queue_mode` | `fifo` | Conservative queue placement |

The seven regimes override these values:

| Regime | Intent |
| --- | --- |
| `low_vol` | Tight spread, low volatility, deep book |
| `high_vol` | High volatility, wider spread, thinner book |
| `high_liquidity` | Deep book, high order rate |
| `low_liquidity` | Thin book, wide spread, low order rate |
| `one_sided` | Buy-side flow bias |
| `clustered` | Hawkes-like self-exciting arrivals |
| `stress` | Volatility spike, liquidity drop, −180 USD shock |

The data are **generated locally at run time**. There are no `.csv` or `.parquet`
market files to download, and `data/` is intentionally empty in git (apart from a
placeholder).

---

## 2. Historical calibration (optional)

`src/mmlab/data/historical.py` looks for the first project in:

1. `$MICROSTRUCTURE_LAB_DIR`, if set;
2. `../microstructure_lab`;
3. `../../microstructure_lab`.

It reads `data/processed/bars_BTCUSDT_*.parquet` and computes:

| Quantity | Value in the included environment |
| --- | ---: |
| Rows | 27,615 |
| Mean mid | 36,366 USD |
| Volatility | 4.94 USD/√s |
| Mean quoted spread | 0.113 USD |
| Mean trades/s | 22.3 |
| Resolution | 1 s, top of book + 30 s banded depth |

If the first project is absent, `calibration_summary()` returns `None` and the
dashboard shows **synthetic only**. No error, no download, no fabricated fallback.

The adapter is used for:

- a calibration summary on the Home page and in the report;
- an optional historical Hawkes count check;
- a tight-spread market regime for interactive experiments.

It is **not** used for the headline strategy ranking. Mixing one-second bars into
an event-driven grid would invite a false sense of realism.

### Historical limitations

- Top-of-book only; no order-level queue, hidden liquidity or message stream.
- One-second aggregation smooths sub-second arrivals and spread dynamics.
- The windows are short and not a full session.
- The adapter is read-only; the first project is never modified.
- Results from this adapter are clustering checks, not a reconstruction of the
  exchange.

---

## 3. What is committed

| Path | Content |
| --- | --- |
| `results/experiments/*.json` | summaries used by the report and dashboard |
| `results/tables/*.parquet` | per-run market-making and stress rows |
| `results/lab.sqlite` | experiment/run history |
| `results/figures/*.png` | generated report figures |
| `results/reports/*` | Markdown, PDF and figure manifest |
| `results/tests/*` | pytest XML and summary |
| `docs/assets/*.png` | dashboard screenshots |

No raw exchange archives, no private keys, no paid data and no cloud exports are
committed.

---

## 4. Reproducing the data

```bash
.venv/bin/python scripts/run_all.py       # regenerates all synthetic experiments
.venv/bin/python scripts/make_report.py   # rebuilds figures and report
```

To enable the optional adapter:

```bash
export MICROSTRUCTURE_LAB_DIR=/path/to/microstructure_lab
```

See [`METHODOLOGY.md`](METHODOLOGY.md) for the simulation mechanics and
[`RESULTS.md`](RESULTS.md) for the numbers.
