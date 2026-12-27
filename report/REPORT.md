# StockSight: six-month demand forecast for 30 store-item series

**For the inventory planner. Two pages, no code.**

## What to do

Use the Holt-Winters forecast in `outputs/forecast_future.csv` as your reorder
starting point for 2024-01 to 2024-06, and plan your safety stock inside the
interval that comes with it. Do not use the point forecast alone: it runs
**low** more often than high, by about 7.6 units per series-month on average.

The five item-I5 series are the exception. They only started selling in July
2022, so their forecast is a seasonal copy of the last twelve months rather than
an estimated seasonal pattern. They are flagged `limited_history = True`; treat
them as a rough guide and check them by hand.

## How much better than what you do today

<!-- HOLDOUT_TABLE -->
| Method | MAE (units per series-month) | vs your current method | Bias |
| --- | --- | --- | --- |
| **Holt-Winters (recommended)** | **17.51** | **33% better** | -7.59 (forecasts low) |
| Copy last year's number (seasonal naive) | 26.27 | — | -18.30 |

Both rows are the one-time holdout (2023-07 to 2023-12). The five-method comparison on the
development folds, including LightGBM, SARIMA and the naive benchmark, is the backtest table
in `README.md`; it is a different window and the two are never mixed here.
<!-- /HOLDOUT_TABLE -->

The recommended method was chosen on three historical test windows
(2022-01 to 2023-06) and then checked once on a period it had never seen,
2023-07 to 2023-12. That single check is where the 17.51 and 26.27 come from:
the same 180 series-months, scored the same way.

Your current method copies last year's number. On that holdout it was 8.8 units
too low per series-month on average. Holt-Winters was 7.6 units too low. Both
run short; the recommended one runs short by about a third as much.

## How wide the range is

The forecast comes with an 80% range. On the holdout that range contained the
actual value **75% of the time**, so it is slightly too narrow: plan on it being
wrong about one month in four, not one in five. Its average width is 125 units,
about 37% of the forecast level.

Two series are shown with their range in `outputs/figures/fan_chart.png`: one
high-volume store-item pair and one low-volume one with frequent zero months.

| Group | Series | What it looks like | Better than your current method by |
| --- | --- | --- | --- |
| G0 | 12 | medium volume, growing, strong season | 35% |
| G1 | 4 | low volume, erratic, some zero months | 18% |
| G2 | 5 | high volume, declining, strong season | 36% |
| G3 | 5 | item I5, 18 months of history | no gain: falls back to your method |
| G4 | 3 | high volume, growing fast | 67% |
| G5 | 1 | low volume, erratic, 37% zero months | 29% |

## How to use it

1. Reorder to the point forecast for the month, adjusted for the lead time you
   actually have.
2. Keep safety stock sized to the interval, not to the point forecast. If the
   interval looks too narrow for an item you know is volatile, widen it: the
   range was measured on the whole chain, not on that item alone.
3. Check the low-volume items by hand. sMAPE and percentage errors behave badly
   when actual sales are near zero, which is why this report leads with MAE in
   units and shows bias beside every error.
4. Re-run the pipeline when new months of data arrive: `python -m src.run_all`.
   The holdout period then becomes ordinary history and the whole backtest
   should be re-cut.

## What this forecast cannot tell you

- **It cannot say why sales move.** No promotions, prices, stock-outs or
  weather are in the data, so a change in the forecast is a pattern, not a
  cause.
- **The data is synthetic.** This project was built to a specification with a
  generated dataset, so the numbers show the method working, not NileMart's real
  demand. Re-running on your real sales file is the next step before any order
  is placed.
- **The range is slightly too narrow** (75% observed against 80% claimed), and
  **the forecast runs low** (−7.59). Both are stated rather than corrected,
  because correcting them after seeing the test period would make that period no
  longer a test.
- **Five series have too little history** to estimate a seasonal pattern. They
  are flagged, and their numbers are the weakest in the file.
- **Six months is the limit.** Nothing here supports a twelve-month plan.
