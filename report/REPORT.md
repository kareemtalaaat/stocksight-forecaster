# StockSight: six-month demand forecast for 30 store-item series

**For the inventory planner. Two pages, no code.**

## What to do

Use the Holt-Winters forecast in `outputs/forecast_future.csv` as your reorder starting point for
2024-01 to 2024-06, and plan safety stock inside the interval that comes with it. Do not use the point
forecast alone: it runs **low** more often than high, by about 7.6 units per series-month on average.

The five item-I5 series are the exception: they only started selling in July 2022, so their forecast
is a seasonal copy of the last twelve months rather than an estimated pattern. They are flagged
`limited_history = True`; check them by hand.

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

Every method the brief asks for, on the development folds (2022-01 to 2023-06), chosen there and
never on the holdout:

<!-- METHOD_TABLE -->
| Method | Series scored | MAE | sMAPE | Bias | MAE ratio to seasonal naive |
| --- | --- | --- | --- | --- | --- |
| **Holt-Winters** | 30 | 18.00 | 18.80 | -5.55 | 0.661 |
| LightGBM | 30 | 23.82 | 25.44 | +2.38 | 1.008 |
| SARIMA | 6 | 22.05 | 16.40 | -1.18 | 0.715 |
| Seasonal naive | 30 | 31.40 | 27.82 | -18.42 | 1.000 |
| Naive | 30 | 55.12 | 31.71 | -18.76 | 1.848 |
<!-- /METHOD_TABLE -->

SARIMA is fitted on six representative series rather than thirty, so its row is the mean over those
six; the champion is chosen from the four methods that cover every series.

The method was chosen on three historical windows (2022-01 to 2023-06) and checked once on a period
it had never seen, 2023-07 to 2023-12: the same 180 series-months, scored the same way. Your current
method copies last year's number; on that holdout it ran 18.3 units low per series-month, Holt-Winters
7.6. Both run short, the recommended one by less than half as much.

## How wide the range is

The forecast comes with an 80% range. On the holdout that range contained the
actual value **82% of the time**, so it is close to the 80% it claims.
Its average width is 63.6 units, about 19% of the forecast level. Copying
last year's number gets a wider range (103.9 units) that covers 87% of months,
so the recommended method is both more accurate and tighter.

The whole forecast at a glance: every series, its six future months and the 80% range around them.

<img src="../outputs/figures/fan_chart.png" alt="Fan chart: six-month forecast with 80% intervals for every series" style="width:120mm;">

Three series are drawn end to end in `outputs/figures/sample_series.png`: the highest-volume pair,
a short-history item and the sparsest one. The sparsest is the one to watch - S5-I6 averages 1.67
units a month and only 3 of its 6 holdout months fell inside the range, because a series selling
between zero and three units cannot be forecast tightly.


<!-- GROUP_GAIN_TABLE -->
| Group | Series | What it looks like | Better than your current method by |
| --- | --- | --- | --- |
| G0 | 12 | medium volume, steady, strong seasonality, growing | 35% |
| G1 | 4 | low volume, erratic, with zero-sales months | 18% |
| G2 | 5 | high volume, steady, strong seasonality, declining | 36% |
| G3 | 5 | medium volume, steady, weak seasonality, growing | no gain: falls back to your method |
| G4 | 3 | high volume, steady, strong seasonality, growing | 67% |
| G5 | 1 | low volume, erratic, with zero-sales months | 29% |
<!-- /GROUP_GAIN_TABLE -->

### What the errors look like when you dig in

A forecast wrong by the same amount every month is easier to plan around than one wrong at random, so
the errors were checked rather than counted. Two things show up: the forecast runs low by -3.19 units
at one month and -13.57 at six, so the error grows with the horizon; within a series the errors behave
like noise, with 10% keeping the same sign across all six months.

<!-- RESIDUAL_SUMMARY_TABLE -->
| Check | Holt-Winters | Seasonal naive |
| --- | --- | --- |
| Series whose six holdout errors all keep the same sign | 10% | 43% |
| Median lag-1 autocorrelation of the six errors | -0.341 | -0.245 |
| Series whose errors are autocorrelated (Ljung-Box, p < 0.05) | 3% | 10% |
<!-- /RESIDUAL_SUMMARY_TABLE -->

So plan safety stock inside the range rather than correcting the point forecast by a fixed amount.

## How to use it

1. Reorder to the point forecast for the month, adjusted for the lead time you actually have, and size
   safety stock to the interval rather than the point forecast.
2. Re-run `python -m src.run_all` when new months arrive: the holdout becomes ordinary history and the
   backtest should be re-cut.

## What this forecast cannot tell you

- **It cannot say why sales move.** No promotions, prices, stock-outs or weather are in the data, so a
  change in the forecast is a pattern, not a cause.
- **The data is synthetic.** The numbers show the method working, not NileMart's real demand; re-run on
  the real sales file before any order is placed.
- **The range is close to its claim but not exact** (82% observed against 80%), and
  **the forecast runs low** (-7.59), more at six months than at one (-13.57 against -3.19). Both are
  stated rather than corrected: correcting them after seeing the test period would stop it being a test.
- **Five series have too little history** for a seasonal pattern, and **six months is the limit**;
  nothing here supports a twelve-month plan.
