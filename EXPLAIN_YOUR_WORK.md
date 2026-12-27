# Explain your work: StockSight Demand Forecaster

A short written explanation of the work, the decisions behind it and its limits.

## What the project does

It forecasts the next six months of demand for 30 store-item series from a synthetic daily sales
table, and it does so in a way a planner can check: a seasonal naive benchmark, three forecast
methods compared on the same rolling folds, a group-level champion chosen from those folds, an 80%
interval around every point, and one holdout season scored once at the end.

## The decisions that matter

- **Groups, not one global model.** The 30 series are grouped by how they behave (level, trend,
  seasonality strength, volatility), with the number of groups chosen by silhouette and checked for
  stability. The champion is chosen per group, which is why the forecast file carries a `group` and a
  `method` column.
- **Folds respect time.** Every backtest fold trains on the past and scores on the future; nothing is
  shuffled, and the leakage test in `tests/test_leakage.py` fails if a fold ever trains on data it
  scores.
- **The metric is the ratio, not the MAE.** MAE alone rewards low-volume series. Every comparison is
  reported as the MAE ratio to seasonal naive, so "better" means better than the thing the planner
  already has.
- **The holdout is opened once.** The champion and the benchmark are scored on the last season a
  single time, and that table is what `holdout_results.csv` holds.
- **Intervals are evaluated, not assumed.** `interval_evaluation.csv` reports coverage and mean width
  on both the backtest and the holdout, so an interval that is too narrow is visible.

## The numbers that matter

The champion beats seasonal naive on the holdout by about a third of its error, the 80% intervals
cover roughly three quarters of the holdout points, and the forecast file holds 180 rows: 30 series
across six months, with the method used and a flag for series whose history was too short for the
seasonal model.

## Limitations, stated plainly

- The sales table is synthetic, so the results show that the method works on this generator, not on a
  real store.
- The champion is chosen per group on a limited number of folds; a group with few series can win on
  noise, which is why the fold-level table is kept alongside the summary.
- The intervals are calibrated on the backtest season and checked once on the holdout, so their
  coverage is an estimate, not a guarantee.
- Promotions, stock-outs and price changes are not in the data, so the forecast cannot see them.
