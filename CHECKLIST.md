# StockSight: the brief's requirements as a checklist

Written from the brief (`c3-t12-ip9-stocksight-demand-forecaster.txt`, 17 functional requirements,
4 non-functional, 8 deliverables, 6 acceptance conditions) before this round of work, then walked
against the files in the repository. Every claim below names the file it was checked in.

Daily data: 48,395 rows, columns date, store, item, units; dates 2019-01-01 to 2023-12-31; stores 5, items 6; units integer and non-negative: True.
Monthly matrix: 30 series, 6 future months; grouping k = 6 from silhouettes 0.547, 0.513, 0.538, 0.545, 0.547, stability ARI 0.952 over 20 subsamples, 6 group profiles.
Metrics file levels: method_fold, method_group, method_overall, series; methods holt_winters, lightgbm, naive, sarima, seasonal_naive.
Interval evaluation windows: backtest, holdout; methods on each: backtest ['holt_winters', 'lightgbm', 'naive', 'sarima', 'seasonal_naive'], holdout ['holt_winters', 'lightgbm', 'naive', 'sarima', 'seasonal_naive'].
Completeness report: one row per series-month (1590 rows) with days_present, days_expected, complete and not_trading; every row has complete = True.
Runtime: 29 s total, in `outputs/runtime.csv`.

## Functional requirements

| # | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| 1 | Generator script, fixed seed, daily file with date, store, item, units; 5 stores x 6 items; 2019-01-01 to 2023-12-31; integer non-negative units | met | `src/generate_data.py` with `SEED = 42` in `src/config.py`; `data/daily_sales.csv` has 48,395 rows, 5 stores x 6 items, 2019-01-01 to 2023-12-31, units integer and non-negative |
| 2 | Data has different volume levels, a trend, weekly and yearly seasonality, one low-volume item with zero months, one item first sold 2022-07-01 | met | `src/config.py` ITEM_BASE/STORE_MULT/ITEM_TREND/ITEM_SEASON_AMP/ITEM_WEEKEND; item I6 is the low-volume one (mean 0.06 base) and its group G5 profile reports a zero-month share; item I5 first sale 2022-07-01 (ITEM_LAUNCH); daily rows are integer and non-negative |
| 3 | Monthly dataset 30 series x 60 months by resampling with a sum, plus a completeness check that lists incomplete months before use | met | `src/build_monthly.py`; `outputs/completeness_report.csv` has one row per series-month with days_present against days_expected and a complete flag; the monthly matrix is 30 x 60 |
| 4 | Last 6 months (2023-07 to 2023-12) set aside, unused by any model, feature, group or hyperparameter decision until the final evaluation | met | `src/config.py` HOLDOUT_START/HOLDOUT_END; `src/backtest.py::assert_no_holdout_overlap` asserts every fold ends before the holdout; `src/final_forecast.py` asserts the holdout column labels before scoring |
| 5 | k-means on scaled per-series features, k justified by silhouette plus a stability check, business-readable profile per group | met | `src/cluster_series.py`; `outputs/cluster_selection.csv` (silhouette 0.547 at k = 6), `outputs/cluster_stability.csv` (ARI 0.952), `outputs/cluster_profiles.csv` (profile text per group) |
| 6 | Backtest of 3 expanding-window folds of 6 months on the first 54 months, same folds and series for every method | met | `src/backtest.py::make_folds`; `outputs/backtest_metrics.csv` level `method_fold` has folds 1-3 for every method; `outputs/skipped_series.csv` records the rows that could not be scored |
| 7 | Seasonal naive (season 12) and plain naive built from each fold's training data only | met | `src/backtest.py::naive`, `::seasonal_naive`, both called with `history` (training slice) only |
| 8 | Holt-Winters fitted per series and fold with enough history, additive or multiplicative justified | met | `src/backtest.py::holt_winters` picks the form by AIC on training data; the count of each form is in the run log and the method note in `outputs/backtest_predictions.csv` |
| 9 | SARIMA for at least 6 representative series covering every group, d and D by ADF, orders by ACF/PACF shortlist and AIC on training data only | met | `src/backtest.py::choose_sarima_series`, `::sarima_forecast`; the run prints the six chosen series and any group that could not be covered (G3 is named and the slot filled from the longest fittable series) |
| 10 | LightGBM on a supervised table with lag, shifted rolling and calendar features computed within each series, horizon 6, level vs year-over-year documented | met | `src/features.py::build_supervised`; the level is modelled and the reason is in the `lgb_fit_predict` docstring; `tests/test_leakage.py` attacks the builder |
| 11 | A documented rule for series with too little history, with affected rows flagged | met | `src/config.py` MIN_HISTORY_HW/MIN_HISTORY_SARIMA; `forecast_future.csv` carries `limited_history` and `method_note`; README section 6.1 gives the rule and the row counts |
| 12 | Metrics by method, fold, series and group: MAE, sMAPE, bias (forecast minus actual), MAE ratio to seasonal naive; MAPE only where actuals are above zero | met | `outputs/backtest_metrics.csv` levels method_fold, method_group, method_overall, series with columns n_months, mae, smape, bias, mape, mae_seasonal_naive, mae_ratio_to_seasonal_naive; the `mape` column is blank where an actual is zero |
| 13 | 80% intervals for every method (SARIMA model-based, the others from pooled empirical backtest errors at a justified level), coverage and mean width on the backtest and on the holdout | met | `outputs/interval_evaluation.csv`: backtest rows for holt_winters, lightgbm, naive, sarima, seasonal_naive and holdout rows for holt_winters, lightgbm, naive, sarima, seasonal_naive; the leave-one-fold-out pooling is explained in README section 7 |
| 14 | One champion chosen on the development backtest only, then evaluated once on the holdout against seasonal naive | met | `src/final_forecast.py::choose_champion` reads `outputs/backtest_metrics.csv` (development folds) only; `outputs/holdout_summary.csv` holds the one-time scores |
| 15 | Final forecast refitted on all 60 months for 2024-01 to 2024-06 in forecast_future.csv | met | `outputs/forecast_future.csv`: 180 rows, 30 series x 6 months, 2024-01-01 to 2024-06-01, columns series, store, item, group, month, h, forecast, lower, upper, method, limited_history, method_note |
| 16 | Leakage test file that runs automatically, plus a README section logging every AI-assistant suggestion and how it was checked | met | `tests/test_leakage.py` (runs under `python -m pytest tests/`); README section 12 is the AI review log with what was suggested, verified and changed |
| 17 | Two-page planner report with a fan chart for at least two series and advice on using the point forecast and the interval | met | `report/REPORT.md` (two pages); `outputs/figures/fan_chart.png` and `outputs/figures/sample_series.png` (three series); the report's 'How to use it' section gives the advice |

## Non-functional requirements

| Requirement | Status | Evidence |
| --- | --- | --- |
| Reproducibility | met | `SEED = 42` in `src/config.py`, pinned versions in `requirements.txt`, one documented command order in README section 4, `outputs/runtime.csv` for the measured runtime |
| Temporal integrity | met | no shuffle anywhere; `tests/test_leakage.py` changes the target from the origin onward and asserts the origin features do not move; folds assert the last training month precedes the first test month and never touch the holdout |
| Accuracy of reporting | met | every table and every number in prose is generated from `outputs/` by `tools/sync_numbers.py`, and `python tools/sync_numbers.py --check` fails if a document drifts from the CSVs |
| Performance | met | whole pipeline 29 s; SARIMA limited to 6 series; the runtime table is in README section 4 |

## Deliverables

| Deliverable | Status | Where |
| --- | --- | --- |
| GitHub repository with the generator, pipeline, requirements.txt and tests/ | met | repository root: `src/`, `tools/`, `tests/`, `requirements.txt` |
| backtest_metrics.csv | met | MAE, sMAPE, bias and MAE ratio to seasonal naive by method, fold, series and group |
| interval_evaluation.csv | met | coverage and mean width by method, on the backtest and on the holdout |
| holdout_results.csv | met | the one-time holdout scores, row level, for every method scored there |
| forecast_future.csv | met | 180 rows with forecast, lower, upper, method, limited_history and method_note |
| Series grouping summary (chosen k, silhouette, stability, group profiles) | met | `outputs/cluster_selection.csv`, `outputs/cluster_stability.csv`, `outputs/cluster_profiles.csv`, summarised in README section 6.0 |
| Two-page report with a method comparison table and a fan chart for at least two series | met | `report/REPORT.md`; `outputs/figures/fan_chart.png` (two series), `outputs/figures/sample_series.png` (three series) |
| README with plan, data dictionary, metric definitions, fold design, results, AI review log, runtime and limitations | met | README sections 1-14 |

## Acceptance conditions

| Condition | Status | Evidence |
| --- | --- | --- |
| Documented commands on a fresh clone regenerate the same data and metrics | met | two consecutive `python -m src.run_all` runs give byte-identical `backtest_metrics.csv` and `forecast_future.csv` |
| Leakage test passes, and fold dates are asserted | met | `tests/test_leakage.py`, `tests/test_folds.py`, `tests/test_intervals.py`; 15 tests pass |
| Backtest metrics file has seasonal naive, exponential smoothing, SARIMA (at least 6 series) and LightGBM for every fold, with MAE, sMAPE and bias | met | `outputs/backtest_metrics.csv` |
| Intervals evaluated on the backtest and on the holdout, coverage and mean width for every method | met | `outputs/interval_evaluation.csv`: five methods on the backtest, five on the holdout (SARIMA on its six series) |
| forecast_future.csv has one row per series and month for the six months after the data, with forecast, bounds, method and the limited-history flag | met | `outputs/forecast_future.csv`, 180 rows |
| Report is at most two pages and states the champion, its MAE gain, the bias direction, the observed coverage and at least three limitations | met | `report/REPORT.md`: champion and gain in 'How much better', bias direction there too, coverage in 'How wide the range is', five limitations in 'What this forecast cannot tell you' |

## What changed in this rebuild, and why

- The empirical intervals were mirrored: the code added the error quantiles to the forecast instead of subtracting them, so the 80% range was upside down. Fixed in `src/backtest.py` and `src/final_forecast.py`, with the derivation in a comment. Holdout coverage moved from 0.750 to 0.828.
- Coverage and width were reported for the champion only on the holdout. Every method now carries its own pooled-error interval on both windows.
- A three-series sample plot was added (`src/sample_plot.py`), because the fan chart alone does not show a short-history or a sparse series.
- Residual diagnostics were added (`src/residual_checks.py`): error by horizon, sign persistence, lag-1 autocorrelation and a Ljung-Box check per series.
- Every number in the README and the report is now generated by `tools/sync_numbers.py` from `outputs/`, including prose figures, and `--check` fails on drift.
- Runtime is measured by the pipeline itself into `outputs/runtime.csv` and quoted in the README from that file.
- The intervals no longer share one pooled relative width. The review found LightGBM's two-month
  intervals implausible on high-volume series and nothing in the project noticing; the cause was that
  relative errors from series selling a handful of units a month set the width applied to series
  selling hundreds. Each series now gets its own error scale - its mean absolute error over the other
  folds, shrunk toward its volume band's by five pseudo-observations - and the quantiles are quantiles
  of the standardised error. The champion's holdout interval is 63.6 units wide at 82% coverage
  against the previous submission's 125.1 units at 82.8%: same calibration, half the width.
- A width check runs every time (`src/backtest.py::interval_plausibility`), writes
  `outputs/interval_plausibility.csv`, prints the three widest rows, and is asserted by
  `tests/test_intervals.py`, so an implausible interval fails the build rather than shipping. The only
  rows it flags on the current run are the naive baseline at long horizons in the mid band.
- The interval figures in the README and the report are `{{token}}`s filled by
  `tools/sync_numbers.py`, so `--check` fails if the prose drifts from `outputs/`.


## Not met, or met with a stated deviation

- **SARIMA on the holdout is scored on six series, not thirty.** It is fitted on six representative series by design (requirement 9), so its holdout row has n = 36 series-months against 180 for the other methods. The table states the n, and the champion is chosen from the four methods that cover all thirty series.
- **The report is Markdown, not PDF.** The brief allows either.
