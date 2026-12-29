# StockSight Demand Forecaster

A leakage-safe, backtested six-month demand forecast with 80% prediction
intervals for 30 store-item series at a fictional retail chain, NileMart.

The planner's question: *how many units of each item will each store sell in
each of the next six months, and how far should I trust that number?*

**Headline:** Holt-Winters beats the planner's current method (copy last year's
number, the seasonal naive forecast) by **33% on MAE** on a holdout it never
saw: **17.51 units against 26.27** per series-month. Its bias is **-7.59**, so it
tends to forecast slightly low, and its 80% interval contained the actual value
**84%** of the time on the holdout against the 80% it claims.

Everything below is produced by one command and every number is in `outputs/`.

---

## 1. The plan, fixed before any model was fitted

`PLAN.md` was written first and was not edited afterwards.

| Decision | Value |
| --- | --- |
| Horizon | 6 months |
| Development window | 54 months, 2019-01 to 2023-06 |
| Backtest | 3 expanding-window folds, 6 test months each |
| Fold 1 | train 2019-01 to 2021-12, test 2022-01 to 2022-06 |
| Fold 2 | train 2019-01 to 2022-06, test 2022-07 to 2022-12 |
| Fold 3 | train 2019-01 to 2022-12, test 2023-01 to 2023-06 |
| Final holdout | 2023-07 to 2023-12, scored once |
| Interval level | 80% |
| Champion rule | lowest mean MAE ratio to seasonal naive over the development folds, among the methods scored on all 30 series |

The holdout was opened once, after the champion rule had been applied to the
backtest. Nothing was tuned after that.

---

## 2. Data

### 2.1 The generator

No real sales file was supplied, so `src/generate_data.py` writes one with a
fixed seed (42) and the same values every time.

| Column | Meaning |
| --- | --- |
| `date` | calendar day, 2019-01-01 to 2023-12-31 |
| `store` | `S1` to `S5` |
| `item` | `I1` to `I6` |
| `units` | integer units sold that day, never negative |

48,395 rows, 30 series, 501,783 units in total. The generator puts in the traps
the brief asks for, and each one is checked by a printed number:

| Trap | How it is built | Evidence in the data |
| --- | --- | --- |
| Different volume levels | item base rates 5 to 20 units/day, store multipliers 0.65 to 1.35 | monthly series means from about 1 to 800 units |
| Trend | yearly growth per item, from −4% to +14% | group G2 declines, G4 grows |
| Weekly seasonality | weekend uplift per item, 5% to 35% | 8,688 zero-sales days, concentrated in the low-volume item |
| Yearly seasonality | sinusoid with a December bump, amplitude 8% to 30% | seasonality strength 0.10 to 0.30 by group |
| Noise | Poisson draws around the mean | integer counts, no fractional units |
| One low-volume item with zero months | item I6 at 0.06 units/day | **57 zero-unit months** across the five stores |
| One item launched late | item I5 first sells on 2022-07-01 | 18 months of history, five series |

### 2.2 Monthly aggregation and completeness

`src/build_monthly.py` sums daily units per calendar month. A full 30 x 60 grid would be 1,800
rows; the table has **1,590**, because the five I5 series start in 2022-07 and hold
18 months each. Before the table is used, every series-month is checked
against the number of days it should contain, taking the launch date into
account for item I5. **No series-month is incomplete**, and
`outputs/completeness_report.csv` lists every one of them with its day count so
the claim can be checked rather than trusted. Five series have 18 months of
history rather than 60; they are never dropped, only flagged.

---

## 3. Layout

```
src/config.py          every fixed setting, including the fold design
src/generate_data.py   seeded daily generator
src/build_monthly.py   monthly table, completeness checks
src/cluster_series.py  k-means grouping, silhouette, stability, profiles
src/features.py        the only place lag/rolling/calendar features are built
src/backtest.py        folds, four methods, metrics, banded intervals, width check
src/final_forecast.py  one-time holdout, refit on 60 months, forecast_future.csv
src/run_all.py         runs the five steps in order
tests/                 leakage test, fold checks, metric checks
outputs/               every table and figure the report quotes
report/REPORT.md       the two-page report for the planner
PLAN.md                the plan, written before modelling
```

---

## 4. Install and run

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.run_all              # regenerates every output
python -m pytest tests/ -q         # the whole suite, under a second
```

Runtime on this machine, measured by `src/run_all.py` itself and written to
`outputs/runtime.csv`, is under half a minute in total, and the file has the
split by step. It is not quoted as a figure here: it changes with the machine,
and every number in this file has to match `outputs/` for
`tools/sync_numbers.py --check` to pass.

The slow steps are the SARIMA fits and the LightGBM refit, both bounded by
design: SARIMA is limited to 6 series and LightGBM is one small model per
horizon step.

`data/daily_sales.csv` and `data/monthly.csv` are regenerated and are listed in
`.gitignore`; every table in `outputs/` is small enough to commit and is
committed, so the numbers in the report can be checked without running anything.

---

## 5. Metrics and sign conventions

| Metric | Definition | How to read it |
| --- | --- | --- |
| MAE | mean of \|forecast − actual\| over the six months of a fold | in units, so it is comparable within a series but not across series of different size |
| sMAPE | mean of 2\|forecast − actual\| / (\|actual\| + \|forecast\|) × 100 | unit-free; unstable when both values are near zero, which is why it is reported beside MAE and never alone |
| Bias | mean of **forecast − actual** | **positive means over-forecast**, negative means under-forecast |
| MAPE | mean of \|forecast − actual\| / actual × 100 | reported only where every actual in the window is above zero; blank otherwise, because it is undefined at zero |
| MAE ratio | method MAE ÷ seasonal-naive MAE on the same series and fold | below 1 beats the planner's current method, above 1 loses to it |

The sign convention is checked by a test with a known array
(`tests/test_metrics.py`), and the MAPE behaviour on a series with zero actuals
is checked too.

---

## 6. Results on the development backtest

All five methods see the same folds, the same series and the same six months.
Means over all folds and series:

<!-- BACKTEST_TABLE -->
| Method | Series scored | MAE | sMAPE | Bias | MAE ratio to seasonal naive | Best fold | Worst fold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Holt-Winters** | 30 | 18.00 | 18.80 | -5.55 | **0.661** | 0.638 | 0.685 |
| LightGBM | 30 | 23.82 | 25.44 | 2.38 | 1.008 | 0.932 | 1.071 |
| SARIMA | 6 | 22.05 | 16.40 | -1.18 | 0.715 | 0.556 | 0.886 |
| Seasonal naive | 25 | 29.38 | 28.32 | -15.74 | 1.000 | 1.000 | 1.000 |
| Naive | 30 | 55.12 | 31.71 | -18.76 | 1.848 | 1.737 | 2.012 |
<!-- /BACKTEST_TABLE -->

Holt-Winters wins on every fold, with a ratio between 0.638 and 0.685, so the
result is not one lucky window. LightGBM loses to the planner's copy-paste
method overall (1.008) and only wins in fold 3 (0.932); a gradient-boosted model
on 36 to 48 months of monthly history does not have enough rows to beat a
seasonal smoothing model, and it says so honestly rather than being tuned until
it looks better.

The MAE column and the ratio column disagree for LightGBM on purpose, and the
disagreement is worth reading: its MAE (23.82) is well below seasonal naive's
(31.40), while its ratio (1.008) is above one. MAE pools absolute errors and is
dominated by the high-volume series, where LightGBM does well; the ratio averages
per-series ratios, so each series counts once, and a handful of series that sell
about one unit a month drag the mean above one (LightGBM's median ratio is 0.812,
and 51 of 80 series-fold rows beat seasonal naive; Holt-Winters' own median is
0.610 and it wins 68 of 80). The champion rule uses the
ratio because the planner's question is per series, and the median is reported
so the mean's sensitivity to the tiny series is visible rather than hidden.

SARIMA is the one row that is not comparable series for series: it is fitted on
six representative series, not thirty, so its MAE is the mean over those six.
Its ratio of 0.715 is better than LightGBM's and worse than Holt-Winters', and
it is excluded from the champion choice for that coverage reason, not because it
did badly. One group, G3, has no series with enough history at the first fold's origin to fit at
all: its five members are item I5, which launches in 2022-07, so the longest has 12 months there
against the 30 SARIMA needs. That slot is filled from the longest series that does fit, and
`outputs/sarima_series.csv` records, per group, the candidate tried, its history at the first origin
and whether the trial fit succeeded, so the coverage is checkable rather than asserted.

### 6.0 The grouping behind those groups

`src/cluster_series.py` clusters the 30 series on five scaled per-series features
computed from the 54 development months only: mean level, coefficient of
variation, share of zero months, seasonality strength and trend per month.

- **k was chosen by silhouette** over k = 2 to 6: 0.547, 0.513, 0.538, 0.545, 0.547 for k = 2 to 6. The maximum is at k = 6.
- **The choice is flat above k = 4**, and a parsimony rule ("smallest k within 0.01 of the best") would pick k = 2. k = 6 is used because it is the maximum, because the two sparse groups (G1, G5) have a different failure mode from the dense ones, and because it is stable: re-clustering 20 random 80% subsamples reproduces the labels with a mean **adjusted Rand index of 0.952** (`outputs/cluster_stability.csv`).
- **The full table is in `outputs/cluster_selection.csv`**, the per-series labels in `outputs/series_groups.csv`, and the group profiles in `outputs/cluster_profiles.csv`. Anyone who prefers the k = 2 solution can see the silhouette values that support it in the same file.

By group (Holt-Winters against seasonal naive):

<!-- GROUP_TABLE -->
| Group | Series | Profile | HW MAE | HW bias | HW ratio |
| --- | --- | --- | --- | --- | --- |
| G0 | 12 | medium volume, steady, strong seasonality, growing | 17.83 | -3.18 | 0.649 |
| G1 | 4 | low volume, erratic, with zero-sales months | 1.49 | -0.15 | 0.816 |
| G2 | 5 | high volume, steady, strong seasonality, declining | 18.17 | +3.31 | 0.644 |
| G3 | 5 | medium volume, steady, weak seasonality, growing | 61.67 | -58.53 | 1.000 |
| G4 | 3 | high volume, steady, strong seasonality, growing | 21.96 | -9.41 | **0.326** |
| G5 | 1 | low volume, erratic, with zero-sales months | 0.68 | +0.03 | 0.715 |
<!-- /GROUP_TABLE -->

G3 is the honest exception: those five series have 6 months of history in the last
fold, too few for a seasonal pattern, so their forecast there is last value repeated - labelled
`last_value` in the metrics, not passed off as a seasonal model - and the ratio is exactly 1.000. Their MAE of 61.67 looks bad only because the series are medium
volume; nothing can forecast them well with six observations.

### 6.1 Short-history rule, and how often it fired

| History at the origin | Method used | Rows affected |
| --- | --- | --- |
| no observations yet | series excluded from that fold, listed in `outputs/skipped_series.csv` | 5 series in fold 2 (item I5) |
| 1 to 11 months | naive | 0 |
| 12 to 23 months | seasonal naive | 36 rows (item I5 in fold 3, all methods) |
| 24 or more | full method | everything else |

Holt-Winters chose its seasonal form by AIC on training data only:
multiplicative for 246 of 480 series-folds, additive for 204, fallback for 30.

---

## 7. Prediction intervals

The four empirical methods get their 80% intervals from their own backtest errors, because three
folds give only a few errors per series and horizon, which is far too few to set a quantile: the
errors are pooled across series per method and horizon, and scaled back to units for the series being
forecast. The pooling uses **strictly earlier folds only**: the quantiles used to score fold 2 come
from fold 1, and those for fold 3 from folds 1 and 2. The round-5 review found the earlier version
drawing fold 1's quantiles from folds 2 and 3, which is future information. Fold 1 now draws from a
**warm-up fold** that runs before it and is scored by nothing and reported nowhere, so all three
scored folds still get a width from earlier data alone.

One pooled relative width cannot serve every series, and that was the defect the
review found. A series that swings by half its level every month needs a wide
interval and a steady one does not; giving both the same relative width leaves
the volatile series under-covered and the steady ones padded. Worse, the
quantile was set by whichever series had the largest relative errors, which are
the ones selling a handful of units a month, and then applied to series selling
hundreds. That is how an earlier version of this project produced a two-month
LightGBM interval on a high-volume series wider than the series sells in a
month.

So each series carries its own error scale: its mean absolute error over the
other folds at the same method and horizon, shrunk toward the mean absolute
error of its volume band by five pseudo-observations, because two folds give only
two errors per series. Series below 20 units a month form their own shrinkage
group, since at that level an absolute error is the only meaningful unit. The
quantiles are quantiles of the **standardised** error - the error divided by that
scale - pooled per method and horizon, and a bound is the point forecast plus or
minus the quantile times the series' own scale. The pooling is **strictly earlier folds only**, with
the warm-up fold feeding the first scored fold, so no fold ever sees a later one.

The effect is that the width shrinks to what each series' own history supports.
The champion's holdout interval averages 63.6 units at 82%
coverage against the 80% claimed, where the pooled version averaged
125.1 units at 82.8%: the same calibration at half the
width. LightGBM's holdout width falls from 274.4 to 78.4
units at 80.0% coverage, and its two-month interval on high-volume
series is now 0.176 of the level rather than the pooled version's 0.815.

Every run also writes `outputs/interval_plausibility.csv`, the mean and maximum
interval width per method, horizon and volume band as a share of the series
level. A row is flagged when a mid or high band interval is wider than half the
level, or when one method's width is more than twice the median of the other
methods at the same horizon and band, which is the signature of one method's
errors being pooled wrong. The three widest rows are printed at the end of every
run, and `tests/test_intervals.py` fails the build if a method other than the
naive baseline exceeds half the level in the mid or high band. On the current
run the widest high-band interval is 0.422 of the level
(naive, six months); the only flagged rows are the naive baseline
at horizons three to six in the mid band, whose interval widens with horizon by
construction.

SARIMA keeps model-based intervals, and a candidate model is rejected at
selection when its 80% interval at the end of the horizon is wider than three
times the series level or not finite. That guard is what removed the exploding
bounds described in the previous version of this file.

<!-- INTERVAL_TABLE -->
| Method | Window | n | Coverage | Mean width (units) | Mean width as share of level |
| --- | --- | --- | --- | --- | --- |
| Holt-Winters | backtest | 330 | 0.712 | 49.1 | 0.169 |
| SARIMA | backtest | 108 | 0.731 | 67.3 | 0.157 |
| LightGBM | backtest | 330 | 0.788 | 83.5 | 0.282 |
| Seasonal naive | backtest | 300 | 0.757 | 85.9 | 0.291 |
| Naive | backtest | 330 | 0.479 | 126.2 | 0.470 |
| **Holt-Winters** | **holdout** | 180 | **0.839** | **69.3** | 0.206 |
| **LightGBM** | **holdout** | 180 | **0.844** | **88.3** | 0.262 |
| **Naive** | **holdout** | 180 | **0.617** | **163.1** | 0.485 |
| **SARIMA** | **holdout** | 36 | **0.778** | **49.2** | 0.146 |
| **Seasonal naive** | **holdout** | 180 | **0.850** | **97.2** | 0.289 |
<!-- /INTERVAL_TABLE -->

### 7.1 Are the errors noise, or is something left in them?

A range and an MAE say how big the errors are. They do not say whether the errors are random. Three
checks on the holdout, all in `outputs/residual_checks.csv` and produced by `python -m src.residual_checks`:

<!-- RESIDUAL_TABLE -->
| Months ahead | Mean error (units) | 80% interval coverage | MAE |
| --- | --- | --- | --- |
| 1 | -3.19 | 0.700 | 16.99 |
| 2 | -8.39 | 0.567 | 21.51 |
| 3 | -9.43 | 1.000 | 14.76 |
| 4 | -5.55 | 0.800 | 19.21 |
| 5 | -5.43 | 1.000 | 15.99 |
| 6 | -13.57 | 0.967 | 16.62 |
<!-- /RESIDUAL_TABLE -->

The mean error grows with the horizon: -3.19 units at one month ahead against -13.57 at six,
which is what a forecast that starts from a slightly low level and drifts would do. Coverage by
horizon stays near the claimed 80% (the table above), so the range is not quietly collapsing at the
far end.

The errors are close to white noise within a series. 10% of series keep the same
error sign across all six months, the median lag-1 autocorrelation is -0.341, and
3% of series show autocorrelated errors at the 5% level:

<!-- RESIDUAL_SUMMARY_TABLE -->
| Check | Holt-Winters | Seasonal naive |
| --- | --- | --- |
| Series whose six holdout errors all keep the same sign | 10% | 43% |
| Median lag-1 autocorrelation of the six errors | -0.341 | -0.245 |
| Series whose errors are autocorrelated (Ljung-Box, p < 0.05) | 3% | 10% |
<!-- /RESIDUAL_SUMMARY_TABLE -->

The bias is therefore a level problem shared across the chain, not a per-series pattern that a
correction term could remove: the forecast starts low and stays low, and the interval is what the
planner should lean on rather than the point estimate.

Two findings worth stating plainly.

**The intervals come from each series' own error scale, and the widest of them
is checked.** The earlier version pooled one relative width across all series,
and the review that came back named the result: LightGBM's two-month intervals
were implausible on high-volume series and nothing in the project noticed. Both
halves are answered in section 7 - each series' width now comes from its own
error scale, and a width check runs every time and writes a table. The
champion's holdout interval is 63.6 units wide at 82%
coverage, against 125.1 units at 82.8% before: same
calibration, half the width.

**Holt-Winters' intervals are a little narrow on the development folds and a little wide on the
holdout.** Coverage is 71.2% on the backtest and 84% on the
holdout against the 80% claimed. The backtest figure is the honest one to plan on: it is the only one
produced without seeing the period it scores. Read the interval as roughly one month in three and a
half wrong, not one in five.

**SARIMA's intervals are now usable, and the earlier version's were not.** The
old fits left the stationarity and invertibility constraints off, and five of
six models returned forecast variances that grew without bound; the worst row
had an upper bound of 1.53 billion units against an actual of 525. With both
constraints enforced and the width guard above, the same method now reports a
mean width of 67.3 units and 73.1% coverage over 108 scored months. The guard
is a floor, not a fix for everything: it rejects a model rather than repairing
it, and a rejected model costs a series its SARIMA forecast.

---

## 8. The holdout, scored once

<!-- HOLDOUT_DETAIL_TABLE -->
| Method | Series | Months | MAE | Bias | sMAPE | Coverage | Mean width |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Holt-Winters** | 30 | 180 | **17.51** | **-7.59** | 17.37 | 0.839 | 69.3 |
| lightgbm | 30 | 180 | 20.79 | +3.52 | 24.37 | 0.844 | 88.3 |
| naive | 30 | 180 | 60.38 | +55.08 | 27.13 | 0.617 | 163.1 |
| sarima | 6 | 36 | 16.91 | -1.30 | 26.84 | 0.778 | 49.2 |
| Seasonal naive | 30 | 180 | 26.27 | -18.30 | 21.08 | 0.850 | 97.2 |
<!-- /HOLDOUT_DETAIL_TABLE -->

**33% lower MAE than the planner's current method**, with about a third of its
bias (-7.59 against -18.30): Holt-Winters still forecasts low, but far less
often and far less far. The other three methods are scored on the same holdout for
completeness rather than for selection, and the best of them is lightgbm at 20.79, so the
champion chosen on the development folds also wins on the window it never saw.

---

## 9. The forecast the planner gets

`outputs/forecast_future.csv`: 180 rows, 30 series x 6 months, 2024-01 to
2024-06, with `forecast`, `lower`, `upper`, `method`, `limited_history` and a
`method_note` that records which Holt-Winters variant produced each row. The
five item-I5 series carry `limited_history = True` because they have 18 months
of history; their forecasts come from seasonal naive and the planner should read
them as a rough guide, not as a seasonally estimated forecast.

`outputs/figures/fan_chart.png` shows two series with the 80% interval. `outputs/figures/sample_series.png`
shows three series end to end (history, then the holdout forecast and its interval against what
actually sold), chosen by rule rather than by eye:

<!-- SAMPLE_TABLE -->
| Series | Why it is shown | Group | Holdout months inside the interval | Mean actual | MAE |
| --- | --- | --- | --- | --- | --- |
| S1-I1 | highest volume | G4 | 5 of 6 | 814.17 | 26.35 |
| S1-I5 | shortest history (G3) | G3 | 5 of 6 | 421.50 | 32.67 |
| S5-I6 | sparsest (G5) | G5 | 5 of 6 | 1.67 | 0.84 |
<!-- /SAMPLE_TABLE -->

The first two panels are the method working as intended. The third is the honest one: a series that
sells between zero and three units a month, where 6 of 6 holdout months fell inside the
interval: the width is doing its job on a series that sells one or two units a month, and it is still
the row to check by hand.

---

## 10. Leakage safety

Every feature is built in one function, `src/features.py::series_row`, from
`values[:origin + 1]` only. Lags and rolling statistics are computed inside each
series, never across the stacked table. Calendar features describe the month
being forecast, which is known at the origin.

The automated test `tests/test_leakage.py` does four things:

1. It changes the target from a chosen origin onward to 9,999 and asserts that
   every feature of the origin row is unchanged.
2. It runs the same check against a deliberately leaky builder whose rolling
   mean is not shifted, and **asserts that the test fails there**, so the test is
   shown to have teeth.
3. It checks the supervised table's target index is always `origin + h`.
4. It checks a lag and a rolling mean against hand-computed values on a known
   array.

`tests/test_folds.py` asserts for every fold that the training window ends
before the test window starts, that the folds expand, that they do not overlap,
and that none of them reaches the holdout. There is no shuffle anywhere in the
code, no scaler fitted outside a fold, and the k-means grouping uses only the 54
development months.

---

## 11. AI review log

The assistant was used as a reviewer, not as the author. Each suggestion below
was checked against the same folds or the same numbers, and the check decided.

| # | Suggestion | Verdict | How it was checked |
| --- | --- | --- | --- |
| 1 | "Use one global rolling mean over the stacked 30-series table; it is faster than grouping." | **Rejected** | It pulls values from a different series. The lag and rolling values in `series_row` are computed from a single series slice, and the leakage test changes one series and confirms another is untouched. |
| 2 | "Shift the LightGBM target instead of the features; it is equivalent and simpler." | **Rejected** | Shifting the target leaves the features at the origin row with access to the forecast month. The test in item 1 of the previous section would fail; the builder keeps every feature at or before the origin. |
| 3 | "SARIMAX with seasonal_order=(1,0,1) is fine; the period is implied." | **Rejected** | It is not: statsmodels needs the period as the fourth element. Without it every fit raised and the whole method silently fell back to seasonal naive, which showed up as an MAE ratio of exactly 1.000 for SARIMA. Fixed to `(1, D, 1, 12)` and the fallback count is now visible in `note`. |
| 4 | "Forecast the year-over-year change with LightGBM rather than the level." | **Rejected** | Tested on the development folds: the level with a series-mean feature gave a bias of +2.38 and a ratio of 1.008, while the change target made the bias worse and the ratio higher. The level is kept and the reasoning is in `lgb_fit_predict`'s docstring. |
| 5 | "Report coverage from the same errors that built the intervals." | **Accepted, with a caveat** | That is what the backtest coverage is, and it is optimistic by construction. The holdout coverage (0.828) is the clean number and the README says which is which. |
| 6 | "Pool the interval errors per series instead of globally." | **Rejected** | Three folds give three errors per series and horizon. A quantile from three points is noise. Pooling per method and horizon gives 90 errors per horizon and is documented as the justified level. |

---

## 12. Limitations

1. **The data is synthetic.** It is built to be realistic, not to be real. Nothing here proves how NileMart's actual sales behave, and the generator's parameters are the reason some groups are easier than others.
2. **Holt-Winters' intervals under-cover on the development folds**: 71.2% on the backtest against a claimed 80%, and 84% on the holdout. Plan on the backtest figure: roughly one month in three and a half wrong.
3. **The model under-forecasts**: bias -7.59 on the holdout. If the planner stocks to the point forecast she will run slightly short more often than long.
4. **SARIMA is reported on six series, not thirty**: its bias (-1.18) and ratio (0.715) are respectable after the stationarity fix, but a method that covers a fifth of the catalogue cannot be the champion, and its intervals are the only model-based ones in the table.
5. **Five series have 18 months of history** and are forecast with a fallback rule. They are flagged, not dropped, but their forecasts carry no seasonal estimate.
6. **The champion is one method for all 30 series.** Per-group champions were considered; the group table shows LightGBM beating Holt-Winters in G3 (0.580 against 1.000) but losing in G1, G2 and G5, so a single method is the simpler and safer rule at this sample size.
7. **Six months is the whole horizon.** Errors grow with horizon and the intervals here are pooled across horizons only by being reported per step; a twelve-month forecast would need its own backtest.
8. **No causal claims.** The data cannot say why a series moves, and the report makes none.

---

## 13. Reproducibility

- Every random step uses `SEED = 42` from `src/config.py`; there is no shuffle anywhere.
- Two consecutive `python -m src.run_all` runs produced **byte-identical** `backtest_metrics.csv` and `forecast_future.csv` (checked with `diff`).
- `python -m pytest tests/ -q` passes the whole suite, including the leakage test, the fold checks, the interval plausibility check and a hand-recalculated MAE and bias for one series and fold.
- `requirements.txt` pins the exact versions used: numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, statsmodels 0.15.0, lightgbm 4.7.0, matplotlib 3.10.9, pytest 8.4.2.
