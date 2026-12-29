# StockSight: a six-month demand forecast the planner can order against

*Two pages, no code. Written for the person who places the reorder, not for a data scientist.*

## The recommendation

**Holt-Winters**, refitted on all 60 months, is the forecast to use for 2024-01 to 2024-06. It is in
`outputs/forecast_future.csv`, one row per series and month, with an 80% interval beside every point.

On the one-time holdout its MAE was **17.51** units per series-month against **26.27** for
copying last year's number, **33% better**. Its 80% interval covered **84%**
of holdout series-months at a mean width of **69.3** units, close to the 80% it claims. It runs
**low** by 7.6 units on average, more at six months than at one, so plan safety stock
inside the interval rather than on the point forecast.

Every method the brief asks for, scored on the development folds and then once on the holdout:

<!-- REPORT_COMPARISON_TABLE -->
| Method | Series | Dev MAE | Holdout MAE | Holdout coverage |
| --- | --- | --- | --- | --- |
| **Holt-Winters (selected)** | 30 | 18.00 | 17.51 | 0.839 |
| LightGBM | 30 | 23.82 | 20.79 | 0.844 |
| SARIMA | 6 | 22.05 | 16.91 | 0.778 |
| Seasonal naive | 30 | 29.38 | 26.27 | 0.850 |
| Naive | 30 | 55.12 | 60.38 | 0.617 |
<!-- /REPORT_COMPARISON_TABLE -->

SARIMA is fitted on six representative series rather than thirty, so its row is the mean over those
six and is not comparable series for series; the selection was made from the four methods that cover
every series.

**How to use it.** Reorder to the point forecast for the month, adjusted for the lead time you actually
have, and size safety stock to the interval rather than the point. The five item-I5 series have 18
months of history, so their forecast is a seasonal copy of the last twelve months rather than an
estimated seasonal pattern; they are
flagged `limited_history = True` and are worth checking by hand. Re-run `python -m src.run_all` when new
months arrive, and the holdout becomes ordinary history.

*Model selection used the development folds only (2022-01 to 2023-06). The holdout was scored once,
after the choice was frozen, and never used to choose anything.*

<div style="page-break-before: always;"></div>

## The forecast itself

Every series, its six future months and the 80% range around them. Two are drawn larger: the
highest-volume series and one that sells a handful of units a month.

<img src="../outputs/figures/fan_chart.png" alt="Fan chart: six months of forecast with the 80% interval for a high-volume and a low-volume series" style="width:150mm;">

## Limitations

**It cannot say why sales move.** No promotions, prices, stock-outs or weather are in the data, so a
change in the forecast is a pattern, not a cause.

**The data is synthetic.** This project was built to a specification with a generated dataset, so the
numbers show the method working, not a real chain's demand. Re-running on the real sales file is the
next step before any order is placed.

**The forecast runs low.** By 7.6 units per series-month on the holdout, and more at six
months than at one. The interval is wide enough to carry that, which is why the advice is to plan
inside it rather than to correct the point.

**The range is a little wide on the holdout** - 84% observed against the 80%
claimed. Both are stated rather than corrected: correcting them after seeing the test period would stop
it being a test.

**Five series have too little history** to estimate a seasonal pattern, and their numbers are the
weakest in the file.

**Six months is the limit.** Nothing here supports a twelve-month plan.
