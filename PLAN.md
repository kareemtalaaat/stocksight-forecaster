# StockSight: the plan, written before any model was fitted

Written on 16 December 2026, before the first forecast. Nothing below was
changed after the holdout was scored.

## The question

NileMart's inventory planner reorders monthly for 30 store-item series (5 stores
x 6 items). She needs a six-month forecast per series and a range she can plan
around. The reference point is what she does today: copy last year's number,
which is the seasonal naive forecast.

## Fixed before modelling

| Decision | Value |
| --- | --- |
| Forecast horizon | 6 months |
| History used for development | 54 months, 2019-01 to 2023-06 |
| Backtest design | 3 scored expanding-window folds, 6 test months each, inside the development window, plus one warm-up fold before them that is never scored and exists only so the first scored fold can draw its interval width from earlier data |
| Fold 1 | train 2019-01 to 2021-12, test 2022-01 to 2022-06 |
| Fold 2 | train 2019-01 to 2022-06, test 2022-07 to 2022-12 |
| Fold 3 | train 2019-01 to 2022-12, test 2023-01 to 2023-06 |
| Final holdout | 2023-07 to 2023-12, scored once, after the champion rule is applied |
| Interval level | 80% |
| Methods | naive, seasonal naive (season 12), Holt-Winters, SARIMA on 6 representative series, LightGBM on per-series lag, rolling and calendar features |
| Champion rule | lowest mean MAE ratio to seasonal naive across the development folds, over the methods scored on all 30 series |
| Metric that decides | MAE, with sMAPE and bias reported beside it |
| Short-history rule | fewer than 12 months of history: naive; 12 to 23 months: seasonal naive; Holt-Winters needs 24; SARIMA needs 30. Every fallback is flagged in the outputs. |

## Why the holdout matters

The champion is chosen from the development folds alone. The holdout is then
opened once. If the champion had been chosen after seeing the holdout, that
number would no longer be a clean test and this file would say so.

## What would make the project fail its own standard

- Any feature that uses a month at or after the forecast origin.
- Any scaler, fill value or group label fitted after the origin.
- Reporting an error metric without its bias, or a coverage without its width.
- Quietly dropping a series that could not be fitted.
