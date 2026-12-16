"""One-time holdout evaluation, then the six-month forecast for the planner.

The champion method is chosen from the development backtest only, on the mean
MAE ratio to seasonal naive across all 30 series. The holdout (2023-07 to
2023-12) is then scored once, and only after that are the models refitted on all
60 months to produce forecast_future.csv for 2024-01 to 2024-06.

    python -m src.final_forecast
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest import (HORIZON, holt_winters, interval_evaluation, naive,
                          seasonal_naive, smape)
from src.build_monthly import build_monthly, load_daily, wide_matrix
from src.config import (DEV_MONTHS, FIG_DIR, FUTURE_END, FUTURE_START, HOLDOUT_END,
                        HOLDOUT_START, INTERVAL_LEVEL, MIN_HISTORY_HW, OUT_DIR)
from src.features import origin_features  # noqa: F401  (kept for parity with the backtest)
from src.backtest import lgb_fit_predict

METHODS_WITH_ALL_SERIES = ["naive", "seasonal_naive", "holt_winters", "lightgbm"]


def choose_champion(metrics: pd.DataFrame) -> str:
    overall = metrics[
        (metrics["level"] == "method_overall")
        & (metrics["method"].isin(METHODS_WITH_ALL_SERIES))
    ]
    return str(overall.loc[overall["mae_ratio_to_seasonal_naive"].idxmin(), "method"])


def forecast_with(method: str, history: np.ndarray, wide: pd.DataFrame,
                  groups: pd.Series, origin: int) -> np.ndarray:
    if method == "naive":
        return naive(history)
    if method == "seasonal_naive":
        return seasonal_naive(history)
    if method == "holt_winters":
        return holt_winters(history)[0]
    if method == "lightgbm":
        index = list(wide.index).index(history.name) if hasattr(history, "name") else None
        preds = lgb_fit_predict(wide, groups, origin)
        return preds[index]
    raise ValueError(f"unknown method {method}")


def interval_quantiles(preds: pd.DataFrame, method: str) -> pd.DataFrame:
    alpha = (1 - INTERVAL_LEVEL) / 2
    sub = preds[preds["method"] == method]
    return (
        sub.groupby("h")["rel_error"]
        .quantile([alpha, 1 - alpha])
        .unstack()
        .rename(columns={alpha: "q_low", 1 - alpha: "q_high"})
    )


def main() -> None:
    daily = load_daily()
    monthly = build_monthly(daily)
    wide = wide_matrix(monthly)
    groups = pd.read_csv(OUT_DIR / "series_groups.csv", index_col=0)["group"]
    metrics = pd.read_csv(OUT_DIR / "backtest_metrics.csv")
    preds = pd.read_csv(OUT_DIR / "backtest_predictions.csv", parse_dates=["target_month"])

    champion = choose_champion(metrics)
    print(f"champion chosen on the development backtest only: {champion}")
    quant = interval_quantiles(preds, champion)

    dev_columns = wide.columns[:DEV_MONTHS]
    holdout_columns = wide.columns[DEV_MONTHS:DEV_MONTHS + HORIZON]
    assert str(holdout_columns[0].date()) == HOLDOUT_START
    assert str(holdout_columns[-1].date()) == HOLDOUT_END

    # ---------------- one-time holdout evaluation ----------------
    rows = []
    for series in wide.index:
        values = wide.loc[series].to_numpy(dtype=float)
        history = values[:DEV_MONTHS]
        observed = history[~np.isnan(history)]
        actual = values[DEV_MONTHS:DEV_MONTHS + HORIZON]
        if len(observed) == 0 or np.isnan(actual).any():
            continue
        level = max(float(np.mean(observed[-12:])), 1.0)
        limited = len(observed) < MIN_HISTORY_HW
        for method in (champion, "seasonal_naive"):
            point = forecast_with(method, history, wide, groups, DEV_MONTHS - 1)
            for h in range(HORIZON):
                low = high = np.nan
                if method == champion:
                    low = point[h] + quant.loc[h + 1, "q_low"] * level
                    high = point[h] + quant.loc[h + 1, "q_high"] * level
                rows.append(
                    {
                        "method": method, "series": series,
                        "group": groups.get(series, "unknown"),
                        "month": holdout_columns[h], "h": h + 1,
                        "actual": actual[h], "forecast": point[h],
                        "lower": low, "upper": high,
                        "abs_error": abs(point[h] - actual[h]),
                        "inside": bool(low <= actual[h] <= high) if method == champion else np.nan,
                        "limited_history": limited,
                    }
                )
    holdout = pd.DataFrame(rows)
    holdout.to_csv(OUT_DIR / "holdout_results.csv", index=False)

    summary = []
    for method, g in holdout.groupby("method"):
        inside = g["inside"].dropna()
        summary.append(
            {
                "window": "holdout", "method": method, "n_series": g["series"].nunique(),
                "n_months": len(g), "mae": float(g["abs_error"].mean()),
                "bias": float((g["forecast"] - g["actual"]).mean()),
                "smape": smape(g["actual"].to_numpy(), g["forecast"].to_numpy()),
                "coverage": float(inside.mean()) if len(inside) else np.nan,
                "mean_width": float((g["upper"] - g["lower"]).dropna().mean())
                if method == champion else np.nan,
                "interval_level": INTERVAL_LEVEL,
            }
        )
    holdout_summary = pd.DataFrame(summary)
    holdout_summary.to_csv(OUT_DIR / "holdout_summary.csv", index=False)
    print(holdout_summary.to_string(index=False))

    # append the holdout interval rows to the interval evaluation file
    intervals = pd.read_csv(OUT_DIR / "interval_evaluation.csv")
    intervals = intervals[intervals["window"] != "holdout"]
    champ_row = holdout_summary[holdout_summary["method"] == champion].iloc[0]
    intervals = pd.concat(
        [
            intervals,
            pd.DataFrame(
                [
                    {
                        "method": champion, "window": "holdout",
                        "n": int(champ_row["n_months"]),
                        "coverage": champ_row["coverage"],
                        "mean_width": champ_row["mean_width"],
                        "mean_width_rel": champ_row["mean_width"]
                        / max(holdout["actual"].mean(), 1e-9),
                        "interval_level": INTERVAL_LEVEL,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    intervals.to_csv(OUT_DIR / "interval_evaluation.csv", index=False)

    # ---------------- refit on all 60 months, forecast the future ----------------
    future_columns = pd.date_range(FUTURE_START, FUTURE_END, freq="MS")
    assert len(future_columns) == HORIZON
    future_rows = []
    for series in wide.index:
        values = wide.loc[series].to_numpy(dtype=float)
        observed = values[~np.isnan(values)]
        level = max(float(np.mean(observed[-12:])), 1.0)
        point, variant = holt_winters(values) if champion == "holt_winters" else (
            forecast_with(champion, values, wide, groups, len(values) - 1), champion)
        limited = len(observed) < MIN_HISTORY_HW
        for h in range(HORIZON):
            future_rows.append(
                {
                    "series": series, "store": series.split("-")[0],
                    "item": series.split("-")[1],
                    "group": groups.get(series, "unknown"),
                    "month": future_columns[h], "h": h + 1,
                    "forecast": float(point[h]),
                    "lower": float(max(0.0, point[h] + quant.loc[h + 1, "q_low"] * level)),
                    "upper": float(point[h] + quant.loc[h + 1, "q_high"] * level),
                    "method": champion,
                    "limited_history": limited,
                    "method_note": variant,
                }
            )
    future = pd.DataFrame(future_rows)
    future.to_csv(OUT_DIR / "forecast_future.csv", index=False)
    print(f"\nforecast_future.csv rows {len(future)} for {future['series'].nunique()} series, "
          f"{future['month'].min():%Y-%m} to {future['month'].max():%Y-%m}")

    # ---------------- fan chart for two series ----------------
    picks = ["S1-I1", "S5-I6"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, series in zip(axes, picks):
        hist = wide.loc[series].dropna()
        fut = future[future["series"] == series]
        ax.plot(hist.index, hist.values, color="black", linewidth=1.4, label="actual")
        ax.plot(fut["month"], fut["forecast"], color="tab:blue", linewidth=1.8,
                marker="o", markersize=3, label=f"{champion} forecast")
        ax.fill_between(fut["month"], fut["lower"], fut["upper"], color="tab:blue",
                        alpha=0.25, label=f"{int(INTERVAL_LEVEL * 100)}% interval")
        ax.set_title(f"{series}: history and 6-month forecast")
        ax.set_xlabel("month")
        ax.set_ylabel("units sold")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("StockSight fan chart: point forecast with the 80% interval")
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fan_chart.png", dpi=150)
    plt.close(fig)

    # ---------------- the planner's numbers ----------------
    champ_mae = float(champ_row["mae"])
    sn_mae = float(holdout_summary.loc[holdout_summary["method"] == "seasonal_naive", "mae"].iloc[0])
    gain = 100 * (sn_mae - champ_mae) / sn_mae
    print(f"holdout MAE {champion} {champ_mae:.2f} vs seasonal naive {sn_mae:.2f} "
          f"-> {gain:.1f}% better | bias {(champ_row['bias']):+.2f} "
          f"| coverage {champ_row['coverage']:.3f} | width {champ_row['mean_width']:.1f}")


if __name__ == "__main__":
    main()
