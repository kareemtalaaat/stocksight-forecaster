"""One-time holdout evaluation, then the six-month forecast for the planner. The champion method is chosen from the development backtest only, on the mean MAE ratio to seasonal naive across all 30 series. The holdout (2023-07 to 2023-12) is then scored once, and only after that are the models refitted on all 60 months to produce forecast_future.csv for 2024-01 to 2024-06. python -m src.final_forecast"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest import (HORIZON, choose_sarima_series, final_scales, holt_winters,
                          interval_evaluation, naive, sarima_forecast, seasonal_naive, smape,
                          volume_bands)
from src.build_monthly import build_monthly, load_daily, wide_matrix
from src.config import (DEV_MONTHS, FIG_DIR, FUTURE_END, FUTURE_START, HOLDOUT_END,
                        HOLDOUT_START, INTERVAL_LEVEL, MIN_HISTORY_HW, OUT_DIR, TINY_LEVEL)
from src.features import origin_features                                                   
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
    """Quantiles of the standardised error per horizon step, matching the pooling the backtest uses."""
    alpha = (1 - INTERVAL_LEVEL) / 2
    sub = preds[preds["method"] == method]
    return (
        sub.groupby(["h"])["standardised_error"]
        .quantile([alpha, 1 - alpha])
        .unstack()
        .rename(columns={alpha: "q_low", 1 - alpha: "q_high"})
    )


def scale_lookup(preds: pd.DataFrame) -> dict[tuple[str, int, str], float]:
    """(method, h, series) -> scale, from every backtest fold, shrunk toward the volume band."""
    table = final_scales(preds)
    return {(m, int(h), s): float(v) for m, h, s, v in
            zip(table["method"], table["h"], table["series"], table["scale"])}


def band_scale_lookup(preds: pd.DataFrame) -> dict[tuple[str, int, str], float]:
    """(method, h, volume band) -> scale, the fallback for a series the backtest never scored."""
    sub = preds.copy()
    sub["abs_error"] = (sub["forecast"] - sub["actual"]).abs()
    table = sub.groupby(["method", "h", "volume_band"])["abs_error"].mean()
    return {(m, int(h), b): float(v) for (m, h, b), v in table.items()}


def main() -> None:
    daily = load_daily()
    monthly = build_monthly(daily)
    wide = wide_matrix(monthly)
    groups = pd.read_csv(OUT_DIR / "series_groups.csv", index_col=0)["group"]
    metrics = pd.read_csv(OUT_DIR / "backtest_metrics.csv")
    preds = pd.read_csv(OUT_DIR / "backtest_predictions.csv", parse_dates=["target_month"])

    champion = choose_champion(metrics)
    print(f"champion chosen on the development backtest only: {champion}")
    # One set of empirical error quantiles per method, so every method carries its own interval on
    # both windows and the holdout comparison is like for like rather than champion-only. SARIMA keeps
    # its model-based interval, as it does on the backtest.
    # The same bands the backtest used: terciles of each series' mean level in the development window.
    bands = volume_bands(wide, DEV_MONTHS)
    dev_level = wide.iloc[:, :DEV_MONTHS].mean(axis=1)
    scale_bands = pd.Series(np.where(dev_level < TINY_LEVEL, "tiny", bands), index=bands.index)
    preds["scale_band"] = preds["series"].map(scale_bands)
    holdout_methods = [m for m in METHODS_WITH_ALL_SERIES]
    quantiles = {
        m: interval_quantiles(preds, m) for m in holdout_methods if (preds["method"] == m).any()
    }
    quant = quantiles[champion]
    scales = scale_lookup(preds)
    band_scales = band_scale_lookup(preds)

    def scale_for(method: str, h: int, series: str, band: str) -> float:
        return scales.get((method, h, series)) or band_scales[(method, h, band)]
    # LightGBM is fitted once at the last development origin and scored on the holdout for all series.
    # The full matrix is passed because the supervised builder needs the target months to exist; the
    # training rows are filtered to targets at or before the origin, so no holdout actual is learned.
    lgb_holdout = lgb_fit_predict(wide, groups, DEV_MONTHS - 1)
    # The six SARIMA series were chosen on the development window, so scoring them on the holdout
    # leaks nothing; the selection is repeated here only to recover their names.
    sarima_series = choose_sarima_series(wide.iloc[:, :DEV_MONTHS], groups,
                                         wide.columns[DEV_MONTHS - 1])
    print(f"holdout methods: {holdout_methods + ['sarima (6 series)']}")

    dev_columns = wide.columns[:DEV_MONTHS]
    holdout_columns = wide.columns[DEV_MONTHS:DEV_MONTHS + HORIZON]
    assert str(holdout_columns[0].date()) == HOLDOUT_START
    assert str(holdout_columns[-1].date()) == HOLDOUT_END

                                                                   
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
        row_index = list(wide.index).index(series)
        band = bands[series]
        for method in holdout_methods + (["sarima"] if series in sarima_series else []):
            if method == "lightgbm":
                point = lgb_holdout[row_index]
                model_bounds = None
            elif method == "sarima":
                fit = sarima_forecast(history)
                point = np.asarray(fit["point"], dtype=float)
                model_bounds = (fit["lower"], fit["upper"])
            else:
                point = forecast_with(method, history, wide, groups, DEV_MONTHS - 1)
                model_bounds = None
            for h in range(HORIZON):
                low = high = np.nan
                q = quantiles.get(method)
                if model_bounds is not None and model_bounds[0] is not None:
                    low = max(0.0, float(model_bounds[0][h]))
                    high = float(model_bounds[1][h])
                elif q is not None:
                    # rel_error is forecast - actual, so solving for the actual puts the high error
                    # quantile on the lower bound and the low quantile on the upper bound.
                    scale = scale_for(method, h + 1, series, band)
                    # Units sold cannot be negative, so the lower bound stops at zero (round-5
                    # review found negative bounds in this file and in the sample plot).
                    low = max(0.0, point[h] - q.loc[h + 1, "q_high"] * scale)
                    high = point[h] - q.loc[h + 1, "q_low"] * scale
                rows.append(
                    {
                        "method": method, "series": series,
                        "group": groups.get(series, "unknown"),
                        "month": holdout_columns[h], "h": h + 1, "volume_band": band,
                        "actual": actual[h], "forecast": point[h],
                        "lower": low, "upper": high,
                        "abs_error": abs(point[h] - actual[h]),
                        "inside": bool(low <= actual[h] <= high)
                        if (np.isfinite(low) and np.isfinite(high)) else np.nan,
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
                if g["upper"].notna().any() else np.nan,
                "interval_level": INTERVAL_LEVEL,
            }
        )
    holdout_summary = pd.DataFrame(summary)
    holdout_summary.to_csv(OUT_DIR / "holdout_summary.csv", index=False)
    print(holdout_summary.to_string(index=False))

                                                                      
    intervals = pd.read_csv(OUT_DIR / "interval_evaluation.csv")
    intervals = intervals[intervals["window"] != "holdout"]
    # Every method with bounds is reported on the holdout, not only the champion, so the comparison
    # of coverage and width is like for like.
    holdout_rows = []
    for row in holdout_summary.itertuples():
        if not np.isfinite(getattr(row, "mean_width")):
            continue
        holdout_rows.append({
            "method": row.method, "window": "holdout", "n": int(row.n_months),
            "coverage": row.coverage, "mean_width": row.mean_width,
            "mean_width_rel": row.mean_width / max(holdout["actual"].mean(), 1e-9),
            "interval_level": INTERVAL_LEVEL,
        })
    champ_row = holdout_summary[holdout_summary["method"] == champion].iloc[0]
    intervals = pd.concat(
        [
            intervals,
            pd.DataFrame(holdout_rows),
        ],
        ignore_index=True,
    )
    intervals.to_csv(OUT_DIR / "interval_evaluation.csv", index=False)

                                                                                   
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
        # A limited-history series is not forecast by the champion: holt_winters falls back to a
        # seasonal copy, and calling that "holt_winters" in this file would be a mislabel (round-5
        # review). The row carries the method that actually produced the number.
        if variant == "fallback_seasonal_naive":
            method_label = "seasonal_naive"
        elif variant == "fallback_last_value":
            method_label = "last_value"
        else:
            method_label = champion
        quant_for_series = quantiles.get(method_label, quant)
        for h in range(HORIZON):
            future_rows.append(
                {
                    "series": series, "store": series.split("-")[0],
                    "item": series.split("-")[1],
                    "group": groups.get(series, "unknown"),
                    "month": future_columns[h], "h": h + 1,
                    "forecast": float(point[h]),
                    "lower": float(max(0.0, point[h] - quant_for_series.loc[h + 1, "q_high"]
                                        * scale_for(method_label, h + 1, series, bands[series]))),
                    "upper": float(point[h] - quant_for_series.loc[h + 1, "q_low"]
                                   * scale_for(method_label, h + 1, series, bands[series])),
                    "method": method_label,
                    "limited_history": limited,
                    "method_note": variant,
                }
            )
    future = pd.DataFrame(future_rows)
    future.to_csv(OUT_DIR / "forecast_future.csv", index=False)
    print(f"\nforecast_future.csv rows {len(future)} for {future['series'].nunique()} series, "
          f"{future['month'].min():%Y-%m} to {future['month'].max():%Y-%m}")

                                                                
    picks = ["S1-I1", "S5-I6"]
    fig, axes = plt.subplots(len(picks), 1, figsize=(12, 10.5))  # stacked: the report needs a tall chart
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

                                                             
    champ_mae = float(champ_row["mae"])
    sn_mae = float(holdout_summary.loc[holdout_summary["method"] == "seasonal_naive", "mae"].iloc[0])
    gain = 100 * (sn_mae - champ_mae) / sn_mae
    print(f"holdout MAE {champion} {champ_mae:.2f} vs seasonal naive {sn_mae:.2f} "
          f"-> {gain:.1f}% better | bias {(champ_row['bias']):+.2f} "
          f"| coverage {champ_row['coverage']:.3f} | width {champ_row['mean_width']:.1f}")


if __name__ == "__main__":
    main()
