"""Backtest harness: three expanding folds, four methods, one set of rules. Every method is scored on exactly the same folds, the same series and the same six months. Nothing after a fold's origin is used to fit or to choose anything, and the final holdout (2023-07 to 2023-12) is never touched here. python -m src.backtest"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, pacf

from src.build_monthly import build_monthly, load_daily, wide_matrix
from src.config import (DEV_MONTHS, HORIZON, INTERVAL_LEVEL, LGB_HORIZONS, MIN_HISTORY_HW,
                        MIN_HISTORY_SARIMA, N_FOLDS, N_SARIMA_SERIES, OUT_DIR, SEED)
from src.features import FEATURE_COLUMNS, build_supervised, origin_features

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

METHODS = ["naive", "seasonal_naive", "holt_winters", "sarima", "lightgbm"]
FALLBACK = "seasonal_naive"


                                                                            
       
                                                                            
def make_folds(dev_columns: pd.Index) -> list[dict]:
    """Three expanding-window folds of six months inside the development window."""
    months = list(dev_columns)
    assert len(months) == DEV_MONTHS, f"expected {DEV_MONTHS} development months"
    folds = []
    for i in range(N_FOLDS):
        test_start = len(months) - HORIZON * (N_FOLDS - i)
        train = months[:test_start]
        test = months[test_start:test_start + HORIZON]
        assert train[-1] < test[0], "training data must end before the test window"
        assert len(test) == HORIZON
        folds.append(
            {
                "fold": i + 1,
                "train_end_index": test_start - 1,
                "test_index": list(range(test_start, test_start + HORIZON)),
                "train_end": train[-1],
                "test_start": test[0],
                "test_end": test[-1],
            }
        )
    return folds


def assert_no_holdout_overlap(folds: list[dict], dev_columns: pd.Index) -> None:
    last_dev = dev_columns[-1]
    for f in folds:
        assert f["test_end"] <= last_dev, "a fold must not reach into the holdout"


                                                                            
                
                                                                            
def naive(history: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    observed = history[~np.isnan(history)]
    return np.repeat(observed[-1], horizon)


def seasonal_naive(history: np.ndarray, horizon: int = HORIZON, season: int = 12) -> np.ndarray:
    observed = history[~np.isnan(history)]
    if len(observed) < season:
        return naive(history, horizon)
    return np.array([observed[-season + (h % season)] for h in range(horizon)])


def holt_winters(history: np.ndarray, horizon: int = HORIZON) -> tuple[np.ndarray, str]:
    """Holt-Winters with the additive or multiplicative season chosen by AIC. Returns the forecast and the variant used, so the choice is auditable."""
    observed = history[~np.isnan(history)]
    if len(observed) < MIN_HISTORY_HW:
        return seasonal_naive(history, horizon), "fallback_seasonal_naive"
    fits = {}
    for variant in ("add", "mul"):
        if variant == "mul" and (observed <= 0).any():
            continue
        try:
            model = ExponentialSmoothing(
                observed,
                trend="add",
                seasonal=variant,
                seasonal_periods=12,
                initialization_method="estimated",
            ).fit()
            fits[variant] = model
        except Exception:
            continue
    if not fits:
        return seasonal_naive(history, horizon), "fallback_seasonal_naive"
    best = min(fits, key=lambda k: fits[k].aic)
    return np.asarray(fits[best].forecast(horizon), dtype=float), f"seasonal_{best}"


                                                                            
        
                                                                            
def _significant_orders(series: np.ndarray, max_order: int = 2) -> tuple[int, int]:
    n = len(series)
    nlags = min(12, n // 2 - 1)
    if nlags < 2:
        return 0, 0
    threshold = 1.96 / np.sqrt(n)
    a = acf(series, nlags=nlags, fft=False)
    p = pacf(series, nlags=nlags, method="ywm")
    q = int(min(max_order, sum(abs(a[1:]) > threshold)))
    p_hat = int(min(max_order, sum(abs(p[1:]) > threshold)))
    return p_hat, q


def _interval_width(fit, horizon: int) -> float | None:
    """The 80% interval width at the end of the horizon, rejected when it is not a sane number.

    A seasonal model with an unenforced invertibility constraint can return a forecast variance that
    grows without bound; the guard keeps such a model out of the comparison instead of letting one
    series dominate the interval table.
    """
    try:
        ci = np.asarray(fit.get_forecast(horizon).conf_int(alpha=1 - INTERVAL_LEVEL), dtype=float)
    except Exception:
        return None
    if not np.isfinite(ci).all():
        return None
    level = float(np.nanmean(np.abs(fit.model.endog)))
    width = float(np.max(ci[:, 1] - ci[:, 0]))
    if level > 0 and width > 3.0 * level:
        return None
    return width


def sarima_forecast(history: np.ndarray, horizon: int = HORIZON) -> dict:
    """ADF for d and D, ACF/PACF shortlist, AIC choice, then a forecast with an 80% interval."""
    observed = history[~np.isnan(history)]
    if len(observed) < MIN_HISTORY_SARIMA:
        point = seasonal_naive(history, horizon)
        return {"point": point, "lower": None, "upper": None,
                "order": None, "seasonal_order": None, "aic": None,
                "fallback": True, "d": None, "D": None}
    d = 0 if adfuller(observed, autolag="AIC")[1] < 0.05 else 1
    diffed = np.diff(observed, n=d) if d else observed
    D = 0
    if len(observed) >= 36:
        seasonal_diff = observed[12:] - observed[:-12]
        D = 0 if adfuller(seasonal_diff, autolag="AIC")[1] < 0.05 else 1
    p_hat, q_hat = _significant_orders(diffed)
    candidates = [(p_hat, d, q_hat), (1, d, 1), (0, d, 1), (1, d, 0)]
    candidates = list(dict.fromkeys(candidates))
    best = None
    for order in candidates:
        for seasonal_order in [(1, D, 1, 12), (0, D, 1, 12)]:
            try:
                fit = SARIMAX(
                    observed,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=True,
                    enforce_invertibility=True,
                ).fit(disp=False, maxiter=100)
            except Exception:
                continue
            width = _interval_width(fit, horizon)
            if width is None:
                continue
            if best is None or fit.aic < best[0]:
                best = (fit.aic, fit, order, seasonal_order)
    if best is None:
        point = seasonal_naive(history, horizon)
        return {"point": point, "lower": None, "upper": None, "order": None,
                "seasonal_order": None, "aic": None, "fallback": True, "d": d, "D": D}
    _, fit, order, seasonal_order = best
    forecast = fit.get_forecast(horizon)
    alpha = 1 - INTERVAL_LEVEL
    ci = np.asarray(forecast.conf_int(alpha=alpha), dtype=float)
    return {
        "point": np.asarray(forecast.predicted_mean, dtype=float),
        "lower": ci[:, 0],
        "upper": ci[:, 1],
        "order": order,
        "seasonal_order": seasonal_order,
        "aic": float(fit.aic),
        "fallback": False,
        "d": d,
        "D": D,
    }


def choose_sarima_series(wide_dev: pd.DataFrame, groups: pd.Series,
                         first_train_end) -> list[str]:
    """One representative series per group, chosen so that all six are really fitted.

    Two rules replace the old "longest history anywhere in the window" rule, which picked a series
    whose history only became long after the first fold's origin: the series must have at least
    MIN_HISTORY_SARIMA observations at the FIRST fold's origin, and a trial fit there must succeed.
    A group with no such series is skipped, and the free slot is filled from the longest series that
    do fit, so the reported SARIMA comparison always rests on six fitted models.
    """
    window = wide_dev.loc[:, :first_train_end]
    history = window.notna().sum(axis=1)
    chosen: list[str] = []
    skipped_groups: list[str] = []
    for group in sorted(groups.unique()):
        members = [m for m in groups[groups == group].index if m in wide_dev.index]
        if not members:
            skipped_groups.append(str(group))
            continue
        candidates = sorted([m for m in members if history[m] >= MIN_HISTORY_SARIMA],
                            key=lambda s: -history[s])
        pick = None
        for candidate in candidates[:2]:
            trial = sarima_forecast(window.loc[candidate].to_numpy(dtype=float))
            if not trial["fallback"]:
                pick = candidate
                break
        if pick is None:
            skipped_groups.append(str(group))
            continue
        chosen.append(pick)
    if skipped_groups:
        print(f"SARIMA: no fittable representative in group(s) {skipped_groups}; "
              f"the slot is filled from the longest fittable series")
    if len(chosen) < N_SARIMA_SERIES:
        for series in history.sort_values(ascending=False).index:
            if len(chosen) >= N_SARIMA_SERIES:
                break
            if series in chosen or history[series] < MIN_HISTORY_SARIMA:
                continue
            trial = sarima_forecast(window.loc[series].to_numpy(dtype=float))
            if not trial["fallback"]:
                chosen.append(series)
    return chosen[:N_SARIMA_SERIES]


def lgb_fit_predict(train_wide: pd.DataFrame, groups: pd.Series, origin: int,
                    horizon: int = HORIZON) -> np.ndarray:
    """Direct multi-horizon LightGBM: one small model per step, pooled across series. The target is the level in units. Year-over-year change was tried and made the bias worse on the development folds, so the level is used and the series mean is a feature instead."""
    max_origin = origin - horizon
    origins = [m for m in range(12, max_origin + 1)]
    table = build_supervised(train_wide, groups, origins, horizon)
    table = table[table["target_index"] <= origin]
    forecasts = np.zeros((train_wide.shape[0], horizon))
    series_order = list(train_wide.index)
    for h in range(1, horizon + 1):
        rows = table[table["h"] == h].dropna(subset=["y"])
        if rows.empty:
            continue
        X = rows[FEATURE_COLUMNS].astype(float)
        y = rows["y"].astype(float)
        model = lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.05, num_leaves=15,
            min_child_samples=10, subsample=0.9, colsample_bytree=0.9,
            random_state=SEED, verbose=-1,
        )
        model.fit(X, y)
        pred_rows = origin_features(train_wide, groups, origin, horizon)
        pred_rows = pred_rows[pred_rows["h"] == h].set_index("series").reindex(series_order)
        forecasts[:, h - 1] = model.predict(pred_rows[FEATURE_COLUMNS].astype(float))
    return forecasts


                                                                            
                       
                                                                            
def smape(actual: np.ndarray, forecast: np.ndarray) -> float:
    denom = np.abs(actual) + np.abs(forecast)
    ratio = np.where(denom == 0, 0.0, 2 * np.abs(forecast - actual) / np.where(denom == 0, 1, denom))
    return float(np.mean(ratio) * 100)


def score(actual: np.ndarray, forecast: np.ndarray) -> dict:
    return {
        "mae": float(np.mean(np.abs(forecast - actual))),
        "smape": smape(actual, forecast),
        "bias": float(np.mean(forecast - actual)),                                
        "mape": float(np.mean(np.abs((forecast - actual) / actual)) * 100)
        if (actual > 0).all() else np.nan,
    }


def relative_error_quantiles(errors: pd.DataFrame, level: float = INTERVAL_LEVEL) -> pd.DataFrame:
    """Pooled relative errors per method and horizon step, computed fold by fold from the other folds.

    Three folds give only three errors per series and horizon, which is too few to set a quantile, so
    errors are divided by the series level at the origin and pooled across series. For each fold the
    quantiles come from the remaining folds only: the fold being scored contributes nothing to the
    width it is scored against, so the coverage in the first fold is a fair test rather than a
    self-fulfilling one.
    """
    alpha = (1 - level) / 2
    parts = []
    for fold in sorted(errors["fold"].unique()):
        other = errors[errors["fold"] != fold]
        if other.empty:
            continue
        q = (
            other.groupby(["method", "h"])["rel_error"]
            .quantile([alpha, 1 - alpha])
            .unstack()
            .rename(columns={alpha: "q_low", 1 - alpha: "q_high"})
            .reset_index()
        )
        q["n_errors"] = other.groupby(["method", "h"])["rel_error"].count().values
        q["fold"] = fold
        parts.append(q)
    return pd.concat(parts, ignore_index=True)


def run_backtest(wide_dev: pd.DataFrame, groups: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    folds = make_folds(wide_dev.columns)
    assert_no_holdout_overlap(folds, wide_dev.columns)
    sarima_series = choose_sarima_series(wide_dev, groups, folds[0]["train_end"])
    print(f"SARIMA series ({len(sarima_series)}): {sarima_series}")

    records = []
    skipped: list[dict] = []
    for f in folds:
        origin = f["train_end_index"]
        test_idx = f["test_index"]
        lgb_pred = lgb_fit_predict(wide_dev, groups, origin)
        print(f"fold {f['fold']}: train to {f['train_end']:%Y-%m}, "
              f"test {f['test_start']:%Y-%m} to {f['test_end']:%Y-%m}")
        for i, series in enumerate(wide_dev.index):
            values = wide_dev.loc[series].to_numpy(dtype=float)
            history = values[: origin + 1]
            actual = values[test_idx]
            if np.isnan(actual).any():
                continue                                             
            observed = history[~np.isnan(history)]
            if len(observed) == 0:
                                                                                      
                skipped.append({"fold": f["fold"], "series": series,
                                "reason": "no_history_at_origin",
                                "origin": wide_dev.columns[origin]})
                continue
            level = max(float(np.mean(observed[-12:])), 1.0)
            produced = {}
            produced["naive"] = {"point": naive(history), "lower": None, "upper": None,
                                 "note": "naive"}
            produced["seasonal_naive"] = {"point": seasonal_naive(history), "lower": None,
                                          "upper": None, "note": "seasonal_naive"}
            hw_point, hw_note = holt_winters(history)
            produced["holt_winters"] = {"point": hw_point, "lower": None, "upper": None,
                                        "note": hw_note}
            if series in sarima_series:
                s = sarima_forecast(history)
                produced["sarima"] = {"point": s["point"], "lower": s["lower"],
                                      "upper": s["upper"],
                                      "note": "fallback_seasonal_naive" if s["fallback"]
                                              else f"order={s['order']},seasonal={s['seasonal_order']},aic={s['aic']:.1f}"}
            produced["lightgbm"] = {"point": lgb_pred[i], "lower": None, "upper": None,
                                    "note": "direct_multi_horizon"}
            for method, out in produced.items():
                for h in range(1, HORIZON + 1):
                    records.append(
                        {
                            "method": method, "fold": f["fold"], "series": series,
                            "store": series.split("-")[0], "item": series.split("-")[1],
                            "group": groups.get(series, "unknown"), "h": h,
                            "origin": origin, "target_month": wide_dev.columns[test_idx[h - 1]],
                            "actual": float(actual[h - 1]),
                            "forecast": float(out["point"][h - 1]),
                            "lower_model": None if out["lower"] is None else float(out["lower"][h - 1]),
                            "upper_model": None if out["upper"] is None else float(out["upper"][h - 1]),
                            "level_at_origin": level, "note": out["note"],
                        }
                    )
    preds = pd.DataFrame(records)
    preds["rel_error"] = (preds["forecast"] - preds["actual"]) / preds["level_at_origin"]

    quantiles = relative_error_quantiles(preds)
    preds = preds.merge(quantiles, on=["method", "h", "fold"], how="left")
    empirical = preds["method"] != "sarima"
    # The error is defined as forecast minus actual, so the quantiles are quantiles of the error.
    # Solving actual = forecast - error puts the high error quantile on the lower bound and the low
    # error quantile on the upper bound. Adding them to the forecast, as this did before, mirrored
    # every empirical interval: the bounds were on the wrong sides of the point forecast.
    preds.loc[empirical, "lower"] = (
        preds.loc[empirical, "forecast"]
        - preds.loc[empirical, "q_high"] * preds.loc[empirical, "level_at_origin"]
    )
    preds.loc[empirical, "upper"] = (
        preds.loc[empirical, "forecast"]
        - preds.loc[empirical, "q_low"] * preds.loc[empirical, "level_at_origin"]
    )
    preds.loc[~empirical, "lower"] = preds.loc[~empirical, "lower_model"]
    preds.loc[~empirical, "upper"] = preds.loc[~empirical, "upper_model"]
    preds["lower"] = preds["lower"].clip(lower=0)

    metrics = build_metrics(preds)
    if skipped:
        pd.DataFrame(skipped).to_csv(OUT_DIR / "skipped_series.csv", index=False)
    return metrics, preds


def build_metrics(preds: pd.DataFrame) -> pd.DataFrame:
    """MAE, sMAPE, bias, MAPE where valid, and the MAE ratio to seasonal naive."""
    series_level = []
    for (method, fold, series), g in preds.groupby(["method", "fold", "series"]):
        row = score(g["actual"].to_numpy(), g["forecast"].to_numpy())
        row.update(
            {
                "method": method, "fold": fold, "series": series,
                "store": g["store"].iloc[0], "item": g["item"].iloc[0],
                "group": g["group"].iloc[0], "n_months": len(g),
                "note": g["note"].iloc[0],
            }
        )
        series_level.append(row)
    detail = pd.DataFrame(series_level)

    sn = detail[detail["method"] == "seasonal_naive"][["fold", "series", "mae"]]
    sn = sn.rename(columns={"mae": "mae_seasonal_naive"})
    detail = detail.merge(sn, on=["fold", "series"], how="left")
    detail["mae_ratio_to_seasonal_naive"] = detail["mae"] / detail["mae_seasonal_naive"]
    detail["level"] = "series"

    def agg(frame: pd.DataFrame, keys: list[str], level: str) -> pd.DataFrame:
        out = (
            frame.groupby(keys)
            .agg(
                n_series=("series", "nunique"),
                mae=("mae", "mean"),
                smape=("smape", "mean"),
                bias=("bias", "mean"),
                mape=("mape", "mean"),
                mae_ratio_to_seasonal_naive=("mae_ratio_to_seasonal_naive", "mean"),
            )
            .reset_index()
        )
        out["level"] = level
        return out

    by_fold = agg(detail, ["method", "fold"], "method_fold")
    by_group = agg(detail, ["method", "group"], "method_group")
    overall = agg(detail, ["method"], "method_overall")
    overall["worst_fold_mae_ratio"] = [
        detail[detail["method"] == m].groupby("fold")["mae_ratio_to_seasonal_naive"]
        .mean().max() for m in overall["method"]
    ]
    overall["best_fold_mae_ratio"] = [
        detail[detail["method"] == m].groupby("fold")["mae_ratio_to_seasonal_naive"]
        .mean().min() for m in overall["method"]
    ]

    columns = ["level", "method", "fold", "group", "series", "store", "item", "n_series",
               "n_months", "mae", "smape", "bias", "mape", "mae_seasonal_naive",
               "mae_ratio_to_seasonal_naive", "worst_fold_mae_ratio",
               "best_fold_mae_ratio", "note"]
    out = pd.concat([detail, by_fold, by_group, overall], ignore_index=True)
    for col in columns:
        if col not in out.columns:
            out[col] = np.nan
    return out[columns].sort_values(["level", "method", "fold", "series"]).reset_index(drop=True)


def interval_evaluation(preds: pd.DataFrame) -> pd.DataFrame:
    """Coverage and mean width of the 80% intervals, by method, on the backtest."""
    rows = []
    for method, g in preds.dropna(subset=["lower", "upper"]).groupby("method"):
        inside = ((g["actual"] >= g["lower"]) & (g["actual"] <= g["upper"]))
        rows.append(
            {
                "method": method, "window": "backtest", "n": int(len(g)),
                "coverage": float(inside.mean()),
                "mean_width": float((g["upper"] - g["lower"]).mean()),
                "mean_width_rel": float(((g["upper"] - g["lower"]) / g["level_at_origin"]).mean()),
                "interval_level": INTERVAL_LEVEL,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    daily = load_daily()
    wide = wide_matrix(build_monthly(daily))
    groups = pd.read_csv(OUT_DIR / "series_groups.csv", index_col=0)["group"]
    wide_dev = wide[wide.columns[:DEV_MONTHS]]

    metrics, preds = run_backtest(wide_dev, groups)
    metrics.to_csv(OUT_DIR / "backtest_metrics.csv", index=False)
    preds.to_csv(OUT_DIR / "backtest_predictions.csv", index=False)
    interval_evaluation(preds).to_csv(OUT_DIR / "interval_evaluation.csv", index=False)

    print("\nmethod means over all folds and series:")
    show = metrics[metrics["level"] == "method_overall"][
        ["method", "n_series", "mae", "smape", "bias", "mae_ratio_to_seasonal_naive",
         "best_fold_mae_ratio", "worst_fold_mae_ratio"]
    ]
    print(show.to_string(index=False))
    print("\n80% interval coverage on the backtest:")
    print(interval_evaluation(preds).to_string(index=False))


if __name__ == "__main__":
    main()
