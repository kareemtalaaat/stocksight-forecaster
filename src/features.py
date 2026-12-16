"""Per-series lag, rolling and calendar features that only use the past.

Every feature for a forecast origin m is computed from months <= m and nothing
else. The target month is m + h, so the calendar features describe the month
being forecast, which is known at the origin; no other value from m+1 onward is
touched. Lags and rolling statistics are computed inside each series, never
across the stacked table.

`build_supervised` is the only place features are made, so the leakage test can
attack one function instead of the whole pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import HORIZON, LGB_LAGS


def series_row(values: np.ndarray, origin: int, target: int) -> dict:
    """Features for one series, one origin, one target month.

    values: monthly units for this series, NaN before the first sale.
    origin: index of the last month whose data may be used.
    target: index of the month being forecast (origin < target).
    """
    assert target > origin, "the target month must come after the origin"
    history = values[: origin + 1]
    observed = history[~np.isnan(history)]
    feats = {}
    for lag in LGB_LAGS:
        idx = len(history) - lag
        feats[f"lag_{lag}"] = float(history[idx]) if idx >= 0 else np.nan
    for window in (3, 6, 12):
        tail = observed[-window:]
        feats[f"roll_mean_{window}"] = float(np.mean(tail)) if len(tail) else np.nan
        if window == 6:
            feats["roll_std_6"] = float(np.std(tail)) if len(tail) > 1 else np.nan
    feats["history_mean_12"] = (
        float(np.mean(observed[-12:])) if len(observed) else np.nan
    )
    feats["n_history"] = int(len(observed))
    feats["month_of_year"] = int((target % 12) + 1)
    feats["month_sin"] = float(np.sin(2 * np.pi * feats["month_of_year"] / 12))
    feats["month_cos"] = float(np.cos(2 * np.pi * feats["month_of_year"] / 12))
    return feats


FEATURE_COLUMNS = (
    [f"lag_{lag}" for lag in LGB_LAGS]
    + ["roll_mean_3", "roll_mean_6", "roll_mean_12", "roll_std_6", "history_mean_12",
       "n_history", "month_of_year", "month_sin", "month_cos"]
)


def build_supervised(
    wide: pd.DataFrame,
    groups: pd.Series,
    origins: list[int],
    horizon: int = HORIZON,
) -> pd.DataFrame:
    """One row per series, origin and horizon step, with the features above."""
    rows = []
    for series, values in wide.iterrows():
        arr = values.to_numpy(dtype=float)
        for origin in origins:
            for h in range(1, horizon + 1):
                target = origin + h
                if target >= len(arr):
                    continue
                row = series_row(arr, origin, target)
                row.update(
                    {
                        "series": series,
                        "store": series.split("-")[0],
                        "item": series.split("-")[1],
                        "group": groups.get(series, "unknown"),
                        "origin": origin,
                        "h": h,
                        "target_index": target,
                        "y": arr[target],
                    }
                )
                rows.append(row)
    return pd.DataFrame(rows)


def origin_features(wide: pd.DataFrame, groups: pd.Series, origin: int,
                    horizon: int = HORIZON) -> pd.DataFrame:
    """The feature rows a model needs to forecast horizon months after origin."""
    return build_supervised(wide, groups, [origin], horizon)
