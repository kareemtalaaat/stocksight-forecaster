"""Residual diagnostics for the recommended forecast, on the holdout only. python -m src.residual_checks

Coverage and MAE say how big the errors are; they do not say whether the errors are noise. This
step asks the questions a planner would ask about a forecast that is used for safety stock: is the
error the same at one month as at six, does it keep the same sign month after month for a given
series, and is it autocorrelated. Everything is written to outputs/residual_checks.csv and the
report quotes that file rather than a number typed into prose.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox

from src.config import HORIZON, OUT_DIR

METHODS = ("holt_winters", "seasonal_naive")
LABELS = {"holt_winters": "Holt-Winters", "seasonal_naive": "Seasonal naive"}


def series_diagnostics(g: pd.DataFrame) -> dict:
    err = (g.sort_values("h")["forecast"] - g.sort_values("h")["actual"]).to_numpy()
    same_sign = bool(np.all(err >= 0) or np.all(err <= 0))
    if len(err) > 2 and np.std(err) > 0:
        lag1 = float(np.corrcoef(err[:-1], err[1:])[0, 1])
        lb_p = float(acorr_ljungbox(err, lags=[len(err) - 1], return_df=True)["lb_pvalue"].iloc[0])
    else:
        lag1, lb_p = np.nan, np.nan
    return {"same_sign": same_sign, "lag1": lag1, "ljung_box_p": lb_p}


def main() -> None:
    holdout = pd.read_csv(OUT_DIR / "holdout_results.csv")
    rows = []
    for method in METHODS:
        m = holdout[holdout["method"] == method]
        if m.empty:
            continue
        for h, g in m.groupby("h"):
            inside = g["inside"].dropna()
            rows.append({
                "check": "by_horizon", "method": method, "horizon": int(h),
                "value": float((g["forecast"] - g["actual"]).mean()),
                "coverage": float(inside.mean()) if len(inside) else np.nan,
                "mae": float(g["abs_error"].mean()),
                "n_series": int(g["series"].nunique()),
            })
        per_series = [series_diagnostics(g) for _, g in m.groupby("series")]
        lag1 = np.array([d["lag1"] for d in per_series], dtype=float)
        pvals = np.array([d["ljung_box_p"] for d in per_series], dtype=float)
        rows.append({
            "check": "sign_persistence", "method": method, "horizon": HORIZON,
            "value": float(np.mean([d["same_sign"] for d in per_series])),
            "coverage": np.nan, "mae": np.nan, "n_series": len(per_series),
        })
        rows.append({
            "check": "median_lag1_autocorrelation", "method": method, "horizon": HORIZON,
            "value": float(np.nanmedian(lag1)), "coverage": np.nan, "mae": np.nan,
            "n_series": int(np.isfinite(lag1).sum()),
        })
        rows.append({
            "check": "share_series_autocorrelated_p05", "method": method, "horizon": HORIZON,
            "value": float(np.nanmean(pvals < 0.05)) if np.isfinite(pvals).any() else np.nan,
            "coverage": np.nan, "mae": np.nan, "n_series": int(np.isfinite(pvals).sum()),
        })
        rows.append({
            "check": "mean_abs_error_last_horizon", "method": method, "horizon": HORIZON,
            "value": float(m[m["h"] == HORIZON]["abs_error"].mean()),
            "coverage": np.nan, "mae": np.nan, "n_series": int(m["series"].nunique()),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "residual_checks.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
