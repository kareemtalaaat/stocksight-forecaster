"""Three series shown end to end: history, the holdout forecast with its interval, and the actuals.

python -m src.sample_plot

The fan chart shows the future for the whole chain. A planner also needs to see, for a few real
series, how the method behaves where it is easy, where the history is short and where the series is
erratic. The three series are chosen by a rule, not by hand: the highest-volume series in the
holdout, the shortest-history group (G3), and the sparsest group (G5).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.build_monthly import build_monthly, load_daily, wide_matrix
from src.config import DEV_MONTHS, FIG_DIR, HORIZON, INTERVAL_LEVEL, OUT_DIR

PLOT_MONTHS = 24


def choose_series(holdout: pd.DataFrame) -> list[tuple[str, str]]:
    champ = holdout[holdout["method"] == "holt_winters"]
    level = champ.groupby("series")["actual"].mean()
    picks = [("highest volume", str(level.idxmax()))]
    g3 = champ[champ["group"] == "G3"]["series"].unique()
    if len(g3):
        picks.append(("shortest history (G3)", str(sorted(g3)[0])))
    g5 = champ[champ["group"] == "G5"]["series"].unique()
    if len(g5):
        picks.append(("sparsest (G5)", str(sorted(g5)[0])))
    return picks


def main() -> None:
    daily = load_daily()
    wide = wide_matrix(build_monthly(daily))
    holdout = pd.read_csv(OUT_DIR / "holdout_results.csv")
    holdout["month"] = pd.to_datetime(holdout["month"])
    champ = holdout[holdout["method"] == "holt_winters"]
    picks = choose_series(holdout)

    fig, axes = plt.subplots(1, len(picks), figsize=(5.2 * len(picks), 4.0), sharex=False)
    if len(picks) == 1:
        axes = [axes]
    for ax, (label, series) in zip(axes, picks):
        values = wide.loc[series].to_numpy(dtype=float)
        months = [pd.Timestamp(m) for m in wide.columns]
        hist = values[max(0, DEV_MONTHS - PLOT_MONTHS):DEV_MONTHS]
        hist_months = months[max(0, DEV_MONTHS - PLOT_MONTHS):DEV_MONTHS]
        ax.plot(hist_months, hist, color="tab:gray", marker="o", ms=3, label="history")
        g = champ[champ["series"] == series].sort_values("h")
        ax.plot(g["month"].tolist(), g["actual"], color="black", marker="o", ms=4, label="actual")
        ax.plot(g["month"].tolist(), g["forecast"], color="tab:blue", marker="o", ms=4,
                label="Holt-Winters")
        ax.fill_between(g["month"].tolist(), g["lower"], g["upper"], color="tab:blue", alpha=0.2,
                        label=f"{int(INTERVAL_LEVEL * 100)}% interval")
        inside = int(g["inside"].sum())
        ax.set_title(f"{series}: {label}\n{inside} of {HORIZON} holdout months inside the interval",
                     fontsize=10)
        ax.set_ylabel("units per month")
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("StockSight: three series through the holdout, forecast made before the period")
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "sample_series.png", dpi=150)
    plt.close(fig)

    rows = []
    for label, series in picks:
        g = champ[champ["series"] == series]
        rows.append({"series": series, "why_chosen": label, "group": g["group"].iloc[0],
                     "holdout_months_inside_interval": int(g["inside"].sum()),
                     "holdout_months": len(g),
                     "mean_actual": float(g["actual"].mean()),
                     "mae": float(g["abs_error"].mean())})
    pd.DataFrame(rows).to_csv(OUT_DIR / "sample_series.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(f"wrote {FIG_DIR / 'sample_series.png'}")


if __name__ == "__main__":
    main()
