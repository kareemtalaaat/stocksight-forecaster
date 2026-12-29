"""Redraw the fan chart from the saved outputs, at the shape the report needs.

The chart is a rendering of `outputs/forecast_future.csv` (and the monthly history it was
fitted on), so it can be redrawn without refitting anything:

    python tools/make_fan_chart.py

The two panels are stacked so the figure fills the upper part of the report page.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.build_monthly import wide_matrix  # noqa: E402
from src.config import INTERVAL_LEVEL  # noqa: E402

PICKS = ["S1-I1", "S5-I6"]  # highest-volume series, and one that sells a handful of units


def main() -> None:
    wide = wide_matrix(pd.read_csv(ROOT / "data" / "monthly.csv", parse_dates=["month"]))
    future = pd.read_csv(ROOT / "outputs" / "forecast_future.csv", parse_dates=["month"])
    champion = str(future["method"].iloc[0])

    fig, axes = plt.subplots(len(PICKS), 1, figsize=(12, 10.5))
    for ax, series in zip(axes, PICKS):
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
        ax.legend(fontsize=9)
    fig.suptitle("StockSight fan chart: point forecast with the 80% interval")
    fig.tight_layout()
    out = ROOT / "outputs" / "figures" / "fan_chart.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
