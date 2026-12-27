"""Rewrite the tables in README.md and report/REPORT.md from outputs/. python tools/sync_numbers.py [--check]

Three tables quote numbers: the five-method backtest comparison, the interval evaluation, and the
holdout comparison in the two-page report. Each is rebuilt from the CSV the pipeline writes, so a
stale number in prose fails `--check` instead of surviving into a hand-in.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
README = ROOT / "README.md"
REPORT = ROOT / "report" / "REPORT.md"


def fmt(value, digits=2):
    return f"{value:,.{digits}f}"


def backtest_table() -> str:
    metrics = pd.read_csv(OUT / "backtest_metrics.csv")
    overall = metrics[metrics["level"] == "method_overall"].copy()
    by_fold = metrics[metrics["level"] == "method_fold"].copy()
    lines = ["| Method | Series scored | MAE | sMAPE | Bias | MAE ratio to seasonal naive | Best fold | Worst fold |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    names = {"holt_winters": "Holt-Winters", "lightgbm": "LightGBM", "sarima": "SARIMA",
             "seasonal_naive": "Seasonal naive", "naive": "Naive"}
    order = ["holt_winters", "lightgbm", "sarima", "seasonal_naive", "naive"]
    for method in order:
        row = overall[overall["method"] == method]
        if row.empty:
            continue
        row = row.iloc[0]
        folds = by_fold[by_fold["method"] == method]["mae_ratio_to_seasonal_naive"]
        name = names[method]
        if method == "holt_winters":
            name = f"**{name}**"
        ratio = f"**{fmt(row['mae_ratio_to_seasonal_naive'], 3)}**" if method == "holt_winters" else fmt(row["mae_ratio_to_seasonal_naive"], 3)
        lines.append(
            f"| {name} | {int(row['n_series'])} | {fmt(row['mae'])} | {fmt(row['smape'])} | "
            f"{fmt(row['bias'])} | {ratio} | {fmt(folds.min(), 3)} | {fmt(folds.max(), 3)} |"
        )
    return "\n".join(lines)


def interval_table() -> str:
    table = pd.read_csv(OUT / "interval_evaluation.csv")
    names = {"holt_winters": "Holt-Winters", "lightgbm": "LightGBM", "naive": "Naive",
             "seasonal_naive": "Seasonal naive", "sarima": "SARIMA"}
    lines = ["| Method | Window | n | Coverage | Mean width (units) | Mean width as share of level |",
             "| --- | --- | --- | --- | --- | --- |"]
    backtest = table[table["window"] == "backtest"].sort_values("mean_width")
    for _, row in backtest.iterrows():
        lines.append(f"| {names.get(row['method'], row['method'])} | backtest | {int(row['n'])} | "
                     f"{row['coverage']:.3f} | {fmt(row['mean_width'], 1)} | {row['mean_width_rel']:.3f} |")
    holdout = table[table["window"] == "holdout"]
    for _, row in holdout.iterrows():
        lines.append(f"| **{names.get(row['method'], row['method'])}** | **holdout** | {int(row['n'])} | "
                     f"**{row['coverage']:.3f}** | **{fmt(row['mean_width'], 1)}** | {row['mean_width_rel']:.3f} |")
    return "\n".join(lines)


def holdout_table() -> str:
    summary = pd.read_csv(OUT / "holdout_summary.csv")
    champ = summary[summary["method"] != "seasonal_naive"].iloc[0]
    bench = summary[summary["method"] == "seasonal_naive"].iloc[0]
    better = 100 * (1 - champ["mae"] / bench["mae"])
    return "\n".join([
        "| Method | MAE (units per series-month) | vs your current method | Bias |",
        "| --- | --- | --- | --- |",
        f"| **{champ['method'].replace('_', '-').title()} (recommended)** | **{fmt(champ['mae'])}** | "
        f"**{better:.0f}% better** | {fmt(champ['bias'])} (forecasts low) |",
        f"| Copy last year's number (seasonal naive) | {fmt(bench['mae'])} | — | {fmt(bench['bias'])} |",
        "",
        "Both rows are the one-time holdout (2023-07 to 2023-12). The five-method comparison on the",
        "development folds, including LightGBM, SARIMA and the naive benchmark, is the backtest table",
        "in `README.md`; it is a different window and the two are never mixed here.",
    ])


def replace(path: Path, marker: str, block: str) -> str:
    text = path.read_text(encoding="utf-8")
    start = text.index(f"<!-- {marker} -->")
    end = text.index(f"<!-- /{marker} -->")
    new = f"<!-- {marker} -->\n{block}\n<!-- /{marker} -->"
    return text[:start] + new + text[end + len(f"<!-- /{marker} -->"):]


def main() -> None:
    blocks = {"BACKTEST_TABLE": backtest_table(), "INTERVAL_TABLE": interval_table()}
    changed = []
    for marker, block in blocks.items():
        current = README.read_text(encoding="utf-8")
        updated = replace(README, marker, block)
        if updated != current:
            changed.append(f"README.md:{marker}")
            if not args.check:
                README.write_text(updated, encoding="utf-8")
    current = REPORT.read_text(encoding="utf-8")
    updated = replace(REPORT, "HOLDOUT_TABLE", holdout_table())
    if updated != current:
        changed.append("report/REPORT.md:HOLDOUT_TABLE")
        if not args.check:
            REPORT.write_text(updated, encoding="utf-8")
    if args.check and changed:
        print("stale tables: " + ", ".join(changed))
        sys.exit(1)
    print("tables rebuilt from outputs/" if not args.check else "every table matches outputs/")
    if not args.check:
        for marker, block in blocks.items():
            print(f"\n--- {marker} ---\n{block}")
        print(f"\n--- HOLDOUT_TABLE ---\n{holdout_table()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    main()
