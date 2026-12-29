"""Rewrite the tables in README.md and report/REPORT.md from outputs/. python tools/sync_numbers.py [--check]

Three tables quote numbers: the five-method backtest comparison, the interval evaluation, and the
holdout comparison in the two-page report. Each is rebuilt from the CSV the pipeline writes, so a
stale number in prose fails `--check` instead of surviving into a hand-in.
"""

from __future__ import annotations

import argparse
import re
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
    champ = summary[summary["method"] == "holt_winters"].iloc[0]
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


def report_comparison_table() -> str:
    """The two-page report's comparison table: development MAE, the one-time holdout MAE and coverage."""
    metrics = pd.read_csv(OUT / "backtest_metrics.csv")
    overall = metrics[metrics["level"] == "method_overall"]
    hold = pd.read_csv(OUT / "holdout_summary.csv")
    names = {"holt_winters": "Holt-Winters", "lightgbm": "LightGBM", "sarima": "SARIMA",
             "seasonal_naive": "Seasonal naive", "naive": "Naive"}
    order = ["holt_winters", "lightgbm", "sarima", "seasonal_naive", "naive"]
    lines = ["| Method | Series | Dev MAE | Holdout MAE | Holdout coverage |",
             "| --- | --- | --- | --- | --- |"]
    for method in order:
        dev = overall[overall["method"] == method]
        ho = hold[hold["method"] == method]
        if dev.empty or ho.empty:
            continue
        dev, ho = dev.iloc[0], ho.iloc[0]
        name = names[method]
        if method == "holt_winters":
            name = f"**{name} (selected)**"
        lines.append(f"| {name} | {int(ho['n_series'])} | {fmt(dev['mae'])} | {fmt(ho['mae'])} | "
                     f"{ho['coverage']:.3f} |")
    return "\n".join(lines)


def method_table() -> str:
    """The five-method development comparison, compact, for the two-page report."""
    metrics = pd.read_csv(OUT / "backtest_metrics.csv")
    overall = metrics[metrics["level"] == "method_overall"]
    names = {"holt_winters": "Holt-Winters", "lightgbm": "LightGBM", "sarima": "SARIMA",
             "seasonal_naive": "Seasonal naive", "naive": "Naive"}
    order = ["holt_winters", "lightgbm", "sarima", "seasonal_naive", "naive"]
    lines = ["| Method | Series scored | MAE | sMAPE | Bias | MAE ratio to seasonal naive |",
             "| --- | --- | --- | --- | --- | --- |"]
    for method in order:
        row = overall[overall["method"] == method]
        if row.empty:
            continue
        row = row.iloc[0]
        name = names[method]
        if method == "holt_winters":
            name = f"**{name}**"
        lines.append(f"| {name} | {int(row['n_series'])} | {fmt(row['mae'])} | {fmt(row['smape'])} | "
                     f"{row['bias']:+.2f} | {row['mae_ratio_to_seasonal_naive']:.3f} |")
    return "\n".join(lines)


def group_table() -> str:
    metrics = pd.read_csv(OUT / "backtest_metrics.csv")
    profiles = pd.read_csv(OUT / "cluster_profiles.csv")
    groups = metrics[(metrics["level"] == "method_group") & (metrics["method"] == "holt_winters")]
    lines = ["| Group | Series | Profile | HW MAE | HW bias | HW ratio |",
             "| --- | --- | --- | --- | --- | --- |"]
    for _, row in groups.sort_values("group").iterrows():
        prof = profiles[profiles["group"] == row["group"]]
        profile = str(prof["profile"].iloc[0]) if len(prof) else ""
        ratio = row["mae_ratio_to_seasonal_naive"]
        shown = f"**{ratio:.3f}**" if ratio < 0.4 else f"{ratio:.3f}"
        lines.append(f"| {row['group']} | {int(row['n_series'])} | {profile} | "
                     f"{fmt(row['mae'])} | {row['bias']:+.2f} | {shown} |")
    return "\n".join(lines)


def holdout_detail_table() -> str:
    hold = pd.read_csv(OUT / "holdout_summary.csv")
    names = {"holt_winters": "Holt-Winters", "seasonal_naive": "Seasonal naive"}
    lines = ["| Method | Series | Months | MAE | Bias | sMAPE | Coverage | Mean width |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, row in hold.iterrows():
        name = names.get(row["method"], row["method"])
        bold = row["method"] == "holt_winters"
        cov = f"{row['coverage']:.3f}" if pd.notna(row["coverage"]) else "—"
        width = fmt(row["mean_width"], 1) if pd.notna(row["mean_width"]) else "—"
        cells = [f"{int(row['n_series'])}", f"{int(row['n_months'])}", fmt(row["mae"]),
                 f"{row['bias']:+.2f}", fmt(row["smape"]), cov, width]
        if bold:
            name = f"**{name}**"
            cells = [f"**{c}**" if i in (2, 3) else c for i, c in enumerate(cells)]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def group_gain_table() -> str:
    metrics = pd.read_csv(OUT / "backtest_metrics.csv")
    profiles = pd.read_csv(OUT / "cluster_profiles.csv")
    groups = metrics[(metrics["level"] == "method_group") & (metrics["method"] == "holt_winters")]
    lines = ["| Group | Series | What it looks like | Better than your current method by |",
             "| --- | --- | --- | --- |"]
    for _, row in groups.sort_values("group").iterrows():
        gain = 100 * (1 - row["mae_ratio_to_seasonal_naive"])
        if gain <= 0.5:
            shown = "no gain: falls back to your method"
        else:
            shown = f"{gain:.0f}%"
        prof = profiles[profiles["group"] == row["group"]]
        profile = str(prof["profile"].iloc[0]) if len(prof) else ""
        lines.append(f"| {row['group']} | {int(row['n_series'])} | {profile} | {shown} |")
    return "\n".join(lines)


def runtime_table() -> str:
    table = pd.read_csv(OUT / "runtime.csv")
    lines = ["| Step | What it does | Seconds |", "| --- | --- | --- |"]
    for _, row in table.iterrows():
        name = "**Total**" if row["step"] == "TOTAL" else f"`{row['step']}`"
        lines.append(f"| {name} | {row['label']} | {row['seconds']:.1f} |")
    return "\n".join(lines)


def residual_table() -> str:
    res = pd.read_csv(OUT / "residual_checks.csv")
    hw = res[(res["method"] == "holt_winters") & (res["check"] == "by_horizon")]
    lines = ["| Months ahead | Mean error (units) | 80% interval coverage | MAE |",
             "| --- | --- | --- | --- |"]
    for _, row in hw.sort_values("horizon").iterrows():
        lines.append(f"| {int(row['horizon'])} | {row['value']:+.2f} | {row['coverage']:.3f} | "
                     f"{fmt(row['mae'])} |")
    return "\n".join(lines)


def residual_summary_table() -> str:
    res = pd.read_csv(OUT / "residual_checks.csv")
    names = {"holt_winters": "Holt-Winters", "seasonal_naive": "Seasonal naive"}
    checks = [("sign_persistence", "Series whose six holdout errors all keep the same sign"),
              ("median_lag1_autocorrelation", "Median lag-1 autocorrelation of the six errors"),
              ("share_series_autocorrelated_p05", "Series whose errors are autocorrelated (Ljung-Box, p < 0.05)")]
    lines = ["| Check | Holt-Winters | Seasonal naive |", "| --- | --- | --- |"]
    for key, label in checks:
        vals = {}
        for method in ("holt_winters", "seasonal_naive"):
            row = res[(res["check"] == key) & (res["method"] == method)]
            vals[method] = float(row["value"].iloc[0]) if len(row) else float("nan")
        if key == "median_lag1_autocorrelation":
            cells = [f"{vals[m]:+.3f}" for m in ("holt_winters", "seasonal_naive")]
        else:
            cells = [f"{100 * vals[m]:.0f}%" for m in ("holt_winters", "seasonal_naive")]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def sample_table() -> str:
    table = pd.read_csv(OUT / "sample_series.csv")
    lines = ["| Series | Why it is shown | Group | Holdout months inside the interval | Mean actual | MAE |",
             "| --- | --- | --- | --- | --- | --- |"]
    for _, row in table.iterrows():
        lines.append(f"| {row['series']} | {row['why_chosen']} | {row['group']} | "
                     f"{int(row['holdout_months_inside_interval'])} of {int(row['holdout_months'])} | "
                     f"{fmt(row['mean_actual'])} | {fmt(row['mae'])} |")
    return "\n".join(lines)


def tokens() -> dict[str, str]:
    """Every number quoted in prose, computed from outputs/. A key that is missing from the text is
    harmless; a token in the text with no value here is an error."""
    hold = pd.read_csv(OUT / "holdout_summary.csv")
    champ = hold[hold["method"] == "holt_winters"].iloc[0]
    bench = hold[hold["method"] == "seasonal_naive"].iloc[0]
    intervals = pd.read_csv(OUT / "interval_evaluation.csv")
    bt = intervals[(intervals["window"] == "backtest") & (intervals["method"] == "holt_winters")]
    metrics = pd.read_csv(OUT / "backtest_metrics.csv")
    overall = metrics[(metrics["level"] == "method_overall") & (metrics["method"] == "holt_winters")].iloc[0]
    lgb = metrics[(metrics["level"] == "method_overall") & (metrics["method"] == "lightgbm")].iloc[0]
    per_series = metrics[metrics["level"] == "series"]
    hw_series = per_series[per_series["method"] == "holt_winters"]
    lgb_series = per_series[per_series["method"] == "lightgbm"]
    hw_int_backtest = bt.iloc[0]
    res = pd.read_csv(OUT / "residual_checks.csv")

    def res_value(check: str, method: str = "holt_winters") -> float:
        row = res[(res["check"] == check) & (res["method"] == method)]
        return float(row["value"].iloc[0])

    def horizon_value(check: str, h: int) -> float:
        row = res[(res["check"] == check) & (res["method"] == "holt_winters") & (res["horizon"] == h)]
        return float(row["value"].iloc[0])

    sarima = metrics[(metrics["level"] == "method_overall") & (metrics["method"] == "sarima")].iloc[0]
    sn_bt = metrics[(metrics["level"] == "method_overall") & (metrics["method"] == "seasonal_naive")].iloc[0]
    folds = metrics[(metrics["level"] == "method_fold") & (metrics["method"] == "holt_winters")]
    lgb_folds = metrics[(metrics["level"] == "method_fold") & (metrics["method"] == "lightgbm")]
    g3 = metrics[(metrics["level"] == "method_group") & (metrics["method"] == "holt_winters")
                 & (metrics["group"] == "G3")].iloc[0]
    sarima_int = intervals[(intervals["window"] == "backtest") & (intervals["method"] == "sarima")].iloc[0]
    stability = pd.read_csv(OUT / "cluster_stability.csv").iloc[0]
    selection = pd.read_csv(OUT / "cluster_selection.csv")
    sample = pd.read_csv(OUT / "sample_series.csv")
    plaus = pd.read_csv(OUT / "interval_plausibility.csv")
    before = pd.read_csv(OUT / "interval_baseline_round3.csv")
    lgb_hold = intervals[(intervals["window"] == "holdout") & (intervals["method"] == "lightgbm")].iloc[0]
    hw_before = before[(before["method"] == "holt_winters")].iloc[0]
    monthly = pd.read_csv(OUT.parent / "data" / "monthly.csv")
    i5_months = int(monthly[monthly["item"] == "I5"].groupby("series")["month"].count().max())
    g3_row = per_series[(per_series["method"] == "holt_winters") & (per_series["series"] == "S1-I5")]
    g3_months = int(metrics[(metrics["level"] == "series") & (metrics["series"] == "S1-I5")
                            & (metrics["fold"] == 3)]["n_months"].max())
    sample_rows = pd.read_csv(OUT / "sample_series.csv")
    s5_inside = int(sample_rows[sample_rows["series"] == "S5-I6"]["holdout_months_inside_interval"].iloc[0])
    monthly_rows = len(monthly)
    lgb_before = before[(before["method"] == "lightgbm")].iloc[0]
    high = plaus[plaus["volume_band"] == "high"]
    lgb_h2_high = plaus[(plaus["method"] == "lightgbm") & (plaus["h"] == 2)
                        & (plaus["volume_band"] == "high")].iloc[0]
    runtime = pd.read_csv(OUT / "runtime.csv")
    others = hold[(hold["method"] != "holt_winters") & (hold["n_series"] >= 30)]
    best_other = others.sort_values("mae").iloc[0]
    gap = 100 * (1 - champ["mae"] / bench["mae"])
    return {
        "mae_hw": fmt(champ["mae"]),
        "mae_sn": fmt(bench["mae"]),
        "bias_hw": f"{champ['bias']:+.2f}",
        "bias_sn": f"{bench['bias']:+.2f}",
        "bias_hw_abs": fmt(abs(champ["bias"]), 1),
        "bias_sn_abs": fmt(abs(bench["bias"]), 1),
        "gap_pct": f"{gap:.0f}%",
        "gap_units": fmt(bench["mae"] - champ["mae"], 1),
        "cov_hw_holdout": f"{champ['coverage']:.3f}",
        "cov_hw_holdout_pct": f"{100 * champ['coverage']:.0f}%",
        "cov_sn_holdout_pct": f"{100 * bench['coverage']:.0f}%",
        "width_hw": fmt(champ["mean_width"], 1),
        "width_sn": fmt(bench["mean_width"], 1),
        "width_share_hw": f"{100 * champ['mean_width'] / hold['n_months'].sum():.0f}",
        "width_share_pct": f"{100 * intervals[(intervals['window'] == 'holdout') & (intervals['method'] == 'holt_winters')]['mean_width_rel'].iloc[0]:.0f}%",
        "cov_hw_backtest": f"{bt['coverage'].iloc[0]:.3f}",
        "ratio_hw": f"{overall['mae_ratio_to_seasonal_naive']:.3f}",
        "ratio_lgb": f"{lgb['mae_ratio_to_seasonal_naive']:.3f}",
        "mae_lgb": fmt(lgb["mae"]),
        "smape_lgb": fmt(lgb["smape"], 1),
        "median_ratio": f"{hw_series['mae_ratio_to_seasonal_naive'].median():.3f}",
        "rows_beating_sn": f"{int((hw_series['mae_ratio_to_seasonal_naive'] < 1).sum())} of {len(hw_series)}",
        "median_ratio_lgb": f"{lgb_series['mae_ratio_to_seasonal_naive'].median():.3f}",
        "rows_beating_sn_lgb": f"{int((lgb_series['mae_ratio_to_seasonal_naive'] < 1).sum())} of {len(lgb_series)}",
        "monthly_rows": f"{monthly_rows:,}",
        "i5_months": str(i5_months),
        "g3_months": str(g3_months),
        "s5_inside": str(s5_inside),
        "cov_hw_backtest_pct": f"{100 * hw_int_backtest['coverage']:.1f}%",
        "median_ratio_lgb": f"{lgb_series['mae_ratio_to_seasonal_naive'].median():.3f}",
        "rows_beating_sn_lgb": (f"{int((lgb_series['mae_ratio_to_seasonal_naive'] < 1).sum())} "
                                f"of {len(lgb_series)}"),
        "cov_hw_backtest_pct": f"{100 * hw_int_backtest['coverage']:.1f}%",
        "mae_sarima": fmt(sarima["mae"]),
        "bias_sarima": f"{sarima['bias']:+.2f}",
        "ratio_sarima": f"{sarima['mae_ratio_to_seasonal_naive']:.3f}",
        "width_sarima": fmt(sarima_int["mean_width"], 1),
        "cov_sarima_pct": f"{100 * sarima_int['coverage']:.1f}%",
        "n_sarima": f"{int(sarima_int['n'])}",
        "ratio_hw_fold_min": f"{folds['mae_ratio_to_seasonal_naive'].min():.3f}",
        "ratio_hw_fold_max": f"{folds['mae_ratio_to_seasonal_naive'].max():.3f}",
        "ratio_lgb_fold3": f"{lgb_folds.loc[lgb_folds['fold'].idxmax(), 'mae_ratio_to_seasonal_naive']:.3f}",
        "mae_sn_backtest": fmt(sn_bt["mae"]),
        "g3_mae": fmt(g3["mae"]),
        "g3_ratio": f"{g3['mae_ratio_to_seasonal_naive']:.3f}",
        "holdout_best_other": f"{best_other['method'].replace('_', '-')} at {fmt(best_other['mae'])}",
        "runtime_total": f"{runtime[runtime['step'] == 'TOTAL']['seconds'].iloc[0]:.0f} s",
        "bias_h1": f"{horizon_value('by_horizon', 1):+.2f}",
        "bias_h6": f"{horizon_value('by_horizon', 6):+.2f}",
        "sign_persistence_pct": f"{100 * res_value('sign_persistence'):.0f}%",
        "lag1_median": f"{res_value('median_lag1_autocorrelation'):+.3f}",
        "autocorr_share_pct": f"{100 * res_value('share_series_autocorrelated_p05'):.0f}%",
        "stability_ari": f"{stability['stability_ari']:.3f}",
        "chosen_k": f"{int(stability['chosen_k'])}",
        "silhouettes": ", ".join(f"{v:.3f}" for v in selection["silhouette"]),
        "k_range": f"{int(selection['k'].min())} to {int(selection['k'].max())}",
        "width_hw_before": fmt(hw_before["mean_width"], 1),
        "cov_hw_before_pct": f"{100 * hw_before['coverage']:.1f}%",
        "width_lgb_before": fmt(lgb_before["mean_width"], 1),
        "cov_lgb_before_pct": f"{100 * lgb_before['coverage']:.1f}%",
        "share_lgb_before": f"{lgb_before['mean_width_rel']:.3f}",
        "width_lgb_holdout": fmt(lgb_hold["mean_width"], 1),
        "cov_lgb_holdout_pct": f"{100 * lgb_hold['coverage']:.1f}%",
        "high_band_max": f"{high['mean_width_rel'].max():.3f}",
        "high_band_max_method": str(high.loc[high['mean_width_rel'].idxmax(), 'method']).replace('_', '-'),
        "lgb_h2_high": f"{lgb_h2_high['mean_width_rel']:.3f}",
        "sample_low_inside": f"{int(sample['holdout_months_inside_interval'].min())} of {int(sample['holdout_months'].max())}",
    }


TOKEN_RE = re.compile(r"\{\{([a-z0-9_]+)\}\}")


def apply_tokens(text: str, values: dict[str, str], where: str) -> str:
    def sub(match):
        key = match.group(1)
        if key not in values:
            raise KeyError(f"{where}: no generated value for token {{{{{key}}}}}")
        return values[key]

    return TOKEN_RE.sub(sub, text)


def replace_text(text: str, marker: str, block: str, where: str) -> str:
    try:
        start = text.index(f"<!-- {marker} -->")
        end = text.index(f"<!-- /{marker} -->")
    except ValueError as exc:
        raise KeyError(f"{where}: marker missing") from exc
    new = f"<!-- {marker} -->\n{block}\n<!-- /{marker} -->"
    return text[:start] + new + text[end + len(f"<!-- /{marker} -->"):]


def main() -> None:
    blocks = {
        "BACKTEST_TABLE": backtest_table(),
        "METHOD_TABLE": method_table(),
        "REPORT_COMPARISON_TABLE": report_comparison_table(),
        "INTERVAL_TABLE": interval_table(),
        "GROUP_TABLE": group_table(),
        "RESIDUAL_TABLE": residual_table(),
        "RESIDUAL_SUMMARY_TABLE": residual_summary_table(),
        "SAMPLE_TABLE": sample_table(),
        "HOLDOUT_DETAIL_TABLE": holdout_detail_table(),
        "GROUP_GAIN_TABLE": group_gain_table(),
    }
    values = tokens()
    # The documents carry numbers, not tokens, so a pipeline re-run can leave a stale number behind
    # with nothing to notice it. This snapshot is what --check compares against.
    import json
    snapshot = OUT / "token_values.json"
    if args.check and snapshot.exists():
        old_values = json.loads(snapshot.read_text())
        drifted = [f"{k}: documents carry {old_values.get(k)!r}, outputs now give {v!r}"
                   for k, v in values.items() if old_values.get(k) != v]
        if drifted:
            print("numbers changed since the last sync:\n  " + "\n  ".join(drifted))
            sys.exit(1)
    changed = []
    for path, markers in ((README, ["BACKTEST_TABLE", "INTERVAL_TABLE", "GROUP_TABLE", "HOLDOUT_DETAIL_TABLE",
                                    "RESIDUAL_TABLE", "RESIDUAL_SUMMARY_TABLE"]),
                          (REPORT, ["REPORT_COMPARISON_TABLE"])):
        current = path.read_text(encoding="utf-8")
        updated = current
        for marker in markers:
            block = holdout_table() if marker == "HOLDOUT_TABLE" else blocks[marker]
            updated = replace_text(updated, marker, block, f"{path.name}:{marker}")
        updated = apply_tokens(updated, values, path.name)
        if updated != current:
            changed.append(path.name)
            if not args.check:
                path.write_text(updated, encoding="utf-8")
    if args.check and changed:
        print("stale numbers in: " + ", ".join(changed))
        sys.exit(1)
    if not args.check:
        snapshot.write_text(json.dumps(values, indent=1, sort_keys=True))
    print("every table and every {{token}} matches outputs/" if args.check
          else "tables and tokens rebuilt from outputs/")
    if not args.check:
        for marker, block in blocks.items():
            print(f"\n--- {marker} ---\n{block}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    main()
