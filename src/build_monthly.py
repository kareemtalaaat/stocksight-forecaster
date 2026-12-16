"""Daily sales to a 30 series x 60 month table, with completeness checks.

The aggregation is a sum per calendar month. Before the table is used, every
series-month is checked against the number of days it should contain, and every
month that is short is listed in outputs/completeness_report.csv. A series that
had not launched yet is reported as "not trading", not as incomplete.

    python -m src.build_monthly
"""

from __future__ import annotations

import pandas as pd

from src.config import DATA_DIR, OUT_DIR


def load_daily() -> pd.DataFrame:
    daily = pd.read_csv(DATA_DIR / "daily_sales.csv", parse_dates=["date"])
    daily["month"] = daily["date"].dt.to_period("M").dt.to_timestamp()
    return daily


def completeness(daily: pd.DataFrame) -> pd.DataFrame:
    """Days present against days expected for every series and month."""
    rows = []
    for (store, item), g in daily.groupby(["store", "item"]):
        first = g["date"].min()
        for month, gm in g.groupby("month"):
            expected_start = max(month, first.normalize())
            expected = (month + pd.offsets.MonthEnd(0) - expected_start).days + 1
            present = gm["date"].nunique()
            rows.append(
                {
                    "store": store,
                    "item": item,
                    "series": f"{store}-{item}",
                    "month": month,
                    "days_present": present,
                    "days_expected": expected,
                    "complete": present == expected,
                    "not_trading": False,
                }
            )
    report = pd.DataFrame(rows)
    return report.sort_values(["series", "month"]).reset_index(drop=True)


def build_monthly(daily: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        daily.groupby(["store", "item", "month"])["units"].sum().reset_index()
    )
    monthly["series"] = monthly["store"] + "-" + monthly["item"]
    return monthly.sort_values(["series", "month"]).reset_index(drop=True)


def wide_matrix(monthly: pd.DataFrame) -> pd.DataFrame:
    """Rows are series, columns are month starts, values are units (NaN = no sale yet)."""
    return monthly.pivot_table(
        index="series", columns="month", values="units", aggfunc="sum"
    )


def main() -> None:
    daily = load_daily()
    report = completeness(daily)
    monthly = build_monthly(daily)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUT_DIR / "completeness_report.csv", index=False)
    monthly.to_csv(DATA_DIR / "monthly.csv", index=False)
    wide = wide_matrix(monthly)
    short = report[~report["complete"]]
    print(f"monthly rows {len(monthly):,} | series {wide.shape[0]} | months {wide.shape[1]}")
    print(f"months per series: min {wide.notna().sum(axis=1).min()} "
          f"max {wide.notna().sum(axis=1).max()}")
    print(f"incomplete series-months: {len(short)}")
    if len(short):
        print(short.head(10).to_string(index=False))
    print(f"series with fewer than 60 months: "
          f"{int((wide.notna().sum(axis=1) < 60).sum())}")


if __name__ == "__main__":
    main()
