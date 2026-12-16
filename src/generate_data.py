"""Seeded generator for five years of daily store-item sales.

One row is one store, one item, one day. The file is written to
data/daily_sales.csv and is byte-identical on every run because every random
draw comes from one generator seeded with SEED.

The traps the brief asks for are all here: different volume levels across items
and stores, a trend, weekly and yearly seasonality, count noise, one low-volume
item with months of zero sales, and one item launched on 2022-07-01.

    python -m src.generate_data
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (DATA_DIR, END_DATE, ITEM_BASE, ITEM_LAUNCH, ITEM_SEASON_AMP,
                        ITEM_TREND, ITEM_WEEKEND, ITEMS, SEED, START_DATE, STORE_MULT,
                        STORES)


def build_daily() -> pd.DataFrame:
    """Daily units for every trading store-item-day."""
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    rows = []
    for store in STORES:
        for item in ITEMS:
            launch = ITEM_LAUNCH.get(item)
            days = dates if launch is None else dates[dates >= pd.Timestamp(launch)]
            n = len(days)
            t = np.arange(n) / 365.25  # years since the series started
            months = (days.year - days.year[0]) * 12 + (days.month - days.month[0])
            level = (
                ITEM_BASE[item]
                * STORE_MULT[store]
                * np.exp(ITEM_TREND[item] * months / 12.0)
            )
            weekend = np.where(days.dayofweek >= 5, 1.0 + ITEM_WEEKEND[item], 1.0)
            doy = days.dayofyear.to_numpy()
            yearly = 1.0 + ITEM_SEASON_AMP[item] * np.sin(2 * np.pi * (doy - 60) / 365.25)
            december = np.where(days.month == 12, 1.0 + 0.25 * ITEM_SEASON_AMP[item], 1.0)
            mean = level * weekend * yearly * december
            units = rng.poisson(mean)
            rows.append(
                pd.DataFrame(
                    {"date": days, "store": store, "item": item, "units": units.astype(int)}
                )
            )
    daily = pd.concat(rows, ignore_index=True)
    return daily.sort_values(["date", "store", "item"]).reset_index(drop=True)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    daily = build_daily()
    out = DATA_DIR / "daily_sales.csv"
    daily.to_csv(out, index=False)
    n_series = daily.groupby(["store", "item"]).ngroups
    print(f"wrote {out} rows={len(daily):,} series={n_series} "
          f"{daily['date'].min().date()} to {daily['date'].max().date()}")
    print(f"units: total {daily['units'].sum():,} | min {daily['units'].min()} "
          f"| max {daily['units'].max()} | zero days {(daily['units'] == 0).sum():,}")


if __name__ == "__main__":
    main()
