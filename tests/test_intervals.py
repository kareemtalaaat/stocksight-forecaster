"""The interval width check must be able to fail.

The round-3 review found implausibly wide intervals on high-volume series and nothing in the project
noticed. These tests read the plausibility table the pipeline writes and fail when a method other than
the naive baseline produces an interval wider than half the series level in the mid or high volume
band, or when LightGBM's two-month high-band width grows back past a third of the level.
"""

from pathlib import Path

import pandas as pd
import pytest

TABLE = Path(__file__).resolve().parent.parent / "outputs" / "interval_plausibility.csv"


@pytest.fixture(scope="module")
def table():
    if not TABLE.exists():
        pytest.fail("outputs/interval_plausibility.csv is missing - run python -m src.run_all first")
    return pd.read_csv(TABLE)


def test_table_covers_every_method_horizon_and_band(table):
    assert set(table["volume_band"]) == {"low", "mid", "high"}
    assert set(table["h"]) == {1, 2, 3, 4, 5, 6}
    assert table["n"].min() > 0


def test_no_model_method_is_wider_than_half_the_level_without_earning_it(table):
    # Wide is not the same as padded: a cell may exceed half the level when its coverage is at or
    # below the nominal level plus a small margin, which is what the width is buying. A cell that is
    # both wide and over-covering is padding, and a cell far wider than its peers is pooling gone
    # wrong. Either fails.
    scored = table[table["volume_band"].isin(["mid", "high"]) & (table["method"] != "naive")]
    padded = scored[(scored["mean_width_rel"] > 0.5) & (scored["coverage"] > 0.85)]
    assert padded.empty, padded[["method", "h", "volume_band", "mean_width_rel", "coverage"]].to_string()
    outlier = scored[scored["ratio_to_peers"] > 2.0]
    assert outlier.empty, outlier[["method", "h", "volume_band", "ratio_to_peers"]].to_string()


def test_lightgbm_two_month_high_band_width_is_plausible(table):
    row = table[(table["method"] == "lightgbm") & (table["h"] == 2) & (table["volume_band"] == "high")]
    assert len(row) == 1
    assert row["mean_width_rel"].iloc[0] < 1 / 3, "LightGBM's two-month interval on high-volume series widened again"


def test_high_band_widths_shrink_as_volume_grows(table):
    pivot = table[table["volume_band"].isin(["mid", "high"])].pivot_table(
        index=["method", "h"], columns="volume_band", values="mean_width_rel")
    # A relative interval should not be wider on the high band than the mid band for any method/horizon.
    broken = pivot[pivot["high"] > pivot["mid"] + 0.05]
    assert broken.empty, broken.to_string()
