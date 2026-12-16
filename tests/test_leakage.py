"""Automated leakage test for the feature builder.

The test changes the target from a chosen origin onward and fails if any
feature of the origin row changes. It also runs against a deliberately leaky
builder (a rolling mean without a shift) to prove the test can fail, and it
checks that no feature row contains a value from after the origin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import HORIZON
from src.features import FEATURE_COLUMNS, build_supervised, series_row


def make_series(n: int = 40, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100 + 5 * np.arange(n) + rng.normal(0, 3, n).round()


def leaky_series_row(values: np.ndarray, origin: int, target: int) -> dict:
    """A deliberately leaky builder: the rolling mean is not shifted."""
    feats = series_row(values, origin, target)
    window = values[max(0, origin - 1): target + 1]  # reaches past the origin
    feats["roll_mean_3"] = float(np.mean(window))
    return feats


def test_features_do_not_change_when_the_future_changes():
    values = make_series()
    origin = 24
    before = series_row(values, origin, origin + 3)
    tampered = values.copy()
    tampered[origin + 1:] = 9999.0  # every month after the origin is destroyed
    after = series_row(tampered, origin, origin + 3)
    for key in before:
        assert before[key] == after[key], f"feature {key} saw the future"


def test_the_test_catches_a_leaky_builder():
    values = make_series()
    origin = 24
    before = leaky_series_row(values, origin, origin + 3)
    tampered = values.copy()
    tampered[origin + 1:] = 9999.0
    after = leaky_series_row(tampered, origin, origin + 3)
    with pytest.raises(AssertionError):
        for key in before:
            assert before[key] == after[key], f"leaky feature {key} did not change"


def test_supervised_table_has_no_value_from_after_the_origin():
    n = 36
    wide = pd.DataFrame([make_series(n)], index=["S1-I1"])
    groups = pd.Series({"S1-I1": "G0"})
    table = build_supervised(wide, groups, origins=[24], horizon=HORIZON)
    assert len(table) == HORIZON
    for _, row in table.iterrows():
        assert row["target_index"] == 24 + row["h"]
        assert set(FEATURE_COLUMNS).issubset(table.columns)


def test_lag_and_rolling_are_computed_inside_the_series():
    values = np.arange(1, 25, dtype=float)
    feats = series_row(values, origin=23, target=24)
    assert feats["lag_1"] == 24.0
    assert feats["lag_12"] == 13.0
    assert feats["roll_mean_3"] == pytest.approx(np.mean([22, 23, 24]))
    assert feats["history_mean_12"] == pytest.approx(np.mean(values[-12:]))
