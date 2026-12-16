"""Metric definitions, sign conventions and one hand-calculated check."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import score, smape
from src.config import OUT_DIR


def test_bias_sign_is_forecast_minus_actual():
    actual = np.array([10.0, 10.0])
    assert score(actual, np.array([12.0, 12.0]))["bias"] == pytest.approx(2.0)
    assert score(actual, np.array([8.0, 8.0]))["bias"] == pytest.approx(-2.0)
    assert score(actual, np.array([12.0, 8.0]))["bias"] == pytest.approx(0.0)


def test_mae_and_smape_on_a_known_array():
    actual = np.array([10.0, 20.0])
    forecast = np.array([12.0, 18.0])
    assert score(actual, forecast)["mae"] == pytest.approx(2.0)
    expected_smape = 100 * np.mean([2 * 2 / 22, 2 * 2 / 38])
    assert smape(actual, forecast) == pytest.approx(expected_smape)


def test_zero_actuals_do_not_break_the_metrics():
    actual = np.array([0.0, 0.0, 5.0])
    forecast = np.array([0.0, 2.0, 4.0])
    out = score(actual, forecast)
    assert np.isnan(out["mape"]), "MAPE is not defined when an actual is zero"
    assert out["smape"] == pytest.approx(100 * np.mean([0.0, 2 * 2 / 2, 2 * 1 / 9]))


def test_hand_calculated_mae_and_bias_match_the_pipeline():
    preds = pd.read_csv(OUT_DIR / "backtest_predictions.csv")
    metrics = pd.read_csv(OUT_DIR / "backtest_metrics.csv")
    rows = preds[
        (preds["method"] == "seasonal_naive")
        & (preds["fold"] == 1)
        & (preds["series"] == "S1-I1")
    ].sort_values("h")
    mae = float(np.mean(np.abs(rows["forecast"] - rows["actual"])))
    bias = float(np.mean(rows["forecast"] - rows["actual"]))
    published = metrics[
        (metrics["level"] == "series")
        & (metrics["method"] == "seasonal_naive")
        & (metrics["fold"] == 1)
        & (metrics["series"] == "S1-I1")
    ].iloc[0]
    assert published["mae"] == pytest.approx(mae)
    assert published["bias"] == pytest.approx(bias)
    assert len(rows) == 6
