"""Fold design checks: dates, ordering and the holdout boundary."""

from __future__ import annotations

import pandas as pd
import pytest

from src.backtest import assert_no_holdout_overlap, make_folds
from src.build_monthly import build_monthly, load_daily, wide_matrix
from src.config import DEV_MONTHS, HOLDOUT_START, HORIZON, N_FOLDS


@pytest.fixture(scope="module")
def wide():
    return wide_matrix(build_monthly(load_daily()))


def test_three_scored_folds_of_six_months_plus_one_warm_up(wide):
    # Fold 0 is a warm-up that is never scored; it exists so fold 1 has an earlier fold to draw its
    # interval width from. The three scored folds are 1, 2 and 3.
    folds = make_folds(wide.columns[:DEV_MONTHS])
    assert len(folds) == N_FOLDS + 1
    assert [f["fold"] for f in folds] == [0, 1, 2, 3]
    for f in folds:
        assert len(f["test_index"]) == HORIZON
        assert f["train_end"] < f["test_start"], "training must end before the test window"
        assert f["test_start"] < f["test_end"]


def test_folds_expand_and_do_not_overlap(wide):
    folds = make_folds(wide.columns[:DEV_MONTHS])
    lengths = [f["train_end_index"] + 1 for f in folds]
    assert lengths == sorted(lengths) and len(set(lengths)) == len(lengths)
    for earlier, later in zip(folds, folds[1:]):
        assert earlier["test_end"] < later["test_start"]


def test_no_fold_reaches_the_holdout(wide):
    dev = wide.columns[:DEV_MONTHS]
    folds = make_folds(dev)
    assert_no_holdout_overlap(folds, dev)
    for f in folds:
        assert f["test_end"] < pd.Timestamp(HOLDOUT_START)
