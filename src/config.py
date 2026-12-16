"""Every fixed setting for the StockSight project, in one place.

The forecast horizon, fold design, holdout window and interval level were
written down before any model was fitted, as the brief requires.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

SEED = 42

# --- synthetic data -------------------------------------------------------
START_DATE = "2019-01-01"
END_DATE = "2023-12-31"
STORES = ["S1", "S2", "S3", "S4", "S5"]
ITEMS = ["I1", "I2", "I3", "I4", "I5", "I6"]

# daily mean units before store, trend and seasonality
ITEM_BASE = {"I1": 12.0, "I2": 8.0, "I3": 20.0, "I4": 5.0, "I5": 9.0, "I6": 0.06}
STORE_MULT = {"S1": 1.35, "S2": 1.00, "S3": 0.80, "S4": 1.15, "S5": 0.65}
# monthly growth, expressed as a yearly multiplier on the level
ITEM_TREND = {"I1": 0.10, "I2": 0.04, "I3": -0.04, "I4": 0.14, "I5": 0.08, "I6": 0.00}
ITEM_WEEKEND = {"I1": 0.18, "I2": 0.30, "I3": 0.10, "I4": 0.22, "I5": 0.35, "I6": 0.05}
ITEM_SEASON_AMP = {"I1": 0.12, "I2": 0.25, "I3": 0.08, "I4": 0.30, "I5": 0.18, "I6": 0.10}
ITEM_LAUNCH = {"I5": "2022-07-01"}

# --- forecast design, fixed before modelling ------------------------------
HORIZON = 6                 # months to forecast
N_FOLDS = 3                 # expanding-window backtest folds
DEV_MONTHS = 54             # months used for development (2019-01 .. 2023-06)
HOLDOUT_START = "2023-07-01"
HOLDOUT_END = "2023-12-01"
FUTURE_START = "2024-01-01"
FUTURE_END = "2024-06-01"
INTERVAL_LEVEL = 0.80
MIN_HISTORY_HW = 24         # months needed for Holt-Winters with a seasonal cycle
MIN_HISTORY_SARIMA = 30     # months needed for the SARIMA order search
N_SARIMA_SERIES = 6         # at least 6, covering every cluster group
K_RANGE = range(2, 7)       # candidate numbers of groups
N_BOOTSTRAP_STABILITY = 20
LGB_HORIZONS = tuple(range(1, HORIZON + 1))
LGB_LAGS = (1, 2, 3, 6, 12)
