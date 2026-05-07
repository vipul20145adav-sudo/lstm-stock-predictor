# ============================================================
# config.py — Central configuration for the LSTM Stock Predictor
# ============================================================

import os

# ── Directory paths ──────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
MODEL_DIR   = os.path.join(BASE_DIR, "models")
PLOT_DIR    = os.path.join(BASE_DIR, "plots")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

for _d in [DATA_DIR, MODEL_DIR, PLOT_DIR, RESULTS_DIR]:
    os.makedirs(_d, exist_ok=True)

# ── Stock universe ────────────────────────────────────────────
STOCKS = {
    "RELIANCE":  "RELIANCE.NS",
    "TCS":       "TCS.NS",
    "INFY":      "INFY.NS",
    "HDFCBANK":  "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "WIPRO":     "WIPRO.NS",
    "BAJFINANCE":"BAJFINANCE.NS",
    "SBIN":      "SBIN.NS",
    "TITAN":     "TITAN.NS",
    "MARUTI":    "MARUTI.NS",
}

# ── Data fetch settings ───────────────────────────────────────
PERIOD_YEARS = 5          # years of historical data
INTERVAL     = "1d"       # daily OHLCV

# ── Feature engineering ───────────────────────────────────────
EMA_PERIODS  = [10, 20, 50]
RSI_PERIOD   = 14

# ── Preprocessing ─────────────────────────────────────────────
SEQUENCE_LEN = 60          # past days used as input window
TRAIN_SPLIT  = 0.80        # 80 % training, 20 % test

# ── Target columns (what the model predicts) ─────────────────
TARGET_COLS  = ["Open", "High", "Low", "Close"]

# ── Model hyperparameters ─────────────────────────────────────
LSTM_UNITS       = [128, 64]   # units per LSTM layer
DROPOUT_RATE     = 0.2
DENSE_UNITS      = 4           # output = OHLC
LEARNING_RATE    = 1e-3
BATCH_SIZE       = 32
EPOCHS           = 100
PATIENCE         = 10          # early-stopping patience

# ── Misc ──────────────────────────────────────────────────────
RANDOM_SEED = 42
