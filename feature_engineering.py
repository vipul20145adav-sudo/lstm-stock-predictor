# ============================================================
# feature_engineering.py — Manual technical indicators
# (no external TA libraries used — only numpy & pandas built-ins)
# ============================================================

import numpy as np
import pandas as pd

from config import EMA_PERIODS, RSI_PERIOD


# ── EMA ──────────────────────────────────────────────────────
def compute_ema(series: pd.Series, period: int) -> pd.Series:
    """
    Exponential Moving Average using pandas ewm.
    α = 2 / (period + 1)  — equivalent to span=period.
    No external TA libraries used.
    """
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


# ── RSI ──────────────────────────────────────────────────────
def compute_rsi(series: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """
    Relative Strength Index using Wilder's smoothing.
    Wilder's EMA uses alpha = 1/period  (com = period - 1).
    Fully vectorised — avoids pandas iloc copy-semantics bug.
    RSI = 100 − 100 / (1 + RS)   where RS = avg_gain / avg_loss
    """
    delta = series.diff()

    gain = delta.clip(lower=0)          # positive changes only
    loss = (-delta).clip(lower=0)       # absolute negative changes

    # Wilder smoothing = EWM with alpha=1/period, adjust=False
    avg_gain = gain.ewm(
        alpha=1.0 / period,
        min_periods=period,
        adjust=False,
    ).mean()
    avg_loss = loss.ewm(
        alpha=1.0 / period,
        min_periods=period,
        adjust=False,
    ).mean()

    rs  = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


# ── Main feature builder ──────────────────────────────────────
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a raw OHLCV DataFrame, add all manual technical features
    and return a cleaned DataFrame (NaNs dropped at the end).
    """
    df = df.copy()

    # Flatten multi-level columns from new yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    # Ensure standard column names
    df.columns = [str(c).strip() for c in df.columns]

    close = df["Close"].astype(float)
    open_ = df["Open"].astype(float)
    high  = df["High"].astype(float)
    low   = df["Low"].astype(float)

    # ── EMA features ─────────────────────────────────────────
    for p in EMA_PERIODS:
        df[f"EMA_{p}"] = compute_ema(close, p)

    # ── RSI ──────────────────────────────────────────────────
    df["RSI"] = compute_rsi(close)

    # ── Daily returns ────────────────────────────────────────
    df["Daily_Return"]  = close.pct_change()               # arithmetic %
    df["Log_Return"]    = np.log(close / close.shift(1))   # log return

    # ── Price difference & range ──────────────────────────────
    df["Price_Diff"]    = close - open_                    # Close − Open
    df["HL_Range"]      = high  - low                      # High  − Low

    # ── Rolling volatility (20-day std of log returns) ───────
    df["Volatility_20"] = df["Log_Return"].rolling(20).std()

    # ── Drop NaN rows introduced by indicators ────────────────
    before = len(df)
    df.dropna(inplace=True)
    df.reset_index(inplace=True)    # keep Date as a column for later use

    print(f"    Feature engineering: {before} → {len(df)} rows "
          f"({before - len(df)} NaN rows dropped)")
    return df


if __name__ == "__main__":
    import yfinance as yf
    raw = yf.download("RELIANCE.NS", period="2y", interval="1d",
                      auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)
    enriched = add_features(raw)
    print(enriched.tail())
    print("RSI min/max:", enriched["RSI"].min(), enriched["RSI"].max())
    print("Feature columns:", enriched.columns.tolist())
