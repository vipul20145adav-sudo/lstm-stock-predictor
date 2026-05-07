# ============================================================
# data_fetcher.py — Download & cache OHLCV data via yfinance
# ============================================================

import os
import datetime
import pandas as pd
import yfinance as yf

from config import STOCKS, PERIOD_YEARS, INTERVAL, DATA_DIR


def fetch_stock_data(ticker: str, name: str) -> pd.DataFrame:
    """
    Download last PERIOD_YEARS years of daily OHLCV data for `ticker`.
    Saves a CSV cache to DATA_DIR and returns a clean DataFrame.
    Compatible with yfinance >= 1.0 (handles multi-level columns).
    """
    cache_path = os.path.join(DATA_DIR, f"{name}.csv")

    # ── Use cache if it exists and is fresh (< 1 day old) ────
    if os.path.exists(cache_path):
        age = datetime.datetime.now() - datetime.datetime.fromtimestamp(
            os.path.getmtime(cache_path)
        )
        if age.days < 1:
            print(f"  [cache] Loading {name} from {cache_path}")
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            # Ensure columns are flat strings
            df.columns = [str(c).strip() for c in df.columns]
            return df

    # ── Download fresh data ───────────────────────────────────
    end_date   = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=PERIOD_YEARS * 365 + 10)

    print(f"  [yfinance] Downloading {name} ({ticker}) …")
    raw = yf.download(
        ticker,
        start=str(start_date),
        end=str(end_date),
        interval=INTERVAL,
        auto_adjust=True,
        progress=False,
    )

    if raw.empty:
        raise ValueError(f"No data returned for {ticker}. Check symbol / internet.")

    # ── Flatten multi-level columns (yfinance >= 0.2.x) ──────
    if isinstance(raw.columns, pd.MultiIndex):
        # Level 0 = field name, Level 1 = ticker → drop ticker level
        raw.columns = raw.columns.get_level_values(0)

    # Flatten any remaining tuple column names
    raw.columns = [str(c).strip() for c in raw.columns]

    # ── Keep required columns ─────────────────────────────────
    cols_needed = ["Open", "High", "Low", "Close", "Volume"]
    available   = [c for c in cols_needed if c in raw.columns]

    if len(available) < 4:
        raise ValueError(
            f"Expected OHLCV columns, got: {raw.columns.tolist()}"
        )

    raw = raw[available].copy()
    raw.index.name = "Date"
    raw.dropna(inplace=True)

    raw.to_csv(cache_path)
    print(f"  [saved]  {name}: {len(raw)} rows → {cache_path}")
    return raw


def fetch_all_stocks() -> dict:
    """
    Loop through all STOCKS and return a dict  {name: DataFrame}.
    """
    all_data = {}
    for name, ticker in STOCKS.items():
        try:
            df = fetch_stock_data(ticker, name)
            all_data[name] = df
        except Exception as exc:
            print(f"  [ERROR] Could not fetch {name}: {exc}")
    return all_data


if __name__ == "__main__":
    data = fetch_all_stocks()
    for k, v in data.items():
        print(f"{k}: {v.shape}  |  {v.index[0]}  →  {v.index[-1]}")
        print("  columns:", v.columns.tolist())
