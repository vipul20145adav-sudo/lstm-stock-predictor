# ============================================================
# predict.py — Load saved models and predict next-day OHLC
# ============================================================

import os
import numpy as np
import pandas as pd

from config import SEQUENCE_LEN, TARGET_COLS, STOCKS, RESULTS_DIR
from data_fetcher import fetch_stock_data
from feature_engineering import add_features
from preprocessing import get_feature_columns, scale_data, load_scaler, inverse_transform_targets
from model import load_saved_model


def predict_next_day(name: str) -> dict:
    """
    For a given stock, load its trained model + scaler and predict
    the NEXT day's Open, High, Low, Close values.

    Returns a dict with the predicted prices.
    """
    ticker = STOCKS[name]

    # ── 1. Get fresh data ─────────────────────────────────────
    raw = fetch_stock_data(ticker, name)
    df  = add_features(raw)

    feature_cols = get_feature_columns(df)
    scaler       = load_scaler(name)

    # ── 2. Scale using the trained scaler ─────────────────────
    scaled = scaler.transform(df[feature_cols].values)

    # ── 3. Use the LAST seq_len rows as input window ──────────
    last_seq = scaled[-SEQUENCE_LEN:]                       # (60, n_features)
    X_input  = last_seq[np.newaxis, :, :]                   # (1, 60, n_features)

    # ── 4. Load model & predict ───────────────────────────────
    model    = load_saved_model(name)
    pred_scaled = model.predict(X_input, verbose=0)         # (1, 4) scaled

    # ── 5. Inverse transform ──────────────────────────────────
    pred_real = inverse_transform_targets(pred_scaled, scaler, feature_cols)

    result = {
        "Stock":      name,
        "Ticker":     ticker,
        "Pred_Open":  round(float(pred_real[0, 0]), 2),
        "Pred_High":  round(float(pred_real[0, 1]), 2),
        "Pred_Low":   round(float(pred_real[0, 2]), 2),
        "Pred_Close": round(float(pred_real[0, 3]), 2),
    }
    return result


def predict_all_stocks() -> pd.DataFrame:
    """
    Run predict_next_day for every stock and compile results to a DataFrame.
    Saves the DataFrame as CSV to RESULTS_DIR.
    """
    rows = []
    for name in STOCKS:
        try:
            row = predict_next_day(name)
            print(f"  {name:12s}  Open={row['Pred_Open']:>9.2f}  "
                  f"High={row['Pred_High']:>9.2f}  "
                  f"Low={row['Pred_Low']:>9.2f}  "
                  f"Close={row['Pred_Close']:>9.2f}")
            rows.append(row)
        except Exception as exc:
            print(f"  [ERROR] {name}: {exc}")

    df = pd.DataFrame(rows)
    out_path = os.path.join(RESULTS_DIR, "next_day_predictions.csv")
    df.to_csv(out_path, index=False)
    print(f"\n  Predictions saved → {out_path}")
    return df


if __name__ == "__main__":
    print("\n📈  Next-Day OHLC Predictions\n" + "─" * 60)
    df = predict_all_stocks()
    print("\n", df.to_string(index=False))
