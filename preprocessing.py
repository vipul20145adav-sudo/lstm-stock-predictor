# ============================================================
# preprocessing.py — Scaling, sequence creation & train/test split
# ============================================================

import numpy as np
import pandas as pd
import joblib
import os

from sklearn.preprocessing import MinMaxScaler
from config import SEQUENCE_LEN, TRAIN_SPLIT, TARGET_COLS, MODEL_DIR


def get_feature_columns(df: pd.DataFrame) -> list:
    """
    Return the ordered list of numeric feature columns to feed the LSTM.
    Excludes non-numeric / date columns.
    """
    exclude = {"Date", "index"}
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


def scale_data(df: pd.DataFrame, name: str, feature_cols: list):
    """
    Fit a MinMaxScaler on the full feature matrix and save it to disk.
    Returns the scaled numpy array and the fitted scaler.
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(df[feature_cols].values)

    scaler_path = os.path.join(MODEL_DIR, f"{name}_scaler.pkl")
    joblib.dump(scaler, scaler_path)

    return scaled, scaler


def load_scaler(name: str):
    """Load a previously saved scaler for `name`."""
    path = os.path.join(MODEL_DIR, f"{name}_scaler.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Scaler not found: {path}")
    return joblib.load(path)


def create_sequences(scaled: np.ndarray,
                     feature_cols: list,
                     seq_len: int = SEQUENCE_LEN):
    """
    Build (X, y) sliding-window sequences.

    X shape : (samples, seq_len, n_features)
    y shape : (samples, 4)  → Open, High, Low, Close indices
    """
    # Indices of target columns inside feature_cols
    target_indices = [feature_cols.index(c) for c in TARGET_COLS]

    X, y = [], []
    for i in range(seq_len, len(scaled)):
        X.append(scaled[i - seq_len : i, :])           # past seq_len rows, all features
        y.append(scaled[i, target_indices])             # next row: OHLC only

    return np.array(X), np.array(y)


def train_test_split_ts(X: np.ndarray, y: np.ndarray,
                        split: float = TRAIN_SPLIT):
    """
    Chronological (non-shuffled) 80/20 split.
    Returns X_train, X_test, y_train, y_test.
    """
    cut = int(len(X) * split)
    return X[:cut], X[cut:], y[:cut], y[cut:]


def inverse_transform_targets(predictions: np.ndarray,
                              scaler: MinMaxScaler,
                              feature_cols: list) -> np.ndarray:
    """
    Map scaled OHLC predictions back to original price scale.

    We build a dummy full-feature row, fill in the predicted OHLC columns,
    then inverse-transform — so the scaler's per-feature statistics are applied.
    """
    target_indices = [feature_cols.index(c) for c in TARGET_COLS]
    n_features     = len(feature_cols)

    dummy = np.zeros((len(predictions), n_features))
    for j, idx in enumerate(target_indices):
        dummy[:, idx] = predictions[:, j]

    original = scaler.inverse_transform(dummy)
    return original[:, target_indices]          # return only OHLC columns


def preprocess_stock(df: pd.DataFrame, name: str):
    """
    Full preprocessing pipeline for one stock.
    Returns: X_train, X_test, y_train, y_test, scaler, feature_cols
    """
    feature_cols        = get_feature_columns(df)
    scaled, scaler      = scale_data(df, name, feature_cols)
    X, y                = create_sequences(scaled, feature_cols)
    X_tr, X_te, y_tr, y_te = train_test_split_ts(X, y)

    print(f"  [{name}] X_train={X_tr.shape}  X_test={X_te.shape}")
    return X_tr, X_te, y_tr, y_te, scaler, feature_cols


if __name__ == "__main__":
    # Quick test
    from data_fetcher import fetch_stock_data
    from feature_engineering import add_features
    raw = fetch_stock_data("RELIANCE.NS", "RELIANCE")
    df  = add_features(raw)
    X_tr, X_te, y_tr, y_te, scaler, fcols = preprocess_stock(df, "RELIANCE")
    print("Feature columns:", fcols)
    print("y_train sample (scaled):", y_tr[:2])
