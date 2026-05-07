# ============================================================
# train.py — Training pipeline (one model per stock)
# ============================================================

import os
import json
import numpy as np
import pandas as pd

from config import EPOCHS, BATCH_SIZE, PATIENCE, RESULTS_DIR
from data_fetcher import fetch_all_stocks
from feature_engineering import add_features
from preprocessing import preprocess_stock
from model import build_lstm_model, get_callbacks, save_model


def train_stock(name: str, df: pd.DataFrame) -> dict:
    """
    Full training pipeline for a single stock.

    Returns a dict with training history and paths.
    """
    print(f"\n{'='*60}")
    print(f"  Training LSTM for: {name}")
    print(f"{'='*60}")

    # ── 1. Preprocess ─────────────────────────────────────────
    X_tr, X_te, y_tr, y_te, scaler, feature_cols = preprocess_stock(df, name)

    n_features = X_tr.shape[2]

    # ── 2. Build model ────────────────────────────────────────
    model = build_lstm_model(n_features=n_features)
    model.summary(print_fn=lambda x: None)   # suppress verbose summary

    # ── 3. Train ──────────────────────────────────────────────
    callbacks = get_callbacks(name, patience=PATIENCE)

    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_te, y_te),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
        shuffle=False,         # preserve temporal order
    )

    # ── 4. Save model ─────────────────────────────────────────
    save_model(model, name)

    # ── 5. Save history JSON ──────────────────────────────────
    hist_dict = {
        "loss":     history.history["loss"],
        "val_loss": history.history["val_loss"],
        "mae":      history.history["mae"],
        "val_mae":  history.history["val_mae"],
    }
    hist_path = os.path.join(RESULTS_DIR, f"{name}_history.json")
    with open(hist_path, "w") as f:
        json.dump(hist_dict, f, indent=2)

    return {
        "name":         name,
        "model":        model,
        "history":      hist_dict,
        "X_test":       X_te,
        "y_test":       y_te,
        "scaler":       scaler,
        "feature_cols": feature_cols,
    }


def train_all_stocks() -> list:
    """
    Fetch data, engineer features, and train an LSTM for each stock.
    Returns a list of result dicts (one per stock).
    """
    print("\n🔄  Fetching stock data …")
    raw_data = fetch_all_stocks()

    results = []
    for name, raw_df in raw_data.items():
        try:
            df     = add_features(raw_df)
            result = train_stock(name, df)
            results.append(result)
        except Exception as exc:
            print(f"\n  [ERROR] Training failed for {name}: {exc}")

    print(f"\n✅  Training complete for {len(results)} stocks.")
    return results


if __name__ == "__main__":
    train_all_stocks()
