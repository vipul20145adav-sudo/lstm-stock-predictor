# ============================================================
# main.py — Master pipeline: train → evaluate → predict → plot
# ============================================================

import os
import sys
import pandas as pd

from config import STOCKS
from data_fetcher import fetch_all_stocks
from feature_engineering import add_features
from train import train_stock
from evaluate import evaluate_all
from predict import predict_all_stocks
from visualize import visualize_stock, plot_metrics_summary


def run_pipeline(skip_training: bool = False):
    """
    End-to-end pipeline:
      1. Fetch data
      2. Engineer features
      3. Train LSTM for each stock  (skip if skip_training=True)
      4. Evaluate on test set
      5. Visualize results
      6. Predict next-day OHLC
    """
    print("\n" + "=" * 65)
    print("  🇮🇳  Indian Stock Market — LSTM OHLC Predictor")
    print("=" * 65)

    # ── 1. Fetch ──────────────────────────────────────────────
    print("\n📥  Step 1 / 5 — Fetching historical data …")
    raw_data = fetch_all_stocks()
    if not raw_data:
        print("  [ABORT] No data fetched. Check internet connection.")
        sys.exit(1)

    # ── 2. Feature engineering ────────────────────────────────
    print("\n⚙️   Step 2 / 5 — Feature engineering …")
    enriched = {}
    for name, raw_df in raw_data.items():
        try:
            enriched[name] = add_features(raw_df)
            print(f"  {name}: {len(enriched[name])} rows | "
                  f"{len(enriched[name].columns)} features")
        except Exception as e:
            print(f"  [ERROR] Feature engineering failed for {name}: {e}")

    # ── 3. Training ───────────────────────────────────────────
    results = []
    if not skip_training:
        print("\n🧠  Step 3 / 5 — Training LSTM models …")
        for name, df in enriched.items():
            try:
                r = train_stock(name, df)
                results.append(r)
            except Exception as e:
                print(f"  [ERROR] Training failed for {name}: {e}")
    else:
        # Load saved models for evaluation only
        print("\n🔁  Step 3 / 5 — Loading saved models (skip_training=True) …")
        from model import load_saved_model
        from preprocessing import preprocess_stock, load_scaler, get_feature_columns
        for name, df in enriched.items():
            try:
                X_tr, X_te, y_tr, y_te, scaler, fcols = preprocess_stock(df, name)
                model = load_saved_model(name)
                results.append({
                    "name":         name,
                    "model":        model,
                    "X_test":       X_te,
                    "y_test":       y_te,
                    "scaler":       scaler,
                    "feature_cols": fcols,
                })
            except Exception as e:
                print(f"  [ERROR] Loading model failed for {name}: {e}")

    # ── 4. Evaluation ─────────────────────────────────────────
    print("\n📊  Step 4 / 5 — Evaluating models …")
    if not results:
        print("  [WARN] No models were trained — skipping evaluation.")
        metrics_df = pd.DataFrame()
    else:
        metrics_df = evaluate_all(results)
        if not metrics_df.empty and "Stock" in metrics_df.columns:
            print("\n  Summary:")
            print(metrics_df[["Stock", "RMSE_mean", "MAE_mean"]].to_string(index=False))

    # ── 5. Visualize ──────────────────────────────────────────
    print("\n🎨  Step 5 / 5 — Generating plots …")
    for r in results:
        df = enriched.get(r["name"])
        if df is not None:
            visualize_stock(r, df)

    if not metrics_df.empty:
        plot_metrics_summary(metrics_df)
    print(f"  Plots saved → plots/")

    # ── 6. Predict next day ───────────────────────────────────
    if results:
        print("\n🔮  Bonus — Next-day OHLC predictions …\n" + "─" * 55)
        preds_df = predict_all_stocks()
    else:
        print("\n  [SKIP] No trained models available for prediction.")
        preds_df = pd.DataFrame()

    print("\n" + "=" * 65)
    print("  ✅  Pipeline complete!")
    print(f"  📁  Results: results/")
    print(f"  📁  Plots:   plots/")
    print(f"  📁  Models:  models/")
    print("=" * 65 + "\n")

    return results, metrics_df, preds_df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Indian Stock LSTM Predictor")
    parser.add_argument("--skip-training", action="store_true",
                        help="Load saved models instead of re-training")
    args = parser.parse_args()
    run_pipeline(skip_training=args.skip_training)
