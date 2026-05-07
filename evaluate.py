# ============================================================
# evaluate.py — RMSE, MAE and test-set evaluation
# ============================================================

import os
import numpy as np
import pandas as pd

from sklearn.metrics import mean_squared_error, mean_absolute_error

from config import TARGET_COLS, RESULTS_DIR
from preprocessing import inverse_transform_targets


def compute_metrics(y_true_real: np.ndarray,
                    y_pred_real: np.ndarray) -> dict:
    """
    Given real-scale arrays of shape (n, 4) for true and predicted OHLC,
    return per-column RMSE, MAE, and overall means.
    """
    metrics = {}
    rmse_list, mae_list = [], []

    for i, col in enumerate(TARGET_COLS):
        rmse = np.sqrt(mean_squared_error(y_true_real[:, i], y_pred_real[:, i]))
        mae  = mean_absolute_error(y_true_real[:, i], y_pred_real[:, i])
        metrics[f"RMSE_{col}"] = round(rmse, 4)
        metrics[f"MAE_{col}"]  = round(mae,  4)
        rmse_list.append(rmse)
        mae_list.append(mae)

    metrics["RMSE_mean"] = round(float(np.mean(rmse_list)), 4)
    metrics["MAE_mean"]  = round(float(np.mean(mae_list)),  4)
    return metrics


def evaluate_stock(name: str,
                   model,
                   X_test: np.ndarray,
                   y_test: np.ndarray,
                   scaler,
                   feature_cols: list) -> dict:
    """
    Evaluate a trained model on the held-out test set.
    Returns the metrics dict and the raw (actual, predicted) arrays.
    """
    # ── Predict on test set ───────────────────────────────────
    y_pred_scaled = model.predict(X_test, verbose=0)

    # ── Inverse transform both ────────────────────────────────
    y_pred_real = inverse_transform_targets(y_pred_scaled, scaler, feature_cols)
    y_true_real = inverse_transform_targets(y_test,        scaler, feature_cols)

    # ── Compute metrics ───────────────────────────────────────
    metrics = compute_metrics(y_true_real, y_pred_real)
    metrics["Stock"] = name

    print(f"\n  [{name}] Test-set metrics:")
    for k, v in metrics.items():
        if k != "Stock":
            print(f"    {k:<20s} {v}")

    return {
        "metrics":      metrics,
        "y_true_real":  y_true_real,
        "y_pred_real":  y_pred_real,
    }


def evaluate_all(results: list) -> pd.DataFrame:
    """
    Run evaluation for each trained stock result dict,
    compile a summary DataFrame and save to CSV.
    """
    all_metrics = []
    for r in results:
        ev = evaluate_stock(
            name         = r["name"],
            model        = r["model"],
            X_test       = r["X_test"],
            y_test       = r["y_test"],
            scaler       = r["scaler"],
            feature_cols = r["feature_cols"],
        )
        r["y_true_real"] = ev["y_true_real"]
        r["y_pred_real"] = ev["y_pred_real"]
        all_metrics.append(ev["metrics"])

    summary_df = pd.DataFrame(all_metrics)
    out_path   = os.path.join(RESULTS_DIR, "evaluation_metrics.csv")
    summary_df.to_csv(out_path, index=False)
    print(f"\n  Evaluation summary saved → {out_path}")
    return summary_df
