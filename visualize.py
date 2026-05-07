# ============================================================
# visualize.py — All plot generation functions
# ============================================================

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for servers)
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import mplfinance as mpf

from config import TARGET_COLS, PLOT_DIR, RESULTS_DIR

# ── Global style ──────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
COLORS = {"Open": "#4FC3F7", "High": "#81C784", "Low": "#E57373", "Close": "#FFD54F"}


# ────────────────────────────────────────────────────────────
# 1.  Actual vs Predicted line plots
# ────────────────────────────────────────────────────────────
def plot_actual_vs_predicted(name: str,
                              y_true: np.ndarray,
                              y_pred: np.ndarray) -> str:
    """
    4-panel line plot: one subplot per OHLC column.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(f"{name} — Actual vs Predicted OHLC (Test Set)",
                 fontsize=15, fontweight="bold", y=1.01)

    axes = axes.flatten()
    for i, col in enumerate(TARGET_COLS):
        ax = axes[i]
        ax.plot(y_true[:, i], label="Actual",    color=COLORS[col],   linewidth=1.5)
        ax.plot(y_pred[:, i], label="Predicted", color="white",
                linewidth=1.2, linestyle="--", alpha=0.85)
        ax.set_title(col, fontsize=12)
        ax.set_xlabel("Test Day Index")
        ax.set_ylabel("Price (₹)")
        ax.legend(fontsize=9)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, f"{name}_actual_vs_pred.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# ────────────────────────────────────────────────────────────
# 2.  Training / Validation loss curve
# ────────────────────────────────────────────────────────────
def plot_training_loss(name: str) -> str:
    """
    Load history JSON and plot train/val loss + mae side-by-side.
    """
    hist_path = os.path.join(RESULTS_DIR, f"{name}_history.json")
    if not os.path.exists(hist_path):
        print(f"  [skip] No history found for {name}")
        return ""

    with open(hist_path) as f:
        hist = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{name} — Training History", fontsize=14, fontweight="bold")

    epochs = range(1, len(hist["loss"]) + 1)

    ax1.plot(epochs, hist["loss"],     label="Train Loss", color="#4FC3F7")
    ax1.plot(epochs, hist["val_loss"], label="Val Loss",   color="#E57373", linestyle="--")
    ax1.set_title("MSE Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(epochs, hist["mae"],     label="Train MAE", color="#81C784")
    ax2.plot(epochs, hist["val_mae"], label="Val MAE",   color="#FFD54F", linestyle="--")
    ax2.set_title("Mean Absolute Error")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MAE")
    ax2.legend()

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, f"{name}_training_loss.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# ────────────────────────────────────────────────────────────
# 3.  RSI + EMA indicator plot
# ────────────────────────────────────────────────────────────
def plot_indicators(name: str, df: pd.DataFrame) -> str:
    """
    Two-panel chart: top = Close + EMA lines, bottom = RSI.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 9),
                                    gridspec_kw={"height_ratios": [3, 1]},
                                    sharex=True)
    fig.suptitle(f"{name} — Price & Technical Indicators", fontsize=14, fontweight="bold")

    # Use the last 252 trading days (≈ 1 year) for readability
    tail = df.tail(252).copy()
    x    = range(len(tail))

    ax1.plot(x, tail["Close"],  label="Close",  color="#FFD54F", linewidth=1.5)
    ax1.plot(x, tail["EMA_10"], label="EMA 10", color="#4FC3F7", linewidth=1,  linestyle="--")
    ax1.plot(x, tail["EMA_20"], label="EMA 20", color="#81C784", linewidth=1,  linestyle="-.")
    ax1.plot(x, tail["EMA_50"], label="EMA 50", color="#E57373", linewidth=1.2, linestyle=":")
    ax1.set_ylabel("Price (₹)")
    ax1.legend(fontsize=9)

    ax2.plot(x, tail["RSI"], color="#CE93D8", linewidth=1.2)
    ax2.axhline(70, color="#E57373", linestyle="--", linewidth=0.8, alpha=0.8)
    ax2.axhline(30, color="#81C784", linestyle="--", linewidth=0.8, alpha=0.8)
    ax2.fill_between(x, tail["RSI"], 70,
                     where=tail["RSI"] >= 70, interpolate=True, alpha=0.2, color="#E57373")
    ax2.fill_between(x, tail["RSI"], 30,
                     where=tail["RSI"] <= 30, interpolate=True, alpha=0.2, color="#81C784")
    ax2.set_ylabel("RSI")
    ax2.set_ylim(0, 100)
    ax2.set_xlabel("Trading Days (last 252)")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, f"{name}_indicators.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# ────────────────────────────────────────────────────────────
# 4.  Candlestick chart (via mplfinance)
# ────────────────────────────────────────────────────────────
def plot_candlestick(name: str, df: pd.DataFrame) -> str:
    """
    Candlestick chart for the last 90 trading days using mplfinance.
    """
    tail = df.tail(90).copy()

    # mplfinance needs a DatetimeIndex
    if "Date" in tail.columns:
        tail = tail.set_index("Date")
    tail.index = pd.to_datetime(tail.index)

    ohlcv = tail[["Open", "High", "Low", "Close", "Volume"]].copy()

    path = os.path.join(PLOT_DIR, f"{name}_candlestick.png")

    # EMA add-plots
    ap = [
        mpf.make_addplot(tail["EMA_10"], color="#4FC3F7", width=1.2, linestyle="--"),
        mpf.make_addplot(tail["EMA_20"], color="#81C784", width=1.0, linestyle="-."),
        mpf.make_addplot(tail["EMA_50"], color="#E57373", width=1.2, linestyle=":"),
    ]

    mpf.plot(
        ohlcv,
        type="candle",
        style="nightclouds",
        title=f"\n{name} — Candlestick (Last 90 Days)",
        ylabel="Price (₹)",
        volume=True,
        addplot=ap,
        savefig=dict(fname=path, dpi=120, bbox_inches="tight"),
    )
    plt.close("all")
    return path


# ────────────────────────────────────────────────────────────
# 5.  Evaluation metrics bar chart
# ────────────────────────────────────────────────────────────
def plot_metrics_summary(metrics_df: pd.DataFrame) -> str:
    """
    Grouped bar chart of RMSE and MAE (mean across OHLC) per stock.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Model Evaluation — RMSE & MAE per Stock",
                 fontsize=14, fontweight="bold")

    stocks  = metrics_df["Stock"].tolist()
    x       = np.arange(len(stocks))
    bar_w   = 0.35

    for ax, metric, color in zip(axes,
                                  ["RMSE_mean", "MAE_mean"],
                                  ["#4FC3F7", "#81C784"]):
        vals = metrics_df[metric].values
        bars = ax.bar(x, vals, color=color, alpha=0.85, width=bar_w * 2)
        ax.set_xticks(x)
        ax.set_xticklabels(stocks, rotation=45, ha="right", fontsize=9)
        ax.set_ylabel("Error (₹)")
        ax.set_title(metric.replace("_", " "))
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "metrics_summary.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


# ────────────────────────────────────────────────────────────
# 6.  Run all visualizations for one stock
# ────────────────────────────────────────────────────────────
def visualize_stock(result: dict, df: pd.DataFrame):
    """
    Generate all plots for one stock result dict.
    """
    name = result["name"]
    print(f"  Plotting {name} …")

    plot_actual_vs_predicted(name, result["y_true_real"], result["y_pred_real"])
    plot_training_loss(name)
    plot_indicators(name, df)
    try:
        plot_candlestick(name, df)
    except Exception as e:
        print(f"    [warn] Candlestick failed for {name}: {e}")
