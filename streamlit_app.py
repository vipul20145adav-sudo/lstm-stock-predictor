# ============================================================
# streamlit_app.py — Interactive dashboard for the LSTM predictor
# Run with:  streamlit run streamlit_app.py
# ============================================================

import os
import json
import datetime
from typing import Optional
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Project imports ───────────────────────────────────────────
from config import STOCKS, PLOT_DIR, RESULTS_DIR, MODEL_DIR, SEQUENCE_LEN, TARGET_COLS
from data_fetcher import fetch_stock_data
from feature_engineering import add_features
from preprocessing import get_feature_columns, load_scaler, inverse_transform_targets
from model import load_saved_model, build_lstm_model, get_callbacks, save_model
from preprocessing import preprocess_stock

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="🇮🇳 Indian Stock LSTM Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1a1f2e, #252b3b);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 16px 20px;
        text-align: center;
        transition: transform 0.2s;
    }
    .metric-card:hover { transform: translateY(-3px); }
    .metric-label { color: #8892a4; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value { color: #e2e8f0; font-size: 1.6rem; font-weight: 700; margin-top: 4px; }
    .metric-value.green { color: #68d391; }
    .metric-value.red   { color: #fc8181; }
    .section-header {
        background: linear-gradient(90deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 1.4rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s;
    }
    .stButton > button:hover { opacity: 0.85; transform: scale(1.02); }
    div[data-testid="stSidebar"] { background: #131720; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# Helper utilities
# ═══════════════════════════════════════════════════════════════

@st.cache_data(ttl=3600, show_spinner=False)
def load_stock_data(name: str) -> pd.DataFrame:
    ticker = STOCKS[name]
    raw = fetch_stock_data(ticker, name)
    return add_features(raw)


def model_exists(name: str) -> bool:
    return os.path.exists(os.path.join(MODEL_DIR, f"{name}_model.h5"))


def scaler_exists(name: str) -> bool:
    return os.path.join(MODEL_DIR, f"{name}_scaler.pkl")


@st.cache_resource(show_spinner=False)
def get_model_and_scaler(name: str):
    model  = load_saved_model(name)
    scaler = load_scaler(name)
    return model, scaler


def predict_next(name: str, df: pd.DataFrame) -> dict:
    feature_cols = get_feature_columns(df)
    model, scaler = get_model_and_scaler(name)
    scaled   = scaler.transform(df[feature_cols].values)
    last_seq = scaled[-SEQUENCE_LEN:][np.newaxis, :, :]
    pred_sc  = model.predict(last_seq, verbose=0)
    pred_real = inverse_transform_targets(pred_sc, scaler, feature_cols)
    return {c: round(float(pred_real[0, i]), 2) for i, c in enumerate(TARGET_COLS)}


def load_history(name: str) -> Optional[dict]:
    path = os.path.join(RESULTS_DIR, f"{name}_history.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def load_metrics() -> Optional[pd.DataFrame]:
    path = os.path.join(RESULTS_DIR, "evaluation_metrics.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def load_predictions() -> Optional[pd.DataFrame]:
    path = os.path.join(RESULTS_DIR, "next_day_predictions.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


# ═══════════════════════════════════════════════════════════════
# Plotly helpers
# ═══════════════════════════════════════════════════════════════

DARK_LAYOUT = dict(
    paper_bgcolor="#0e1117",
    plot_bgcolor="#131720",
    font=dict(color="#e2e8f0", family="Inter"),
    xaxis=dict(gridcolor="#1e2535", linecolor="#2d3748"),
    yaxis=dict(gridcolor="#1e2535", linecolor="#2d3748"),
)

def candlestick_fig(df: pd.DataFrame, name: str) -> go.Figure:
    tail = df.tail(120).copy()
    if "Date" in tail.columns:
        x = pd.to_datetime(tail["Date"])
    else:
        x = tail.index

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        row_heights=[0.55, 0.25, 0.20],
                        vertical_spacing=0.03)

    fig.add_trace(go.Candlestick(
        x=x, open=tail["Open"], high=tail["High"],
        low=tail["Low"], close=tail["Close"],
        name="OHLC",
        increasing_line_color="#68d391", decreasing_line_color="#fc8181",
    ), row=1, col=1)

    for ema, col in [("EMA_10", "#63b3ed"), ("EMA_20", "#68d391"), ("EMA_50", "#f6ad55")]:
        fig.add_trace(go.Scatter(x=x, y=tail[ema], name=ema,
                                  line=dict(color=col, width=1.2, dash="dot")), row=1, col=1)

    fig.add_trace(go.Scatter(x=x, y=tail["RSI"], name="RSI",
                              line=dict(color="#b794f4", width=1.4)), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#fc8181", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#68d391", row=2, col=1)

    fig.add_trace(go.Bar(x=x, y=tail["Volume"], name="Volume",
                          marker_color="#4a5568"), row=3, col=1)

    fig.update_layout(
        title=f"<b>{name}</b> — Candlestick + Indicators (Last 120 Days)",
        height=680,
        showlegend=True,
        xaxis_rangeslider_visible=False,
        **DARK_LAYOUT,
    )
    return fig


def actual_vs_pred_fig(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> go.Figure:
    colors_act  = ["#63b3ed", "#68d391", "#fc8181", "#fbd38d"]
    colors_pred = ["#3182ce", "#38a169", "#e53e3e", "#d69e2e"]

    fig = make_subplots(rows=2, cols=2,
                         subplot_titles=[f"<b>{c}</b>" for c in TARGET_COLS])
    positions = [(1,1),(1,2),(2,1),(2,2)]

    for i, (col, (r, c)) in enumerate(zip(TARGET_COLS, positions)):
        fig.add_trace(go.Scatter(y=y_true[:, i], name=f"Actual {col}",
                                  line=dict(color=colors_act[i], width=1.5)), row=r, col=c)
        fig.add_trace(go.Scatter(y=y_pred[:, i], name=f"Pred {col}",
                                  line=dict(color=colors_pred[i], width=1.2, dash="dash")),
                      row=r, col=c)

    fig.update_layout(
        title=f"<b>{name}</b> — Actual vs Predicted OHLC",
        height=560, **DARK_LAYOUT,
    )
    return fig


def loss_fig(hist: dict, name: str) -> go.Figure:
    epochs = list(range(1, len(hist["loss"]) + 1))
    fig = make_subplots(rows=1, cols=2, subplot_titles=["<b>MSE Loss</b>", "<b>MAE</b>"])

    fig.add_trace(go.Scatter(x=epochs, y=hist["loss"],     name="Train Loss",
                              line=dict(color="#63b3ed")), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs, y=hist["val_loss"], name="Val Loss",
                              line=dict(color="#fc8181", dash="dash")), row=1, col=1)

    fig.add_trace(go.Scatter(x=epochs, y=hist["mae"],     name="Train MAE",
                              line=dict(color="#68d391")), row=1, col=2)
    fig.add_trace(go.Scatter(x=epochs, y=hist["val_mae"], name="Val MAE",
                              line=dict(color="#fbd38d", dash="dash")), row=1, col=2)

    fig.update_layout(title=f"<b>{name}</b> — Training History",
                       height=380, **DARK_LAYOUT)
    return fig


# ═══════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🇮🇳 Stock LSTM")
    st.markdown("---")
    selected_stock = st.selectbox("Select Stock", list(STOCKS.keys()), index=0)
    st.markdown("---")
    st.markdown("### ⚡ Quick Actions")

    run_train = st.button("🧠 Train This Stock", use_container_width=True)
    run_all   = st.button("🚀 Train All Stocks",  use_container_width=True)
    st.markdown("---")
    st.markdown("### 📅 Data Period")
    st.info("Last 5 years of daily OHLCV")
    st.markdown("---")
    st.caption("Built with TensorFlow/Keras + Streamlit")
    st.caption(f"Last updated: {datetime.date.today()}")


# ═══════════════════════════════════════════════════════════════
# Header
# ═══════════════════════════════════════════════════════════════

st.markdown("""
<div style="background:linear-gradient(135deg,#1a1f35,#252b45);
            border-radius:16px;padding:28px 36px;margin-bottom:24px;
            border:1px solid #2d3748;">
  <h1 style="color:#e2e8f0;margin:0;font-size:2rem;">
    📈 Indian Stock Market LSTM Predictor
  </h1>
  <p style="color:#8892a4;margin:8px 0 0;font-size:0.95rem;">
    Deep learning model predicting next-day Open · High · Low · Close for 10 NSE stocks
  </p>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# Load data for selected stock
# ═══════════════════════════════════════════════════════════════

with st.spinner(f"Loading {selected_stock} data …"):
    try:
        df = load_stock_data(selected_stock)
        data_ok = True
    except Exception as e:
        st.error(f"Failed to load data: {e}")
        data_ok = False


# ═══════════════════════════════════════════════════════════════
# Training triggers
# ═══════════════════════════════════════════════════════════════

if run_train and data_ok:
    from train import train_stock
    from evaluate import evaluate_stock
    with st.spinner(f"Training LSTM for {selected_stock} … (this may take a few minutes)"):
        try:
            r = train_stock(selected_stock, df)
            ev = evaluate_stock(selected_stock, r["model"],
                                r["X_test"], r["y_test"],
                                r["scaler"], r["feature_cols"])
            st.success(f"✅ {selected_stock} trained! RMSE={ev['metrics']['RMSE_mean']:.2f} | MAE={ev['metrics']['MAE_mean']:.2f}")
            st.cache_resource.clear()
        except Exception as e:
            st.error(f"Training failed: {e}")

if run_all:
    from train import train_all_stocks
    from evaluate import evaluate_all
    with st.spinner("Training all 10 stocks … (may take 10–30 mins)"):
        try:
            results = train_all_stocks()
            metrics_df = evaluate_all(results)
            st.success(f"✅ All {len(results)} stocks trained successfully!")
            st.cache_resource.clear()
            st.cache_data.clear()
        except Exception as e:
            st.error(f"Training failed: {e}")


# ═══════════════════════════════════════════════════════════════
# Main content tabs
# ═══════════════════════════════════════════════════════════════

if data_ok:
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Charts",
        "🔮 Predictions",
        "📉 Evaluation",
        "🏋️ Training",
        "📋 All Stocks",
    ])

    # ── TAB 1: Charts ─────────────────────────────────────────
    with tab1:
        st.markdown(f'<p class="section-header">📊 {selected_stock} Market Analysis</p>',
                    unsafe_allow_html=True)

        # Candlestick
        st.plotly_chart(candlestick_fig(df, selected_stock),
                         use_container_width=True)

        # Raw OHLCV table
        with st.expander("📄 Raw Data (last 30 days)"):
            disp = df.tail(30).copy()
            if "Date" in disp.columns:
                disp = disp.set_index("Date")
            st.dataframe(
                disp[["Open", "High", "Low", "Close", "Volume"]].round(2),
                use_container_width=True,
            )

    # ── TAB 2: Predictions ────────────────────────────────────
    with tab2:
        st.markdown(f'<p class="section-header">🔮 Next-Day Prediction — {selected_stock}</p>',
                    unsafe_allow_html=True)

        if model_exists(selected_stock):
            try:
                with st.spinner("Predicting …"):
                    preds = predict_next(selected_stock, df)

                last_close = float(df["Close"].iloc[-1])

                col1, col2, col3, col4 = st.columns(4)
                labels = ["Open", "High", "Low", "Close"]
                icons  = ["🔓", "🔼", "🔽", "🔒"]

                for col_ui, label, icon in zip([col1, col2, col3, col4], labels, icons):
                    val   = preds[label]
                    delta = val - last_close
                    color = "green" if delta >= 0 else "red"
                    arrow = "▲" if delta >= 0 else "▼"
                    with col_ui:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-label">{icon} Predicted {label}</div>
                            <div class="metric-value {color}">₹{val:,.2f}</div>
                            <div style="color:{'#68d391' if delta>=0 else '#fc8181'};
                                        font-size:0.82rem;margin-top:4px;">
                                {arrow} {abs(delta):.2f} vs last close
                            </div>
                        </div>""", unsafe_allow_html=True)

                # All-stock predictions table
                st.markdown("#### 📋 All Stocks — Next-Day Predictions")
                preds_df = load_predictions()
                if preds_df is not None:
                    st.dataframe(preds_df.set_index("Stock").style.format("₹{:.2f}"),
                                  use_container_width=True)
                else:
                    st.info("Run the full pipeline (main.py) or train all stocks to see predictions.")

            except Exception as e:
                st.warning(f"Prediction unavailable: {e}")
                st.info("👆 Train the model first using the sidebar button.")
        else:
            st.info(f"⚠️ No trained model found for {selected_stock}. "
                    f"Click **🧠 Train This Stock** in the sidebar.")

    # ── TAB 3: Evaluation ─────────────────────────────────────
    with tab3:
        st.markdown(f'<p class="section-header">📉 Model Evaluation — {selected_stock}</p>',
                    unsafe_allow_html=True)

        metrics_df = load_metrics()
        if metrics_df is not None:
            # Per-stock row
            row = metrics_df[metrics_df["Stock"] == selected_stock]
            if not row.empty:
                m1, m2, m3, m4 = st.columns(4)
                for ui_col, target in zip([m1, m2, m3, m4], TARGET_COLS):
                    with ui_col:
                        rmse = row[f"RMSE_{target}"].values[0]
                        mae  = row[f"MAE_{target}"].values[0]
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-label">RMSE {target}</div>
                            <div class="metric-value">₹{rmse:.2f}</div>
                            <div class="metric-label" style="margin-top:8px;">MAE {target}</div>
                            <div class="metric-value">₹{mae:.2f}</div>
                        </div>""", unsafe_allow_html=True)

            # Summary bar chart
            st.markdown("#### 📊 RMSE & MAE — All Stocks")
            fig_metrics = px.bar(
                metrics_df, x="Stock", y=["RMSE_mean", "MAE_mean"],
                barmode="group",
                color_discrete_map={"RMSE_mean": "#63b3ed", "MAE_mean": "#68d391"},
                template="plotly_dark",
            )
            fig_metrics.update_layout(**DARK_LAYOUT, height=400)
            st.plotly_chart(fig_metrics, use_container_width=True)

            st.dataframe(metrics_df.set_index("Stock").round(2), use_container_width=True)
        else:
            st.info("No evaluation data yet. Train the models first.")

        # Actual vs Predicted chart (if saved images exist)
        img_path = os.path.join(PLOT_DIR, f"{selected_stock}_actual_vs_pred.png")
        if os.path.exists(img_path):
            st.image(img_path, caption=f"{selected_stock} — Actual vs Predicted (test set)")

    # ── TAB 4: Training loss ──────────────────────────────────
    with tab4:
        st.markdown(f'<p class="section-header">🏋️ Training History — {selected_stock}</p>',
                    unsafe_allow_html=True)

        hist = load_history(selected_stock)
        if hist:
            st.plotly_chart(loss_fig(hist, selected_stock), use_container_width=True)

            col_a, col_b = st.columns(2)
            col_a.metric("Final Train Loss", f"{hist['loss'][-1]:.6f}")
            col_a.metric("Final Val Loss",   f"{hist['val_loss'][-1]:.6f}")
            col_b.metric("Final Train MAE",  f"{hist['mae'][-1]:.4f}")
            col_b.metric("Final Val MAE",    f"{hist['val_mae'][-1]:.4f}")
            st.info(f"Training converged after {len(hist['loss'])} epochs.")
        else:
            st.info("No training history found for this stock. Train the model first.")

    # ── TAB 5: All stocks overview ────────────────────────────
    with tab5:
        st.markdown('<p class="section-header">📋 All Stocks Overview</p>',
                    unsafe_allow_html=True)

        rows = []
        for name in STOCKS:
            try:
                d = load_stock_data(name)
                rows.append({
                    "Stock":       name,
                    "Ticker":      STOCKS[name],
                    "Records":     len(d),
                    "From":        str(d["Date"].iloc[0].date()) if "Date" in d.columns else "—",
                    "To":          str(d["Date"].iloc[-1].date()) if "Date" in d.columns else "—",
                    "Last Close":  round(float(d["Close"].iloc[-1]), 2),
                    "Model Saved": "✅" if model_exists(name) else "❌",
                })
            except Exception:
                rows.append({"Stock": name, "Ticker": STOCKS[name],
                              "Records": 0, "Model Saved": "❌"})

        overview_df = pd.DataFrame(rows)
        st.dataframe(overview_df.set_index("Stock"), use_container_width=True)

        preds_df = load_predictions()
        if preds_df is not None:
            st.markdown("#### 🔮 Latest Next-Day Predictions")
            st.dataframe(preds_df.set_index("Stock").style.format(
                {c: "₹{:.2f}" for c in ["Pred_Open","Pred_High","Pred_Low","Pred_Close"]}
            ), use_container_width=True)
