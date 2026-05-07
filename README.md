# 🇮🇳 Indian Stock Market LSTM OHLC Predictor

A complete deep-learning pipeline that predicts the **next-day Open, High, Low, Close (OHLC)** prices for 10 popular Indian NSE stocks using a stacked **LSTM** model built with TensorFlow/Keras.

---

## 📁 Project Structure

```
share_market_lstm/
├── config.py              # Central settings (stocks, paths, hyperparams)
├── data_fetcher.py        # yfinance download + CSV cache
├── feature_engineering.py # Manual EMA, RSI, returns, etc.
├── preprocessing.py       # MinMaxScaler, sequence creation, train/test split
├── model.py               # LSTM architecture + callbacks
├── train.py               # Training loop (one model per stock)
├── evaluate.py            # RMSE / MAE evaluation
├── predict.py             # Next-day OHLC prediction
├── visualize.py           # Matplotlib/mplfinance plots
├── main.py                # Master pipeline orchestrator
├── streamlit_app.py       # Interactive Streamlit dashboard
├── requirements.txt       # Python dependencies
├── data/                  # Cached CSV files (auto-created)
├── models/                # Saved .h5 models + scalers (auto-created)
├── plots/                 # All generated plots (auto-created)
└── results/               # Metrics CSV + history JSON (auto-created)
```

---

## 🛠️ Setup

### 1. Create a Virtual Environment (Python 3.9.6 — Apple Silicon)

It is highly recommended to create a virtual environment to manage dependencies locally.

```bash
# 1. Create a virtual environment named ".venv"
python3 -m venv .venv

# 2. Activate the virtual environment
source .venv/bin/activate

# 3. Upgrade pip inside the environment
pip install --upgrade pip

# 4. Install dependencies (optimized for M-chip GPU)
pip install -r requirements.txt
```

> **Note for Apple M-seriepythos (M1/M2/M3/M5):** The `requirements.txt` includes
> specific versions of `tensorflow-macos`, `tensorflow-metal`, `jax`, and `jaxlib` 
> which guarantee hardware acceleration on Apple Silicon and avoid conflict errors. 
> Do **not** install plain `tensorflow` — it will fall back to CPU.

---

## 🚀 Running the Full Pipeline

### Option A — Full pipeline (fetch + train + evaluate + predict + plot)

```bash
python main.py
```

### Option B — Skip re-training (use saved models)

```bash
python main.py --skip-training
```

### Option C — Predict only (models must already be trained)

```bash
python predict.py
```

---

## 📊 Streamlit Dashboard

```bash
streamlit run streamlit_app.py
```

Opens an interactive browser dashboard with:
- 🕯️ Live candlestick + EMA/RSI charts
- 🔮 Next-day OHLC predictions per stock
- 📉 Actual vs Predicted overlay
- 🏋️ Training loss / MAE history
- 📋 All-stock evaluation table

---

## 📌 Stocks Covered

| Name       | Ticker        |
|------------|---------------|
| Reliance   | RELIANCE.NS   |
| TCS        | TCS.NS        |
| Infosys    | INFY.NS       |
| HDFC Bank  | HDFCBANK.NS   |
| ICICI Bank | ICICIBANK.NS  |
| Wipro      | WIPRO.NS      |
| Bajaj Finance | BAJFINANCE.NS |
| SBI        | SBIN.NS       |
| Titan      | TITAN.NS      |
| Maruti     | MARUTI.NS     |

---

## ⚙️ Key Hyperparameters (edit `config.py`)

| Parameter      | Default | Description                    |
|----------------|---------|--------------------------------|
| `SEQUENCE_LEN` | 60      | Past days used as input window |
| `LSTM_UNITS`   | [128,64]| Units per LSTM layer           |
| `DROPOUT_RATE` | 0.2     | Dropout probability            |
| `EPOCHS`       | 100     | Max training epochs            |
| `PATIENCE`     | 10      | Early stopping patience        |
| `BATCH_SIZE`   | 32      | Mini-batch size                |
| `TRAIN_SPLIT`  | 0.80    | 80 % train / 20 % test         |

---

## 📈 Features Engineered (manual, no external TA libs)

- **EMA** — 10, 20, 50 period Exponential Moving Averages
- **RSI** — 14-period Relative Strength Index (Wilder's method)
- **Daily Return** — Arithmetic % change
- **Log Return** — Logarithmic return
- **Price Diff** — Close − Open
- **HL Range** — High − Low
- **Volatility 20** — 20-day rolling std of log returns

---

## 📤 Outputs

| File | Description |
|------|-------------|
| `results/next_day_predictions.csv` | Next-day OHLC for all 10 stocks |
| `results/evaluation_metrics.csv`  | RMSE & MAE per stock per column  |
| `results/<STOCK>_history.json`    | Train/val loss per epoch         |
| `models/<STOCK>_model.h5`         | Trained Keras model              |
| `models/<STOCK>_scaler.pkl`       | Fitted MinMaxScaler              |
| `plots/<STOCK>_candlestick.png`   | Candlestick + EMA chart          |
| `plots/<STOCK>_indicators.png`    | RSI + EMA indicator plot         |
| `plots/<STOCK>_actual_vs_pred.png`| Actual vs Predicted OHLC         |
| `plots/<STOCK>_training_loss.png` | Loss / MAE training curves       |
| `plots/metrics_summary.png`       | All-stock RMSE/MAE bar chart     |
