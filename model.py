# ============================================================
# model.py — LSTM architecture builder
# ============================================================

import os
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (LSTM, Dense, Dropout,
                                      BatchNormalization, Input)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from config import (LSTM_UNITS, DROPOUT_RATE, DENSE_UNITS,
                    LEARNING_RATE, SEQUENCE_LEN, MODEL_DIR, RANDOM_SEED)

# Reproducibility
tf.random.set_seed(RANDOM_SEED)


def build_lstm_model(n_features: int,
                     seq_len: int    = SEQUENCE_LEN,
                     lstm_units: list = LSTM_UNITS,
                     dropout: float   = DROPOUT_RATE,
                     lr: float        = LEARNING_RATE) -> tf.keras.Model:
    """
    Build a stacked LSTM model.

    Architecture:
        Input  →  LSTM(128, return_sequences=True)  →  Dropout
               →  BatchNorm
               →  LSTM(64, return_sequences=False)  →  Dropout
               →  BatchNorm
               →  Dense(32, relu)
               →  Dense(4)   ← predicts Open, High, Low, Close

    Parameters
    ----------
    n_features : int   number of input features
    seq_len    : int   look-back window length
    lstm_units : list  units for each LSTM layer
    dropout    : float dropout probability
    lr         : float Adam learning-rate
    """
    model = Sequential(name="LSTM_OHLC_Predictor")

    model.add(Input(shape=(seq_len, n_features)))

    # ── First LSTM layer ──────────────────────────────────────
    model.add(LSTM(lstm_units[0],
                   return_sequences=True,
                   kernel_regularizer=tf.keras.regularizers.l2(1e-4)))
    model.add(Dropout(dropout))
    model.add(BatchNormalization())

    # ── Second LSTM layer ─────────────────────────────────────
    model.add(LSTM(lstm_units[1],
                   return_sequences=False,
                   kernel_regularizer=tf.keras.regularizers.l2(1e-4)))
    model.add(Dropout(dropout))
    model.add(BatchNormalization())

    # ── Dense head ────────────────────────────────────────────
    model.add(Dense(32, activation="relu"))
    model.add(Dense(DENSE_UNITS, activation="linear"))   # 4 outputs: OHLC

    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="mse",
        metrics=["mae"],
    )
    return model


def get_callbacks(name: str, patience: int = 10) -> list:
    """
    Return standard training callbacks:
    - EarlyStopping   — stop when val_loss stops improving
    - ReduceLROnPlateau — halve LR on plateau
    - ModelCheckpoint — save the best weights
    """
    ckpt_path = os.path.join(MODEL_DIR, f"{name}_best.h5")

    return [
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=ckpt_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
    ]


def save_model(model: tf.keras.Model, name: str) -> str:
    """Save the full Keras model and return its path."""
    path = os.path.join(MODEL_DIR, f"{name}_model.h5")
    model.save(path)
    print(f"  [saved] Model → {path}")
    return path


def load_saved_model(name: str) -> tf.keras.Model:
    """Load a previously saved model by stock name."""
    path = os.path.join(MODEL_DIR, f"{name}_model.h5")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    return load_model(path)


if __name__ == "__main__":
    # Quick architecture check
    m = build_lstm_model(n_features=15)
    m.summary()
