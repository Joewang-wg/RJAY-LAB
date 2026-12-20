#!/usr/bin/env python3
"""TAIEX daily 1D-CNN direction experiment v1.
Usage: python cnn_taiex_daily_v1.py TAIEX_1980-2026_daily.csv
Dependencies: pip install pandas numpy scikit-learn tensorflow
Target: next-session close > current-session close.
Chronological 70/15/15 split; no random split.
"""
import sys, random
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, roc_auc_score, confusion_matrix)

SEED, WINDOW = 42, 30
FEATURES = ["close_ret", "open_gap", "high_range", "low_range", "candle_body"]

def report(name, y, prob):
    pred = (prob >= 0.5).astype(int)
    out = {"model": name, "accuracy": accuracy_score(y, pred),
           "balanced_accuracy": balanced_accuracy_score(y, pred),
           "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred, zero_division=0),
           "confusion_matrix": confusion_matrix(y, pred).tolist()}
    try: out["roc_auc"] = roc_auc_score(y, prob)
    except ValueError: out["roc_auc"] = None
    print(out)

def main(path):
    random.seed(SEED); np.random.seed(SEED)
    df = pd.read_csv(path)
    required = {"Date", "Close", "Open", "High", "Low"}
    if required - set(df.columns):
        raise ValueError("Missing columns: " + str(sorted(required - set(df.columns))))
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in ["Close", "Open", "High", "Low"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Date", "Close", "Open", "High", "Low"])
    df = df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)

    prev = df["Close"].shift(1)
    df["close_ret"] = df["Close"] / prev - 1
    df["open_gap"] = df["Open"] / prev - 1
    df["high_range"] = df["High"] / df["Open"] - 1
    df["low_range"] = df["Low"] / df["Open"] - 1
    df["candle_body"] = df["Close"] / df["Open"] - 1
    df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(float)
    df.loc[df.index[-1], "target"] = np.nan
    df = df.dropna(subset=FEATURES + ["target"]).reset_index(drop=True)

    rows = df[FEATURES].to_numpy(dtype=np.float32)
    labels = df["target"].to_numpy(dtype=np.int32)
    X, y, target_dates, target_idx = [], [], [], []
    for t in range(WINDOW - 1, len(df)):
        X.append(rows[t-WINDOW+1:t+1]); y.append(labels[t])
        target_dates.append(df.loc[t, "Date"]); target_idx.append(t)
    X, y = np.asarray(X, np.float32), np.asarray(y, np.int32)
    target_idx = np.asarray(target_idx)
    n = len(y); tr_end, va_end = int(n*.70), int(n*.85)
    if tr_end < 100 or n-va_end < 100:
        raise ValueError("Not enough samples.")

    # Fit only on feature rows available by the last training target date.
    scaler = StandardScaler()
    scaler.fit(rows[:target_idx[tr_end-1]+1])
    X = scaler.transform(X.reshape(-1, len(FEATURES))).reshape(X.shape).astype(np.float32)
    Xtr, Xva, Xte = X[:tr_end], X[tr_end:va_end], X[va_end:]
    ytr, yva, yte = y[:tr_end], y[tr_end:va_end], y[va_end:]

    print("Rows/samples:", len(df), n, "| splits:", len(ytr), len(yva), len(yte))
    print("Train positive rate:", round(float(ytr.mean()), 4))
    print("Test dates:", target_dates[va_end].date(), "to", target_dates[-1].date())

    majority = int(ytr.mean() >= .5)
    report("majority_class", yte, np.full(len(yte), float(majority)))
    logit = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
    logit.fit(Xtr.reshape(len(Xtr), -1), ytr)
    report("logistic_regression", yte,
           logit.predict_proba(Xte.reshape(len(Xte), -1))[:, 1])

    try:
        import tensorflow as tf
    except ImportError:
        raise SystemExit("TensorFlow missing. Install with: pip install tensorflow")
    tf.keras.utils.set_random_seed(SEED)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(WINDOW, len(FEATURES))),
        tf.keras.layers.Conv1D(32, 3, activation="relu", padding="same"),
        tf.keras.layers.Conv1D(32, 3, activation="relu", padding="same"),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dropout(.20),
        tf.keras.layers.Dense(1, activation="sigmoid")])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),
                  loss="binary_crossentropy", metrics=["accuracy"])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                            restore_best_weights=True)
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=60,
              batch_size=64, shuffle=False, callbacks=[stop], verbose=2)
    report("cnn_1d_v1", yte, model.predict(Xte, verbose=0).ravel())

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python cnn_taiex_daily_v1.py TAIEX_1980-2026_daily.csv")
    main(sys.argv[1])
