#!/usr/bin/env python3
"""Walk-forward comparison for the one-price-one-trend experiment.

Target: next-session MA3 change, scaled by today's close.
One price is reconstructed from the forecast MA3. One trend is the
forecast MA3 slope. No next Open/Close prediction is exposed as output.
"""
from __future__ import annotations
import os, random, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/TAIEX_1980-2026_daily.csv"
OUT = ROOT / "results/one-price-one-trend"
OUT.mkdir(parents=True, exist_ok=True)

def load_data():
    df = pd.read_csv(DATA)
    df["Date"] = pd.to_datetime(df["Date"])
    for c in ["Open", "High", "Low", "Close", "VolumeRaw"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    c = df["Close"]
    ma3 = c.rolling(3).mean()
    # At date t, target is the change from today's MA3 to tomorrow's MA3.
    df["ma3"] = ma3
    df["target"] = (ma3.shift(-1) - ma3) / c
    # All predictors are known at the close of date t.
    ret = np.log(c).diff()
    for lag in [1, 2, 3, 5, 10, 20]:
        df[f"ret_{lag}"] = ret.rolling(lag).sum()
        df[f"ma_gap_{lag}"] = c / c.rolling(lag).mean() - 1
        df[f"vol_{lag}"] = ret.rolling(lag).std()
        df[f"range_{lag}"] = ((df["High"] - df["Low"]) / c).rolling(lag).mean()
    df["body"] = (df["Close"] - df["Open"]) / c
    df["upper_wick"] = (df["High"] - df[["Open", "Close"]].max(axis=1)) / c
    df["lower_wick"] = (df[["Open", "Close"]].min(axis=1) - df["Low"]) / c
    df["ma3_slope_now"] = ma3.diff() / c
    # Volume may be absent in early records; retain missingness and never fill as zero.
    if "VolumeRaw" in df:
        v = df["VolumeRaw"]
        df["volume_change"] = np.log(v.where(v > 0)).diff()
        df["volume_ma_ratio"] = v / v.rolling(20, min_periods=5).mean()
    return df.replace([np.inf, -np.inf], np.nan)

FEATURES = [c for c in [
    "ret_1","ret_2","ret_3","ret_5","ret_10","ret_20",
    "ma_gap_1","ma_gap_2","ma_gap_3","ma_gap_5","ma_gap_10","ma_gap_20",
    "vol_1","vol_2","vol_3","vol_5","vol_10","vol_20",
    "range_1","range_2","range_3","range_5","range_10","range_20",
    "body","upper_wick","lower_wick","ma3_slope_now",
    "volume_change","volume_ma_ratio"
]]

def build_sequences(X, y, lookback=20):
    xs, ys, idx = [], [], []
    for i in range(lookback - 1, len(X)):
        if np.isfinite(y[i]):
            xs.append(X[i-lookback+1:i+1])
            ys.append(y[i])
            idx.append(i)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), np.asarray(idx)

def neural_model(kind, n_features):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    inp = tf.keras.Input(shape=(20, n_features))
    if kind == "CNN":
        x = tf.keras.layers.Conv1D(32, 3, padding="causal", activation="relu")(inp)
        x = tf.keras.layers.Conv1D(32, 3, padding="causal", dilation_rate=2, activation="relu")(x)
        x = tf.keras.layers.GlobalAveragePooling1D()(x)
    elif kind == "LSTM":
        x = tf.keras.layers.LSTM(32)(inp)
    elif kind == "TCN":
        x = inp
        for dilation in [1, 2, 4]:
            residual = x
            x = tf.keras.layers.Conv1D(32, 3, padding="causal", dilation_rate=dilation, activation="relu")(x)
            x = tf.keras.layers.Dropout(0.1)(x)
            if residual.shape[-1] != 32:
                residual = tf.keras.layers.Conv1D(32, 1, padding="same")(residual)
            x = tf.keras.layers.Add()([x, residual])
        x = tf.keras.layers.GlobalAveragePooling1D()(x)
    else:  # small Transformer encoder
        x = tf.keras.layers.Dense(32)(inp)
        attn = tf.keras.layers.MultiHeadAttention(num_heads=2, key_dim=16)(x, x)
        x = tf.keras.layers.LayerNormalization()(x + attn)
        ff = tf.keras.layers.Dense(64, activation="relu")(x)
        ff = tf.keras.layers.Dense(32)(ff)
        x = tf.keras.layers.LayerNormalization()(x + ff)
        x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(16, activation="relu")(x)
    out = tf.keras.layers.Dense(1)(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return model

def main():
    df = load_data()
    df = df.dropna(subset=["ma3"]).reset_index(drop=True)
    # Use a fixed, chronological annual walk-forward: train only on dates before
    # each test year; fit scalers and models anew for each year.
    test_years = list(range(2010, int(df.Date.dt.year.max()) + 1))
    records = []
    for year in test_years:
        train = df[(df.Date.dt.year < year)].copy()
        test = df[(df.Date.dt.year == year)].copy()
        if len(train) < 1500 or len(test) == 0:
            continue
        X_train_raw = train[FEATURES].to_numpy(dtype=float)
        X_test_raw = test[FEATURES].to_numpy(dtype=float)
        y_train = train["target"].to_numpy(dtype=float)
        y_test = test["target"].to_numpy(dtype=float)
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(imputer.fit_transform(X_train_raw))
        Xte = scaler.transform(imputer.transform(X_test_raw))
        # A training label is usable only if its outcome date is still before
        # the test year. This masks the prior-year row whose target uses the
        # first test-year close.
        train_next_year = df["Date"].shift(-1).loc[train.index].dt.year.to_numpy()
        valid = np.isfinite(y_train) & (train_next_year < year)
        Xtr, ytr = Xtr[valid], y_train[valid]

        # Two transparent baselines:
        # (1) tomorrow's MA3 equals today's MA3;
        # (2) tomorrow's close equals today's close, then reconstruct MA3.
        close_persistence = (test["Close"].to_numpy() - df.loc[test.index - 2, "Close"].to_numpy()) / (3.0 * test["Close"].to_numpy())
        predictions = {
            "Naive_MA3_persistence": np.zeros(len(test)),
            "Close_persistence": close_persistence,
        }
        models = {
            "Ridge": make_pipeline(Ridge(alpha=10.0)),
            "RandomForest": RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=8, n_jobs=-1, random_state=SEED),
            "ExtraTrees": ExtraTreesRegressor(n_estimators=300, max_depth=8, min_samples_leaf=8, n_jobs=-1, random_state=SEED),
            "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=250, max_leaf_nodes=15, l2_regularization=2.0, random_state=SEED),
            "XGBoost": XGBRegressor(n_estimators=350, max_depth=3, learning_rate=0.025, subsample=0.85, colsample_bytree=0.85, reg_lambda=5, objective="reg:squarederror", n_jobs=2, random_state=SEED),
        }
        for name, model in models.items():
            try:
                model.fit(Xtr, ytr)
                predictions[name] = model.predict(Xte)
            except Exception as e:
                print(f"SKIP {year} {name}: {e}", flush=True)

        # Sequence models use the same feature set and training/test dates.
        try:
            import tensorflow as tf
            tf.get_logger().setLevel("ERROR")
            Xall = np.vstack([Xtr, Xte])
            # Keep exact chronological arrays for sequence construction.
            Xraw_all = np.vstack([X_train_raw, X_test_raw])
            Ximp_all = imputer.transform(Xraw_all)
            Xscaled_all = scaler.transform(Ximp_all)
            yall = np.concatenate([y_train, y_test])
            split = len(train)
            # Prevent the final training sequence label from using the first
            # test-year close through the shifted next-session target.
            yall[split - 1] = np.nan
            seqX, seqY, seqIdx = build_sequences(Xscaled_all, yall, 20)
            trmask = seqIdx < split
            temask = seqIdx >= split
            xseqtr, yseqtr = seqX[trmask], seqY[trmask]
            xseqte, test_idx = seqX[temask], seqIdx[temask] - split
            for kind in ["CNN", "LSTM", "TCN", "Transformer"]:
                try:
                    tf.keras.backend.clear_session()
                    net = neural_model(kind, Xscaled_all.shape[1])
                    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
                    net.fit(xseqtr, yseqtr, epochs=12, batch_size=64, validation_split=0.1, shuffle=False, verbose=0, callbacks=cb)
                    pred = np.full(len(test), np.nan)
                    pred[test_idx] = net.predict(xseqte, verbose=0).reshape(-1)
                    predictions[kind] = pred
                except Exception as e:
                    print(f"SKIP {year} {kind}: {e}", flush=True)
        except Exception as e:
            print(f"Neural models unavailable in {year}: {e}", flush=True)

        for model_name, pred in predictions.items():
            for j, (_, row) in enumerate(test.iterrows()):
                # No realized next-session OHLC exists for the final data row.
                if row.name + 1 >= len(df):
                    continue
                if j >= len(pred) or not np.isfinite(pred[j]):
                    continue
                predicted_ma3 = row["ma3"] + pred[j] * row["Close"]
                predicted_price = 3 * predicted_ma3 - row["Close"] - df.loc[row.name - 1, "Close"]
                actual_next_ma3 = df.loc[row.name + 1, "ma3"] if row.name + 1 < len(df) else np.nan
                actual_next_price = df.loc[row.name + 1, "Close"] if row.name + 1 < len(df) else np.nan
                next_row = df.loc[row.name + 1] if row.name + 1 < len(df) else None
                touched_range = bool(next_row is not None and next_row["Low"] <= predicted_price <= next_row["High"])
                actual_slope = actual_next_ma3 - row["ma3"] if np.isfinite(actual_next_ma3) else np.nan
                records.append({
                    "date": row["Date"].date().isoformat(), "test_year": year, "model": model_name,
                    "predicted_ma3": predicted_ma3, "one_price": predicted_price,
                    "one_trend_slope": predicted_ma3 - row["ma3"],
                    "actual_next_ma3": actual_next_ma3, "actual_next_close": actual_next_price,
                    "actual_next_low": next_row["Low"] if next_row is not None else np.nan,
                    "actual_next_high": next_row["High"] if next_row is not None else np.nan,
                    "price_range_contains": touched_range,
                    "trend_direction_correct": bool((predicted_ma3-row["ma3"]) * actual_slope > 0) if np.isfinite(actual_slope) else np.nan,
                    "ma3_abs_error": abs(predicted_ma3-actual_next_ma3) if np.isfinite(actual_next_ma3) else np.nan,
                    "one_price_distance_to_range": max(next_row["Low"]-predicted_price, 0, predicted_price-next_row["High"]) if next_row is not None else np.nan,
                })
        print(f"Completed test year {year}: {len(predictions)} models", flush=True)

    result = pd.DataFrame(records)
    result.to_csv(OUT / "daily_predictions.csv", index=False)
    if len(result):
        summary = result.groupby("model").agg(
            n=("date","count"),
            ma3_mae=("ma3_abs_error","mean"),
            range_contains_rate=("price_range_contains","mean"),
            trend_direction_accuracy=("trend_direction_correct","mean"),
            mean_price_distance=("one_price_distance_to_range","mean")
        ).reset_index().sort_values(["range_contains_rate","ma3_mae"], ascending=[False, True])
        summary.to_csv(OUT / "model_summary.csv", index=False)
        yearly = result.groupby(["model", "test_year"]).agg(
            n=("date", "count"),
            ma3_mae=("ma3_abs_error", "mean"),
            range_contains_rate=("price_range_contains", "mean"),
            trend_direction_accuracy=("trend_direction_correct", "mean"),
            mean_price_distance=("one_price_distance_to_range", "mean")
        ).reset_index()
        yearly.to_csv(OUT / "yearly_summary.csv", index=False)
        (OUT / "evaluation_notes.txt").write_text(
            "Target: next-session MA3 change, scaled by current close.\\n"
            "One price is reconstructed from predicted MA3.\\n"
            "Close_persistence baseline assumes next close equals current close.\\n"
            "Training rows are excluded if their next-session target date falls in the test year.\\n"
            "The final row with no realized next-session OHLC is excluded from scoring.\\n"
            "price_range_contains means the predicted price lies between next-session Low and High; "
            "it does not prove an intraday trade or executable fill.\\n",
            encoding="utf-8"
        )
        print(summary.to_string(index=False), flush=True)
        print("\\nYEARLY SUMMARY\\n", yearly.to_string(index=False), flush=True)
    else:
        raise RuntimeError("No predictions were generated.")

if __name__ == "__main__":
    main()
