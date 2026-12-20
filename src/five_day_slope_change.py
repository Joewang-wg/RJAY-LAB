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
OUT = ROOT / "results/five-day-slope-change"
OUT.mkdir(parents=True, exist_ok=True)

def load_data():
    df = pd.read_csv(DATA)
    df["Date"] = pd.to_datetime(df["Date"])
    for c in ["Open", "High", "Low", "Close", "VolumeRaw"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    c = df["Close"]
    ma5 = c.rolling(5).mean()
    # Daily MA5 slope; target is the change in that slope tomorrow.
    slope5 = ma5.diff()
    df["ma5"] = ma5
    df["ma5_slope"] = slope5
    df["target"] = (slope5.shift(-1) - slope5) / c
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
    df["ma5_slope_now"] = slope5 / c
    df["ma5_slope_change_now"] = slope5.diff() / c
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
    "body","upper_wick","lower_wick","ma5_slope_now","ma5_slope_change_now",
    "volume_change","volume_ma_ratio"
]]

def slope_phase(current_slope, next_slope):
    """Classify the next MA5-slope move relative to the current slope."""
    if not np.isfinite(current_slope) or not np.isfinite(next_slope):
        return "unknown"
    if current_slope > 0:
        return "up_accelerating" if next_slope > current_slope else (
            "up_slowing" if next_slope < current_slope else "up_steady")
    if current_slope < 0:
        return "down_accelerating" if next_slope < current_slope else (
            "down_slowing" if next_slope > current_slope else "down_steady")
    return "flat_to_up" if next_slope > 0 else ("flat_to_down" if next_slope < 0 else "flat_steady")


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
    df = df.dropna(subset=["ma5", "ma5_slope"]).reset_index(drop=True)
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

        # Baseline A: tomorrow's MA5 slope does not change.
        # Baseline B: tomorrow close equals today's close.
        close_persistence = (df.loc[test.index - 5, "Close"].to_numpy()
                             - df.loc[test.index - 4, "Close"].to_numpy()) / (5.0 * test["Close"].to_numpy())
        predictions = {
            "Slope_change_zero": np.zeros(len(test)),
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
                predicted_slope_change = pred[j] * row["Close"]
                predicted_next_slope = row["ma5_slope"] + predicted_slope_change
                actual_next_slope = df.loc[row.name + 1, "ma5_slope"]
                actual_slope_change = actual_next_slope - row["ma5_slope"]
                records.append({
                    "date": row["Date"].date().isoformat(), "test_year": year, "model": model_name,
                    "today_ma5_slope": row["ma5_slope"],
                    "predicted_slope_change": predicted_slope_change,
                    "predicted_next_slope": predicted_next_slope,
                    "actual_next_slope": actual_next_slope,
                    "actual_slope_change": actual_slope_change,
                    "slope_change_abs_error": abs(predicted_slope_change - actual_slope_change),
                    "slope_change_direction_correct": bool(np.sign(predicted_slope_change) == np.sign(actual_slope_change)),
                    "next_slope_direction_correct": bool(np.sign(predicted_next_slope) == np.sign(actual_next_slope)),
                    "slope_sign_reversal_actual": bool(np.sign(row["ma5_slope"]) != np.sign(actual_next_slope)),
                    "slope_sign_reversal_predicted": bool(np.sign(row["ma5_slope"]) != np.sign(predicted_next_slope)),
                    "actual_slope_phase": slope_phase(row["ma5_slope"], actual_next_slope),
                    "predicted_slope_phase": slope_phase(row["ma5_slope"], predicted_next_slope),
                })
        print(f"Completed test year {year}: {len(predictions)} models", flush=True)

    result = pd.DataFrame(records)
    result.to_csv(OUT / "five_day_slope_change_predictions.csv", index=False)
    if len(result):
        summary = result.groupby("model").agg(
            n=("date","count"),
            slope_change_mae=("slope_change_abs_error","mean"),
            slope_change_direction_accuracy=("slope_change_direction_correct","mean"),
            next_slope_direction_accuracy=("next_slope_direction_correct","mean"),
            actual_reversal_rate=("slope_sign_reversal_actual","mean"),
            predicted_reversal_rate=("slope_sign_reversal_predicted","mean")
        ).reset_index().sort_values("slope_change_mae")
        summary.to_csv(OUT / "five_day_slope_change_summary.csv", index=False)
        yearly = result.groupby(["model", "test_year"]).agg(
            n=("date","count"),
            slope_change_mae=("slope_change_abs_error","mean"),
            slope_change_direction_accuracy=("slope_change_direction_correct","mean"),
            next_slope_direction_accuracy=("next_slope_direction_correct","mean"),
            actual_reversal_rate=("slope_sign_reversal_actual","mean"),
            predicted_reversal_rate=("slope_sign_reversal_predicted","mean")
        ).reset_index()
        yearly.to_csv(OUT / "five_day_slope_change_yearly.csv", index=False)
        # Four interpretable slope phases, plus separate flat/steady edge cases.
        phase_rows = result[
            result["actual_slope_phase"].isin([
                "up_accelerating", "up_slowing", "down_accelerating", "down_slowing"
            ])
        ]
        phase_metrics = phase_rows.groupby("actual_slope_phase").agg(
            n=("date", "count"),
            predicted_phase_accuracy=("actual_slope_phase", lambda s: float(
                (s.to_numpy() == phase_rows.loc[s.index, "predicted_slope_phase"].to_numpy()).mean()
            )),
            actual_reversal_rate=("slope_sign_reversal_actual", "mean"),
            predicted_reversal_rate=("slope_sign_reversal_predicted", "mean"),
        ).reset_index()
        phase_metrics.to_csv(OUT / "five_day_slope_phase_metrics.csv", index=False)
        phase_confusion = pd.crosstab(
            phase_rows["actual_slope_phase"], phase_rows["predicted_slope_phase"],
            rownames=["actual_phase"], colnames=["predicted_phase"], dropna=False
        )
        phase_confusion.to_csv(OUT / "five_day_slope_phase_confusion.csv")
        # Explicit reversal detection quality, not merely overall slope-sign accuracy.
        reversal_rows = result.groupby("model").apply(
            lambda g: pd.Series({
                "actual_reversals": int(g["slope_sign_reversal_actual"].sum()),
                "predicted_reversals": int(g["slope_sign_reversal_predicted"].sum()),
                "reversal_true_positive": int((g["slope_sign_reversal_actual"] & g["slope_sign_reversal_predicted"]).sum()),
                "reversal_recall": float((g["slope_sign_reversal_actual"] & g["slope_sign_reversal_predicted"]).sum() / max(1, g["slope_sign_reversal_actual"].sum())),
                "reversal_precision": float((g["slope_sign_reversal_actual"] & g["slope_sign_reversal_predicted"]).sum() / max(1, g["slope_sign_reversal_predicted"].sum())),
            }), include_groups=False
        ).reset_index()
        reversal_rows.to_csv(OUT / "five_day_slope_reversal_metrics.csv", index=False)
        (OUT / "evaluation_notes.txt").write_text(
            "Target: next-session change in daily MA5 slope, scaled by current close.\\n"
            "Slope S_t = MA5_t - MA5_(t-1); target = S_(t+1) - S_t.\\n"
            "Slope_change_zero predicts no change in tomorrow's MA5 slope.\\n"
            "Close_persistence assumes tomorrow close equals today's close.\\n"
            "Training rows are excluded if their next-session target date falls in the test year.\\n"
            "Final row without a realized next-session close is excluded.\\n"\n            "Four slope phases: up-accelerating, up-slowing, down-accelerating, down-slowing.\\n"\n            "Slope-sign reversal precision and recall are reported separately.\\n",
            encoding="utf-8"
        )
        print(summary.to_string(index=False), flush=True)
        print("\\nYEARLY SUMMARY\\n", yearly.to_string(index=False), flush=True)
    else:
        raise RuntimeError("No predictions were generated.")

if __name__ == "__main__":
    main()
