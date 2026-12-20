#!/usr/bin/env python3
"""Frozen-model feature occlusion diagnostics for the TAIEX daily CNN.

For each saved feature-set model, replace one standardized input channel with
zero (the training mean) across the full 30-session window. Weights, labels,
dates, scaler, and all other channels remain fixed. This measures model
sensitivity to each channel; it is not a causal feature-importance estimate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, roc_auc_score

import cnn_taiex_daily_v2 as base
import cnn_taiex_ohlcv_experiment as exp

VARIANTS = exp.VARIANTS
GROUPS = {
    "volatility": ["vol30", "high_range", "low_range"],
    "volume": ["log_vol", "vol_rel5", "vol5_rel10"],
    "ohlc_trend": ["o_rel5", "o5_rel10", "h_rel5", "h5_rel10",
                   "l_rel5", "l5_rel10", "c_rel5", "c5_rel10"],
}
SPLITS = [
    ("train_in_sample", "2000-01-01", "2004-12-31", "predictions_train.csv"),
    ("test_held_out_2005", "2005-01-01", "2005-12-31", "predictions_test.csv"),
]


def unique_window_rows(rec, indices):
    return np.unique(np.concatenate([
        np.arange(int(rec.loc[i, "start_row"]), int(rec.loc[i, "end_row"]) + 1)
        for i in indices
    ]))


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    pred = (p >= 0.5).astype(int)
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": auc,
        "brier": float(brier_score_loss(y, p)),
        "predicted_up": int(pred.sum()),
        "predicted_down": int(len(pred) - pred.sum()),
        "mean_prob_up": float(p.mean()),
        "std_prob_up": float(p.std()),
    }


def safe_corr(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--window", type=int, default=30)
    args = ap.parse_args()

    model_root = Path(args.models)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    prediction_rows = []

    for variant, features in VARIANTS.items():
        folder = model_root / variant
        scaler = json.loads((folder / "scaler.json").read_text(encoding="utf-8"))
        if scaler["features"] != features:
            raise ValueError(f"{variant}: feature order differs from saved scaler")
        mu = np.asarray(scaler["mean"], dtype=np.float32)
        sd = np.asarray(scaler["scale"], dtype=np.float32)
        if len(mu) != len(features) or len(sd) != len(features):
            raise ValueError(f"{variant}: scaler dimension mismatch")

        df = exp.prepare_data(args.data, features)
        base.FEATURES = list(features)
        X_all, rec = base.make_windows(df, args.window)
        model = tf.keras.models.load_model(folder / "model.keras", compile=False)

        for split_name, start, end, saved_name in SPLITS:
            known = rec["actual_up"].notna().to_numpy()
            idx = np.flatnonzero(base.mask_dates(rec, start, end) & known)
            if not len(idx):
                raise ValueError(f"{variant}/{split_name}: no usable samples")

            X = base.scale_x(X_all[idx], mu, sd)
            y = rec.iloc[idx]["actual_up"].to_numpy(dtype=int)
            dates = pd.to_datetime(rec.iloc[idx]["date"]).dt.strftime("%Y-%m-%d").to_numpy()
            saved = pd.read_csv(folder / saved_name)
            if len(saved) != len(idx):
                raise ValueError(f"{variant}/{split_name}: saved prediction length mismatch")
            if not np.array_equal(saved["actual_up"].to_numpy(dtype=int), y):
                raise ValueError(f"{variant}/{split_name}: saved labels do not align")

            p0 = model.predict(X, verbose=0).ravel()
            if not np.allclose(saved["prob_up"].to_numpy(float), p0, atol=2e-5, rtol=2e-5):
                raise ValueError(f"{variant}/{split_name}: saved model does not reproduce baseline predictions")

            base_metrics = metrics(y, p0)
            summary_rows.append({
                "variant": variant, "split": split_name, "feature": "__BASELINE__",
                "n": len(y), **base_metrics,
                "delta_auc": 0.0, "delta_brier": 0.0,
                "mean_abs_probability_change": 0.0, "mean_probability_change": 0.0,
                "prediction_flip_count": 0, "prediction_flip_rate": 0.0,
                "probability_correlation": 1.0,
            })
            prediction_rows.append(pd.DataFrame({
                "variant": variant, "split": split_name, "feature": "__BASELINE__",
                "date": dates, "actual_up": y, "prob_baseline": p0,
                "prob_occluded": p0, "delta_probability": np.zeros(len(y)),
            }))

            # Group ablation: zero all channels in one conceptual feature family.
            for group_name, group_members in GROUPS.items():
                selected = [name for name in group_members if name in features]
                if not selected:
                    continue
                channel_indices = [features.index(name) for name in selected]
                X_occ = X.copy()
                X_occ[:, :, channel_indices] = 0.0
                p1 = model.predict(X_occ, verbose=0).ravel()
                occ_metrics = metrics(y, p1)
                delta = p1 - p0
                flips = (p1 >= 0.5) != (p0 >= 0.5)
                summary_rows.append({
                    "variant": variant, "split": split_name,
                    "feature": f"GROUP:{group_name}",
                    "group_members": ";".join(selected), "n": len(y), **occ_metrics,
                    "delta_auc": occ_metrics["roc_auc"] - base_metrics["roc_auc"],
                    "delta_brier": occ_metrics["brier"] - base_metrics["brier"],
                    "mean_abs_probability_change": float(np.mean(np.abs(delta))),
                    "mean_probability_change": float(np.mean(delta)),
                    "prediction_flip_count": int(flips.sum()),
                    "prediction_flip_rate": float(np.mean(flips)),
                    "probability_correlation": safe_corr(p0, p1),
                })
                prediction_rows.append(pd.DataFrame({
                    "variant": variant, "split": split_name,
                    "feature": f"GROUP:{group_name}", "date": dates,
                    "actual_up": y, "prob_baseline": p0,
                    "prob_occluded": p1, "delta_probability": delta,
                }))
            print(f"{variant}/{split_name}: {len(idx)} samples; {len(features)} channels tested")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "feature_group_occlusion_summary.csv", index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        out / "feature_group_occlusion_predictions.csv", index=False
    )

    report = [
        "# TAIEX CNN Frozen-Model Feature-Group Occlusion",
        "",
        "## Question",
        "",
        "Which conceptual feature groups does each already-trained CNN rely on, and does that sensitivity change between the 2000-2004 training period and held-out 2005?",
        "",
        "## Method",
        "",
        "- All saved model weights, training-only scalers, dates, labels, and 30-session windows are held fixed.",
        "- For one feature group at a time, every channel in that group is replaced with zero (the training mean) across the 30-session window. All other channels remain unchanged.",
        "- Baseline predictions are reproduced from the saved model and checked against the saved prediction CSVs before occlusion is evaluated.",
        "- Train metrics are in-sample. 2005 metrics are held out. Neither split is retrained or recalibrated.",
        "",
        "This is an input-sensitivity / ablation diagnostic, not causal proof and not a clean measure of independent feature value. Replacing one channel can create combinations unlike naturally observed market data, especially when features are correlated.",
        "",
        "## Reading the columns",
        "",
        "- delta_auc: occluded AUC minus baseline AUC. Negative means ranking discrimination worsened after removing that channel.",
        "- delta_brier: occluded Brier minus baseline Brier. Positive means probability error worsened.",
        "- mean_abs_probability_change: average size of probability movement, regardless of direction.",
        "- prediction_flip_rate: fraction of samples crossing the 0.5 decision threshold.",
        "- probability_correlation: correlation between original and occluded probabilities.",
        "",
        "A feature can move probabilities substantially without improving or worsening AUC. Therefore, do not rank channels from probability movement alone.",
        "",
        "## Results",
        "",
        "| Model | Split | Feature | ΔAUC | ΔBrier | Mean |Δp| | Flip rate | Corr(p) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        if r["feature"] == "__BASELINE__":
            continue
        report.append(
            f"| {r['variant']} | {r['split']} | {r['feature']} | "
            f"{r['delta_auc']:+.4f} | {r['delta_brier']:+.4f} | "
            f"{r['mean_abs_probability_change']:.4f} | "
            f"{r['prediction_flip_rate']:.3f} | {r['probability_correlation']:.3f} |"
        )
    report += [
        "",
        "## Interpretation limits",
        "",
        "A large negative delta_auc suggests the frozen model's ranking depends on that group in this split; it does not prove the channel contains a stable market signal.",
        "A train-versus-2005 difference indicates that the model's dependence on a channel is not transferring cleanly across these periods.",
        "A single seed, one held-out year, and one-channel-at-a-time ablation are exploratory evidence only. Follow-up should test interactions and multiple rolling-origin years before drawing broad conclusions.",
    ]
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Feature-group occlusion outputs written to {out}")


if __name__ == "__main__":
    main()
