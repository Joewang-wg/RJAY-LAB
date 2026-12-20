#!/usr/bin/env python3
"""One-feature-at-a-time distribution-restoration sensitivity test for saved CNNs.

Diagnostic-only: no fitting, label edits, or model weight updates.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import cnn_taiex_ohlcv_experiment as exp
import cnn_taiex_daily_v2 as base

VARIANTS = exp.VARIANTS

def unique_window_rows(rec, indices):
    return np.unique(np.concatenate([
        np.arange(int(rec.loc[i, "start_row"]), int(rec.loc[i, "end_row"]) + 1)
        for i in indices
    ]))

def stats(z):
    return float(np.mean(z)), float(np.std(z))

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--train-start", default="2000-01-01")
    p.add_argument("--train-end", default="2004-12-31")
    p.add_argument("--test-start", default="2005-01-01")
    p.add_argument("--test-end", default="2005-12-31")
    p.add_argument("--window", type=int, default=30)
    a = p.parse_args()
    model_root = Path(a.models)
    out_root = Path(a.output)
    out_root.mkdir(parents=True, exist_ok=True)
    summaries, sample_frames = [], []

    for name, features in VARIANTS.items():
        folder = model_root / name
        scaler = json.loads((folder / "scaler.json").read_text(encoding="utf-8"))
        if scaler["features"] != features:
            raise ValueError(f"{name}: saved scaler feature order differs from experiment definition")
        mu = np.asarray(scaler["mean"], dtype=np.float32)
        sd = np.asarray(scaler["scale"], dtype=np.float32)

        df = exp.prepare_data(a.data, features)
        base.FEATURES = list(features)
        X_all, rec = base.make_windows(df, a.window)
        known = rec["actual_up"].notna().to_numpy()
        tr = np.flatnonzero(base.mask_dates(rec, a.train_start, a.train_end) & known)
        te = np.flatnonzero(base.mask_dates(rec, a.test_start, a.test_end) & known)
        train_rows = unique_window_rows(rec, tr)
        test_rows = unique_window_rows(rec, te)
        Xte = base.scale_x(X_all[te], mu, sd)
        model = tf.keras.models.load_model(folder / "model.keras", compile=False)
        p0 = model.predict(Xte, verbose=0).ravel()
        saved = pd.read_csv(folder / "predictions_test.csv")
        saved_p = saved["prob_up"].to_numpy(dtype=float)
        if len(saved_p) != len(p0) or not np.allclose(saved_p, p0, atol=2e-5, rtol=2e-5):
            raise ValueError(f"{name}: loaded model predictions do not match saved baseline predictions")

        baseline_mean, baseline_std = float(p0.mean()), float(p0.std())
        summaries.append({
            "variant": name, "feature": "__BASELINE__", "n": len(p0),
            "baseline_mean": baseline_mean, "changed_mean": baseline_mean,
            "mean_delta": 0.0, "mean_abs_delta": 0.0,
            "delta_std": 0.0, "changed_std": baseline_std,
            "changed_min": float(p0.min()), "changed_max": float(p0.max()),
            "pred_up_count": int((p0 >= .5).sum()),
            "crossed_0_5_count": 0, "train_z_mean": np.nan,
            "train_z_std": np.nan, "test_z_mean": np.nan, "test_z_std": np.nan,
        })
        base_frame = pd.DataFrame({
            "variant": name, "feature": "__BASELINE__",
            "sample_index": np.arange(len(p0)),
            "date": pd.to_datetime(rec.iloc[te]["date"]).dt.strftime("%Y-%m-%d").to_numpy(),
            "prob_up": p0,
        })
        sample_frames.append(base_frame)

        for j, feature in enumerate(features):
            # Moment-match this single standardized channel from the 2005 input
            # population to the 2000-2004 training input population. All other
            # channels, time ordering, samples, weights and model parameters stay fixed.
            train_z = (df.loc[train_rows, feature].to_numpy(np.float64) - float(mu[j])) / float(sd[j])
            test_z = (df.loc[test_rows, feature].to_numpy(np.float64) - float(mu[j])) / float(sd[j])
            tr_mean, tr_std = stats(train_z)
            te_mean, te_std = stats(test_z)
            if te_std < 1e-10:
                raise ValueError(f"{name}/{feature}: test feature has near-zero variance")
            Xmod = Xte.copy()
            Xmod[:, :, j] = (Xmod[:, :, j] - te_mean) * (tr_std / te_std) + tr_mean
            p1 = model.predict(Xmod, verbose=0).ravel()
            delta = p1 - p0
            summaries.append({
                "variant": name, "feature": feature, "n": len(p0),
                "baseline_mean": baseline_mean, "changed_mean": float(p1.mean()),
                "mean_delta": float(delta.mean()), "mean_abs_delta": float(np.abs(delta).mean()),
                "delta_std": float(delta.std()), "changed_std": float(p1.std()),
                "changed_min": float(p1.min()), "changed_max": float(p1.max()),
                "pred_up_count": int((p1 >= .5).sum()),
                "crossed_0_5_count": int(((p0 >= .5) != (p1 >= .5)).sum()),
                "train_z_mean": tr_mean, "train_z_std": tr_std,
                "test_z_mean": te_mean, "test_z_std": te_std,
            })
            sample_frames.append(pd.DataFrame({
                "variant": name, "feature": feature,
                "sample_index": np.arange(len(p1)),
                "date": pd.to_datetime(rec.iloc[te]["date"]).dt.strftime("%Y-%m-%d").to_numpy(),
                "prob_up": p1, "baseline_prob_up": p0, "delta": delta,
            }))
        print(f"{name}: baseline mean={baseline_mean:.4f}, std={baseline_std:.4f}; features tested={len(features)}")

    summary = pd.DataFrame(summaries)
    summary.to_csv(out_root / "one_feature_sensitivity_summary.csv", index=False)
    pd.concat(sample_frames, ignore_index=True).to_csv(out_root / "one_feature_sensitivity_predictions.csv", index=False)

    report = [
        "# CNN 2005 One-Feature-at-a-Time Sensitivity",
        "",
        "## Method",
        "",
        "The saved CNN weights and training-only scaler are loaded; no training or weight updates occur.",
        "For each model, the original 2005 predictions are reproduced and checked against the saved predictions.",
        "Then one input feature channel at a time is moment-matched from the 2005 unique input-window rows to the 2000-2004 unique training-window rows in standardized space: subtract the 2005 mean, multiply by training SD / 2005 SD, then add the training mean.",
        "All other channels, 30-day ordering, samples, model weights and labels remain unchanged.",
        "",
        "This is a controlled sensitivity intervention, not a causal test. Moment matching can create feature combinations that did not occur naturally.",
        "",
        "## Results",
        "",
        "| Model | Feature | Baseline mean | Changed mean | Mean Δ | Mean |Δ| | Changed SD | Predicted Up | Threshold flips |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for _, r in summary.iterrows():
        report.append(
            f"| {r['variant']} | {r['feature']} | {r['baseline_mean']:.4f} | {r['changed_mean']:.4f} | "
            f"{r['mean_delta']:.4f} | {r['mean_abs_delta']:.4f} | {r['changed_std']:.4f} | "
            f"{int(r['pred_up_count'])}/{int(r['n'])} | {int(r['crossed_0_5_count'])} |"
        )
    report += [
        "",
        "## Interpretation",
        "",
        "- A large mean absolute probability change indicates sensitivity to that feature's distribution shift.",
        "- A change in probability spread or threshold-crossing count indicates that the feature affects output saturation/class balance.",
        "- Small changes do not prove a feature is irrelevant; effects may be nonlinear or interactive.",
        "- Single-channel interventions can break natural correlations, so findings should guide the next experiment rather than establish causation."
    ]
    (out_root / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
