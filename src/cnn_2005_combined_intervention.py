#!/usr/bin/env python3
"""Combined volatility/range distribution interventions on held-out TAIEX 2005.

Loads saved models and training-only scalers. No fitting, weight updates, or label changes.
The experiment asks whether restoring selected 2005 feature distributions toward
the 2000-2004 training population changes out-of-sample direction metrics.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, brier_score_loss
import cnn_taiex_ohlcv_experiment as exp
import cnn_taiex_daily_v2 as base

CASES = [
    ("baseline", []),
    ("vol30_only", ["vol30"]),
    ("high_range_only", ["high_range"]),
    ("vol30_plus_high_range", ["vol30", "high_range"]),
    ("vol30_high_range_low_range", ["vol30", "high_range", "low_range"]),
]

def unique_window_rows(rec, indices):
    return np.unique(np.concatenate([
        np.arange(int(rec.loc[i, "start_row"]), int(rec.loc[i, "end_row"]) + 1)
        for i in indices
    ]))

def metric_row(y, p):
    pred = (p >= 0.5).astype(int)
    return {
        "samples": int(len(y)),
        "actual_up_rate": float(np.mean(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "brier_score": float(brier_score_loss(y, p)),
        "predicted_up": int(pred.sum()),
        "predicted_down": int(len(pred) - pred.sum()),
        "prob_mean": float(np.mean(p)),
        "prob_std": float(np.std(p)),
        "prob_min": float(np.min(p)),
        "prob_max": float(np.max(p)),
    }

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
    model_root, out_root = Path(a.models), Path(a.output)
    out_root.mkdir(parents=True, exist_ok=True)
    all_metrics, all_predictions = [], []

    for name, features in exp.VARIANTS.items():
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
        if not len(tr) or not len(te):
            raise ValueError(f"{name}: empty train/test split")
        train_rows, test_rows = unique_window_rows(rec, tr), unique_window_rows(rec, te)
        Xte = base.scale_x(X_all[te], mu, sd)
        y = rec.iloc[te]["actual_up"].to_numpy(dtype=int)
        if len(y) != len(Xte) or np.isnan(y).any():
            raise ValueError(f"{name}: labels and test predictions are misaligned")

        model = tf.keras.models.load_model(folder / "model.keras", compile=False)
        p0 = model.predict(Xte, verbose=0).ravel()
        saved = pd.read_csv(folder / "predictions_test.csv")
        if len(saved) != len(p0) or not np.allclose(saved["prob_up"].to_numpy(float), p0, atol=2e-5, rtol=2e-5):
            raise ValueError(f"{name}: loaded model does not reproduce saved baseline predictions")
        if not np.array_equal(saved["actual_up"].to_numpy(dtype=int), y):
            raise ValueError(f"{name}: saved test labels do not match current labels")

        index = {f: j for j, f in enumerate(features)}
        # Calculate moment-match parameters on unique source rows, in the same
        # training-scaled z-space consumed by the CNN.
        match = {}
        for f in ("vol30", "high_range", "low_range"):
            if f not in index:
                continue
            j = index[f]
            tr_z = (df.loc[train_rows, f].to_numpy(float) - float(mu[j])) / float(sd[j])
            te_z = (df.loc[test_rows, f].to_numpy(float) - float(mu[j])) / float(sd[j])
            te_std = float(np.std(te_z))
            if te_std < 1e-10:
                raise ValueError(f"{name}/{f}: test feature has near-zero variance")
            match[f] = (float(np.mean(te_z)), te_std, float(np.mean(tr_z)), float(np.std(tr_z)))

        for case, requested in CASES:
            missing = [f for f in requested if f not in index]
            if missing:
                continue
            Xmod = Xte.copy()
            for f in requested:
                j = index[f]
                te_mean, te_std, tr_mean, tr_std = match[f]
                Xmod[:, :, j] = (Xmod[:, :, j] - te_mean) * (tr_std / te_std) + tr_mean
            probs = p0 if not requested else model.predict(Xmod, verbose=0).ravel()
            m = metric_row(y, probs)
            all_metrics.append({"variant": name, "condition": case,
                                "features_restored": "+".join(requested) if requested else "none",
                                **m})
            all_predictions.append(pd.DataFrame({
                "variant": name, "condition": case,
                "date": pd.to_datetime(rec.iloc[te]["date"]).dt.strftime("%Y-%m-%d").to_numpy(),
                "actual_up": y, "prob_up": probs,
                "predicted_up": (probs >= .5).astype(int)
            }))
        print(f"{name}: {len(te)} held-out 2005 samples; available interventions={sum(1 for _, fs in CASES if all(f in index for f in fs))}")

    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv(out_root / "combined_intervention_metrics.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(out_root / "combined_intervention_predictions.csv", index=False)

    lines = [
        "# CNN 2005 Combined Volatility / Range Intervention",
        "",
        "## Question",
        "",
        "Does the CNN use volatility/range features as part of its direction signal, or does a 2005 feature-distribution shift destabilize its predictions?",
        "",
        "## Method",
        "",
        "The saved model weights, training-only scaler, 30-session windows, 2005 dates and actual labels are held fixed. No training or weight updates occur.",
        "For each available selected feature, the 2005 unique input-window rows are moment-matched in standardized feature space to the 2000-2004 unique training-window rows. Combined conditions apply the transformations simultaneously to the listed channels; all other channels remain unchanged.",
        "Conditions: baseline; vol30 only; high_range only; vol30 + high_range; vol30 + high_range + low_range. Models without vol30 omit conditions requiring vol30.",
        "",
        "This is a distribution-shift diagnostic, not a causal proof. Moment matching can create feature combinations that did not naturally occur, and it does not show what the network learned during training.",
        "",
        "## Metrics on the same actual 2005 labels",
        "",
        "| Model | Condition | Restored features | N | Actual Up | Accuracy | Balanced acc. | ROC-AUC | Brier | Pred. Up | Mean p | SD p |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for _, r in metrics.iterrows():
        lines.append(
            f"| {r['variant']} | {r['condition']} | {r['features_restored']} | {r['samples']} | "
            f"{r['actual_up_rate']:.4f} | {r['accuracy']:.4f} | {r['balanced_accuracy']:.4f} | "
            f"{r['roc_auc']:.4f} | {r['brier_score']:.4f} | {r['predicted_up']} | "
            f"{r['prob_mean']:.4f} | {r['prob_std']:.4f} |"
        )
    lines += [
        "",
        "## How to read this",
        "",
        "- If restoring volatility/range distributions improves ROC-AUC and balanced accuracy and lowers Brier score, that supports the view that the 2005 distribution shift was damaging the model's usable direction signal.",
        "- If probabilities move substantially but discrimination metrics do not improve, the feature is influencing confidence/class balance without providing reliable direction information under this test.",
        "- If restoring vol30 alone helps but adding range channels hurts (or vice versa), the model may be sensitive to interactions or inconsistent feature relationships.",
        "- If none of the interventions improves discrimination, the evidence does not support a simple volatility-distribution explanation; the model may have learned an unstable or non-transferable mapping.",
        "",
        "A single seed and one held-out year cannot establish a general rule. The next confirmation would be the same frozen-model intervention across multiple later years or rolling-origin folds."
    ]
    (out_root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
