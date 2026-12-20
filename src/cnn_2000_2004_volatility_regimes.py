#!/usr/bin/env python3
"""Measure frozen CNN direction skill in low/high volatility regimes during 2000-2004.

Uses saved train (in-sample) and early-stopping validation predictions. Regimes are
defined by the median trailing 30-session close-return volatility over 2000-2004.
No model is retrained and no labels or weights are changed.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, brier_score_loss
import cnn_taiex_ohlcv_experiment as exp

def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= 0.5).astype(int)
    return {
        "samples": int(len(y)),
        "actual_up_rate": float(y.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "brier_score": float(brier_score_loss(y, p)),
        "predicted_up": int(pred.sum()),
        "predicted_down": int(len(pred) - pred.sum()),
        "mean_prob_up": float(p.mean()),
        "std_prob_up": float(p.std()),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default="2004-12-31")
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    all_rows, all_preds = [], []
    thresholds = {}

    for variant, features in exp.VARIANTS.items():
        df = exp.prepare_data(args.data, features)
        if "vol30" not in df:
            raise ValueError("vol30 was not created by prepare_data")
        vol = pd.DataFrame({
            "date": pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d"),
            "vol30": df["vol30"].astype(float)
        })
        vol = vol.dropna().drop_duplicates("date")
        in_period = vol["date"].between(args.start, args.end)
        cutoff = float(vol.loc[in_period, "vol30"].median())
        thresholds[variant] = cutoff

        folder = Path(args.models) / variant
        for split, filename in [
            ("train_in_sample", "predictions_train.csv"),
            ("validation_early_stop", "predictions_validation.csv"),
        ]:
            pred_file = folder / filename
            if not pred_file.exists():
                raise FileNotFoundError(pred_file)
            p = pd.read_csv(pred_file)
            p["date"] = pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d")
            p = p.merge(vol, on="date", how="left", validate="one_to_one")
            p = p.dropna(subset=["actual_up", "prob_up", "vol30"]).copy()
            p = p[p["date"].between(args.start, args.end)].copy()
            p["regime"] = np.where(p["vol30"] <= cutoff, "low_volatility", "high_volatility")
            p["variant"] = variant
            p["split"] = split
            for regime in ("low_volatility", "high_volatility"):
                q = p[p["regime"] == regime]
                if q.empty:
                    continue
                m = metrics(q["actual_up"], q["prob_up"])
                all_rows.append({
                    "variant": variant, "split": split, "regime": regime,
                    "vol30_median_cutoff": cutoff,
                    "vol30_mean": float(q["vol30"].mean()),
                    "vol30_min": float(q["vol30"].min()),
                    "vol30_max": float(q["vol30"].max()),
                    **m
                })
            all_preds.append(p[["variant", "split", "date", "vol30", "regime",
                                "actual_up", "prob_up", "predicted_up"]])

    result = pd.DataFrame(all_rows)
    result.to_csv(out / "volatility_regime_metrics.csv", index=False)
    pd.concat(all_preds, ignore_index=True).to_csv(out / "volatility_regime_predictions.csv", index=False)

    lines = [
        "# CNN Direction Skill by Volatility Regime (2000-2004)", "",
        "## Method",
        "",
        "For each feature variant, the regime boundary is the median of trailing 30-session standard deviation of daily close-to-close returns (vol30) over 2000-2004. Samples at or below the median are low volatility; samples above it are high volatility.",
        "The vol30 regime variable is calculated from information available on the prediction date. It is used only to group results, not as a replacement feature or label.",
        "The saved CNN predictions and original next-session close-to-close Up/Down labels are used unchanged. No model is retrained.",
        "",
        "Two prediction splits are reported separately: train_in_sample predictions come from models fitted on the full 2000-2004 period and are optimistic; validation_early_stop predictions are from the chronological validation tail withheld from gradient updates during early stopping, and are the more informative check. The validation model is an early-stopping diagnostic model, not the final full-period refit.",
        "",
        "## Results", "",
        "| Model | Prediction split | Volatility regime | N | Actual Up | Accuracy | Balanced acc. | ROC-AUC | Brier | Pred Up | Mean p(Up) | vol30 mean |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for _, r in result.iterrows():
        lines.append(
            f"| {r['variant']} | {r['split']} | {r['regime']} | {r['samples']} | "
            f"{r['actual_up_rate']:.4f} | {r['accuracy']:.4f} | {r['balanced_accuracy']:.4f} | "
            f"{r['roc_auc']:.4f} | {r['brier_score']:.4f} | {r['predicted_up']} | "
            f"{r['mean_prob_up']:.4f} | {r['vol30_mean']:.6f} |"
        )
    lines += [
        "",
        "## Interpretation cautions",
        "",
        "- Do not treat train_in_sample scores as out-of-sample performance.",
        "- Compare high and low regimes within the same model and split; sample counts and actual Up rates matter.",
        "- ROC-AUC measures ranking/discrimination; balanced accuracy measures thresholded class performance; Brier measures probability error.",
        "- This is a regime-conditional diagnostic, not proof that volatility causes prediction changes. One chronological period and one seed are not enough to establish a stable relationship.",
        "",
        "## Median cutoffs by feature variant", ""
    ]
    for name, cutoff in thresholds.items():
        lines.append(f"- {name}: vol30 median = {cutoff:.8f}")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(result.to_string(index=False))
    print("Wrote:", out / "report.md")

if __name__ == "__main__":
    main()
