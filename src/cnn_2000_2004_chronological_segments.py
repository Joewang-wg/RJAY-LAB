#!/usr/bin/env python3
"""Chronological quarterly CNN diagnostics for 2000-2004.

Each calendar quarter is one uninterrupted time segment. A quarter is classified
high/low volatility by comparing its mean trailing vol30 with the full-period
daily vol30 median. Saved predictions, labels, weights and training are unchanged.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, brier_score_loss
import cnn_taiex_ohlcv_experiment as exp


def score(y, p):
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
        "mean_prob_up": float(p.mean()),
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
    all_metrics, all_predictions, segment_rows = [], [], []

    for variant in exp.VARIANTS:
        # Build vol30 with the same feature-preparation code used by the CNN experiment.
        frame = exp.prepare_data(args.data, exp.VARIANTS[variant])
        vol = pd.DataFrame({
            "date": pd.to_datetime(frame["Date"]).dt.normalize(),
            "vol30": pd.to_numeric(frame["vol30"], errors="coerce"),
        }).dropna().drop_duplicates("date")
        vol = vol[(vol["date"] >= pd.Timestamp(args.start)) &
                  (vol["date"] <= pd.Timestamp(args.end))].copy()
        vol["quarter"] = vol["date"].dt.to_period("Q").astype(str)
        full_period_median = float(vol["vol30"].median())

        # A quarter remains an uninterrupted chronological block.
        segments = (vol.groupby("quarter", sort=True)
                    .agg(start_date=("date", "min"),
                         end_date=("date", "max"),
                         trading_days=("date", "nunique"),
                         mean_vol30=("vol30", "mean"),
                         median_vol30=("vol30", "median"),
                         min_vol30=("vol30", "min"),
                         max_vol30=("vol30", "max"))
                    .reset_index())
        segments["regime"] = np.where(
            segments["mean_vol30"] > full_period_median,
            "high_volatility", "low_volatility")
        segments["period_vol30_median"] = full_period_median
        segment_rows.extend(segments.assign(variant=variant).to_dict("records"))

        model_dir = Path(args.models) / variant
        for split, filename in [
            ("train_in_sample", "predictions_train.csv"),
            ("validation_early_stop", "predictions_validation.csv"),
        ]:
            pred_path = model_dir / filename
            if not pred_path.exists():
                raise FileNotFoundError(pred_path)
            p = pd.read_csv(pred_path)
            p["date"] = pd.to_datetime(p["date"]).dt.normalize()
            p = p.merge(vol[["date", "vol30", "quarter"]], on="date",
                        how="inner", validate="one_to_one")
            p = p[(p["date"] >= pd.Timestamp(args.start)) &
                  (p["date"] <= pd.Timestamp(args.end))].copy()
            p["variant"] = variant
            p["split"] = split
            p = p.merge(segments[["quarter", "start_date", "end_date",
                                  "trading_days", "mean_vol30", "regime"]],
                        on="quarter", how="left", validate="many_to_one")
            all_predictions.append(p[[
                "variant", "split", "date", "quarter", "regime", "vol30",
                "actual_up", "prob_up"
            ]])

            for _, seg in segments.iterrows():
                q = p[p["quarter"] == seg["quarter"]]
                if q.empty:
                    continue
                row = {
                    "variant": variant,
                    "split": split,
                    "segment": seg["quarter"],
                    "start_date": seg["start_date"].strftime("%Y-%m-%d"),
                    "end_date": seg["end_date"].strftime("%Y-%m-%d"),
                    "segment_trading_days": int(seg["trading_days"]),
                    "regime": seg["regime"],
                    "segment_mean_vol30": float(seg["mean_vol30"]),
                    "period_vol30_median": full_period_median,
                    **score(q["actual_up"], q["prob_up"]),
                }
                all_metrics.append(row)

    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv(out / "chronological_segment_metrics.csv", index=False)
    pd.DataFrame(segment_rows).to_csv(out / "chronological_segments.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(
        out / "chronological_segment_predictions.csv", index=False)

    lines = [
        "# CNN Direction Skill by Chronological Volatility Segments (2000-2004)", "",
        "## Method", "",
        "2000-2004 is divided into uninterrupted calendar-quarter segments. For each model variant, each quarter's mean trailing 30-session standard deviation of daily close-to-close returns (vol30) is compared with the full 2000-2004 daily vol30 median. A quarter above the median is high volatility; otherwise it is low volatility.",
        "The quarter is the unit of analysis: dates are never pulled out of order or combined across separate episodes in the main results. Quarter boundaries are calendar boundaries, not selected after inspecting model performance.",
        "Original saved CNN predictions and next-session close-to-close Up/Down labels are unchanged. No training, retraining, weight updates, or label changes occur.",
        "Train predictions are in-sample and optimistic. Validation predictions are the chronological early-stopping validation tail and are the more informative diagnostic; only quarters containing validation samples appear for that split.",
        "",
        "## Segment definitions", "",
        "| Model | Quarter | Start | End | Days | Regime | Mean vol30 | Full-period median |",
        "|---|---|---|---|---:|---|---:|---:|",
    ]
    segdf = pd.DataFrame(segment_rows)
    for _, r in segdf.iterrows():
        lines.append(
            f"| {r['variant']} | {r['quarter']} | {r['start_date'].date()} | "
            f"{r['end_date'].date()} | {int(r['trading_days'])} | {r['regime']} | "
            f"{r['mean_vol30']:.6f} | {r['period_vol30_median']:.6f} |"
        )
    lines += [
        "", "## CNN results by uninterrupted segment", "",
        "| Model | Split | Quarter | Regime | N | Actual Up | Accuracy | Balanced acc. | ROC-AUC | Brier | Pred Up | Mean p(Up) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in metrics.iterrows():
        lines.append(
            f"| {r['variant']} | {r['split']} | {r['segment']} | {r['regime']} | "
            f"{r['samples']} | {r['actual_up_rate']:.4f} | {r['accuracy']:.4f} | "
            f"{r['balanced_accuracy']:.4f} | {r['roc_auc']:.4f} | "
            f"{r['brier_score']:.4f} | {r['predicted_up']} | {r['mean_prob_up']:.4f} |"
        )
    lines += [
        "", "## Interpretation cautions", "",
        "- Compare adjacent quarters and the same model across time; a single quarter has fewer observations, so ROC-AUC and accuracy can be noisy.",
        "- A quarter's high/low label is based on its mean vol30, not on each individual day's label. This preserves contiguous chronological periods.",
        "- Train metrics are not out-of-sample evidence. Validation metrics cover only the chronological validation tail.",
        "- These diagnostics show when the frozen CNN worked or failed; they do not prove volatility caused the change.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(metrics.to_string(index=False))
    print("Wrote:", out / "report.md")


if __name__ == "__main__":
    main()
