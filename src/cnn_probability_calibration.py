#!/usr/bin/env python3
"""Calibration diagnostics for frozen TAIEX CNN predictions; never retrains models."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

VARIANTS = [
    "A_baseline_5", "B_volatility_volume",
    "C_OHLC_moving_averages", "D_all_features",
]

def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan
    brier = float(brier_score_loss(y, p))
    ll = float(log_loss(y, p, labels=[0, 1]))
    return {"n": len(y), "actual_up_rate": float(y.mean()),
            "mean_prob_up": float(p.mean()), "roc_auc": auc,
            "brier": brier, "log_loss": ll}

def reliability_bins(frame, variant, split, quarter=None, n_bins=5):
    d = frame.copy()
    if quarter is not None:
        d = d[pd.to_datetime(d["date"]).dt.to_period("Q").astype(str) == quarter]
    d = d.dropna(subset=["actual_up", "prob_up"]).sort_values("prob_up").reset_index(drop=True)
    if d.empty:
        return []
    # Equal-frequency bins avoid empty tails when probabilities occupy a narrow range.
    k = min(n_bins, len(d))
    labels = np.array_split(np.arange(len(d)), k)
    rows = []
    for i, ix in enumerate(labels, 1):
        z = d.iloc[ix]
        rows.append({
            "variant": variant, "split": split, "quarter": quarter or "ALL",
            "bin": i, "n": len(z),
            "prob_min": float(z.prob_up.min()), "prob_max": float(z.prob_up.max()),
            "mean_predicted": float(z.prob_up.mean()),
            "observed_up_rate": float(z.actual_up.mean()),
            "calibration_gap": float(z.actual_up.mean() - z.prob_up.mean()),
        })
    return rows

def ece_from_bins(rows):
    if not rows:
        return np.nan
    total = sum(r["n"] for r in rows)
    return float(sum(r["n"] * abs(r["calibration_gap"]) for r in rows) / total)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    root, out = Path(args.models), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    all_metrics, all_bins, all_quarters = [], [], []

    for variant in VARIANTS:
        folder = root / variant
        split_frames = {}
        for split, filename in [
            ("train_in_sample", "predictions_train.csv"),
            ("validation_early_stop", "predictions_validation.csv"),
            ("test_held_out", "predictions_test.csv"),
        ]:
            f = pd.read_csv(folder / filename)
            f["date"] = pd.to_datetime(f["date"])
            f["actual_up"] = f["actual_up"].astype(int)
            f["prob_up"] = f["prob_up"].astype(float).clip(1e-7, 1-1e-7)
            split_frames[split] = f
            m = metrics(f.actual_up, f.prob_up)
            bins = reliability_bins(f, variant, split, n_bins=5)
            m["variant"], m["split"] = variant, split
            m["ece_5_quantile_bins"] = ece_from_bins(bins)
            all_metrics.append(m)
            all_bins.extend(bins)

            # Quarter-level diagnostics; three equal-count bins per quarter when possible.
            f["quarter"] = f.date.dt.to_period("Q").astype(str)
            for q, qf in f.groupby("quarter", sort=True):
                qm = metrics(qf.actual_up, qf.prob_up)
                qb = reliability_bins(qf, variant, split, quarter=q, n_bins=3)
                qm.update({"variant": variant, "split": split, "quarter": q,
                           "ece_3_quantile_bins": ece_from_bins(qb)})
                all_quarters.append(qm)
                all_bins.extend(qb)

        # One reliability chart per model: train, validation, held-out 2005.
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True)
        fig.suptitle(f"{variant}: probability calibration (frozen predictions)")
        for ax, (split, frame) in zip(axes, split_frames.items()):
            rows = [r for r in all_bins if r["variant"] == variant and
                    r["split"] == split and r["quarter"] == "ALL"]
            ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Perfect calibration")
            if rows:
                xs = [r["mean_predicted"] for r in rows]
                ys = [r["observed_up_rate"] for r in rows]
                sizes = [max(24, r["n"] * 2) for r in rows]
                ax.scatter(xs, ys, s=sizes)
                for r in rows:
                    ax.annotate(str(r["n"]), (r["mean_predicted"], r["observed_up_rate"]),
                                xytext=(4, 4), textcoords="offset points", fontsize=8)
            ax.set_title(f"{split}\nN={len(frame)}")
            ax.set_xlabel("Mean predicted p(Up)")
            ax.grid(alpha=.25)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        axes[0].set_ylabel("Observed Up frequency")
        axes[0].legend(fontsize=8, loc="upper left")
        fig.tight_layout(rect=[0, 0, 1, .90])
        fig.savefig(out / f"{variant}_reliability.png", dpi=170)
        plt.close(fig)

    pd.DataFrame(all_metrics).to_csv(out / "calibration_metrics_by_split.csv", index=False)
    pd.DataFrame(all_quarters).to_csv(out / "calibration_metrics_by_quarter.csv", index=False)
    pd.DataFrame(all_bins).to_csv(out / "calibration_reliability_bins.csv", index=False)

    # A concise human-readable report, preserving the train/validation/test distinction.
    report = [
        "# CNN probability calibration diagnostics",
        "",
        "No model was trained, loaded, or modified. These diagnostics use the saved prediction CSVs only.",
        "",
        "- Train predictions are in-sample and optimistic.",
        "- Validation predictions are from the chronological early-stopping tail and were not used for gradient updates.",
        "- Test predictions are the held-out 2005 period.",
        "- Reliability bins are equal-frequency (up to five bins per split; three per quarter).",
        "- ECE is the sample-weighted absolute gap between mean predicted probability and observed Up frequency across bins.",
        "- Brier and log loss combine calibration and discrimination effects; they are not pure calibration measures.",
        "",
        "## Overall split metrics",
        "",
        "| Model | Split | N | Actual Up | Mean p(Up) | ROC-AUC | Brier | Log loss | ECE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_metrics:
        report.append(
            f"| {r['variant']} | {r['split']} | {r['n']} | {r['actual_up_rate']:.3f} | "
            f"{r['mean_prob_up']:.3f} | {r['roc_auc']:.3f} | {r['brier']:.3f} | "
            f"{r['log_loss']:.3f} | {r['ece_5_quantile_bins']:.3f} |"
        )
    report += [
        "", "## Interpretation limits", "",
        "A low ECE on a small sample is not proof of reliable probabilities. Read each bin's sample count and the reliability plots.",
        "Quarter-level validation has only about 60-65 observations per quarter; its three-bin estimates are noisy.",
        "The training split is shown only as an in-sample reference and must not be compared as if it were out-of-sample.",
        "No post-hoc calibrator is fitted in this experiment.",
    ]
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"Calibration outputs written to {out}")

if __name__ == "__main__":
    main()
