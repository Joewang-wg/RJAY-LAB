#!/usr/bin/env python3
"""Plot quarterly actual direction, CNN probability distributions and ROC-AUC.

Uses the already-saved predictions only. No training, model loading or weight
changes. The full 2000-2004 series is the in-sample training prediction stream;
the chronological validation tail is overlaid where it exists (2004 Q2-Q4).
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cnn_taiex_ohlcv_experiment as exp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    model_root, out = Path(args.models), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    summary = []

    for variant in exp.VARIANTS:
        d = model_root / variant
        train = pd.read_csv(d / "predictions_train.csv")
        train["date"] = pd.to_datetime(train["date"])
        train["quarter"] = train["date"].dt.to_period("Q").astype(str)
        train = train[(train["date"] >= "2000-01-01") &
                      (train["date"] <= "2004-12-31")].copy()

        val_path = d / "predictions_validation.csv"
        val = pd.read_csv(val_path)
        val["date"] = pd.to_datetime(val["date"])
        val["quarter"] = val["date"].dt.to_period("Q").astype(str)
        val = val[(val["date"] >= "2000-01-01") &
                  (val["date"] <= "2004-12-31")].copy()

        quarters = sorted(train["quarter"].unique())
        if len(quarters) != 20:
            raise ValueError(f"{variant}: expected 20 quarters, got {len(quarters)}")

        tr_rows, va_rows = [], []
        for q in quarters:
            t, v = train[train.quarter == q], val[val.quarter == q]
            tr_auc = float(t["actual_up"].corr(t["prob_up"], method="spearman"))
            # Use the same rank-based AUC calculation as sklearn, handling ties.
            from sklearn.metrics import roc_auc_score
            tr_auc = (float(roc_auc_score(t["actual_up"], t["prob_up"]))
                      if t["actual_up"].nunique() == 2 else np.nan)
            va_auc = (float(roc_auc_score(v["actual_up"], v["prob_up"]))
                      if len(v) and v["actual_up"].nunique() == 2 else np.nan)
            tr_rows.append({
                "variant": variant, "quarter": q, "split": "train_in_sample",
                "n": len(t), "actual_up_rate": t["actual_up"].mean(),
                "mean_prob_up": t["prob_up"].mean(), "roc_auc": tr_auc,
                "prob_q10": t["prob_up"].quantile(.10),
                "prob_q25": t["prob_up"].quantile(.25),
                "prob_median": t["prob_up"].median(),
                "prob_q75": t["prob_up"].quantile(.75),
                "prob_q90": t["prob_up"].quantile(.90),
            })
            if len(v):
                va_rows.append({
                    "variant": variant, "quarter": q, "split": "validation_early_stop",
                    "n": len(v), "actual_up_rate": v["actual_up"].mean(),
                    "mean_prob_up": v["prob_up"].mean(), "roc_auc": va_auc,
                    "prob_q10": v["prob_up"].quantile(.10),
                    "prob_q25": v["prob_up"].quantile(.25),
                    "prob_median": v["prob_up"].median(),
                    "prob_q75": v["prob_up"].quantile(.75),
                    "prob_q90": v["prob_up"].quantile(.90),
                })

        stats = pd.DataFrame(tr_rows + va_rows)
        summary.append(stats)
        stats.to_csv(out / f"{variant}_quarterly_timeline.csv", index=False)

        x = np.arange(len(quarters), dtype=float)
        val_quarters = [q for q in quarters if q in set(val["quarter"])]
        val_x = np.array([quarters.index(q) for q in val_quarters], dtype=float)
        fig, axes = plt.subplots(3, 1, figsize=(15, 11), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1.5, 1]})
        fig.suptitle(
            f"{variant}: quarterly market direction and frozen CNN diagnostics\n"
            "2000-2004 | training predictions are in-sample; validation shown separately",
            fontsize=13)

        # Panel 1: market's realized Up share.
        axes[0].plot(x, [r["actual_up_rate"] for r in tr_rows],
                     marker="o", label="Actual Up rate (train dates)")
        if va_rows:
            axes[0].scatter(val_x, [r["actual_up_rate"] for r in va_rows],
                            marker="D", s=45, label="Actual Up rate (validation)")
        axes[0].axhline(.5, linestyle="--", linewidth=1)
        axes[0].set_ylabel("Actual Up rate")
        axes[0].set_ylim(0, 1)
        axes[0].legend(loc="best", fontsize=8)
        axes[0].grid(alpha=.25)

        # Panel 2: probability distribution by quarter, not just its mean.
        train_data = [train.loc[train.quarter == q, "prob_up"].dropna().values
                      for q in quarters]
        axes[1].boxplot(train_data, positions=x - .10, widths=.22,
                        showfliers=False, patch_artist=False,
                        medianprops={"linewidth": 1.6})
        if val_quarters:
            val_data = [val.loc[val.quarter == q, "prob_up"].dropna().values
                        for q in val_quarters]
            axes[1].boxplot(val_data, positions=val_x + .12, widths=.22,
                            showfliers=False, patch_artist=False,
                            medianprops={"linewidth": 1.8, "linestyle": "--"})
        axes[1].axhline(.5, linestyle="--", linewidth=1, label="p(Up)=0.5")
        axes[1].set_ylabel("CNN predicted p(Up)")
        axes[1].set_ylim(0, 1)
        axes[1].grid(alpha=.25)
        axes[1].legend(loc="best", fontsize=8)
        axes[1].text(.01, .02,
                     "Box = 25th-75th percentile; center = median. "
                     "Solid: in-sample train; dashed median/offset boxes: validation.",
                     transform=axes[1].transAxes, fontsize=8)

        # Panel 3: ranking ability. AUC is independent of the 0.5 decision threshold.
        axes[2].plot(x, [r["roc_auc"] for r in tr_rows],
                     marker="o", label="ROC-AUC (train, in-sample)")
        if va_rows:
            axes[2].plot(val_x, [r["roc_auc"] for r in va_rows],
                         marker="D", linestyle="--",
                         label="ROC-AUC (validation)")
        axes[2].axhline(.5, linestyle=":", linewidth=1.5, label="Random ranking = 0.5")
        axes[2].set_ylabel("ROC-AUC")
        axes[2].set_ylim(0, 1)
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(quarters, rotation=55, ha="right")
        axes[2].set_xlabel("Calendar quarter (chronological)")
        axes[2].grid(alpha=.25)
        axes[2].legend(loc="best", fontsize=8)

        fig.tight_layout(rect=[0, 0, 1, .94])
        fig.savefig(out / f"{variant}_quarterly_timeline.png", dpi=170)
        plt.close(fig)

    all_stats = pd.concat(summary, ignore_index=True)
    all_stats.to_csv(out / "quarterly_timeline_all_models.csv", index=False)
    print(all_stats.to_string(index=False))
    print(f"Wrote quarterly charts and tables to {out}")


if __name__ == "__main__":
    main()
