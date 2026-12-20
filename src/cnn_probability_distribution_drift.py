#!/usr/bin/env python3
"""Compare frozen CNN probability distributions across 2000-04 and held-out 2005."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp, wasserstein_distance

VARIANTS = [
    "A_baseline_5", "B_volatility_volume",
    "C_OHLC_moving_averages", "D_all_features",
]
SPLITS = [
    ("train_in_sample", "predictions_train.csv", "2000-2004 train (in-sample)"),
    ("validation_early_stop", "predictions_validation.csv", "2000-2004 validation (early-stop)"),
    ("test_held_out", "predictions_test.csv", "2005 held-out test"),
]
QUANTILES = [0, .01, .05, .10, .25, .50, .75, .90, .95, .99, 1]

def summarize(frame, variant, split):
    p = frame.prob_up.to_numpy(float)
    y = frame.actual_up.to_numpy(int)
    q = np.quantile(p, QUANTILES)
    row = {
        "variant": variant, "split": split, "n": len(p),
        "actual_up_rate": float(y.mean()),
        "mean": float(p.mean()), "std": float(p.std()),
        "min": float(p.min()), "max": float(p.max()),
        "fraction_ge_0_5": float(np.mean(p >= .5)),
        "fraction_ge_0_6": float(np.mean(p >= .6)),
        "fraction_le_0_4": float(np.mean(p <= .4)),
    }
    for label, value in zip(["q"+str(int(x*100)).zfill(2) for x in QUANTILES], q):
        row[label] = float(value)
    return row

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    root, out = Path(args.models), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    summaries, comparisons = [], []

    for variant in VARIANTS:
        frames = {}
        for split, filename, _ in SPLITS:
            f = pd.read_csv(root / variant / filename)
            f["prob_up"] = pd.to_numeric(f["prob_up"], errors="raise").clip(1e-7, 1-1e-7)
            f["actual_up"] = pd.to_numeric(f["actual_up"], errors="raise").astype(int)
            frames[split] = f
            summaries.append(summarize(f, variant, split))

        # Compare 2005 with both 2000-04 prediction sources separately.
        for ref in ["train_in_sample", "validation_early_stop"]:
            a = frames[ref].prob_up.to_numpy(float)
            b = frames["test_held_out"].prob_up.to_numpy(float)
            ks = ks_2samp(a, b, alternative="two-sided", method="auto")
            comparisons.append({
                "variant": variant, "reference_split": ref,
                "comparison_split": "test_held_out",
                "reference_n": len(a), "test_n": len(b),
                "mean_difference_2005_minus_reference": float(b.mean()-a.mean()),
                "std_difference_2005_minus_reference": float(b.std()-a.std()),
                "wasserstein_distance": float(wasserstein_distance(a,b)),
                "ks_statistic": float(ks.statistic),
                "ks_p_value_descriptive": float(ks.pvalue),
            })

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        fig.suptitle(f"{variant}: frozen prediction probability distribution")
        labels = [x[2] for x in SPLITS]
        colors = None
        bins = np.linspace(0, 1, 21)
        for (split, _, label) in SPLITS:
            p = frames[split].prob_up.to_numpy(float)
            axes[0].hist(p, bins=bins, density=True, histtype="step", linewidth=2, label=label)
            xs = np.sort(p)
            ys = np.arange(1, len(xs)+1) / len(xs)
            axes[1].plot(xs, ys, label=label)
        axes[0].set_title("Histogram (common 0–1 bins)")
        axes[0].set_xlabel("Predicted p(Up)")
        axes[0].set_ylabel("Density")
        axes[1].set_title("Empirical cumulative distribution")
        axes[1].set_xlabel("Predicted p(Up)")
        axes[1].set_ylabel("Cumulative fraction")
        for ax in axes:
            ax.set_xlim(0, 1)
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, .91])
        fig.savefig(out / f"{variant}_probability_distribution_drift.png", dpi=170)
        plt.close(fig)

    sm = pd.DataFrame(summaries)
    cp = pd.DataFrame(comparisons)
    sm.to_csv(out / "probability_distribution_summary.csv", index=False)
    cp.to_csv(out / "probability_distribution_comparisons.csv", index=False)

    lines = [
        "# CNN prediction probability distribution drift",
        "",
        "Frozen prediction CSVs only: no model retraining, weight changes, or probability recalibration.",
        "",
        "- Train 2000–04 predictions are in-sample and optimistic.",
        "- Validation 2000–04 predictions come from the early-stopping model; this period was excluded from gradient updates but used for early stopping/model selection.",
        "- 2005 predictions are the held-out test predictions from the final refit model.",
        "- Therefore train/validation/test are not three independent samples from one unchanged fitted model. Read them as a diagnostic comparison of the saved experiment outputs.",
        "- KS p-values are descriptive only: daily financial observations are serially dependent, so the usual independent-sample significance interpretation is not valid.",
        "- Distribution drift does not by itself imply calibration drift, loss of ranking ability, or causation.",
        "",
        "## Summary statistics",
        "",
        "| Model | Split | N | Actual Up | Mean p | SD | Median | p≥0.5 | p≥0.6 | p≤0.4 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summaries:
        lines.append(
            f"| {r['variant']} | {r['split']} | {r['n']} | {r['actual_up_rate']:.3f} | "
            f"{r['mean']:.3f} | {r['std']:.3f} | {r['q50']:.3f} | "
            f"{r['fraction_ge_0_5']:.3f} | {r['fraction_ge_0_6']:.3f} | {r['fraction_le_0_4']:.3f} |"
        )
    lines += [
        "", "## 2005 distribution-distance comparisons", "",
        "| Model | Reference | Mean shift | SD shift | Wasserstein | KS statistic | KS p (descriptive) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in comparisons:
        lines.append(
            f"| {r['variant']} | {r['reference_split']} | "
            f"{r['mean_difference_2005_minus_reference']:.3f} | "
            f"{r['std_difference_2005_minus_reference']:.3f} | "
            f"{r['wasserstein_distance']:.3f} | {r['ks_statistic']:.3f} | "
            f"{r['ks_p_value_descriptive']:.4g} |"
        )
    lines += [
        "", "## Interpretation", "",
        "A mean shift indicates the model's overall confidence level changed; an SD or quantile shift indicates its confidence spread changed. Wasserstein distance measures the average displacement between the two probability distributions. KS is a shape-difference statistic, but its p-value is not a valid standalone significance test for serially dependent daily data.",
        "",
        "Compare these findings with the separate ROC-AUC and calibration reports. A distribution can shift while ranking ability remains unchanged; conversely, a model can lose ranking ability without a large marginal probability-distribution shift.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Outputs written to {out}")

if __name__ == "__main__":
    main()
