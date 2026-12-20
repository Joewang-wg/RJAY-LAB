#!/usr/bin/env python3
"""Paired retraining experiment: each feature set with and without volatility inputs."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import cnn_taiex_daily_v2 as base
import cnn_taiex_ohlcv_experiment as exp

VOLATILITY = {"vol30", "high_range", "low_range"}

def train_one(data_path, output_root, variant, condition, features, args):
    df = exp.prepare_data(data_path, features)
    base.FEATURES = list(features)
    X_all, rec = base.make_windows(df, args.window)
    known = rec["actual_up"].notna().to_numpy()
    tr = np.flatnonzero(base.mask_dates(rec, args.train_start, args.train_end) & known)
    te = np.flatnonzero(base.mask_dates(rec, args.test_start, args.test_end) & known)
    if len(tr) < 100 or not len(te):
        raise ValueError(f"{variant}/{condition}: insufficient samples train={len(tr)} test={len(te)}")
    if np.intersect1d(tr, te).size or rec.loc[tr, "date"].max() >= rec.loc[te, "date"].min():
        raise ValueError(f"{variant}/{condition}: chronological split overlap")
    nval = max(1, int(round(len(tr) * args.validation_fraction)))
    fit_idx, val_idx = tr[:-nval], tr[-nval:]
    fit_rows = np.unique(np.concatenate([
        np.arange(int(rec.loc[i, "start_row"]), int(rec.loc[i, "end_row"]) + 1)
        for i in fit_idx
    ]))
    mu0, sd0 = base.scaler_fit(df.loc[fit_rows, features].to_numpy(np.float32))
    Xfit, Xval = base.scale_x(X_all[fit_idx], mu0, sd0), base.scale_x(X_all[val_idx], mu0, sd0)
    yfit = rec.loc[fit_idx, "actual_up"].to_numpy(np.int32)
    yval = rec.loc[val_idx, "actual_up"].to_numpy(np.int32)
    base.set_seeds(args.seed)
    model = base.build_model(args.window, len(features))
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True)
    history = model.fit(Xfit, yfit, validation_data=(Xval, yval), epochs=args.epochs,
                        batch_size=args.batch_size, shuffle=False, callbacks=[stop], verbose=0)
    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)

    train_rows = np.unique(np.concatenate([
        np.arange(int(rec.loc[i, "start_row"]), int(rec.loc[i, "end_row"]) + 1)
        for i in tr
    ]))
    mu, sd = base.scaler_fit(df.loc[train_rows, features].to_numpy(np.float32))
    Xtr, Xte = base.scale_x(X_all[tr], mu, sd), base.scale_x(X_all[te], mu, sd)
    ytr = rec.loc[tr, "actual_up"].to_numpy(np.int32)
    yte = rec.loc[te, "actual_up"].to_numpy(np.int32)
    base.set_seeds(args.seed)
    final = base.build_model(args.window, len(features))
    final.fit(Xtr, ytr, epochs=best_epoch, batch_size=args.batch_size, shuffle=False, verbose=0)
    p_tr, p_te = final.predict(Xtr, verbose=0).ravel(), final.predict(Xte, verbose=0).ravel()
    train_metrics, test_metrics = base.calc_metrics(ytr, p_tr), base.calc_metrics(yte, p_te)

    folder = Path(output_root) / f"{variant}__{condition}"
    folder.mkdir(parents=True, exist_ok=True)
    final.save(folder / "model.keras")
    (folder / "scaler.json").write_text(json.dumps({
        "features": features, "mean": mu.tolist(), "scale": sd.tolist(),
        "fit_first_feature_date": str(df.loc[train_rows[0], "Date"].date()),
        "fit_last_feature_date": str(df.loc[train_rows[-1], "Date"].date())
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    config = {
        "variant": variant, "condition": condition, "features": features,
        "seed": args.seed, "window": args.window, "epochs_max": args.epochs,
        "selected_epochs": best_epoch, "batch_size": args.batch_size,
        "validation_fraction": args.validation_fraction, "patience": args.patience,
        "train_start": args.train_start, "train_end": args.train_end,
        "test_start": args.test_start, "test_end": args.test_end,
        "train_samples": len(tr), "validation_samples": len(val_idx),
        "test_samples": len(te), "tensorflow_version": tf.__version__
    }
    (folder / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(history.history).to_csv(folder / "epoch_history.csv", index=False)
    base.add_preds(rec.loc[tr].reset_index(drop=True), p_tr, "train").to_csv(folder / "predictions_train.csv", index=False)
    base.add_preds(rec.loc[te].reset_index(drop=True), p_te, "test").to_csv(folder / "predictions_test.csv", index=False)
    result = {
        "variant": variant, "condition": condition, "features": features,
        "feature_count": len(features), "train_samples": len(tr),
        "validation_samples": len(val_idx), "test_samples": len(te),
        "selected_epochs": best_epoch, "train_metrics": train_metrics,
        "validation_metrics": base.calc_metrics(yval, model.predict(Xval, verbose=0).ravel()),
        "test_metrics": test_metrics, "test_probability_mean": float(np.mean(p_te)),
        "test_probability_std": float(np.std(p_te)),
        "test_probability_min": float(np.min(p_te)), "test_probability_max": float(np.max(p_te))
    }
    (folder / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "variant": variant, "condition": condition, "features": len(features),
        "selected_epochs": best_epoch, "test_auc": test_metrics["roc_auc"],
        "test_brier": test_metrics["brier_score"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "predicted_up": test_metrics["predicted_up_count"],
        "mean_probability": float(np.mean(p_te))
    }, ensure_ascii=False))
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--output", required=True)
    p.add_argument("--train-start", default="2000-01-01"); p.add_argument("--train-end", default="2004-12-31")
    p.add_argument("--test-start", default="2005-01-01"); p.add_argument("--test-end", default="2005-12-31")
    p.add_argument("--window", type=int, default=30); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60); p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--validation-fraction", type=float, default=.15); p.add_argument("--patience", type=int, default=8)
    args = p.parse_args()
    root = Path(args.output); root.mkdir(parents=True, exist_ok=True)
    all_results = []
    for variant, with_features in exp.VARIANTS.items():
        without_features = [f for f in with_features if f not in VOLATILITY]
        if not without_features: raise ValueError(f"{variant}: removing volatility leaves no features")
        all_results.append(train_one(args.data, root, variant, "with_volatility", with_features, args))
        all_results.append(train_one(args.data, root, variant, "without_volatility", without_features, args))

    rows, by_variant = [], {}
    for r in all_results:
        by_variant.setdefault(r["variant"], {})[r["condition"]] = r
        m = r["test_metrics"]
        rows.append({
            "variant": r["variant"], "condition": r["condition"],
            "feature_count": r["feature_count"], "features": ";".join(r["features"]),
            "train_samples": r["train_samples"], "test_samples": r["test_samples"],
            "selected_epochs": r["selected_epochs"], "test_accuracy": m["accuracy"],
            "test_balanced_accuracy": m["balanced_accuracy"], "test_roc_auc": m["roc_auc"],
            "test_brier": m["brier_score"], "test_actual_up_rate": m["positive_rate"],
            "test_predicted_up": m["predicted_up_count"], "test_predicted_down": m["predicted_down_count"],
            "test_prob_mean": r["test_probability_mean"], "test_prob_std": r["test_probability_std"]
        })
    pd.DataFrame(rows).to_csv(root / "paired_comparison.csv", index=False)
    paired = []
    for variant, pair in by_variant.items():
        w, n = pair["with_volatility"], pair["without_volatility"]
        wm, nm = w["test_metrics"], n["test_metrics"]
        paired.append({
            "variant": variant, "auc_with_volatility": wm["roc_auc"],
            "auc_without_volatility": nm["roc_auc"],
            "delta_auc_without_minus_with": nm["roc_auc"] - wm["roc_auc"],
            "brier_with_volatility": wm["brier_score"], "brier_without_volatility": nm["brier_score"],
            "delta_brier_without_minus_with": nm["brier_score"] - wm["brier_score"],
            "balanced_accuracy_with_volatility": wm["balanced_accuracy"],
            "balanced_accuracy_without_volatility": nm["balanced_accuracy"],
            "predicted_up_with_volatility": wm["predicted_up_count"],
            "predicted_up_without_volatility": nm["predicted_up_count"],
            "mean_probability_with_volatility": w["test_probability_mean"],
            "mean_probability_without_volatility": n["test_probability_mean"],
            "epochs_with_volatility": w["selected_epochs"], "epochs_without_volatility": n["selected_epochs"]
        })
    pd.DataFrame(paired).to_csv(root / "paired_effects.csv", index=False)
    (root / "results.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = [
        "# TAIEX CNN: Retrain With vs Without Volatility Features", "",
        "## Experimental design", "",
        "- Eight models: A/B/C/D feature variants, each trained from scratch with and without the volatility group.",
        "- Volatility group removed: vol30, high_range, low_range.",
        "- All other feature definitions are unchanged. Volume and OHLC moving-average features remain where included.",
        "- Same chronological training interval (2000-01-01 to 2004-12-31), held-out test interval (2005-01-01 to 2005-12-31), 30-session window, CNN architecture, Adam optimizer, batch size, maximum epochs, validation fraction, patience and Seed 42.",
        "- Each model independently selects its epoch count using the chronological validation tail, then is freshly initialized with the same seed and refit on the full training interval.",
        "- Standardization is fit on training rows only. Test labels are not used for fitting, scaling or epoch selection.",
        "",
        "No-volatility models intentionally have fewer channels. This is the intervention being tested.",
        "",
        "## Paired held-out 2005 results", "",
        "| Variant | AUC with | AUC without | ΔAUC (without − with) | Brier with | Brier without | ΔBrier | Balanced acc. with | Balanced acc. without |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for r in paired:
        report.append(
            f"| {r['variant']} | {r['auc_with_volatility']:.4f} | {r['auc_without_volatility']:.4f} | "
            f"{r['delta_auc_without_minus_with']:+.4f} | {r['brier_with_volatility']:.4f} | "
            f"{r['brier_without_volatility']:.4f} | {r['delta_brier_without_minus_with']:+.4f} | "
            f"{r['balanced_accuracy_with_volatility']:.4f} | {r['balanced_accuracy_without_volatility']:.4f} |"
        )
    report += [
        "", "## Interpretation", "",
        "- Positive ΔAUC means the model trained without volatility features ranked 2005 Up/Down outcomes better.",
        "- Negative ΔBrier means the model trained without volatility features produced better probability scores.",
        "- Accuracy alone is insufficient; read AUC, Brier, balanced accuracy, prediction balance and probability distribution together.",
        "- This is a controlled comparison for one seed and one held-out year. It cannot establish generalization across market eras.",
        "- Follow-up confirmation should use multiple seeds and rolling-origin test periods."
    ]
    (root / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Wrote paired experiment:", root / "paired_effects.csv")

if __name__ == "__main__":
    main()
