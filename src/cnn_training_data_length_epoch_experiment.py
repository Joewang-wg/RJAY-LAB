#!/usr/bin/env python3
"""Factorial CNN experiment: training-history length (5y vs 10y) x epoch budget (60 vs 120)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import cnn_taiex_daily_v2 as base
import cnn_taiex_ohlcv_experiment as feat

VARIANTS = feat.VARIANTS
TRAIN_STARTS = {"five_years":"2000-01-01", "ten_years":"1995-01-01"}
EPOCH_CHECKPOINTS = (60, 120)

def run_one(df, variant, features, history_name, train_start, epoch_budget, args, out):
    base.FEATURES = list(base.FEATURES_DEFAULT if hasattr(base, "FEATURES_DEFAULT") else ["close_ret","open_gap","high_range","low_range","candle_body"])
    work = df.copy()
    # Feature preparation uses the established causal feature engineering implementation.
    prepared = feat.prepare_data(args.data, features)
    base.FEATURES = list(features)
    X_all, rec = base.make_windows(prepared, args.window)
    known = rec["actual_up"].notna().to_numpy()
    tr = np.flatnonzero(base.mask_dates(rec, train_start, "2004-12-31") & known)
    te = np.flatnonzero(base.mask_dates(rec, "2005-01-01", "2005-12-31") & known)
    if len(tr) < 100 or not len(te):
        raise ValueError(f"{variant}/{history_name}: insufficient samples train={len(tr)} test={len(te)}")
    if rec.loc[tr, "date"].max() >= rec.loc[te, "date"].min():
        raise ValueError("Test period must follow training period.")

    nv = max(1, int(round(len(tr) * args.validation_fraction)))
    fit_idx, val_idx = tr[:-nv], tr[-nv:]
    fit_rows = np.unique(np.concatenate([
        np.arange(rec.loc[i, "start_row"], rec.loc[i, "end_row"] + 1) for i in fit_idx]))
    mu0, sd0 = base.scaler_fit(prepared.loc[fit_rows, features].to_numpy(np.float32))
    Xfit = base.scale_x(X_all[fit_idx], mu0, sd0)
    Xval = base.scale_x(X_all[val_idx], mu0, sd0)
    yfit = rec.loc[fit_idx, "actual_up"].to_numpy(np.int32)
    yval = rec.loc[val_idx, "actual_up"].to_numpy(np.int32)

    base.set_seeds(args.seed)
    model = base.build_model(args.window, len(features))
    history = model.fit(Xfit, yfit, validation_data=(Xval, yval),
        epochs=epoch_budget, batch_size=args.batch_size, shuffle=False, verbose=0)
    hist = pd.DataFrame(history.history)
    hist.insert(0, "epoch", np.arange(1, len(hist)+1))
    hist.to_csv(out / f"{variant}_{history_name}_epochs{epoch_budget}_history.csv", index=False)

    # Validation checkpoint predictions from the same 120-epoch trajectory.
    val_prob = model.predict(Xval, verbose=0).ravel()
    val_metrics = base.calc_metrics(yval, val_prob)

    # Final refit on all training dates, preserving the original pipeline's scaler policy.
    train_rows = np.unique(np.concatenate([
        np.arange(rec.loc[i, "start_row"], rec.loc[i, "end_row"] + 1) for i in tr]))
    mu, sd = base.scaler_fit(prepared.loc[train_rows, features].to_numpy(np.float32))
    Xtr = base.scale_x(X_all[tr], mu, sd)
    Xte = base.scale_x(X_all[te], mu, sd)
    ytr = rec.loc[tr, "actual_up"].to_numpy(np.int32)
    yte = rec.loc[te, "actual_up"].to_numpy(np.int32)

    # Refit exactly at the requested epoch budget, with identical initialization seed.
    base.set_seeds(args.seed)
    final = base.build_model(args.window, len(features))
    final.fit(Xtr, ytr, epochs=epoch_budget, batch_size=args.batch_size,
              shuffle=False, verbose=0)
    p_train = final.predict(Xtr, verbose=0).ravel()
    p_test = final.predict(Xte, verbose=0).ravel()
    result = {
        "variant": variant, "features": features, "history": history_name,
        "train_start": train_start, "train_end": "2004-12-31",
        "epoch_budget": epoch_budget, "actual_epochs_run": len(hist),
        "selected_validation_epoch_min_val_loss": int(hist["val_loss"].idxmin()+1),
        "train_samples": len(tr), "validation_samples": len(val_idx), "test_samples": len(te),
        "train_first_target_date": str(rec.loc[tr, "date"].min().date()),
        "train_last_target_date": str(rec.loc[tr, "date"].max().date()),
        "validation": val_metrics,
        "train_in_sample": base.calc_metrics(ytr, p_train),
        "test_2005": base.calc_metrics(yte, p_test),
        "validation_prob_mean": float(val_prob.mean()),
        "test_prob_mean": float(p_test.mean()),
        "test_prob_std": float(p_test.std()),
    }
    folder = out / variant
    folder.mkdir(parents=True, exist_ok=True)
    final.save(folder / f"{history_name}_epochs{epoch_budget}.keras")
    pred = rec.loc[te].reset_index(drop=True).copy()
    pred["prob_up"] = p_test
    pred["predicted_up"] = (p_test >= .5).astype(int)
    pred.to_csv(folder / f"{history_name}_epochs{epoch_budget}_test_2005.csv", index=False)
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--validation-fraction", type=float, default=.15)
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    # Build each feature set separately; the feature builder retains only causal rolling features.
    for variant, features in VARIANTS.items():
        for history_name, train_start in TRAIN_STARTS.items():
            for epoch_budget in EPOCH_CHECKPOINTS:
                print(f"RUN {variant} {history_name} {epoch_budget}", flush=True)
                results.append(run_one(None, variant, features, history_name,
                                       train_start, epoch_budget, args, out))
    frame = pd.json_normalize(results)
    frame.to_csv(out / "factorial_results.csv", index=False)
    compact = []
    for r in results:
        compact.append({
            "model": r["variant"], "history": r["history"], "train_start": r["train_start"],
            "epochs": r["epoch_budget"], "actual_epochs_run": r["actual_epochs_run"],
            "train_n": r["train_samples"], "validation_n": r["validation_samples"],
            "test_n": r["test_samples"], "val_auc": r["validation"]["roc_auc"],
            "val_accuracy": r["validation"]["accuracy"], "val_balanced_accuracy": r["validation"]["balanced_accuracy"],
            "test_auc_2005": r["test_2005"]["roc_auc"], "test_accuracy_2005": r["test_2005"]["accuracy"],
            "test_balanced_accuracy_2005": r["test_2005"]["balanced_accuracy"],
            "test_brier_2005": r["test_2005"]["brier_score"],
            "test_pred_up_2005": r["test_2005"]["predicted_up_count"],
            "test_mean_p_up_2005": r["test_prob_mean"], "test_sd_p_up_2005": r["test_prob_std"],
            "best_val_epoch": r["selected_validation_epoch_min_val_loss"]
        })
    summary = pd.DataFrame(compact)
    summary.to_csv(out / "comparison_summary.csv", index=False)
    lines = [
        "# CNN training-history length × epoch-budget experiment", "",
        "## Design",
        "- Same seed (42), 30-session input window, architecture, feature definitions, optimizer, batch size and 2005 held-out test period.",
        "- Factor 1: training history starts in 2000 (5 years) or 1995 (10 years); both end 2004-12-31.",
        "- Factor 2: fixed final-refit training budgets of 60 or 120 epochs.",
        "- For each model/history pair, a chronological final 15% validation tail is used to inspect learning curves and validation performance; the final test model is then refit on all training dates for exactly the stated epoch budget.",
        "- No early stopping in the final refit: this deliberately tests 60 vs 120 epochs. Validation curves are retained to expose overfitting rather than silently selecting a preferred checkpoint.",
        "- All four existing feature variants A–D are tested. 2005 is never used for fitting, scaling, or epoch selection.",
        "", "## 2005 held-out comparison", "",
        "| Model | History | Epochs | Train N | Val AUC | Test AUC | Test balanced acc. | Test Brier | Pred. Up | Mean p(Up) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for r in compact:
        lines.append(f"| {r['model']} | {r['history']} | {r['epochs']} | {r['train_n']} | {r['val_auc']:.3f} | {r['test_auc_2005']:.3f} | {r['test_balanced_accuracy_2005']:.3f} | {r['test_brier_2005']:.3f} | {r['test_pred_up_2005']} | {r['test_mean_p_up_2005']:.3f} |")
    lines += [
        "", "## Reading the experiment",
        "- A consistent improvement from 5y to 10y at both epoch budgets supports the 'not enough historical variety' hypothesis.",
        "- A consistent improvement from 60 to 120 epochs at both history lengths supports the 'not trained long enough' hypothesis.",
        "- If validation loss improves while 2005 worsens, the extra epochs are overfitting or fitting relationships that do not transfer.",
        "- If neither factor improves held-out discrimination, the cause may be feature/label/model limitations or non-stationary relationships; this experiment alone cannot identify which.",
        "- Compare ROC-AUC and balanced accuracy, not accuracy alone. Also inspect prediction balance and probability distributions.",
        "- This is one seed and one test year: diagnostic evidence, not a final generalization claim."
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary.to_string(index=False), flush=True)

if __name__ == "__main__":
    main()
