#!/usr/bin/env python3
"""Multi-seed paired volatility ablation with rolling-origin year tests."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import cnn_taiex_daily_v2 as base
import cnn_taiex_ohlcv_experiment as exp

VOLATILITY = {"vol30", "high_range", "low_range"}
SEEDS_DEFAULT = [42, 123, 456, 789, 2026]
TEST_YEARS_DEFAULT = [2005, 2010, 2015, 2020, 2025]

def train_evaluate(df, features, seed, test_year, args):
    base.FEATURES = list(features)
    data = df.dropna(subset=list(features)).reset_index(drop=True)
    X_all, rec = base.make_windows(data, args.window)
    known = rec["actual_up"].notna().to_numpy()
    train_start = f"{test_year-args.train_years}-01-01"
    train_end = f"{test_year-1}-12-31"
    test_start = f"{test_year}-01-01"
    test_end = f"{test_year}-12-31"
    tr = np.flatnonzero(base.mask_dates(rec, train_start, train_end) & known)
    te = np.flatnonzero(base.mask_dates(rec, test_start, test_end) & known)
    if len(tr) < 100 or len(te) < 50:
        raise ValueError(f"Insufficient data for {test_year}: train={len(tr)} test={len(te)}")
    if rec.loc[tr, "date"].max() >= rec.loc[te, "date"].min():
        raise ValueError("Chronological train/test split violation.")

    nval = max(1, int(round(len(tr) * args.validation_fraction)))
    fit_idx, val_idx = tr[:-nval], tr[-nval:]
    if len(fit_idx) < 100:
        raise ValueError("Too few gradient-fit samples.")
    fit_rows = np.unique(np.concatenate([
        np.arange(int(rec.loc[i, "start_row"]), int(rec.loc[i, "end_row"])+1)
        for i in fit_idx
    ]))
    mu0, sd0 = base.scaler_fit(data.loc[fit_rows, features].to_numpy(np.float32))
    Xfit, Xval = base.scale_x(X_all[fit_idx], mu0, sd0), base.scale_x(X_all[val_idx], mu0, sd0)
    yfit = rec.loc[fit_idx, "actual_up"].to_numpy(np.int32)
    yval = rec.loc[val_idx, "actual_up"].to_numpy(np.int32)

    tf.keras.backend.clear_session()
    base.set_seeds(seed)
    model = base.build_model(args.window, len(features))
    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=args.patience, restore_best_weights=True
    )
    history = model.fit(
        Xfit, yfit, validation_data=(Xval, yval), epochs=args.epochs,
        batch_size=args.batch_size, shuffle=False, callbacks=[stop], verbose=0
    )
    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    val_prob = model.predict(Xval, verbose=0).ravel()
    val_metrics = base.calc_metrics(yval, val_prob)

    train_rows = np.unique(np.concatenate([
        np.arange(int(rec.loc[i, "start_row"]), int(rec.loc[i, "end_row"])+1)
        for i in tr
    ]))
    mu, sd = base.scaler_fit(data.loc[train_rows, features].to_numpy(np.float32))
    Xtr, Xte = base.scale_x(X_all[tr], mu, sd), base.scale_x(X_all[te], mu, sd)
    ytr = rec.loc[tr, "actual_up"].to_numpy(np.int32)
    yte = rec.loc[te, "actual_up"].to_numpy(np.int32)

    tf.keras.backend.clear_session()
    base.set_seeds(seed)
    final = base.build_model(args.window, len(features))
    final.fit(
        Xtr, ytr, epochs=best_epoch, batch_size=args.batch_size,
        shuffle=False, verbose=0
    )
    test_prob = final.predict(Xte, verbose=0).ravel()
    test_metrics = base.calc_metrics(yte, test_prob)
    return {
        "seed": seed, "test_year": test_year, "train_start": train_start,
        "train_end": train_end, "train_samples": len(tr), "validation_samples": len(val_idx),
        "test_samples": len(te), "selected_epochs": best_epoch,
        "validation_auc": val_metrics["roc_auc"], "validation_brier": val_metrics["brier_score"],
        "test_auc": test_metrics["roc_auc"], "test_brier": test_metrics["brier_score"],
        "test_accuracy": test_metrics["accuracy"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "actual_up_rate": test_metrics["positive_rate"],
        "predicted_up": test_metrics["predicted_up_count"],
        "predicted_down": test_metrics["predicted_down_count"],
        "probability_mean": float(np.mean(test_prob)),
        "probability_std": float(np.std(test_prob)),
        "features": ";".join(features),
    }, base.add_preds(rec.loc[te].reset_index(drop=True), test_prob, "test")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seeds", default=",".join(map(str, SEEDS_DEFAULT)))
    p.add_argument("--test-years", default=",".join(map(str, TEST_YEARS_DEFAULT)))
    p.add_argument("--train-years", type=int, default=5)
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--validation-fraction", type=float, default=.15)
    p.add_argument("--patience", type=int, default=8)
    args = p.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    years = [int(x) for x in args.test_years.split(",") if x.strip()]
    if len(seeds) < 2 or len(years) < 2:
        raise ValueError("Use at least two seeds and two test years.")
    if len(set(seeds)) != len(seeds) or len(set(years)) != len(years):
        raise ValueError("Seeds and test years must be unique.")

    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    # Build each feature set once. Feature engineering is causal/backward-looking.
    full = {}
    for variant, with_features in exp.VARIANTS.items():
        without_features = [f for f in with_features if f not in VOLATILITY]
        full[(variant, "with_volatility")] = (with_features, exp.prepare_data(args.data, with_features))
        full[(variant, "without_volatility")] = (without_features, exp.prepare_data(args.data, without_features))

    results, predictions = [], []
    total = len(seeds) * len(years) * len(full)
    counter = 0
    for year in years:
        for seed in seeds:
            for (variant, condition), (features, df) in full.items():
                counter += 1
                print(f"[{counter}/{total}] year={year} seed={seed} variant={variant} condition={condition}", flush=True)
                row, pred = train_evaluate(df, features, seed, year, args)
                row.update({"variant": variant, "condition": condition})
                results.append(row)
                pred["seed"] = seed
                pred["test_year"] = year
                pred["variant"] = variant
                pred["condition"] = condition
                predictions.append(pred)

    raw = pd.DataFrame(results)
    raw.to_csv(root / "seed_year_results.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(root / "test_predictions_all.csv", index=False)

    # Paired differences: without-vol minus with-vol, matched on seed/year/variant.
    idx = ["seed", "test_year", "variant"]
    wide = raw.pivot(index=idx, columns="condition", values=["test_auc", "test_brier", "test_balanced_accuracy", "predicted_up"])
    paired = pd.DataFrame(index=wide.index).reset_index()
    for metric in ["test_auc", "test_brier", "test_balanced_accuracy", "predicted_up"]:
        paired[f"{metric}_with"] = wide[(metric, "with_volatility")].to_numpy()
        paired[f"{metric}_without"] = wide[(metric, "without_volatility")].to_numpy()
        paired[f"delta_{metric}_without_minus_with"] = (
            wide[(metric, "without_volatility")] - wide[(metric, "with_volatility")]
        ).to_numpy()
    paired.to_csv(root / "paired_seed_year_effects.csv", index=False)

    aggregate = raw.groupby(["test_year", "variant", "condition"], as_index=False).agg(
        seeds=("seed", "nunique"),
        auc_mean=("test_auc", "mean"), auc_sd=("test_auc", "std"),
        brier_mean=("test_brier", "mean"), brier_sd=("test_brier", "std"),
        balanced_accuracy_mean=("test_balanced_accuracy", "mean"),
        predicted_up_mean=("predicted_up", "mean"),
        probability_mean=("probability_mean", "mean"),
        selected_epochs_mean=("selected_epochs", "mean")
    )
    aggregate.to_csv(root / "year_seed_summary.csv", index=False)
    paired_agg = paired.groupby(["test_year", "variant"], as_index=False).agg(
        seeds=("seed", "nunique"),
        delta_auc_mean=("delta_test_auc_without_minus_with", "mean"),
        delta_auc_sd=("delta_test_auc_without_minus_with", "std"),
        delta_brier_mean=("delta_test_brier_without_minus_with", "mean"),
        delta_balanced_accuracy_mean=("delta_test_balanced_accuracy_without_minus_with", "mean"),
        no_vol_auc_better_fraction=("delta_test_auc_without_minus_with", lambda x: float((x > 0).mean()))
    )
    paired_agg.to_csv(root / "paired_year_summary.csv", index=False)

    lines = [
        "# CNN multi-seed and rolling-origin volatility ablation", "",
        "## Design", "",
        f"- Seeds: {seeds}",
        f"- Held-out test years: {years}",
        f"- Fixed rolling training window: {args.train_years} calendar years immediately before each test year.",
        f"- Models: {len(seeds)} seeds × {len(years)} years × 4 feature variants × 2 volatility conditions = {total} fits.",
        "- Each with/without pair shares the same seed, year, architecture, window, optimizer, batch size and epoch-selection procedure.",
        "- Volatility inputs removed only in no-volatility condition: vol30, high_range, low_range.",
        "- Each model selects epochs on the chronological final 15% of its training interval, then is freshly initialized with the same seed and refit on the full training interval.",
        "- Scalers are fit only on rows belonging to that training interval. Test-year labels are not used for fitting or epoch selection.",
        "- This is fixed-window rolling-origin evaluation, not random train/test splitting.", "",
        "## How to read", "",
        "- AUC: ranking/discrimination; higher is better.",
        "- Brier: probability error; lower is better.",
        "- Positive delta AUC (without minus with) means no-volatility performed better.",
        "- Negative delta Brier means no-volatility produced better probability scores.",
        "- Seed variability is summarized by SD across seeds; year variability is visible across test years.",
        "- Five test years are deliberately separated snapshots, not every single year. A consistent effect across them is stronger evidence than one 2005 result, but does not prove causality for all future markets.",
        "", "## Paired effect summary", "",
        "| Test year | Variant | Mean ΔAUC (no-vol − with-vol) | SD across seeds | Mean ΔBrier | No-vol AUC better fraction |",
        "|---:|---|---:|---:|---:|---:|"
    ]
    for r in paired_agg.itertuples(index=False):
        lines.append(f"| {r.test_year} | {r.variant} | {r.delta_auc_mean:+.4f} | {r.delta_auc_sd:.4f} | {r.delta_brier_mean:+.4f} | {r.no_vol_auc_better_fraction:.2f} |")
    lines += ["", "## Caveats", "",
        "- A positive AUC difference is not by itself proof that volatility features are intrinsically harmful.",
        "- Seeds quantify sensitivity to stochastic training; test years quantify sensitivity to market period.",
        "- Read per-seed paired results as well as averages. Averages can hide mixed outcomes.",
        "- The five-year training window is held fixed to make the training-history length comparable across test years."
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Completed {total} model fits. Results: {root}", flush=True)

if __name__ == "__main__":
    main()
