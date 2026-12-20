#!/usr/bin/env python3
"""Four controlled TAIEX CNN feature-set experiments with causal OHLCV features."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import cnn_taiex_daily_v2 as base

BASE = ["close_ret","open_gap","high_range","low_range","candle_body"]
VOLUME = ["vol30","log_vol","vol_rel5","vol5_rel10"]
OHLC_MA = [
    "o_rel5","o5_rel10","h_rel5","h5_rel10",
    "l_rel5","l5_rel10","c_rel5","c5_rel10"
]
VARIANTS = {
    "A_baseline_5": BASE,
    "B_volatility_volume": BASE + VOLUME,
    "C_OHLC_moving_averages": BASE + OHLC_MA,
    "D_all_features": BASE + VOLUME + OHLC_MA,
}

def parse_volume(value):
    """Parse source values such as 4.11B, 221.55K; blanks stay missing."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().replace(",", "")
    if not s or s.lower() in {"nan", "none", "-"}:
        return np.nan
    multiplier = 1.0
    suffix = s[-1].upper()
    if suffix in {"K", "M", "B", "T"}:
        multiplier = {"K":1e3, "M":1e6, "B":1e9, "T":1e12}[suffix]
        s = s[:-1]
    try:
        return float(s) * multiplier
    except ValueError:
        return np.nan

def prepare_data(path, features):
    # base loader creates causal daily return/OHLC features and keeps source columns.
    base.FEATURES = list(BASE)
    df = base.load_frame(path).copy()
    if "VolumeRaw" not in df.columns:
        raise ValueError("CSV must contain VolumeRaw for volume-feature experiments.")
    volume = df["VolumeRaw"].map(parse_volume).astype(float)
    df["volume_value"] = volume

    # Trailing volatility includes returns up to and including the prediction date.
    vol30 = df["close_ret"].rolling(30, min_periods=30).std()
    df["vol30"] = vol30

    # OHLC moving averages are backward-looking rolling means, including today's bar.
    for key, col in [("o","Open"),("h","High"),("l","Low"),("c","Close")]:
        ma5 = df[col].rolling(5, min_periods=5).mean()
        ma10 = df[col].rolling(10, min_periods=10).mean()
        df[f"{key}_rel5"] = df[col] / ma5 - 1.0
        df[f"{key}5_rel10"] = ma5 / ma10 - 1.0

    # Volume level is log-compressed; ratios express activity relative to recent history.
    vol5 = volume.rolling(5, min_periods=5).mean()
    vol10 = volume.rolling(10, min_periods=10).mean()
    df["log_vol"] = np.log1p(volume.clip(lower=0))
    df["vol_rel5"] = volume / vol5 - 1.0
    df["vol5_rel10"] = vol5 / vol10 - 1.0

    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Missing engineered features: {missing}")
    # Volume variants naturally start only where historical volume is available.
    return df.dropna(subset=list(features)).reset_index(drop=True)

def run_variant(name, features, args, root):
    df = prepare_data(args.data, features)
    base.FEATURES = list(features)
    X_all, rec = base.make_windows(df, args.window)
    known = rec["actual_up"].notna().to_numpy()
    tr = np.flatnonzero(base.mask_dates(rec,args.train_start,args.train_end) & known)
    te = np.flatnonzero(base.mask_dates(rec,args.test_start,args.test_end) & known)
    later = np.flatnonzero(base.mask_dates(rec,args.later_start,args.later_end) & known)
    if len(tr)<100 or not len(te):
        raise ValueError(f"{name}: insufficient samples train={len(tr)} test={len(te)}")
    if np.intersect1d(tr,te).size or rec.loc[tr,"date"].max()>=rec.loc[te,"date"].min():
        raise ValueError(f"{name}: test period must follow training period")

    nv=max(1,int(round(len(tr)*args.validation_fraction)))
    fit_idx,val_idx=tr[:-nv],tr[-nv:]
    fit_rows=np.unique(np.concatenate([
        np.arange(rec.loc[i,"start_row"],rec.loc[i,"end_row"]+1) for i in fit_idx]))
    mu0,sd0=base.scaler_fit(df.loc[fit_rows,features].to_numpy(np.float32))
    Xfit=base.scale_x(X_all[fit_idx],mu0,sd0)
    Xval=base.scale_x(X_all[val_idx],mu0,sd0)
    yfit=rec.loc[fit_idx,"actual_up"].to_numpy(np.int32)
    yval=rec.loc[val_idx,"actual_up"].to_numpy(np.int32)

    base.set_seeds(args.seed)
    import tensorflow as tf
    model=base.build_model(args.window,len(features))
    stop=tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=args.patience,restore_best_weights=True)
    hist=model.fit(Xfit,yfit,validation_data=(Xval,yval),epochs=args.epochs,
        batch_size=args.batch_size,shuffle=False,callbacks=[stop],verbose=0)
    best_epoch=int(np.argmin(hist.history["val_loss"])+1)

    # Save predictions from the early-stopping model on the untouched chronological
    # validation tail. These labels were not used for gradient updates.
    p_val=model.predict(Xval,verbose=0).ravel()
    val_out=base.add_preds(rec.loc[val_idx].reset_index(drop=True),p_val,"validation")

    # Final scaler/model fit only on the training interval; test and later are untouched.
    base.set_seeds(args.seed)
    train_rows=np.unique(np.concatenate([
        np.arange(rec.loc[i,"start_row"],rec.loc[i,"end_row"]+1) for i in tr]))
    mu,sd=base.scaler_fit(df.loc[train_rows,features].to_numpy(np.float32))
    Xtr=base.scale_x(X_all[tr],mu,sd)
    Xte=base.scale_x(X_all[te],mu,sd)
    # Same validation inputs, now transformed with the final training-only scaler.
    # These final-refit validation predictions are in-sample (the refit saw their labels);
    # they are diagnostic only and must not be treated as independent validation scores.
    Xval_final=base.scale_x(X_all[val_idx],mu,sd)
    final=base.build_model(args.window,len(features))
    final.fit(Xtr,rec.loc[tr,"actual_up"].to_numpy(np.int32),
        epochs=best_epoch,batch_size=args.batch_size,shuffle=False,verbose=0)

    folder=root/name
    folder.mkdir(parents=True,exist_ok=True)
    final.save(folder/"model.keras")
    (folder/"scaler.json").write_text(json.dumps({
        "features":features,"mean":mu.tolist(),"scale":sd.tolist(),
        "fit_first_feature_date":str(df.loc[train_rows[0],"Date"].date()),
        "fit_last_feature_date":str(df.loc[train_rows[-1],"Date"].date())
    },ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    p_tr=final.predict(Xtr,verbose=0).ravel()
    p_te=final.predict(Xte,verbose=0).ravel()
    p_val_final=final.predict(Xval_final,verbose=0).ravel()
    train_out=base.add_preds(rec.loc[tr].reset_index(drop=True),p_tr,"train")
    test_out=base.add_preds(rec.loc[te].reset_index(drop=True),p_te,"test")
    train_out.to_csv(folder/"predictions_train.csv",index=False)
    val_out.to_csv(folder/"predictions_validation.csv",index=False)
    test_out.to_csv(folder/"predictions_test.csv",index=False)
    val_refit_out=base.add_preds(rec.loc[val_idx].reset_index(drop=True),p_val_final,"validation_final_refit")
    val_refit_out.to_csv(folder/"predictions_validation_final_refit.csv",index=False)
    pd.DataFrame(hist.history).to_csv(folder/"epoch_history.csv",index=False)

    # Probability distribution by month and split. Train is in-sample; validation
    # early-stop is held out from gradient updates; final-refit validation is in-sample.
    prob_frames=[]
    for split_name, records, probs in [
        ("train_in_sample",rec.loc[tr].reset_index(drop=True),p_tr),
        ("validation_early_stop",rec.loc[val_idx].reset_index(drop=True),p_val),
        ("validation_final_refit_in_sample",rec.loc[val_idx].reset_index(drop=True),p_val_final),
        ("test_held_out",rec.loc[te].reset_index(drop=True),p_te)]:
        q=records[["date","actual_up"]].copy()
        q["prob_up"]=probs
        q["predicted_up"]=(probs>=.5).astype(int)
        q["split"]=split_name
        q["month"]=pd.to_datetime(q["date"]).dt.to_period("M").astype(str)
        prob_frames.append(q)
    monthly=pd.concat(prob_frames,ignore_index=True).groupby(["split","month"],as_index=False).agg(
        samples=("prob_up","size"),actual_up_rate=("actual_up","mean"),
        prob_mean=("prob_up","mean"),prob_std=("prob_up","std"),
        prob_min=("prob_up","min"),prob_max=("prob_up","max"),
        predicted_up_count=("predicted_up","sum"))
    monthly.to_csv(folder/"probability_diagnostics_monthly.csv",index=False)

    # Feature drift measured after applying the final scaler. Each split's unique
    # source rows are used once (not repeated 30-day windows).
    drift=[]
    split_rows={
        "train":train_rows,
        "validation":np.unique(np.concatenate([np.arange(rec.loc[i,"start_row"],rec.loc[i,"end_row"]+1) for i in val_idx])),
        "test":np.unique(np.concatenate([np.arange(rec.loc[i,"start_row"],rec.loc[i,"end_row"]+1) for i in te]))
    }
    for split_name,row_idx in split_rows.items():
        z=(df.loc[row_idx,features].to_numpy(np.float64)-mu.astype(np.float64))/sd.astype(np.float64)
        for j,feature in enumerate(features):
            v=z[:,j]
            drift.append({"split":split_name,"feature":feature,"rows":len(v),
                "mean_z":float(np.mean(v)),"std_z":float(np.std(v)),
                "min_z":float(np.min(v)),"max_z":float(np.max(v)),
                "pct_abs_z_gt_2":float(np.mean(np.abs(v)>2)),
                "pct_abs_z_gt_3":float(np.mean(np.abs(v)>3))})
    pd.DataFrame(drift).to_csv(folder/"feature_drift_diagnostics.csv",index=False)

    result={
        "variant":name,"features":features,
        "train":base.calc_metrics(rec.loc[tr,"actual_up"].to_numpy(np.int32),p_tr),
        "validation":base.calc_metrics(yval,p_val),
        "test":base.calc_metrics(rec.loc[te,"actual_up"].to_numpy(np.int32),p_te),
        "validation_probability_mean":float(np.mean(p_val)),
        "validation_probability_std":float(np.std(p_val)),
        "validation_probability_min":float(np.min(p_val)),
        "validation_probability_max":float(np.max(p_val)),
        "validation_final_refit_probability_mean":float(np.mean(p_val_final)),
        "validation_final_refit_probability_std":float(np.std(p_val_final)),
        "validation_final_refit_predicted_up":int(np.sum(p_val_final>=.5)),
        "train_probability_mean":float(np.mean(p_tr)),
        "train_probability_std":float(np.std(p_tr)),
        "test_probability_mean":float(np.mean(p_te)),
        "test_probability_std":float(np.std(p_te)),
        "test_probability_min":float(np.min(p_te)),
        "test_probability_max":float(np.max(p_te)),
        "selected_epochs":best_epoch,"train_samples":len(tr),"test_samples":len(te),
        "train_first_date":str(rec.loc[tr,"date"].min().date()),
        "train_last_date":str(rec.loc[tr,"date"].max().date()),
        "test_first_date":str(rec.loc[te,"date"].min().date()),
        "test_last_date":str(rec.loc[te,"date"].max().date())
    }
    if len(later):
        Xlater=base.scale_x(X_all[later],mu,sd)
        p_later=final.predict(Xlater,verbose=0).ravel()
        later_out=base.add_preds(rec.iloc[later].reset_index(drop=True),p_later,"later")
        later_out.to_csv(folder/"predictions_later.csv",index=False)
        result["later_samples"]=len(later)
        result["later_probability_mean"]=float(np.mean(p_later))
        result["later_probability_std"]=float(np.std(p_later))
    (folder/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"variant":name,"test":result["test"],
        "test_probability_mean":result["test_probability_mean"],
        "test_probability_std":result["test_probability_std"],
        "selected_epochs":best_epoch},ensure_ascii=False))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True); p.add_argument("--output",required=True)
    p.add_argument("--train-start",default="2000-01-01"); p.add_argument("--train-end",default="2004-12-31")
    p.add_argument("--test-start",default="2005-01-01"); p.add_argument("--test-end",default="2005-12-31")
    p.add_argument("--later-start",default="2006-01-01"); p.add_argument("--later-end",default="2026-12-31")
    p.add_argument("--window",type=int,default=30); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--epochs",type=int,default=60); p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--validation-fraction",type=float,default=.15); p.add_argument("--patience",type=int,default=8)
    a=p.parse_args()
    root=Path(a.output); root.mkdir(parents=True,exist_ok=True)
    results=[run_variant(name,features,a,root) for name,features in VARIANTS.items()]
    summary=[]
    for r in results:
        m=r["test"]
        summary.append({
            "variant":r["variant"],"feature_count":len(r["features"]),
            "features":";".join(r["features"]),"train_samples":r["train_samples"],
            "validation_samples":r["validation"]["samples"],
            "validation_actual_up_rate":r["validation"]["positive_rate"],
            "validation_accuracy":r["validation"]["accuracy"],
            "validation_balanced_accuracy":r["validation"]["balanced_accuracy"],
            "validation_roc_auc":r["validation"]["roc_auc"],
            "validation_brier":r["validation"]["brier_score"],
            "validation_predicted_up":r["validation"]["predicted_up_count"],
            "validation_prob_mean":r["validation_probability_mean"],
            "validation_prob_std":r["validation_probability_std"],
            "test_samples":r["test_samples"],"test_actual_up_rate":m["positive_rate"],
            "test_accuracy":m["accuracy"],"test_balanced_accuracy":m["balanced_accuracy"],
            "test_roc_auc":m["roc_auc"],"test_brier":m["brier_score"],
            "test_predicted_up":m["predicted_up_count"],
            "test_predicted_down":m["predicted_down_count"],
            "test_prob_mean":r["test_probability_mean"],"test_prob_std":r["test_probability_std"],
            "test_prob_min":r["test_probability_min"],"test_prob_max":r["test_probability_max"],
            "selected_epochs":r["selected_epochs"]
        })
    pd.DataFrame(summary).to_csv(root/"comparison_summary.csv",index=False)
    (root/"comparison_summary.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    report=[
        "# TAIEX CNN OHLCV Feature Expansion",
        "",
        "All variants use the same chronological split, seed, CNN architecture, optimizer, window and training procedure.",
        "",
        "## Feature definitions",
        "- A: original five daily return/candle features.",
        "- B: A plus trailing 30-session return volatility, log(1+daily volume), daily volume relative to its 5-day mean, and 5-day mean volume relative to its 10-day mean.",
        "- C: A plus O/H/L/C structure: each daily OHLC value relative to its 5-day moving average, and each 5-day moving average relative to its 10-day moving average.",
        "- D: all B and C features combined.",
        "",
        "Moving averages and volatility are backward-looking and include the current session only. No centered windows or future values are used.",
        "VolumeRaw suffixes K/M/B/T are parsed into numeric values. Rows without volume history are excluded only from B and D; A and C retain their available price-only history.",
        "Scaler parameters are fit on training dates only. 2005 remains held out from fitting, scaling and epoch selection.",
        "",
        "## Test comparison",
        "",
        "| Variant | Features | Samples | Accuracy | Balanced acc. | ROC-AUC | Brier | Pred. up | Mean p(up) | SD p(up) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for r in results:
        m=r["test"]; auc=m["roc_auc"]
        report.append(f"| {r['variant']} | {len(r['features'])} | {m['samples']} | {m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | {auc:.4f} | {m['brier_score']:.4f} | {m['predicted_up_count']} | {r['test_probability_mean']:.4f} | {r['test_probability_std']:.4f} |")
    report += [
        "",
        "## Interpretation caution",
        "",
        "One seed and one held-out year are diagnostic, not conclusive. Follow with multiple seeds and rolling-origin test years before treating any feature set as robust.",
        "A higher accuracy alone is not sufficient: inspect balanced accuracy, ROC-AUC, Brier score, prediction balance and probability dispersion together."
    ]
    (root/"report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print("Wrote comparison:",root/"comparison_summary.csv")

if __name__=="__main__":
    main()
