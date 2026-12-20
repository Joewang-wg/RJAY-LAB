#!/usr/bin/env python3
"""Four controlled feature ablations for the TAIEX daily CNN."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import cnn_taiex_daily_v2 as base

VARIANTS = {
    "A_baseline_5": ["close_ret","open_gap","high_range","low_range","candle_body"],
    "B_no_high_low_range": ["close_ret","open_gap","candle_body"],
    "C_plus_vol30": ["close_ret","open_gap","high_range","low_range","candle_body","vol30"],
    "D_vol_normalized": ["close_ret_n","open_gap_n","high_range_n","low_range_n","candle_body_n"],
}

def prepare_data(path, features):
    # Load base price features first; engineered volatility columns follow.
    base.FEATURES = ["close_ret","open_gap","high_range","low_range","candle_body"]
    df = base.load_frame(path)
    base.FEATURES = list(features)
    vol = df["close_ret"].rolling(30, min_periods=30).std()
    df["vol30"] = vol
    for col in ["close_ret","open_gap","high_range","low_range","candle_body"]:
        df[col+"_n"] = df[col] / vol.replace(0, np.nan)
    return df.dropna(subset=features).reset_index(drop=True)

def run_variant(name, features, args, root):
    base.FEATURES = list(features)
    df = prepare_data(args.data, features)
    X_all, rec = base.make_windows(df, args.window)
    known = rec["actual_up"].notna().to_numpy()
    tr = np.flatnonzero(base.mask_dates(rec,args.train_start,args.train_end) & known)
    te = np.flatnonzero(base.mask_dates(rec,args.test_start,args.test_end) & known)
    later = np.flatnonzero(base.mask_dates(rec,args.later_start,args.later_end))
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

    # Refit with all training data. Test/later dates are never used for fitting.
    base.set_seeds(args.seed)
    train_rows=np.unique(np.concatenate([
        np.arange(rec.loc[i,"start_row"],rec.loc[i,"end_row"]+1) for i in tr]))
    mu,sd=base.scaler_fit(df.loc[train_rows,features].to_numpy(np.float32))
    Xtr=base.scale_x(X_all[tr],mu,sd)
    Xte=base.scale_x(X_all[te],mu,sd)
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
    train_out=base.add_preds(rec.loc[tr].reset_index(drop=True),p_tr,"train")
    test_out=base.add_preds(rec.loc[te].reset_index(drop=True),p_te,"test")
    train_out.to_csv(folder/"predictions_train.csv",index=False)
    test_out.to_csv(folder/"predictions_test.csv",index=False)
    pd.DataFrame(hist.history).to_csv(folder/"epoch_history.csv",index=False)

    result={
        "variant":name,"features":features,"train":base.calc_metrics(
            rec.loc[tr,"actual_up"].to_numpy(np.int32),p_tr),
        "test":base.calc_metrics(rec.loc[te,"actual_up"].to_numpy(np.int32),p_te),
        "train_probability_mean":float(np.mean(p_tr)),
        "train_probability_std":float(np.std(p_tr)),
        "test_probability_mean":float(np.mean(p_te)),
        "test_probability_std":float(np.std(p_te)),
        "test_probability_min":float(np.min(p_te)),
        "test_probability_max":float(np.max(p_te)),
        "selected_epochs":best_epoch,
        "train_samples":len(tr),"test_samples":len(te)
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
    results=[]
    for name,features in VARIANTS.items():
        results.append(run_variant(name,features,a,root))
    pd.DataFrame([{
        "variant":r["variant"],"features":";".join(r["features"]),
        "test_samples":r["test_samples"],"test_actual_up_rate":r["test"]["positive_rate"],
        "test_accuracy":r["test"]["accuracy"],"test_balanced_accuracy":r["test"]["balanced_accuracy"],
        "test_roc_auc":r["test"]["roc_auc"],"test_brier":r["test"]["brier_score"],
        "test_predicted_up":r["test"]["predicted_up_count"],
        "test_prob_mean":r["test_probability_mean"],"test_prob_std":r["test_probability_std"],
        "test_prob_min":r["test_probability_min"],"test_prob_max":r["test_probability_max"],
        "selected_epochs":r["selected_epochs"]
    } for r in results]).to_csv(root/"comparison_summary.csv",index=False)
    (root/"comparison_summary.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    report=["# TAIEX CNN Four-Variant Feature Ablation","",
        "Same chronological train/test split, seed, architecture, optimizer, window and training procedure.",
        "A: original five features. B: remove high/low range. C: add trailing 30-session close-return volatility.",
        "D: divide each of the five original daily price features by trailing 30-session volatility.",
        "Volatility uses information through the prediction date only; no future observations are used.",
        "The 2005 period is held out from fitting, scaling and epoch selection.","",
        "## Test comparison","",
        "| Variant | Accuracy | Balanced accuracy | ROC-AUC | Brier | Predicted up | Mean p(up) | SD p(up) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        m=r["test"]
        auc=m["roc_auc"] if m["roc_auc"] is not None else float("nan")
        report.append(f"| {r['variant']} | {m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | {auc:.4f} | {m['brier_score']:.4f} | {m['predicted_up_count']} | {r['test_probability_mean']:.4f} | {r['test_probability_std']:.4f} |")
    report += ["","## Interpretation caution","",
        "A single seed and a single test year are diagnostic, not conclusive. Repeat with multiple seeds and additional rolling-origin test periods before claiming a stable result.",
        "D is a volatility-normalized feature ablation, not a claim that volatility has been perfectly removed."]
    (root/"report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print("Wrote comparison:",root/"comparison_summary.csv")

if __name__=="__main__":
    main()
