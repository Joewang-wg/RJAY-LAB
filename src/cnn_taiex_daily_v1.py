#!/usr/bin/env python3
"""Reproducible TAIEX daily 1D-CNN pipeline. Commands: train, predict, evaluate."""
from __future__ import annotations
import argparse, json, os, random
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, precision_score, recall_score, roc_auc_score

FEATURES=["close_ret","open_gap","high_range","low_range","candle_body"]
PRICE_COLUMNS=["Close","Open","High","Low"]
SEED_DEFAULT=42
WINDOW_DEFAULT=30

def set_seeds(seed):
    os.environ["PYTHONHASHSEED"]=str(seed)
    os.environ["TF_DETERMINISTIC_OPS"]="1"
    random.seed(seed); np.random.seed(seed)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    try: tf.config.experimental.enable_op_determinism()
    except Exception: pass

def load_frame(path):
    df=pd.read_csv(path)
    missing={"Date",*PRICE_COLUMNS}-set(df.columns)
    if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
    df["Date"]=pd.to_datetime(df["Date"],errors="coerce")
    for c in PRICE_COLUMNS: df[c]=pd.to_numeric(df[c],errors="coerce")
    df=df.dropna(subset=["Date",*PRICE_COLUMNS]).sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    if (df[PRICE_COLUMNS]<=0).any().any(): raise ValueError("OHLC values must be positive.")
    prev=df["Close"].shift(1)
    df["close_ret"]=df["Close"]/prev-1
    df["open_gap"]=df["Open"]/prev-1
    df["high_range"]=df["High"]/df["Open"]-1
    df["low_range"]=df["Low"]/df["Open"]-1
    df["candle_body"]=df["Close"]/df["Open"]-1
    df["next_date"]=df["Date"].shift(-1)
    df["next_close"]=df["Close"].shift(-1)
    df["target"]=(df["next_close"]>df["Close"]).astype(float)
    df.loc[df.index[-1],"target"]=np.nan
    return df.dropna(subset=FEATURES).reset_index(drop=True)

def make_windows(df,window):
    rows=df[FEATURES].to_numpy(np.float32); xs=[]; rec=[]
    for end in range(window-1,len(df)):
        block=rows[end-window+1:end+1]
        if not np.isfinite(block).all(): continue
        target=df.loc[end,"target"]
        next_close=df.loc[end,"next_close"]
        xs.append(block)
        rec.append({"date":df.loc[end,"Date"],"next_date":df.loc[end,"next_date"],
            "close":float(df.loc[end,"Close"]),
            "next_close":float(next_close) if pd.notna(next_close) else np.nan,
            "actual_up":int(target) if pd.notna(target) else np.nan,
            "end_row":end,"start_row":end-window+1})
    if not xs: raise ValueError("No usable sequence windows.")
    return np.asarray(xs,np.float32),pd.DataFrame(rec)

def mask_dates(rec,start,end):
    d=pd.to_datetime(rec["date"]); m=np.ones(len(rec),bool)
    if start: m &= d>=pd.Timestamp(start)
    if end: m &= d<=pd.Timestamp(end)
    return m

def scaler_fit(rows):
    flat=rows.reshape(-1,rows.shape[-1]).astype(np.float64)
    mean=flat.mean(0); scale=flat.std(0); scale[scale==0]=1
    return mean.astype(np.float32),scale.astype(np.float32)

def scale_x(x,mean,scale):
    return ((x-mean.reshape(1,1,-1))/scale.reshape(1,1,-1)).astype(np.float32)

def build_model(window,n_features):
    import tensorflow as tf
    m=tf.keras.Sequential([
        tf.keras.layers.Input(shape=(window,n_features)),
        tf.keras.layers.Conv1D(32,3,activation="relu",padding="same"),
        tf.keras.layers.Conv1D(32,3,activation="relu",padding="same"),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(16,activation="relu"),
        tf.keras.layers.Dropout(.20),
        tf.keras.layers.Dense(1,activation="sigmoid")])
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),
        loss="binary_crossentropy",metrics=["accuracy"])
    return m

def calc_metrics(y,prob):
    pred=(prob>=.5).astype(int)
    try: auc=float(roc_auc_score(y,prob))
    except ValueError: auc=None
    return {"samples":int(len(y)),"positive_rate":float(np.mean(y)),
        "accuracy":float(accuracy_score(y,pred)),
        "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
        "precision":float(precision_score(y,pred,zero_division=0)),
        "recall":float(recall_score(y,pred,zero_division=0)),
        "roc_auc":auc,"brier_score":float(brier_score_loss(y,prob)),
        "threshold":.5,"confusion_matrix_actual_rows_predicted_columns":confusion_matrix(y,pred,labels=[0,1]).tolist(),
        "predicted_up_count":int(pred.sum()),"predicted_down_count":int(len(pred)-pred.sum())}

def add_preds(records,prob,split):
    out=records.copy(); out["prob_up"]=prob.astype(float)
    out["predicted_up"]=(prob>=.5).astype(int); out["split"]=split
    return out.drop(columns=["end_row","start_row"],errors="ignore")

def write_json(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")

def train(a):
    set_seeds(a.seed)
    import tensorflow as tf
    df=load_frame(a.data); X_all,rec=make_windows(df,a.window)
    known=rec["actual_up"].notna().to_numpy()
    tr=np.flatnonzero(mask_dates(rec,a.train_start,a.train_end) & known)
    te=np.flatnonzero(mask_dates(rec,a.test_start,a.test_end) & known)
    if len(tr)<100 or not len(te): raise ValueError(f"Insufficient samples: train={len(tr)}, test={len(te)}")
    if np.intersect1d(tr,te).size or rec.loc[tr,"date"].max()>=rec.loc[te,"date"].min():
        raise ValueError("Test period must follow and not overlap training period.")
    nv=max(1,int(round(len(tr)*a.validation_fraction)))
    fit_idx,val_idx=tr[:-nv],tr[-nv:]
    if len(fit_idx)<100: raise ValueError("Too few fitting samples after validation split.")
    fit_rows=np.unique(np.concatenate([np.arange(rec.loc[i,"start_row"],rec.loc[i,"end_row"]+1) for i in fit_idx]))
    mu0,sd0=scaler_fit(df.loc[fit_rows,FEATURES].to_numpy(np.float32))
    Xfit=scale_x(X_all[fit_idx],mu0,sd0); Xval=scale_x(X_all[val_idx],mu0,sd0)
    yfit=rec.loc[fit_idx,"actual_up"].to_numpy(np.int32)
    yval=rec.loc[val_idx,"actual_up"].to_numpy(np.int32)
    model=build_model(a.window,len(FEATURES))
    stop=tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=a.patience,restore_best_weights=True)
    hist=model.fit(Xfit,yfit,validation_data=(Xval,yval),epochs=a.epochs,
        batch_size=a.batch_size,shuffle=False,callbacks=[stop],verbose=2)
    best_epoch=int(np.argmin(hist.history["val_loss"])+1)

    # Final refit uses all training samples; held-out test data is never used for fitting.
    set_seeds(a.seed)
    train_rows=np.unique(np.concatenate([np.arange(rec.loc[i,"start_row"],rec.loc[i,"end_row"]+1) for i in tr]))
    mu,sd=scaler_fit(df.loc[train_rows,FEATURES].to_numpy(np.float32))
    Xtr=scale_x(X_all[tr],mu,sd); Xte=scale_x(X_all[te],mu,sd)
    ytr=rec.loc[tr,"actual_up"].to_numpy(np.int32); yte=rec.loc[te,"actual_up"].to_numpy(np.int32)
    final=build_model(a.window,len(FEATURES))
    final.fit(Xtr,ytr,epochs=best_epoch,batch_size=a.batch_size,shuffle=False,verbose=2)

    folder=Path(a.output); folder.mkdir(parents=True,exist_ok=True)
    final.save(folder/"model.keras")
    write_json(folder/"scaler.json",{"features":FEATURES,"mean":mu.tolist(),"scale":sd.tolist(),
        "fit_first_feature_date":str(df.loc[train_rows[0],"Date"].date()),
        "fit_last_feature_date":str(df.loc[train_rows[-1],"Date"].date())})
    cfg={"model_version":"taiex_daily_cnn_v2","seed":a.seed,"window":a.window,"features":FEATURES,
        "architecture":["Conv1D(32,3,relu,same)","Conv1D(32,3,relu,same)","GlobalAveragePooling1D",
            "Dense(16,relu)","Dropout(0.20)","Dense(1,sigmoid)"],
        "optimizer":"Adam","learning_rate":.001,"loss":"binary_crossentropy",
        "max_epochs":a.epochs,"selected_epochs":best_epoch,"batch_size":a.batch_size,
        "validation_fraction":a.validation_fraction,"patience":a.patience,"threshold":.5,
        "data_file":Path(a.data).name,"train_start":a.train_start,"train_end":a.train_end,
        "test_start":a.test_start,"test_end":a.test_end,"train_samples":len(tr),
        "validation_samples":len(val_idx),"test_samples":len(te),
        "training_label_start":str(pd.to_datetime(rec.loc[tr,"date"].min()).date()),
        "training_label_end":str(pd.to_datetime(rec.loc[tr,"date"].max()).date()),
        "test_label_start":str(pd.to_datetime(rec.loc[te,"date"].min()).date()),
        "test_label_end":str(pd.to_datetime(rec.loc[te,"date"].max()).date()),
        "tensorflow_version":tf.__version__,"numpy_version":np.__version__,"pandas_version":pd.__version__}
    write_json(folder/"config.json",cfg)
    p_tr=final.predict(Xtr,verbose=0).ravel(); p_te=final.predict(Xte,verbose=0).ravel()
    train_out=add_preds(rec.loc[tr].reset_index(drop=True),p_tr,"train")
    test_out=add_preds(rec.loc[te].reset_index(drop=True),p_te,"test")
    train_out.to_csv(folder/"predictions_train.csv",index=False)
    test_out.to_csv(folder/"predictions_test.csv",index=False)
    pd.DataFrame(hist.history).to_csv(folder/"epoch_history.csv",index=False)
    mt=calc_metrics(ytr,p_tr); me=calc_metrics(yte,p_te)
    report=["# TAIEX Daily CNN Training Report","",
        "Training predictions are in-sample; test predictions are held out.","",
        "## Configuration","",f"- Seed: {a.seed}",f"- Window: {a.window}",
        f"- Training target dates: {cfg['training_label_start']} to {cfg['training_label_end']}",
        f"- Test target dates: {cfg['test_label_start']} to {cfg['test_label_end']}",
        f"- Selected epochs: {best_epoch}",f"- TensorFlow: {tf.__version__}","",
        "## Training metrics","",json.dumps(mt,ensure_ascii=False,indent=2),"",
        "## Held-out test metrics","",json.dumps(me,ensure_ascii=False,indent=2),"",
        "## Saved artifacts","- model.keras: model weights and architecture",
        "- scaler.json: feature standardization parameters","- config.json: run configuration",
        "- predictions_train.csv: per-session training predictions",
        "- predictions_test.csv: per-session held-out predictions",
        "- epoch_history.csv: validation/training history","- report.md: metrics report","",
        "Validation tail selects epoch count. Final model is refit on the full training interval."]
    (folder/"report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print("Saved model package:",folder.resolve())
    print("TEST METRICS:",json.dumps(me,ensure_ascii=False))

def load_model_package(folder):
    import tensorflow as tf
    folder=Path(folder)
    cfg=json.loads((folder/"config.json").read_text(encoding="utf-8"))
    sc=json.loads((folder/"scaler.json").read_text(encoding="utf-8"))
    model=tf.keras.models.load_model(folder/"model.keras")
    if cfg["features"]!=sc["features"]: raise ValueError("Feature order mismatch.")
    return model,cfg,sc

def predict(a):
    model,cfg,sc=load_model_package(a.model_dir)
    df=load_frame(a.data); X,rec=make_windows(df,int(cfg["window"]))
    idx=np.flatnonzero(mask_dates(rec,a.start,a.end))
    if not len(idx): raise ValueError("No samples in requested date range.")
    prob=model.predict(scale_x(X[idx],np.array(sc["mean"],np.float32),
        np.array(sc["scale"],np.float32)),verbose=0).ravel()
    out=add_preds(rec.iloc[idx].reset_index(drop=True),prob,"prediction")
    dest=Path(a.output); dest.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(dest,index=False)
    print(f"Saved {len(out)} row predictions to {dest.resolve()}")

def evaluate(a):
    d=pd.read_csv(a.predictions).dropna(subset=["actual_up","prob_up"])
    result=calc_metrics(d["actual_up"].to_numpy(np.int32),d["prob_up"].to_numpy(np.float64))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if a.report: Path(a.report).write_text("# Prediction Evaluation\n\n"+json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def parser():
    p=argparse.ArgumentParser(description="Reproducible TAIEX CNN workflow")
    sub=p.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train"); t.add_argument("--data",required=True); t.add_argument("--output",required=True)
    t.add_argument("--train-start",default="1980-01-01"); t.add_argument("--train-end",required=True)
    t.add_argument("--test-start",required=True); t.add_argument("--test-end",required=True)
    t.add_argument("--window",type=int,default=WINDOW_DEFAULT); t.add_argument("--seed",type=int,default=SEED_DEFAULT)
    t.add_argument("--epochs",type=int,default=60); t.add_argument("--batch-size",type=int,default=64)
    t.add_argument("--validation-fraction",type=float,default=.15); t.add_argument("--patience",type=int,default=8)
    t.set_defaults(func=train)
    q=sub.add_parser("predict"); q.add_argument("--data",required=True); q.add_argument("--model-dir",required=True)
    q.add_argument("--start"); q.add_argument("--end"); q.add_argument("--output",required=True); q.set_defaults(func=predict)
    e=sub.add_parser("evaluate"); e.add_argument("--predictions",required=True); e.add_argument("--report")
    e.set_defaults(func=evaluate)
    return p

if __name__=="__main__":
    args=parser().parse_args(); args.func(args)
