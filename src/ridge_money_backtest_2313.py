#!/usr/bin/env python3
"""Ridge one-price/one-trend stop-trigger paper backtest.

Signals are generated after each close using only information available then.
A bullish forecast (positive predicted MA3 slope AND predicted one-price above
today's close) places a one-session buy-stop at the forecast price.
A bearish forecast (negative slope AND forecast price below today's close)
places a one-session sell-stop when already long. Unfilled orders expire at
the next close and are replaced by the next forecast; an unfilled order is
not recorded as a losing trade.

IMPORTANT: source data are TAIEX index OHLC, not an executable security.
NTD P&L is a synthetic 1:1 percentage-tracking portfolio illustration, not
a claim of actual index execution. Replace the input with tradable instrument
OHLC before interpreting NTD results as investable performance.
"""
from __future__ import annotations
import warnings
import json
import time
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/ridge-money-backtest-2313/2313_daily.csv"
OUT = ROOT / "results/ridge-money-backtest-2313"
INITIAL_CASH = 1_000_000.0
ALLOCATION = 0.50
RIDGE_ALPHA = 10.0
BUY_COMMISSION = 0.001425
SELL_COMMISSION = 0.001425
SELL_TAX = 0.003
SLIPPAGE = 0.0005

FEATURES = [
    "ret_1","ret_2","ret_3","ret_5","ret_10","ret_20",
    "ma_gap_1","ma_gap_2","ma_gap_3","ma_gap_5","ma_gap_10","ma_gap_20",
    "vol_1","vol_2","vol_3","vol_5","vol_10","vol_20",
    "range_1","range_2","range_3","range_5","range_10","range_20",
    "body","upper_wick","lower_wick","ma3_slope_now",
    "volume_change","volume_ma_ratio"
]

def load_data():
    # Yahoo Finance chart endpoint: split-adjusted daily OHLCV for 2313.TW.
    period1 = 946684800  # 2000-01-01 UTC
    period2 = int(time.time()) + 86400
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/2313.TW"
        f"?period1={period1}&period2={period2}&interval=1d&events=history"
        "&includeAdjustedClose=true"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 RJAY-LAB research"})
    with urllib.request.urlopen(req, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
    chart = payload.get("chart", {})
    if chart.get("error"):
        raise RuntimeError(f"Yahoo chart API error: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise RuntimeError("Yahoo returned no 2313.TW daily history.")
    result = results[0]
    timestamps = result.get("timestamp") or []
    quote = result["indicators"]["quote"][0]
    rows = []
    for i, ts in enumerate(timestamps):
        rows.append({
            "Date": pd.to_datetime(ts, unit="s", utc=True).tz_convert("Asia/Taipei").tz_localize(None),
            "Open": quote["open"][i],
            "High": quote["high"][i],
            "Low": quote["low"][i],
            "Close": quote["close"][i],
            "VolumeRaw": quote["volume"][i],
        })
    df = pd.DataFrame(rows)
    df.to_csv(DATA, index=False)
    df["Date"] = pd.to_datetime(df["Date"])
    for col in ["Open","High","Low","Close","VolumeRaw"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    df = df.dropna(subset=["Open","High","Low","Close","VolumeRaw"]).copy()
    if len(df) < 1600:
        raise RuntimeError(f"Insufficient Yahoo 2313 history: only {len(df)} valid daily bars.")
    if not ((df["High"] >= df[["Open","Close","Low"]].max(axis=1)).all()
            and (df["Low"] <= df[["Open","Close","High"]].min(axis=1)).all()):
        raise RuntimeError("OHLC integrity check failed for Yahoo 2313 data.")
    print(f"2313.TW data: {len(df)} bars, {df.Date.min().date()} to {df.Date.max().date()}", flush=True)
    c = df["Close"]
    ma3 = c.rolling(3).mean()
    df["ma3"] = ma3
    df["target"] = (ma3.shift(-1) - ma3) / c
    ret = np.log(c).diff()
    for lag in [1,2,3,5,10,20]:
        df[f"ret_{lag}"] = ret.rolling(lag).sum()
        df[f"ma_gap_{lag}"] = c / c.rolling(lag).mean() - 1
        df[f"vol_{lag}"] = ret.rolling(lag).std()
        df[f"range_{lag}"] = ((df["High"]-df["Low"])/c).rolling(lag).mean()
    df["body"] = (df["Close"]-df["Open"])/c
    df["upper_wick"] = (df["High"]-df[["Open","Close"]].max(axis=1))/c
    df["lower_wick"] = (df[["Open","Close"]].min(axis=1)-df["Low"])/c
    df["ma3_slope_now"] = ma3.diff()/c
    v = df["VolumeRaw"]
    df["volume_change"] = np.log(v.where(v>0)).diff()
    df["volume_ma_ratio"] = v/v.rolling(20,min_periods=5).mean()
    return df.replace([np.inf,-np.inf],np.nan).dropna(subset=["ma3"]).reset_index(drop=True)

def walk_forward_predictions(df):
    rows=[]
    max_year=int(df.Date.dt.year.max())
    for year in range(2010,max_year+1):
        train=df[df.Date.dt.year<year]
        test=df[df.Date.dt.year==year]
        if len(train)<1500 or test.empty:
            continue
        xtr0=train[FEATURES].to_numpy(float)
        xte0=test[FEATURES].to_numpy(float)
        ytr=train["target"].to_numpy(float)
        # Keep only labels whose next-session outcome is known before test year.
        next_year=df.Date.shift(-1).loc[train.index].dt.year.to_numpy()
        valid=np.isfinite(ytr)&(next_year<year)
        if valid.sum()<1000:
            continue
        imp=SimpleImputer(strategy="median")
        scale=StandardScaler()
        xtr=scale.fit_transform(imp.fit_transform(xtr0))
        xte=scale.transform(imp.transform(xte0))
        model=make_pipeline(Ridge(alpha=RIDGE_ALPHA))
        model.fit(xtr[valid],ytr[valid])
        pred=model.predict(xte)
        for j,(_,row) in enumerate(test.iterrows()):
            idx=int(row.name)
            if idx+1>=len(df) or not np.isfinite(pred[j]):
                continue
            pred_ma3=row.ma3+pred[j]*row.Close
            one_price=3.0*pred_ma3-row.Close-df.loc[idx-1,"Close"]
            slope=pred_ma3-row.ma3
            if slope>0 and one_price>row.Close:
                signal="BUY_STOP"
            elif slope<0 and one_price<row.Close:
                signal="SELL_STOP"
            else:
                signal="WAIT"
            nxt=df.loc[idx+1]
            rows.append({
                "signal_date":row.Date.date().isoformat(),
                "execution_date":nxt.Date.date().isoformat(),
                "model_year":year,
                "close_t":float(row.Close),
                "predicted_one_price":float(one_price),
                "predicted_one_trend_slope":float(slope),
                "signal":signal,
                "next_open":float(nxt.Open),
                "next_high":float(nxt.High),
                "next_low":float(nxt.Low),
                "next_close":float(nxt.Close),
            })
    out=pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError("No out-of-sample Ridge predictions were generated.")
    return out

def buy_fill(open_,high_,stop):
    # A buy-stop gaps to the opening price if the market opens above the trigger.
    if open_>=stop:
        return open_
    if high_>=stop:
        return stop
    return np.nan

def sell_fill(open_,low_,stop):
    # A sell-stop gaps to the opening price if the market opens below the trigger.
    if open_<=stop:
        return open_
    if low_<=stop:
        return stop
    return np.nan

def simulate(pred):
    cash=INITIAL_CASH
    qty=0.0
    entry_date=None
    entry_price=None
    trades=[]
    daily=[]
    signals=[]
    daily.append({"date":pred.iloc[0].signal_date,"cash":cash,"position_units":0.0,
                  "equity":cash,"event":"START"})
    for r in pred.itertuples(index=False):
        fill=np.nan
        event="NO_ORDER"
        raw_signal=r.signal
        order_active = (qty<=0 and raw_signal=="BUY_STOP") or (qty>0 and raw_signal=="SELL_STOP")
        if qty<=0 and raw_signal=="BUY_STOP":
            event="NO_FILL"
            raw=buy_fill(r.next_open,r.next_high,r.predicted_one_price)
            if np.isfinite(raw):
                exec_price=raw*(1+SLIPPAGE)
                budget=cash*ALLOCATION
                new_qty=budget/(exec_price*(1+BUY_COMMISSION))
                cost=new_qty*exec_price*(1+BUY_COMMISSION)
                if cost<=cash and new_qty>0:
                    cash-=cost
                    qty=new_qty
                    entry_date=r.execution_date
                    entry_price=exec_price
                    fill=exec_price
                    event="BUY"
        elif qty>0 and raw_signal=="SELL_STOP":
            event="NO_FILL"
            raw=sell_fill(r.next_open,r.next_low,r.predicted_one_price)
            if np.isfinite(raw):
                exec_price=raw*(1-SLIPPAGE)
                gross=qty*exec_price
                commission=gross*SELL_COMMISSION
                tax=gross*SELL_TAX
                net=gross-commission-tax
                cash+=net
                fill=exec_price
                pnl=net-(qty*entry_price*(1+BUY_COMMISSION))
                trades.append({
                    "entry_date":entry_date,"exit_date":r.execution_date,
                    "entry_price_after_slippage":entry_price,
                    "exit_price_after_slippage":exec_price,
                    "units":qty,"net_pnl":pnl,
                    "return_on_entry_cost":pnl/(qty*entry_price*(1+BUY_COMMISSION)),
                    "exit_reason":"Ridge bearish one-price/one-trend signal"
                })
                qty=0.0
                entry_date=None
                entry_price=None
                event="SELL"
        close=float(r.next_close)
        equity=cash+qty*close
        daily.append({"date":r.execution_date,"cash":cash,"position_units":qty,
                      "equity":equity,"event":event})
        signals.append({
            "signal_date":r.signal_date,"execution_date":r.execution_date,
            "signal":raw_signal,"one_price":r.predicted_one_price,
            "one_trend_slope":r.predicted_one_trend_slope,
            "next_open":r.next_open,"next_high":r.next_high,"next_low":r.next_low,
            "fill_price":fill,"execution":event,"order_active":bool(order_active),"unfilled_signal":bool(order_active and event=="NO_FILL")
        })
    # Liquidate any remaining long position at the final available close.
    if qty>0:
        last=pred.iloc[-1]
        raw=float(last.next_close)
        exec_price=raw*(1-SLIPPAGE)
        gross=qty*exec_price
        net=gross*(1-SELL_COMMISSION-SELL_TAX)
        cash+=net
        pnl=net-(qty*entry_price*(1+BUY_COMMISSION))
        trades.append({
            "entry_date":entry_date,"exit_date":last.execution_date,
            "entry_price_after_slippage":entry_price,
            "exit_price_after_slippage":exec_price,
            "units":qty,"net_pnl":pnl,
            "return_on_entry_cost":pnl/(qty*entry_price*(1+BUY_COMMISSION)),
            "exit_reason":"End-of-test forced liquidation"
        })
        qty=0.0
        daily[-1]["cash"]=cash
        daily[-1]["position_units"]=0.0
        daily[-1]["equity"]=cash
        daily[-1]["event"]="FINAL_LIQUIDATION"
    return pd.DataFrame(daily),pd.DataFrame(trades),pd.DataFrame(signals)

def buy_hold_curve(pred):
    first=float(pred.iloc[0].close_t)
    budget=INITIAL_CASH*ALLOCATION
    buy_px=first*(1+SLIPPAGE)
    units=budget/(buy_px*(1+BUY_COMMISSION))
    rows=[{"date":pred.iloc[0].signal_date,"equity":INITIAL_CASH}]
    for r in pred.itertuples(index=False):
        marked=INITIAL_CASH-budget+units*float(r.next_close)
        rows.append({"date":r.execution_date,"equity":marked})
    # Mark the final portfolio after paying exit slippage, commission and tax.
    last=float(pred.iloc[-1].next_close)
    sell_px=last*(1-SLIPPAGE)
    final_cash=INITIAL_CASH-budget+units*sell_px*(1-SELL_COMMISSION-SELL_TAX)
    rows[-1]["equity"]=final_cash
    return pd.DataFrame(rows), final_cash

def max_drawdown(equity):
    s=pd.Series(equity,dtype=float)
    peak=s.cummax()
    return float((s/peak-1).min())

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    df=load_data()
    pred=walk_forward_predictions(df)
    curve,trades,signals=simulate(pred)
    bh_curve,bh_final=buy_hold_curve(pred)
    strat_final=float(curve.iloc[-1].equity)
    years=(pd.to_datetime(pred.iloc[-1].execution_date)-pd.to_datetime(pred.iloc[0].signal_date)).days/365.25
    strat_cagr=((strat_final/INITIAL_CASH)**(1/years)-1)*100
    bh_cagr=((bh_final/INITIAL_CASH)**(1/years)-1)*100
    n=len(trades)
    wins=int((trades.net_pnl>0).sum()) if n else 0
    summary=pd.DataFrame([
        {"strategy":"Ridge_one_price_one_trend","initial_capital":INITIAL_CASH,
         "final_equity":strat_final,"net_profit":strat_final-INITIAL_CASH,
         "return_pct":(strat_final/INITIAL_CASH-1)*100,
         "cagr_pct":strat_cagr,
         "max_drawdown_pct":max_drawdown(curve.equity)*100,
         "closed_trades":n,"win_rate_pct":(wins/n*100 if n else 0),
         "unfilled_actionable_signals":int(signals.unfilled_signal.sum()) if len(signals) else 0},
        {"strategy":"Buy_and_hold_50pct","initial_capital":INITIAL_CASH,
         "final_equity":bh_final,"net_profit":bh_final-INITIAL_CASH,
         "return_pct":(bh_final/INITIAL_CASH-1)*100,
         "cagr_pct":bh_cagr,
         "max_drawdown_pct":max_drawdown(bh_curve.equity)*100,"closed_trades":1,"win_rate_pct":np.nan,
         "unfilled_actionable_signals":0}
    ])
    pred.to_csv(OUT/"ridge_daily_forecasts_and_orders.csv",index=False)
    signals.to_csv(OUT/"order_execution_log.csv",index=False)
    trades.to_csv(OUT/"closed_trades.csv",index=False)
    curve.to_csv(OUT/"equity_curve.csv",index=False)
    bh_curve.to_csv(OUT/"buy_hold_equity_curve.csv",index=False)
    summary.to_csv(OUT/"performance_summary.csv",index=False)
    report=f"""# 2313 華通 Ridge 一價一勢：交易獲利回測

## 核心結果

{summary.to_string(index=False)}

- 測試區間：{pred.iloc[0].signal_date} 至 {pred.iloc[-1].execution_date}
- 預測／下單日數：{len(pred)}
- 成交筆數：{n}
- 未成交的可執行方向訊號：{int(signals.unfilled_signal.sum()) if len(signals) else 0}
- 買進佣金假設：{BUY_COMMISSION*100:.4f}%；賣出佣金假設：{SELL_COMMISSION*100:.4f}%
- 賣出交易稅假設：{SELL_TAX*100:.4f}%；每邊滑價假設：{SLIPPAGE*100:.4f}%
- 單次投入：當時帳戶權益的 {ALLOCATION*100:.0f}%；不融資、不放空、不加碼。
- 買進：預測一勢向上且一價高於今日收盤，下一交易日設買進停損觸發單。
- 賣出：持有部位時，預測一勢向下且一價低於今日收盤，下一交易日設賣出停損觸發單。
- 委託只有效一個交易日；未觸發不算虧損，下一日由新預測取代。
- 最後一天仍持有的部位，以最後可用收盤價強制平倉。
- 對照組：同一初始資金、50%資金買進並持有至測試結束。

## 重要限制

資料來源：Yahoo Finance 的 2313.TW 日 OHLCV chart。價格欄位為 Yahoo 回傳的歷史 OHLC（通常已按股票分割調整）；本版不計現金股利，因此是價格報酬回測，不是含息總報酬。資料可能有缺漏，正式判斷前須核對 TWSE/券商原始資料。日 OHLC 的觸發模擬仍忽略逐筆成交、排隊與流動性；停損觸發價也不保證真實成交。
"""
    (OUT/"report.md").write_text(report,encoding="utf-8")
    print(summary.to_string(index=False),flush=True)
    print(f"Forecast rows={len(pred)}; fills={n}; unfilled signals={int(signals.unfilled_signal.sum())}",flush=True)

if __name__=="__main__":
    main()
