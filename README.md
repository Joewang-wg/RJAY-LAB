# R.Jay Lab

R.Jay 的市場資料、研究程式與實驗紀錄共用工作區。

## 專案結構

```text
RJAY-LAB/
├── README.md
├── .gitignore
├── data/
│   ├── raw/                 # 主要原始行情資料
│   ├── source_fragments/    # 原始來源分段檔，保留來源檔案
│   └── quality/             # 資料品質檢查與檢查明細
├── src/                     # 研究程式
├── experiments/
│   └── cnn/                 # CNN 實驗設計與結果報告
├── models/                  # 訓練後模型、scaler、設定與預測輸出
└── docs/
    └── connection_test/     # GitHub 連線測試紀錄
```

## 目前研究

### TAIEX 日線 CNN
- 主資料：`data/raw/TAIEX_1980-2026_daily.csv`
- 程式：`src/cnn_taiex_daily_v1.py`
- 實驗設計：`experiments/cnn/CNN_TAIEX_DAILY_EXPERIMENT_v1.md`
- 初步試跑報告：`experiments/cnn/CNN_TAIEX_2000-2004_train_2005_test_report.md`

目前 2000–2004 訓練、2005 測試的結果，是一次簡化 CNN 探索性試跑；不是正式 TensorFlow v1 模型結果。模型權重尚未保存，不能把該次模型當成可重現的已保存模型。

## 資料原則
- 原始資料與加工資料分開存放，不覆寫原始來源。
- 每次實驗保留設定、程式版本、資料版本、預測輸出及報告。
- 訓練／驗證／測試依時間切分，不隨機打散時間序列。
- 不只看準確率；策略評估必須納入手續費、稅、滑價、換手率與回撤。
- 使用者提供的歷史修正值需標示來源，未經獨立核對不得稱為官方驗證。

## 執行 CNN v1

在安裝相依套件後，從專案根目錄執行：

```bash
pip install pandas numpy scikit-learn tensorflow
python src/cnn_taiex_daily_v1.py data/raw/TAIEX_1980-2026_daily.csv
```

注意：目前腳本仍是原始 v1 實驗程式，尚未加入模型權重、標準化器與逐筆預測結果的自動保存。
