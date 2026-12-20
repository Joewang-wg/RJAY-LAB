# R.Jay Lab

R.Jay 的市場資料、研究程式與實驗紀錄共用工作區。

## 專案結構

- data/raw：整理後的主要行情資料
- data/source_fragments：來源分段檔，保留原始來源
- data/quality：資料品質檢查
- src：研究程式
- experiments：實驗設計與報告
- models：訓練完成的模型套件
- docs：專案文件及連線測試

## TAIEX 日線 CNN v2

程式：src/cnn_taiex_daily_v1.py

此版本將訓練、載入預測、評估拆成三個命令。每次訓練會保存：
- model.keras：模型結構與權重
- scaler.json：特徵順序、平均值及標準差
- config.json：亂數種子、資料期間、模型結構、訓練參數及套件版本
- predictions_train.csv：訓練期間逐筆預測
- predictions_test.csv：測試期間逐筆預測
- epoch_history.csv：訓練及驗證歷程
- report.md：指標報告

### 安裝套件

```bash
python -m pip install pandas numpy scikit-learn tensorflow
```

### 2000–2004 訓練、2005 測試

在專案根目錄執行：

```bash
python src/cnn_taiex_daily_v1.py train --data data/raw/TAIEX_1980-2026_daily.csv --output models/CNN_TAIEX_2000_2004_v2 --train-start 2000-01-01 --train-end 2004-12-31 --test-start 2005-01-01 --test-end 2005-12-31 --seed 42
```

訓練期間最後 15% 樣本只用來選擇訓練 epoch；選好 epoch 後，程式會以固定 seed 重新初始化模型，再用完整 2000–2004 訓練資料重訓。2005 不參與訓練、標準化或 epoch 選擇。

### 載入已保存模型，逐筆預測

```bash
python src/cnn_taiex_daily_v1.py predict --data data/raw/TAIEX_1980-2026_daily.csv --model-dir models/CNN_TAIEX_2000_2004_v2 --start 2006-01-01 --end 2026-12-31 --output models/CNN_TAIEX_2000_2004_v2/predictions_2006_2026.csv
```

predict 不會重新訓練。也會包含資料最後一個交易日的預測列；因為尚無下一交易日收盤價，該列 actual_up 與 next_close 會留空。

### 獨立評估預測結果

```bash
python src/cnn_taiex_daily_v1.py evaluate --predictions models/CNN_TAIEX_2000_2004_v2/predictions_test.csv --report models/CNN_TAIEX_2000_2004_v2/evaluation_test.md
```

## 研究紀律

- 嚴格按日期切分，不隨機打散時間序列。
- 標準化參數只從訓練期輸入資料估計。
- 2005 測試結果不得拿來反覆調參。
- 訓練期預測是 in-sample，不可當成樣本外績效。
- 準確率不是交易獲利；策略測試還要納入手續費、證交稅、滑價、執行時點、換手率與回撤。
- 固定 seed 可提高可重現性，但不同 TensorFlow 版本、硬體或運算環境仍可能造成細微差異。
- 目前程式已寫入 GitHub；模型二進位權重必須在實際訓練環境產生，尚未有訓練結果可宣稱。
