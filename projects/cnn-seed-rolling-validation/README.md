# CNN 多 Seed／Rolling 波動特徵檢驗

## 研究問題
檢查 CNN 方向分類的結果是否受到波動特徵、訓練 Seed 或測試年份影響，並檢驗波動特徵是否有穩定的正／負效應。

## 實驗設計
- Seeds：42、123、456、789、2026
- 測試年份：2005、2010、2015、2020、2025
- 每個測試年份使用緊接在前的五個日曆年作訓練窗。
- 四種特徵組合，各自比較含／不含波動特徵。
- 合計 5 × 5 × 4 × 2 = 200 fits。
- no-volatility 條件移除 vol30、high_range、low_range。
- scaler 僅以訓練資料 fit；依時間順序保留 validation tail 選 epoch，再重新初始化並用完整訓練窗重訓。

## 主要結果
- 去除波動特徵的效果跨年份、特徵組合不一致，不能說波動特徵系統性有害。
- 不同 Seed 的結果有可觀差異，顯示訓練隨機性敏感。
- 測試年份之間也有差異。
- 多個模型出現預測幾乎全為 Up 的輸出偏斜。
- 整體 AUC 多在 0.5 附近，尚未顯示穩定方向預測能力。

## 結論與限制
這個實驗檢驗的是次日漲跌分類，不是明日價位預測、價位觸及機率，也不是可直接交易的策略。結果不應被解讀為 CNN 已掌握市場規律。

## 原始結果
- 報告：`experiments/cnn/seed_rolling_validation/report.md`
- 配對年度摘要：`experiments/cnn/seed_rolling_validation/paired_year_summary.csv`
- 年份／Seed 摘要：`experiments/cnn/seed_rolling_validation/year_seed_summary.csv`
- Seed 年度明細：`experiments/cnn/seed_rolling_validation/paired_seed_year_effects.csv`
- Workflow：[Run 50637038033](https://github.com/Joewang-wg/RJAY-LAB/actions/runs/50637038033)
