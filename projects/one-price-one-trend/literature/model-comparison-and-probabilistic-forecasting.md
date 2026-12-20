# 一價一勢：模型比較與機率預測文獻調查

調查日期：2026-12-20

## 0. 研究問題先釐清

本專案不是一般的「預測明日收盤價」或「預測漲跌方向」。目標是收盤後預測下一交易日的價格機率分布，並從分布中取得各價格區間的機率。

尤其要分清兩種不同目標：

1. **明日收盤價的分布**：(P(C_{t+1}=p\mid X_{\le t}))。
2. **明日盤中觸及某價格的機率**：(P(L_{t+1}\le p\le H_{t+1}\mid X_{\le t}))。

第二個才直接對應「預測某價位會不會發生／被觸及」。只預測收盤價分布，不能直接當成盤中觸價機率。若要做掛單研究，應直接預測明日 Low、High 的條件分布或聯合分布，或直接對候選價格計算觸及事件機率。

## 1. 文獻調查重點

### A. 股票預測模型比較：沒有公認永遠勝出的模型

**Liu (2026), A Comparative Study of Transformer-Based and Classical Models for Financial Time-Series Forecasting.**
- 比較 ARIMA、Random Forest、RNN、LSTM、CNN、Transformer。
- 六支美股、日資料，預測下一日 log return。
- 使用 walk-forward out-of-sample；每個訓練窗內才做調參及縮放。
- 結論：模型表現依股票而異；ARIMA、Random Forest 是難以擊敗的基準，LSTM 在部分情況有競爭力，Transformer 並非全面領先。
- 對本專案的意義：應同時比較不同家族，不能預設深度模型一定勝出。
- 來源：https://www.mdpi.com/1911-8074/19/3/203

**Bustos, Pomares-Quimbaya & Stellian (2025), Machine learning, stock market forecasting, and market efficiency: a comparative study.**
- 比較 SVM、ANN、Gradient-Boosted Trees、Naive Bayes、Random Forest、Logistic Regression、LSTM。
- 範圍涵蓋 55 個市場、65 個期間。
- 作者指出文獻缺乏一致的最佳模型結論；許多研究只使用少數市場、短期間。
- 對本專案的意義：單一標的、單一時段的勝出不能證明模型普遍較好。
- 來源：https://link.springer.com/article/10.1007/s41060-025-00854-4

**Parker, Ghahremani & Shiaeles (2025), Stock Price Prediction Using a Stacked Heterogeneous Ensemble.**
- 以 ARIMA、Random Forest、LSTM、GRU、Transformer 為基模型，再用 XGBoost 組合。
- 研究預測 OHLC 價格範圍／range-based volatility，與單純收盤價預測較接近本專案需求。
- 但它主要報告 R²、MAE、MAPE 等點預測指標，不等於已證明完整機率分布校準良好。
- 作者也承認只做單次實驗，未充分測試不同市場 regime；高統計準確度不保證交易獲利。
- 對本專案的意義：可參考異質模型組合，但不能直接照搬其高 R² 當成機率預測成功。
- 來源：https://www.mdpi.com/2227-7072/13/4/201

**Sezer, Gudelek & Ozbayoglu (2020), Financial time series forecasting with deep learning: A systematic literature review: 2005–2019.**
- 系統性整理金融時間序列深度學習文獻。
- RNN 系列（尤其 LSTM、GRU）是常見方法。
- 對本專案的意義：LSTM、GRU 是重要參賽者，但文獻使用頻率不代表在我們資料上一定最好。
- 來源：https://www.sciencedirect.com/science/article/pii/S1568494620301216

### B. 直接預測機率分布的文獻：這比單純點預測更貼近本專案

**Baruník & Hanus (2024), Taming Data-Driven Probability Distributions.**
- 提出以深度學習，尤其 recurrent neural networks，直接學習金融與總體經濟變數的條件機率分布。
- 特別指出金融報酬常有厚尾、偏態、非平穩與 regime shifts，不能只假設常態分布。
- 使用美國流動性高的股票報酬資料作為實證之一。
- 對本專案的意義：預測整個分布是有既有研究基礎的方向，不是把點預測硬改成區間。
- 來源：https://onlinelibrary.wiley.com/doi/full/10.1002/for.3208

**Michańków (2025), Forecasting Probability Distributions of Financial Returns with Deep Neural Networks.**
- SSRN 工作論文；直接比較 1D CNN 與 LSTM。
- 網路輸出 Normal、Student-t、skewed Student-t 等分布參數，以 negative log-likelihood 訓練。
- 使用六個主要股票指數，評估 Log Predictive Score、CRPS、PIT，並與 GARCH 類方法比較 VaR。
- 對本專案的意義：這篇最直接支持「CNN 不只輸出一個價，而是輸出一個機率分布」的做法；但它是工作論文，仍須自行驗證其結論。
- 來源：https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=5408726

**Baruník et al. (2026), Forecasting stock return distributions around the globe with quantile neural networks.**
- 以兩階段 quantile neural network 加 spline interpolation 建構平滑、彈性的條件分布。
- 目標是股票報酬分布，可處理非高斯、厚尾與偏態。
- 對本專案的意義：Quantile Neural Network 是值得納入的分布預測候選方法。
- 來源：https://www.sciencedirect.com/science/article/abs/pii/S0169207026000348

**Anatolyev & Baruník (2019), Forecasting dynamic return distributions based on ordered binary choice.**
- 用有序二元選擇迴歸，直接預測資產報酬的條件分布。
- 對本專案的意義：分布預測不一定要用深度神經網路；簡單模型也應保留作為基準。
- 來源：https://www.sciencedirect.com/science/article/pii/S0169207019300445

## 2. 候選模型：建議的參賽名單

不要一次塞進十幾種近似架構。先選擇不同歸納偏好的代表，並讓它們使用相同輸入、相同預測日期與相同評分方式。

| 候選模型 | 家族／學習方式 | 本專案納入理由 | 主要風險／注意事項 |
|---|---|---|---|
| CNN 1D | 卷積網路 | 從 OHLCV 歷史窗口抽取局部形態；已有 CNN 分布預測研究 | 感受野與窗口設計影響大；不能只用分類版 CNN |
| LSTM | 循環記憶網路 | 學習時間依賴；金融序列文獻常用 | 訓練較慢，長序列未必學得好 |
| GRU | 精簡循環網路 | 與 LSTM 比較記憶架構的成本與效果 | 與 LSTM 能力重疊，保留作精簡對照 |
| TCN | 因果時序卷積 | 對序列建模，訓練可平行化；因果卷積可避免未來資訊滲漏 | dilation、receptive field 需合理設定 |
| Transformer encoder | 注意力網路 | 比較注意力是否能捕捉跨時間關係 | 日資料樣本有限時容易過度複雜 |
| DeepAR | 自回歸機率模型 | 直接輸出條件分布；適合多序列共享學習 | 單一股票序列時，全球／多資產訓練優勢未必存在 |
| XGBoost quantile | 梯度提升樹 | 非神經網路、強而快速的特徵基準；可做分位數預測 | 各分位數可能交叉，需處理分位數一致性 |
| GARCH / GJR-GARCH | 波動統計模型 | 金融報酬分布的重要傳統基準，可配合 Student-t 誤差 | 對非線性多變量形態的表達有限 |
| Quantile Neural Network | 分位數神經網路輸出頭 | 直接輸出多個分位數，適合建立整個分布 | 需避免 quantile crossing，並檢查校準 |

### 第一輪真正建議的名單

若控制訓練成本，第一輪用以下 7 個即可：
1. CNN 1D + 分布輸出頭
2. LSTM + 分布輸出頭
3. TCN + 分位數輸出頭
4. Transformer encoder + 分位數輸出頭
5. DeepAR
6. XGBoost quantile
7. GARCH / GJR-GARCH（Student-t）

GRU 可作為 LSTM 的替代對照；N-HiTS 可列入第二輪。N-HiTS 原始研究主要聚焦長期、多步時間序列預測，並非專為股票盤中觸價機率設計，第一輪優先度較低。
N-HiTS 論文：https://arxiv.org/abs/2201.12886

## 3. 對「價格區間與機率分布」的輸出設計

最重要的不是每個模型使用完全不同的預測目標，而是讓不同模型盡量共用相同的機率預測任務。

### 路線 A：分位數輸出
模型直接輸出例如：
- q05、q10、q25、q50、q75、q90、q95。

由分位數形成中位數、中央 50% 區間、中央 80%／90% 區間。
優點：不必預先假設常態分布；適合偏態與厚尾。
缺點：只有有限個分位數時，需插值才能得到任意價位機率；需檢查分位數交叉。

### 路線 B：參數式分布輸出
模型輸出分布參數，例如 Student-t 或 skewed Student-t 的位置、尺度、自由度／偏態參數。
優點：可直接計算任意區間機率與尾端機率。
缺點：若分布族假設錯誤，會產生系統性失準。

### 路線 C：樣本／情境式分布
模型產生大量可能的明日價格情境，再由樣本統計分布。
優點：可描述多峰或較複雜分布。
缺點：情境數、尾部樣本、生成穩定性與校準都要檢驗。

### 關鍵：收盤分布與盤中觸價分布不是同一件事

若研究目標是明日「哪個價格會被碰到」，應以次日 Low／High 的預測為核心，或建立觸價事件模型：
[
P(L_{t+1}\le p\le H_{t+1}\mid X_{\le t})
]
可對每個候選價位 p 產生觸及機率曲線。若同時預測 Low 與 High，必須保留兩者的聯合關係；只分別預測兩個邊際分布，不能任意假設它們獨立。

## 4. 評分方法：不能再只看 MAE、RMSE 或 R²

| 評分面向 | 建議指標 | 要回答的問題 |
|---|---|---|
| 分布整體品質 | CRPS | 整個預測分布是否接近實際結果？ |
| 分位數品質 | Pinball loss | 各個分位數預測是否準確？ |
| 分布對數品質 | Negative log-likelihood / Log score | 實際結果在模型分布下是否合理？ |
| 分布校準 | PIT histogram | 預測機率是否系統性偏高或偏低？ |
| 區間校準 | 50%、80%、90% coverage + interval width | 實際值是否按預期比例落入區間，區間是否過寬？ |
| 價位觸及事件 | Brier score + reliability bins | 模型說某價位 70% 會被觸及，長期是否真的約 70%？ |

CRPS 同時考慮校準與分布集中程度；Pinball loss 適合逐個分位數評估。不能只報命中率，也不能只報區間涵蓋率，因為把區間放得很寬就容易涵蓋實際值。

## 5. 對本專案的實驗設計建議

### 共用資料與切分
- 所有模型使用完全相同的 OHLCV 資料、特徵可用時間與預測日期。
- 以 walk-forward／rolling-origin 做真正樣本外測試。
- 每個測試日只使用當日收盤已知資訊。
- scaler、特徵選擇、超參數調整、機率校準，只能在該測試日以前的訓練／驗證資料完成。
- 保留多個 random seeds；不要只報最好的 seed。
- 另報不同波動 regime 的結果。

### 第一個目標定義
建議先把「下一交易日盤中觸價」設為主要目標，而非只預測收盤：
- 對候選價位 p，定義觸及事件：Low(t+1) ≤ p ≤ High(t+1)。
- 價格需符合 tick size。
- 另行測試精確 tick、±1 tick、±2 ticks 等容差；容差必須事先固定，不能事後挑最好看的。
- 觸及不等於可成交；之後的交易模擬需處理跳空、排隊、流動性、滑價與未成交。

### 建議的執行順序
1. 先完成目標定義與資料檢查。
2. 建立 GARCH、XGBoost quantile 等基準。
3. 加入 CNN、LSTM、TCN、Transformer、DeepAR 的分布預測版本。
4. 用同一套 walk-forward 測試。
5. 先比較 CRPS、Pinball、PIT、區間 coverage 與觸價 Brier score。
6. 只有在模型的機率校準及樣本外穩定性站得住腳後，才轉入多價位掛單模擬。

## 6. 文獻調查後的結論

1. **CNN 值得保留，但不能獨占。** 直接預測金融報酬分布的研究已比較 CNN 與 LSTM；CNN 可以輸出分布參數，而不是只輸出漲跌標籤。
2. **LSTM、GRU、TCN、Transformer 都值得比較，但沒有文獻證明其中某一種永遠最好。** 股票與市場不同，結果會變。
3. **XGBoost、GARCH 等非深度模型必須入場。** 否則無法知道神經網路是否真的帶來增益。
4. **預測分布比單點預測更符合本專案問題。** Quantile neural network、distributional neural network、DeepAR 是直接相關方法。
5. **本專案必須直接評估盤中觸價機率。** 收盤價分布不能替代觸價機率。
6. **公平比較比模型數量重要。** 同資料、同時間切分、同目標、同評分、同樣的調參紀律，才知道誰真的比較好。

## 參考資料

1. Sezer, O. B., Gudelek, M. U., & Ozbayoglu, A. M. (2020). *Financial time series forecasting with deep learning: A systematic literature review: 2005–2019*. Applied Soft Computing. https://doi.org/10.1016/j.asoc.2020.106181
2. Baruník, J., & Hanus, L. (2024). *Taming Data-Driven Probability Distributions*. Journal of Forecasting. https://doi.org/10.1002/for.3208
3. Michańków, J. (2025). *Forecasting Probability Distributions of Financial Returns with Deep Neural Networks*. SSRN working paper. https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=5408726
4. Liu, T. (2026). *A Comparative Study of Transformer-Based and Classical Models for Financial Time-Series Forecasting*. Journal of Risk and Financial Management. https://doi.org/10.3390/jrfm19030203
5. Bustos, O., Pomares-Quimbaya, A., & Stellian, R. (2025). *Machine learning, stock market forecasting, and market efficiency: a comparative study*. International Journal of Data Science and Analytics. https://doi.org/10.1007/s41060-025-00854-4
6. Parker, M., Ghahremani, M., & Shiaeles, S. (2025). *Stock Price Prediction Using a Stacked Heterogeneous Ensemble*. International Journal of Financial Studies. https://doi.org/10.3390/ijfs13040201
7. Anatolyev, S., & Baruník, J. (2019). *Forecasting dynamic return distributions based on ordered binary choice*. International Journal of Forecasting. https://doi.org/10.1016/j.ijforecast.2019.01.005
8. Challu, C. et al. (2022). *N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting*. https://arxiv.org/abs/2201.12886
9. Baruník, J. et al. (2026). *Forecasting stock return distributions around the globe with quantile neural networks*. International Journal of Forecasting. https://doi.org/10.1016/j.ijforecast.2026.04.004
