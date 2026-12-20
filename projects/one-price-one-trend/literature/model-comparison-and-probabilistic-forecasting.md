# 一價一勢：模型比較與方法依據

調查日期：2026-12-20

## 1. 本專案真正要預測什麼

本專案只要求每天收盤後輸出：

- **一價**：明天一個具有交易意義、預期盤中會發生的價格。
- **一勢**：明天趨勢方向，以預測的 3 日平均線斜率表示。

第一個可檢驗的操作定義，是預測明日 3 日平均線：

\[
\widehat{MA3}_{t+1}
\]

由此反推出一價：

\[
P_{t+1}=3\widehat{MA3}_{t+1}-C_t-C_{t-1}
\]

一勢：

\[
S_{t+1}=\widehat{MA3}_{t+1}-MA3_t
\]

這個公式有一個必須明講的數學事實：以收盤價定義 MA3 時，反推出的 P 等同於預測明日收盤價。這不表示我們要把收盤價當成交易目標；本實驗要檢查的是這個隱含價位能否在明日盤中成為有用的交易基準，並以盤中是否交易到它來評價。

**不把明日開盤價、收盤價作為最終預測輸出；不做多價位機率曲線；不把問題擴大成完整價格分布預測。**

## 2. 一價的成功判定與資料限制

第一版若只有日 OHLC，可先用：

\[
Low_{t+1}\le P_{t+1}\le High_{t+1}
\]

作為「當日價格範圍涵蓋預測價」的代理指標。

但日 OHLC 不含盤中路徑，不能證明實際成交曾在該價位發生；若價格跳空跨過預測價，Low/High 仍可能涵蓋它。要嚴格判斷真實觸價，需分 K 或逐筆成交資料。要判斷委託能否成交，還需考慮買賣方向、委託簿、排隊、流動性與滑價。

因此第一輪可以用日資料做可重現的初篩，但報告必須稱為「價格區間涵蓋」，不能誇大為已證實可成交。

## 3. 文獻給我們的模型選擇原則

既有金融時間序列研究沒有證明某一種模型在所有股票、期間和市場狀態下都最好。不同模型家族應在相同資料切分與相同目標下比較；傳統統計、樹模型與神經網路都要有代表。

### 股票預測模型比較

**Liu (2026), A Comparative Study of Transformer-Based and Classical Models for Financial Time-Series Forecasting.**
- 比較 ARIMA、Random Forest、RNN、LSTM、CNN、Transformer。
- 六支美股日資料，預測下一日 log return，採 walk-forward out-of-sample。
- 結果依股票而異；Transformer 並非全面領先，傳統基準仍有競爭力。
- 意義：不能預設最新或最複雜的網路會贏。
- https://www.mdpi.com/1911-8074/19/3/203

**Bustos, Pomares-Quimbaya & Stellian (2025), Machine learning, stock market forecasting, and market efficiency: a comparative study.**
- 比較 SVM、ANN、Gradient-Boosted Trees、Naive Bayes、Random Forest、Logistic Regression、LSTM。
- 涵蓋 55 個市場、65 個期間；作者指出沒有一致的最佳模型結論。
- 意義：模型要跨時期檢驗，不能只挑一段行情。
- https://link.springer.com/article/10.1007/s41060-025-00854-4

**Parker, Ghahremani & Shiaeles (2025), Stock Price Prediction Using a Stacked Heterogeneous Ensemble.**
- 結合 ARIMA、Random Forest、LSTM、GRU、Transformer 與 XGBoost。
- 研究 OHLC 價格範圍及波動相關預測；但點預測指標不等於交易獲利，也不等於盤中觸價已被證明。
- 意義：異質模型組合可列為後續方向，第一輪先看單模型基準。
- https://www.mdpi.com/2227-7072/13/4/201

**Sezer, Gudelek & Ozbayoglu (2020), Financial time series forecasting with deep learning: A systematic literature review: 2005–2019.**
- 系統整理金融時間序列深度學習研究；LSTM、GRU 等循環網路是常見方法。
- 意義：循環網路值得比較，但常見不代表必然勝出。
- https://www.sciencedirect.com/science/article/pii/S1568494620301216

### 機率預測與分布方法研究

**Baruník & Hanus (2024), Taming Data-Driven Probability Distributions.**
- 以深度學習直接學習金融與總體變數的條件機率分布，討論厚尾、偏態與市場狀態變化。
- 本專案不直接照搬分布輸出任務；這項研究提供金融資料建模及不確定性處理的參考。
- https://onlinelibrary.wiley.com/doi/full/10.1002/for.3208

**Michańków (2025), Forecasting Probability Distributions of Financial Returns with Deep Neural Networks.**
- SSRN 工作論文，比較 1D CNN 與 LSTM 的金融報酬分布預測，並以 NLL、CRPS、PIT 等方法評估。
- 意義：CNN 與 LSTM 都有直接預測金融分布的研究先例；但本專案的最終輸出更簡單，是一價一勢。
- https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=5408726

**Baruník et al. (2026), Forecasting stock return distributions around the globe with quantile neural networks.**
- 使用 quantile neural network 預測股票報酬分布。
- 意義：分位數輸出是一種可研究的機率建模方法，但不必因此把本專案改成輸出多個價位。
- https://www.sciencedirect.com/science/article/abs/pii/S0169207026000348

**Anatolyev & Baruník (2019), Forecasting dynamic return distributions based on ordered binary choice.**
- 使用有序二元選擇方法預測條件報酬分布。
- 意義：機率預測並非只能依賴深度神經網路。
- https://www.sciencedirect.com/science/article/pii/S0169207019300445

## 4. 第一批實際執行模型

第一批程式已實作以下十個模型／基準，涵蓋不同家族，不追求模型數量越多越好：

| 模型 | 類型 | 納入理由 |
|---|---|---|
| MA3 persistence | 簡單延續基準 | 確認複雜模型是否真的有增益 |
| ARIMA | 傳統時間序列 | 經典均值預測基準 |
| GARCH / GJR-GARCH | 條件波動模型 | 檢驗波動聚集是否有幫助；需搭配均值方程 |
| Random Forest | 樹模型 | 非線性、穩健基準 |
| XGBoost | 梯度提升樹 | 強力表格特徵模型 |
| CNN 1D | 卷積網路 | 學習局部時間形態 |
| LSTM | 循環網路 | 學習序列依賴 |
| TCN | 因果時序卷積 | 可平行訓練的序列模型 |
| Transformer encoder | 注意力模型 | 檢驗長距離依賴是否帶來增益 |

技術上可以訓練這些模型；真正的限制通常是資料量、訓練時間、算力、程式品質與公平驗證，而不是模型數量本身。若單一標的歷史資料不足以支撐複雜模型，必須如實標示，不能靠增加 epoch 假裝樣本變多。

GRU、DeepAR、N-HiTS 先放第二輪，避免第一輪過度擴張。模型比較採相同目標：預測明日 MA3，再反推出一價並計算一勢。

## 5. 公平比較與評分

所有模型使用相同的：
- 輸入資料與特徵可用時間；
- 訓練、驗證、測試日期；
- walk-forward 方式；
- 預測目標與評分指標；
- 調參預算及防止資料洩漏規則。

評分分成三層：

1. **MA3 預測**：MAE、RMSE，並與簡單延續基準比較。
2. **一價**：明日 Low/High 是否涵蓋預測價；報告命中率、樣本數、價位誤差，並按年份及波動環境分層。日 OHLC 結果只稱價格區間涵蓋代理。
3. **一勢**：斜率方向正確率、斜率誤差，以及不同市場階段的穩定性。

最後才將一價、一勢放入事先固定的交易規則，納入 tick、手續費、交易稅、滑價、跳空與未成交。不能把統計命中率直接當作獲利。

## 6. 執行結論

- 可以比較多個模型，而且應該比較不同家族。
- 第一輪先做九個代表模型／基準，控制範圍，全部使用同一個一價一勢定義。
- 先回答哪個模型能穩定預測明日 MA3；再看反推出的一價是否常在盤中發生，以及一勢是否有判別力。
- 不因模型複雜、訓練分數漂亮或單一年份成功就宣布勝出。
- 目前這份文件是研究設計，不代表模型已訓練或已有答案。

## 參考資料

1. Sezer, O. B., Gudelek, M. U., & Ozbayoglu, A. M. (2020). *Financial time series forecasting with deep learning: A systematic literature review: 2005–2019*. https://doi.org/10.1016/j.asoc.2020.106181
2. Baruník, J., & Hanus, L. (2024). *Taming Data-Driven Probability Distributions*. https://doi.org/10.1002/for.3208
3. Michańków, J. (2025). *Forecasting Probability Distributions of Financial Returns with Deep Neural Networks*. SSRN working paper. https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=5408726
4. Liu, T. (2026). *A Comparative Study of Transformer-Based and Classical Models for Financial Time-Series Forecasting*. https://doi.org/10.3390/jrfm19030203
5. Bustos, O., Pomares-Quimbaya, A., & Stellian, R. (2025). *Machine learning, stock market forecasting, and market efficiency: a comparative study*. https://doi.org/10.1007/s41060-025-00854-4
6. Parker, M., Ghahremani, M., & Shiaeles, S. (2025). *Stock Price Prediction Using a Stacked Heterogeneous Ensemble*. https://doi.org/10.3390/ijfs13040201
7. Anatolyev, S., & Baruník, J. (2019). *Forecasting dynamic return distributions based on ordered binary choice*. https://doi.org/10.1016/j.ijforecast.2019.01.005
8. Challu, C. et al. (2022). *N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting*. https://arxiv.org/abs/2201.12886
9. Baruník, J. et al. (2026). *Forecasting stock return distributions around the globe with quantile neural networks*. https://doi.org/10.1016/j.ijforecast.2026.04.004
