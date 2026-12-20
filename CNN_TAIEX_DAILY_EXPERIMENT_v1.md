# TAIEX Daily CNN Experiment v1

## Research question
Can a 1D CNN use the previous 30 TAIEX trading sessions to predict whether the next session's close will be higher than the current session's close?
This is a prediction experiment, not yet a trading strategy.

## Data
- Source: TAIEX_1980-2026_daily.csv
- 12,099 rows, 1980-01-04 through 2026-12-18.
- Price-derived features only in v1. Historical volume is missing in 1,177 rows and its representation varies, so volume is excluded rather than treating blanks as zero.
- The two corrected OHLCV rows are user-supplied and not independently source-verified.

## Label
For session t, target = 1 when Close[t+1] > Close[t], otherwise 0.
Each sample uses sessions t-29 through t to predict t+1. No target-session feature enters its own input.

## Input features
1. Close-to-close return: Close[t] / Close[t-1] - 1
2. Open gap: Open[t] / Close[t-1] - 1
3. Intraday high range: High[t] / Open[t] - 1
4. Intraday low range: Low[t] / Open[t] - 1
5. Candle body: Close[t] / Open[t] - 1
No future values are used. First row without previous close is dropped.

## Validation design
- Strict chronological split by target date: first 70% train, next 15% validation, final 15% test.
- No random split and no shuffling across chronological boundaries.
- StandardScaler is fitted only on training-period feature rows.
- Validation is for model selection; final test is held out.
- Compare CNN with majority-class and logistic-regression baselines on the same windows.
- Metrics: accuracy, balanced accuracy, precision, recall, ROC-AUC, confusion matrix.

## CNN v1
- CPU-friendly 1D CNN: Conv1D(32, kernel 3) -> ReLU -> Conv1D(32, kernel 3) -> ReLU -> GlobalAveragePooling -> Dense(16, ReLU) -> sigmoid.
- Early stopping on validation loss; fixed random seed.

## Interpretation rules
- Accuracy above 50% alone is not evidence of an edge.
- If CNN does not beat baselines on untouched test data, report that plainly.
- Only after prediction evaluation should probabilities become a trading rule. Then include fees, tax, slippage, execution timing, drawdown and turnover.
- This experiment does not establish that index prediction implies trading profitability.