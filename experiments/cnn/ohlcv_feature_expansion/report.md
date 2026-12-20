# TAIEX CNN OHLCV Feature Expansion

All variants use the same chronological split, seed, CNN architecture, optimizer, window and training procedure.

## Feature definitions
- A: original five daily return/candle features.
- B: A plus trailing 30-session return volatility, log(1+daily volume), daily volume relative to its 5-day mean, and 5-day mean volume relative to its 10-day mean.
- C: A plus O/H/L/C structure: each daily OHLC value relative to its 5-day moving average, and each 5-day moving average relative to its 10-day moving average.
- D: all B and C features combined.

Moving averages and volatility are backward-looking and include the current session only. No centered windows or future values are used.
VolumeRaw suffixes K/M/B/T are parsed into numeric values. Rows without volume history are excluded only from B and D; A and C retain their available price-only history.
Scaler parameters are fit on training dates only. 2005 remains held out from fitting, scaling and epoch selection.

## Test comparison

| Variant | Features | Samples | Accuracy | Balanced acc. | ROC-AUC | Brier | Pred. up | Mean p(up) | SD p(up) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_baseline_5 | 5 | 247 | 0.4939 | 0.5000 | 0.4536 | 0.2572 | 247 | 0.5739 | 0.0088 |
| B_volatility_volume | 9 | 247 | 0.4939 | 0.5000 | 0.4668 | 0.2781 | 247 | 0.6482 | 0.0441 |
| C_OHLC_moving_averages | 13 | 247 | 0.4939 | 0.5000 | 0.4715 | 0.2510 | 247 | 0.5232 | 0.0090 |
| D_all_features | 17 | 247 | 0.4939 | 0.5000 | 0.4960 | 0.2661 | 247 | 0.6133 | 0.0384 |

## Interpretation caution

One seed and one held-out year are diagnostic, not conclusive. Follow with multiple seeds and rolling-origin test years before treating any feature set as robust.
A higher accuracy alone is not sufficient: inspect balanced accuracy, ROC-AUC, Brier score, prediction balance and probability dispersion together.
