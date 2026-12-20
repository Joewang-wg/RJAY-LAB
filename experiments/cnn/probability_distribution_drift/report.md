# CNN prediction probability distribution drift

Frozen prediction CSVs only: no model retraining, weight changes, or probability recalibration.

- Train 2000–04 predictions are in-sample and optimistic.
- Validation 2000–04 predictions come from the early-stopping model; this period was excluded from gradient updates but used for early stopping/model selection.
- 2005 predictions are the held-out test predictions from the final refit model.
- Therefore train/validation/test are not three independent samples from one unchanged fitted model. Read them as a diagnostic comparison of the saved experiment outputs.
- KS p-values are descriptive only: daily financial observations are serially dependent, so the usual independent-sample significance interpretation is not valid.
- Distribution drift does not by itself imply calibration drift, loss of ranking ability, or causation.

## Summary statistics

| Model | Split | N | Actual Up | Mean p | SD | Median | p≥0.5 | p≥0.6 | p≤0.4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A_baseline_5 | train_in_sample | 1262 | 0.480 | 0.502 | 0.037 | 0.507 | 0.563 | 0.000 | 0.002 |
| A_baseline_5 | validation_early_stop | 189 | 0.503 | 0.498 | 0.035 | 0.502 | 0.519 | 0.000 | 0.000 |
| A_baseline_5 | test_held_out | 247 | 0.494 | 0.574 | 0.009 | 0.574 | 1.000 | 0.000 | 0.000 |
| B_volatility_volume | train_in_sample | 1252 | 0.482 | 0.523 | 0.069 | 0.538 | 0.730 | 0.091 | 0.078 |
| B_volatility_volume | validation_early_stop | 188 | 0.500 | 0.487 | 0.065 | 0.491 | 0.495 | 0.000 | 0.149 |
| B_volatility_volume | test_held_out | 247 | 0.494 | 0.648 | 0.044 | 0.650 | 1.000 | 0.854 | 0.000 |
| C_OHLC_moving_averages | train_in_sample | 1262 | 0.480 | 0.489 | 0.036 | 0.495 | 0.443 | 0.000 | 0.025 |
| C_OHLC_moving_averages | validation_early_stop | 189 | 0.503 | 0.482 | 0.025 | 0.485 | 0.201 | 0.000 | 0.000 |
| C_OHLC_moving_averages | test_held_out | 247 | 0.494 | 0.523 | 0.009 | 0.520 | 1.000 | 0.000 | 0.000 |
| D_all_features | train_in_sample | 1252 | 0.482 | 0.489 | 0.086 | 0.502 | 0.525 | 0.042 | 0.154 |
| D_all_features | validation_early_stop | 188 | 0.500 | 0.502 | 0.077 | 0.534 | 0.691 | 0.000 | 0.138 |
| D_all_features | test_held_out | 247 | 0.494 | 0.613 | 0.038 | 0.617 | 1.000 | 0.648 | 0.000 |

## 2005 distribution-distance comparisons

| Model | Reference | Mean shift | SD shift | Wasserstein | KS statistic | KS p (descriptive) |
|---|---|---:|---:|---:|---:|---:|
| A_baseline_5 | train_in_sample | 0.072 | -0.028 | 0.072 | 0.937 | 1.387e-213 |
| A_baseline_5 | validation_early_stop | 0.076 | -0.026 | 0.076 | 0.983 | 4.792e-120 |
| B_volatility_volume | train_in_sample | 0.126 | -0.024 | 0.126 | 0.764 | 6.047e-122 |
| B_volatility_volume | validation_early_stop | 0.162 | -0.021 | 0.162 | 0.962 | 8.319e-112 |
| C_OHLC_moving_averages | train_in_sample | 0.034 | -0.027 | 0.035 | 0.698 | 6.292e-99 |
| C_OHLC_moving_averages | validation_early_stop | 0.041 | -0.016 | 0.041 | 0.842 | 2.611e-78 |
| D_all_features | train_in_sample | 0.124 | -0.048 | 0.124 | 0.743 | 4.094e-114 |
| D_all_features | validation_early_stop | 0.111 | -0.039 | 0.111 | 0.780 | 5.834e-65 |

## Interpretation

A mean shift indicates the model's overall confidence level changed; an SD or quantile shift indicates its confidence spread changed. Wasserstein distance measures the average displacement between the two probability distributions. KS is a shape-difference statistic, but its p-value is not a valid standalone significance test for serially dependent daily data.

Compare these findings with the separate ROC-AUC and calibration reports. A distribution can shift while ranking ability remains unchanged; conversely, a model can lose ranking ability without a large marginal probability-distribution shift.
