# CNN probability calibration diagnostics

No model was trained, loaded, or modified. These diagnostics use the saved prediction CSVs only.

- Train predictions are in-sample and optimistic.
- Validation predictions are from the chronological early-stopping tail and were not used for gradient updates.
- Test predictions are the held-out 2005 period.
- Reliability bins are equal-frequency (up to five bins per split; three per quarter).
- ECE is the sample-weighted absolute gap between mean predicted probability and observed Up frequency across bins.
- Brier and log loss combine calibration and discrimination effects; they are not pure calibration measures.

## Overall split metrics

| Model | Split | N | Actual Up | Mean p(Up) | ROC-AUC | Brier | Log loss | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A_baseline_5 | train_in_sample | 1262 | 0.480 | 0.502 | 0.616 | 0.244 | 0.681 | 0.065 |
| A_baseline_5 | validation_early_stop | 189 | 0.503 | 0.498 | 0.536 | 0.248 | 0.689 | 0.075 |
| A_baseline_5 | test_held_out | 247 | 0.494 | 0.574 | 0.454 | 0.257 | 0.708 | 0.088 |
| B_volatility_volume | train_in_sample | 1252 | 0.482 | 0.523 | 0.627 | 0.241 | 0.674 | 0.053 |
| B_volatility_volume | validation_early_stop | 188 | 0.500 | 0.487 | 0.597 | 0.244 | 0.681 | 0.043 |
| B_volatility_volume | test_held_out | 247 | 0.494 | 0.648 | 0.467 | 0.278 | 0.753 | 0.154 |
| C_OHLC_moving_averages | train_in_sample | 1262 | 0.480 | 0.489 | 0.580 | 0.246 | 0.686 | 0.040 |
| C_OHLC_moving_averages | validation_early_stop | 189 | 0.503 | 0.482 | 0.524 | 0.249 | 0.692 | 0.079 |
| C_OHLC_moving_averages | test_held_out | 247 | 0.494 | 0.523 | 0.472 | 0.251 | 0.695 | 0.081 |
| D_all_features | train_in_sample | 1252 | 0.482 | 0.489 | 0.633 | 0.237 | 0.666 | 0.033 |
| D_all_features | validation_early_stop | 188 | 0.500 | 0.502 | 0.597 | 0.243 | 0.679 | 0.015 |
| D_all_features | test_held_out | 247 | 0.494 | 0.613 | 0.496 | 0.266 | 0.726 | 0.121 |

## Interpretation limits

A low ECE on a small sample is not proof of reliable probabilities. Read each bin's sample count and the reliability plots.
Quarter-level validation has only about 60-65 observations per quarter; its three-bin estimates are noisy.
The training split is shown only as an in-sample reference and must not be compared as if it were out-of-sample.
No post-hoc calibrator is fitted in this experiment.
