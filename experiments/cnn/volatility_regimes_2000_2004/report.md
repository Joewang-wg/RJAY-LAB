# CNN Direction Skill by Volatility Regime (2000-2004)

## Method

For each feature variant, the regime boundary is the median of trailing 30-session standard deviation of daily close-to-close returns (vol30) over 2000-2004. Samples at or below the median are low volatility; samples above it are high volatility.
The vol30 regime variable is calculated from information available on the prediction date. It is used only to group results, not as a replacement feature or label.
The saved CNN predictions and original next-session close-to-close Up/Down labels are used unchanged. No model is retrained.

Two prediction splits are reported separately: train_in_sample predictions come from models fitted on the full 2000-2004 period and are optimistic; validation_early_stop predictions are from the chronological validation tail withheld from gradient updates during early stopping, and are the more informative check. The validation model is an early-stopping diagnostic model, not the final full-period refit.

## Results

| Model | Prediction split | Volatility regime | N | Actual Up | Accuracy | Balanced acc. | ROC-AUC | Brier | Pred Up | Mean p(Up) | vol30 mean |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_baseline_5 | train_in_sample | low_volatility | 631 | 0.4834 | 0.5642 | 0.5704 | 0.6040 | 0.2449 | 432 | 0.5120 | 0.012839 |
| A_baseline_5 | train_in_sample | high_volatility | 631 | 0.4770 | 0.5816 | 0.5791 | 0.6363 | 0.2431 | 279 | 0.4927 | 0.021081 |
| A_baseline_5 | validation_early_stop | low_volatility | 119 | 0.5126 | 0.5042 | 0.4999 | 0.5105 | 0.2486 | 80 | 0.5085 | 0.011106 |
| A_baseline_5 | validation_early_stop | high_volatility | 70 | 0.4857 | 0.5429 | 0.5359 | 0.5645 | 0.2473 | 18 | 0.4788 | 0.021383 |
| B_volatility_volume | train_in_sample | low_volatility | 626 | 0.4872 | 0.5895 | 0.5949 | 0.6266 | 0.2382 | 446 | 0.5191 | 0.012807 |
| B_volatility_volume | train_in_sample | high_volatility | 626 | 0.4760 | 0.5463 | 0.5583 | 0.6270 | 0.2429 | 468 | 0.5263 | 0.020904 |
| B_volatility_volume | validation_early_stop | low_volatility | 119 | 0.5126 | 0.5462 | 0.5400 | 0.5927 | 0.2442 | 89 | 0.5151 | 0.011106 |
| B_volatility_volume | validation_early_stop | high_volatility | 69 | 0.4783 | 0.5507 | 0.5316 | 0.6355 | 0.2431 | 4 | 0.4375 | 0.021393 |
| C_OHLC_moving_averages | train_in_sample | low_volatility | 631 | 0.4834 | 0.5547 | 0.5582 | 0.5869 | 0.2464 | 382 | 0.5015 | 0.012839 |
| C_OHLC_moving_averages | train_in_sample | high_volatility | 631 | 0.4770 | 0.5658 | 0.5558 | 0.5759 | 0.2463 | 177 | 0.4772 | 0.021081 |
| C_OHLC_moving_averages | validation_early_stop | low_volatility | 119 | 0.5126 | 0.4790 | 0.4859 | 0.4901 | 0.2498 | 27 | 0.4894 | 0.011106 |
| C_OHLC_moving_averages | validation_early_stop | high_volatility | 70 | 0.4857 | 0.5000 | 0.4902 | 0.5384 | 0.2489 | 11 | 0.4701 | 0.021383 |
| D_all_features | train_in_sample | low_volatility | 626 | 0.4872 | 0.5911 | 0.5914 | 0.6330 | 0.2363 | 319 | 0.4875 | 0.012807 |
| D_all_features | train_in_sample | high_volatility | 626 | 0.4760 | 0.5911 | 0.5932 | 0.6345 | 0.2372 | 338 | 0.4901 | 0.020904 |
| D_all_features | validation_early_stop | low_volatility | 119 | 0.5126 | 0.5546 | 0.5465 | 0.5902 | 0.2425 | 98 | 0.5257 | 0.011106 |
| D_all_features | validation_early_stop | high_volatility | 69 | 0.4783 | 0.6087 | 0.6073 | 0.6027 | 0.2432 | 32 | 0.4610 | 0.021393 |

## Interpretation cautions

- Do not treat train_in_sample scores as out-of-sample performance.
- Compare high and low regimes within the same model and split; sample counts and actual Up rates matter.
- ROC-AUC measures ranking/discrimination; balanced accuracy measures thresholded class performance; Brier measures probability error.
- This is a regime-conditional diagnostic, not proof that volatility causes prediction changes. One chronological period and one seed are not enough to establish a stable relationship.

## Median cutoffs by feature variant

- A_baseline_5: vol30 median = 0.01685848
- B_volatility_volume: vol30 median = 0.01682290
- C_OHLC_moving_averages: vol30 median = 0.01685848
- D_all_features: vol30 median = 0.01682290
