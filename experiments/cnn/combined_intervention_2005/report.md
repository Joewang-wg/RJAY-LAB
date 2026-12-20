# CNN 2005 Combined Volatility / Range Intervention

## Question

Does the CNN use volatility/range features as part of its direction signal, or does a 2005 feature-distribution shift destabilize its predictions?

## Method

The saved model weights, training-only scaler, 30-session windows, 2005 dates and actual labels are held fixed. No training or weight updates occur.
For each available selected feature, the 2005 unique input-window rows are moment-matched in standardized feature space to the 2000-2004 unique training-window rows. Combined conditions apply the transformations simultaneously to the listed channels; all other channels remain unchanged.
Conditions: baseline; vol30 only; high_range only; vol30 + high_range; vol30 + high_range + low_range. Models without vol30 omit conditions requiring vol30.

This is a distribution-shift diagnostic, not a causal proof. Moment matching can create feature combinations that did not naturally occur, and it does not show what the network learned during training.

## Metrics on the same actual 2005 labels

| Model | Condition | Restored features | N | Actual Up | Accuracy | Balanced acc. | ROC-AUC | Brier | Pred. Up | Mean p | SD p |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_baseline_5 | baseline | none | 247 | 0.4939 | 0.4939 | 0.5000 | 0.4536 | 0.2572 | 247 | 0.5739 | 0.0088 |
| A_baseline_5 | high_range_only | high_range | 247 | 0.4939 | 0.4413 | 0.4406 | 0.4260 | 0.2533 | 110 | 0.4950 | 0.0228 |
| B_volatility_volume | baseline | none | 247 | 0.4939 | 0.4939 | 0.5000 | 0.4668 | 0.2781 | 247 | 0.6482 | 0.0441 |
| B_volatility_volume | vol30_only | vol30 | 247 | 0.4939 | 0.4656 | 0.4641 | 0.4500 | 0.2747 | 94 | 0.4460 | 0.1115 |
| B_volatility_volume | high_range_only | high_range | 247 | 0.4939 | 0.4939 | 0.5000 | 0.4607 | 0.2756 | 247 | 0.6393 | 0.0429 |
| B_volatility_volume | vol30_plus_high_range | vol30+high_range | 247 | 0.4939 | 0.4656 | 0.4651 | 0.4444 | 0.2653 | 114 | 0.4821 | 0.0827 |
| B_volatility_volume | vol30_high_range_low_range | vol30+high_range+low_range | 247 | 0.4939 | 0.4494 | 0.4512 | 0.4392 | 0.2616 | 160 | 0.5134 | 0.0659 |
| C_OHLC_moving_averages | baseline | none | 247 | 0.4939 | 0.4939 | 0.5000 | 0.4715 | 0.2510 | 247 | 0.5232 | 0.0090 |
| C_OHLC_moving_averages | high_range_only | high_range | 247 | 0.4939 | 0.4696 | 0.4691 | 0.4689 | 0.2510 | 113 | 0.4982 | 0.0149 |
| D_all_features | baseline | none | 247 | 0.4939 | 0.4939 | 0.5000 | 0.4960 | 0.2661 | 247 | 0.6133 | 0.0384 |
| D_all_features | vol30_only | vol30 | 247 | 0.4939 | 0.4939 | 0.4928 | 0.4702 | 0.2963 | 101 | 0.4107 | 0.1667 |
| D_all_features | high_range_only | high_range | 247 | 0.4939 | 0.4939 | 0.4998 | 0.4891 | 0.2622 | 243 | 0.5942 | 0.0403 |
| D_all_features | vol30_plus_high_range | vol30+high_range | 247 | 0.4939 | 0.4818 | 0.4815 | 0.4662 | 0.2784 | 118 | 0.4469 | 0.1286 |
| D_all_features | vol30_high_range_low_range | vol30+high_range+low_range | 247 | 0.4939 | 0.4656 | 0.4646 | 0.4624 | 0.2654 | 104 | 0.4645 | 0.0862 |

## How to read this

- If restoring volatility/range distributions improves ROC-AUC and balanced accuracy and lowers Brier score, that supports the view that the 2005 distribution shift was damaging the model's usable direction signal.
- If probabilities move substantially but discrimination metrics do not improve, the feature is influencing confidence/class balance without providing reliable direction information under this test.
- If restoring vol30 alone helps but adding range channels hurts (or vice versa), the model may be sensitive to interactions or inconsistent feature relationships.
- If none of the interventions improves discrimination, the evidence does not support a simple volatility-distribution explanation; the model may have learned an unstable or non-transferable mapping.

A single seed and one held-out year cannot establish a general rule. The next confirmation would be the same frozen-model intervention across multiple later years or rolling-origin folds.
