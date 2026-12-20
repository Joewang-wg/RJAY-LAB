# TAIEX CNN Frozen-Model Feature-Group Occlusion

## Question

Which conceptual feature groups does each already-trained CNN rely on, and does that sensitivity change between the 2000-2004 training period and held-out 2005?

## Method

- All saved model weights, training-only scalers, dates, labels, and 30-session windows are held fixed.
- For one feature group at a time, every channel in that group is replaced with zero (the training mean) across the 30-session window. All other channels remain unchanged.
- Baseline predictions are reproduced from the saved model and checked against the saved prediction CSVs before occlusion is evaluated.
- Train metrics are in-sample. 2005 metrics are held out. Neither split is retrained or recalibrated.

This is an input-sensitivity / ablation diagnostic, not causal proof and not a clean measure of independent feature value. Replacing one channel can create combinations unlike naturally observed market data, especially when features are correlated.

## Reading the columns

- delta_auc: occluded AUC minus baseline AUC. Negative means ranking discrimination worsened after removing that channel.
- delta_brier: occluded Brier minus baseline Brier. Positive means probability error worsened.
- mean_abs_probability_change: average size of probability movement, regardless of direction.
- prediction_flip_rate: fraction of samples crossing the 0.5 decision threshold.
- probability_correlation: correlation between original and occluded probabilities.

A feature can move probabilities substantially without improving or worsening AUC. Therefore, do not rank channels from probability movement alone.

## Results

| Model | Split | Feature | ΔAUC | ΔBrier | Mean |Δp| | Flip rate | Corr(p) |
|---|---|---|---:|---:|---:|---:|---:|
| A_baseline_5 | train_in_sample | GROUP:volatility | -0.0666 | +0.0049 | 0.0290 | 0.394 | 0.268 |
| A_baseline_5 | test_held_out_2005 | GROUP:volatility | +0.0549 | -0.0072 | 0.0811 | 0.806 | -0.357 |
| B_volatility_volume | train_in_sample | GROUP:volatility | -0.0729 | +0.0067 | 0.0488 | 0.334 | 0.481 |
| B_volatility_volume | train_in_sample | GROUP:volume | -0.0405 | +0.0062 | 0.0296 | 0.128 | 0.835 |
| B_volatility_volume | test_held_out_2005 | GROUP:volatility | -0.0044 | -0.0272 | 0.1655 | 0.931 | -0.014 |
| B_volatility_volume | test_held_out_2005 | GROUP:volume | -0.0172 | +0.0070 | 0.0269 | 0.000 | 0.886 |
| C_OHLC_moving_averages | train_in_sample | GROUP:volatility | -0.0179 | +0.0012 | 0.0151 | 0.227 | 0.855 |
| C_OHLC_moving_averages | train_in_sample | GROUP:ohlc_trend | -0.0565 | +0.0030 | 0.0275 | 0.303 | 0.598 |
| C_OHLC_moving_averages | test_held_out_2005 | GROUP:volatility | +0.0673 | -0.0014 | 0.0229 | 0.595 | 0.860 |
| C_OHLC_moving_averages | test_held_out_2005 | GROUP:ohlc_trend | -0.0077 | -0.0003 | 0.0087 | 0.000 | 0.489 |
| D_all_features | train_in_sample | GROUP:volatility | -0.0599 | +0.0075 | 0.0398 | 0.275 | 0.725 |
| D_all_features | train_in_sample | GROUP:volume | -0.0281 | +0.0051 | 0.0343 | 0.176 | 0.776 |
| D_all_features | train_in_sample | GROUP:ohlc_trend | -0.0585 | +0.0152 | 0.0902 | 0.388 | 0.581 |
| D_all_features | test_held_out_2005 | GROUP:volatility | +0.0402 | -0.0166 | 0.1236 | 0.692 | 0.291 |
| D_all_features | test_held_out_2005 | GROUP:volume | -0.0052 | +0.0006 | 0.0059 | 0.000 | 0.989 |
| D_all_features | test_held_out_2005 | GROUP:ohlc_trend | -0.0621 | +0.0026 | 0.0295 | 0.000 | 0.460 |

## Interpretation limits

A large negative delta_auc suggests the frozen model's ranking depends on that group in this split; it does not prove the channel contains a stable market signal.
A train-versus-2005 difference indicates that the model's dependence on a channel is not transferring cleanly across these periods.
A single seed, one held-out year, and one-channel-at-a-time ablation are exploratory evidence only. Follow-up should test interactions and multiple rolling-origin years before drawing broad conclusions.
