# CNN 2005 One-Feature-at-a-Time Sensitivity

## Method

The saved CNN weights and training-only scaler are loaded; no training or weight updates occur.
For each model, the original 2005 predictions are reproduced and checked against the saved predictions.
Then one input feature channel at a time is moment-matched from the 2005 unique input-window rows to the 2000-2004 unique training-window rows in standardized space: subtract the 2005 mean, multiply by training SD / 2005 SD, then add the training mean.
All other channels, 30-day ordering, samples, model weights and labels remain unchanged.

This is a controlled sensitivity intervention, not a causal test. Moment matching can create feature combinations that did not occur naturally.

## Results

| Model | Feature | Baseline mean | Changed mean | Mean Δ | Mean |Δ| | Changed SD | Predicted Up | Threshold flips |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A_baseline_5 | __BASELINE__ | 0.5739 | 0.5739 | 0.0000 | 0.0000 | 0.0088 | 247/247 | 0 |
| A_baseline_5 | close_ret | 0.5739 | 0.5623 | -0.0116 | 0.0116 | 0.0125 | 247/247 | 0 |
| A_baseline_5 | open_gap | 0.5739 | 0.5688 | -0.0051 | 0.0056 | 0.0085 | 247/247 | 0 |
| A_baseline_5 | high_range | 0.5739 | 0.4950 | -0.0789 | 0.0789 | 0.0228 | 110/247 | 137 |
| A_baseline_5 | low_range | 0.5739 | 0.5482 | -0.0258 | 0.0258 | 0.0079 | 247/247 | 0 |
| A_baseline_5 | candle_body | 0.5739 | 0.5709 | -0.0030 | 0.0045 | 0.0089 | 247/247 | 0 |
| B_volatility_volume | __BASELINE__ | 0.6482 | 0.6482 | 0.0000 | 0.0000 | 0.0441 | 247/247 | 0 |
| B_volatility_volume | close_ret | 0.6482 | 0.6452 | -0.0031 | 0.0043 | 0.0460 | 247/247 | 0 |
| B_volatility_volume | open_gap | 0.6482 | 0.6456 | -0.0026 | 0.0064 | 0.0460 | 247/247 | 0 |
| B_volatility_volume | high_range | 0.6482 | 0.6393 | -0.0089 | 0.0089 | 0.0429 | 247/247 | 0 |
| B_volatility_volume | low_range | 0.6482 | 0.6424 | -0.0059 | 0.0084 | 0.0399 | 247/247 | 0 |
| B_volatility_volume | candle_body | 0.6482 | 0.6430 | -0.0053 | 0.0061 | 0.0405 | 247/247 | 0 |
| B_volatility_volume | vol30 | 0.6482 | 0.4460 | -0.2022 | 0.2022 | 0.1115 | 94/247 | 153 |
| B_volatility_volume | log_vol | 0.6482 | 0.6531 | 0.0049 | 0.0203 | 0.0518 | 247/247 | 0 |
| B_volatility_volume | vol_rel5 | 0.6482 | 0.6417 | -0.0065 | 0.0066 | 0.0411 | 247/247 | 0 |
| B_volatility_volume | vol5_rel10 | 0.6482 | 0.6434 | -0.0049 | 0.0109 | 0.0518 | 247/247 | 0 |
| C_OHLC_moving_averages | __BASELINE__ | 0.5232 | 0.5232 | 0.0000 | 0.0000 | 0.0090 | 247/247 | 0 |
| C_OHLC_moving_averages | close_ret | 0.5232 | 0.5200 | -0.0032 | 0.0032 | 0.0102 | 247/247 | 0 |
| C_OHLC_moving_averages | open_gap | 0.5232 | 0.5191 | -0.0041 | 0.0043 | 0.0104 | 247/247 | 0 |
| C_OHLC_moving_averages | high_range | 0.5232 | 0.4982 | -0.0250 | 0.0250 | 0.0149 | 113/247 | 134 |
| C_OHLC_moving_averages | low_range | 0.5232 | 0.5067 | -0.0164 | 0.0164 | 0.0104 | 182/247 | 65 |
| C_OHLC_moving_averages | candle_body | 0.5232 | 0.5220 | -0.0011 | 0.0015 | 0.0084 | 247/247 | 0 |
| C_OHLC_moving_averages | o_rel5 | 0.5232 | 0.5222 | -0.0010 | 0.0033 | 0.0071 | 247/247 | 0 |
| C_OHLC_moving_averages | o5_rel10 | 0.5232 | 0.5235 | 0.0003 | 0.0032 | 0.0063 | 247/247 | 0 |
| C_OHLC_moving_averages | h_rel5 | 0.5232 | 0.5176 | -0.0056 | 0.0056 | 0.0112 | 244/247 | 3 |
| C_OHLC_moving_averages | h5_rel10 | 0.5232 | 0.5251 | 0.0019 | 0.0042 | 0.0127 | 244/247 | 3 |
| C_OHLC_moving_averages | l_rel5 | 0.5232 | 0.5214 | -0.0018 | 0.0041 | 0.0132 | 239/247 | 8 |
| C_OHLC_moving_averages | l5_rel10 | 0.5232 | 0.5264 | 0.0032 | 0.0047 | 0.0061 | 247/247 | 0 |
| C_OHLC_moving_averages | c_rel5 | 0.5232 | 0.5226 | -0.0006 | 0.0030 | 0.0121 | 247/247 | 0 |
| C_OHLC_moving_averages | c5_rel10 | 0.5232 | 0.5194 | -0.0037 | 0.0054 | 0.0140 | 230/247 | 17 |
| D_all_features | __BASELINE__ | 0.6133 | 0.6133 | 0.0000 | 0.0000 | 0.0384 | 247/247 | 0 |
| D_all_features | close_ret | 0.6133 | 0.6091 | -0.0041 | 0.0041 | 0.0395 | 247/247 | 0 |
| D_all_features | open_gap | 0.6133 | 0.6099 | -0.0033 | 0.0036 | 0.0400 | 246/247 | 1 |
| D_all_features | high_range | 0.6133 | 0.5942 | -0.0191 | 0.0191 | 0.0403 | 243/247 | 4 |
| D_all_features | low_range | 0.6133 | 0.5763 | -0.0370 | 0.0370 | 0.0382 | 239/247 | 8 |
| D_all_features | candle_body | 0.6133 | 0.6111 | -0.0021 | 0.0027 | 0.0365 | 247/247 | 0 |
| D_all_features | vol30 | 0.6133 | 0.4107 | -0.2026 | 0.2026 | 0.1667 | 101/247 | 146 |
| D_all_features | log_vol | 0.6133 | 0.6071 | -0.0062 | 0.0072 | 0.0367 | 247/247 | 0 |
| D_all_features | vol_rel5 | 0.6133 | 0.6118 | -0.0014 | 0.0029 | 0.0360 | 247/247 | 0 |
| D_all_features | vol5_rel10 | 0.6133 | 0.6128 | -0.0005 | 0.0046 | 0.0430 | 247/247 | 0 |
| D_all_features | o_rel5 | 0.6133 | 0.6126 | -0.0007 | 0.0013 | 0.0396 | 247/247 | 0 |
| D_all_features | o5_rel10 | 0.6133 | 0.6172 | 0.0040 | 0.0056 | 0.0430 | 247/247 | 0 |
| D_all_features | h_rel5 | 0.6133 | 0.6136 | 0.0004 | 0.0044 | 0.0334 | 247/247 | 0 |
| D_all_features | h5_rel10 | 0.6133 | 0.6105 | -0.0028 | 0.0076 | 0.0472 | 243/247 | 4 |
| D_all_features | l_rel5 | 0.6133 | 0.6135 | 0.0002 | 0.0017 | 0.0401 | 245/247 | 2 |
| D_all_features | l5_rel10 | 0.6133 | 0.6173 | 0.0041 | 0.0112 | 0.0500 | 243/247 | 4 |
| D_all_features | c_rel5 | 0.6133 | 0.6131 | -0.0001 | 0.0045 | 0.0434 | 244/247 | 3 |
| D_all_features | c5_rel10 | 0.6133 | 0.6213 | 0.0080 | 0.0101 | 0.0465 | 246/247 | 1 |

## Interpretation

- A large mean absolute probability change indicates sensitivity to that feature's distribution shift.
- A change in probability spread or threshold-crossing count indicates that the feature affects output saturation/class balance.
- Small changes do not prove a feature is irrelevant; effects may be nonlinear or interactive.
- Single-channel interventions can break natural correlations, so findings should guide the next experiment rather than establish causation.
