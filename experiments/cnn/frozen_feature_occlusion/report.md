# TAIEX CNN Frozen-Model Feature Occlusion

## Question

Which input channels does each already-trained CNN rely on, and does that sensitivity change between the 2000-2004 training period and held-out 2005?

## Method

- All saved model weights, training-only scalers, dates, labels, and 30-session windows are held fixed.
- For one feature at a time, its entire 30-session standardized channel is replaced with zero (the training mean). Other channels are unchanged.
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
| A_baseline_5 | train_in_sample | close_ret | -0.0241 | +0.0045 | 0.0241 | 0.311 | 0.891 |
| A_baseline_5 | train_in_sample | open_gap | -0.0254 | +0.0014 | 0.0141 | 0.132 | 0.894 |
| A_baseline_5 | train_in_sample | high_range | -0.0517 | +0.0057 | 0.0348 | 0.367 | 0.364 |
| A_baseline_5 | train_in_sample | low_range | -0.0351 | +0.0024 | 0.0278 | 0.321 | 0.793 |
| A_baseline_5 | train_in_sample | candle_body | -0.0175 | +0.0014 | 0.0100 | 0.115 | 0.948 |
| A_baseline_5 | test_held_out_2005 | close_ret | +0.0110 | +0.0011 | 0.0072 | 0.000 | 0.973 |
| A_baseline_5 | test_held_out_2005 | open_gap | -0.0045 | +0.0007 | 0.0033 | 0.000 | 0.968 |
| A_baseline_5 | test_held_out_2005 | high_range | +0.0582 | -0.0062 | 0.0533 | 0.105 | 0.003 |
| A_baseline_5 | test_held_out_2005 | low_range | +0.0019 | -0.0048 | 0.0395 | 0.000 | 0.915 |
| A_baseline_5 | test_held_out_2005 | candle_body | +0.0185 | -0.0003 | 0.0033 | 0.000 | 0.892 |
| B_volatility_volume | train_in_sample | close_ret | -0.0167 | +0.0019 | 0.0111 | 0.042 | 0.977 |
| B_volatility_volume | train_in_sample | open_gap | -0.0239 | +0.0013 | 0.0229 | 0.125 | 0.893 |
| B_volatility_volume | train_in_sample | high_range | -0.0247 | +0.0056 | 0.0261 | 0.141 | 0.905 |
| B_volatility_volume | train_in_sample | low_range | -0.0207 | +0.0004 | 0.0379 | 0.245 | 0.850 |
| B_volatility_volume | train_in_sample | candle_body | -0.0139 | +0.0013 | 0.0127 | 0.061 | 0.969 |
| B_volatility_volume | train_in_sample | vol30 | -0.0693 | +0.0072 | 0.0541 | 0.312 | 0.426 |
| B_volatility_volume | train_in_sample | log_vol | -0.0134 | +0.0015 | 0.0158 | 0.082 | 0.941 |
| B_volatility_volume | train_in_sample | vol_rel5 | -0.0189 | +0.0050 | 0.0233 | 0.113 | 0.918 |
| B_volatility_volume | train_in_sample | vol5_rel10 | -0.0184 | +0.0017 | 0.0158 | 0.045 | 0.959 |
| B_volatility_volume | test_held_out_2005 | close_ret | -0.0073 | +0.0014 | 0.0058 | 0.000 | 0.996 |
| B_volatility_volume | test_held_out_2005 | open_gap | -0.0062 | +0.0002 | 0.0057 | 0.000 | 0.989 |
| B_volatility_volume | test_held_out_2005 | high_range | +0.0037 | +0.0019 | 0.0076 | 0.000 | 0.997 |
| B_volatility_volume | test_held_out_2005 | low_range | +0.0034 | -0.0017 | 0.0039 | 0.000 | 0.999 |
| B_volatility_volume | test_held_out_2005 | candle_body | +0.0037 | +0.0002 | 0.0023 | 0.000 | 0.999 |
| B_volatility_volume | test_held_out_2005 | vol30 | +0.0104 | -0.0150 | 0.2647 | 1.000 | 0.235 |
| B_volatility_volume | test_held_out_2005 | log_vol | -0.0050 | +0.0034 | 0.0085 | 0.000 | 0.993 |
| B_volatility_volume | test_held_out_2005 | vol_rel5 | +0.0045 | +0.0018 | 0.0057 | 0.000 | 0.999 |
| B_volatility_volume | test_held_out_2005 | vol5_rel10 | -0.0160 | +0.0016 | 0.0181 | 0.000 | 0.918 |
| C_OHLC_moving_averages | train_in_sample | close_ret | -0.0052 | +0.0007 | 0.0091 | 0.102 | 0.980 |
| C_OHLC_moving_averages | train_in_sample | open_gap | -0.0073 | +0.0005 | 0.0063 | 0.088 | 0.981 |
| C_OHLC_moving_averages | train_in_sample | high_range | -0.0098 | +0.0010 | 0.0135 | 0.160 | 0.915 |
| C_OHLC_moving_averages | train_in_sample | low_range | -0.0062 | +0.0005 | 0.0071 | 0.140 | 0.978 |
| C_OHLC_moving_averages | train_in_sample | candle_body | -0.0082 | +0.0004 | 0.0047 | 0.059 | 0.989 |
| C_OHLC_moving_averages | train_in_sample | o_rel5 | -0.0084 | +0.0007 | 0.0074 | 0.052 | 0.976 |
| C_OHLC_moving_averages | train_in_sample | o5_rel10 | -0.0099 | +0.0006 | 0.0106 | 0.132 | 0.949 |
| C_OHLC_moving_averages | train_in_sample | h_rel5 | -0.0014 | +0.0006 | 0.0073 | 0.061 | 0.995 |
| C_OHLC_moving_averages | train_in_sample | h5_rel10 | -0.0105 | +0.0008 | 0.0192 | 0.266 | 0.835 |
| C_OHLC_moving_averages | train_in_sample | l_rel5 | -0.0003 | +0.0006 | 0.0072 | 0.053 | 0.988 |
| C_OHLC_moving_averages | train_in_sample | l5_rel10 | -0.0290 | +0.0015 | 0.0186 | 0.185 | 0.816 |
| C_OHLC_moving_averages | train_in_sample | c_rel5 | -0.0008 | +0.0003 | 0.0063 | 0.080 | 0.984 |
| C_OHLC_moving_averages | train_in_sample | c5_rel10 | -0.0037 | +0.0003 | 0.0090 | 0.124 | 0.944 |
| C_OHLC_moving_averages | test_held_out_2005 | close_ret | +0.0066 | -0.0001 | 0.0018 | 0.000 | 0.989 |
| C_OHLC_moving_averages | test_held_out_2005 | open_gap | -0.0139 | +0.0003 | 0.0011 | 0.000 | 0.989 |
| C_OHLC_moving_averages | test_held_out_2005 | high_range | +0.0256 | -0.0007 | 0.0123 | 0.235 | 0.956 |
| C_OHLC_moving_averages | test_held_out_2005 | low_range | +0.0511 | -0.0009 | 0.0137 | 0.142 | 0.761 |
| C_OHLC_moving_averages | test_held_out_2005 | candle_body | -0.0036 | +0.0001 | 0.0008 | 0.000 | 0.995 |
| C_OHLC_moving_averages | test_held_out_2005 | o_rel5 | +0.0007 | +0.0002 | 0.0022 | 0.000 | 0.980 |
| C_OHLC_moving_averages | test_held_out_2005 | o5_rel10 | -0.0068 | +0.0003 | 0.0030 | 0.012 | 0.967 |
| C_OHLC_moving_averages | test_held_out_2005 | h_rel5 | +0.0220 | -0.0001 | 0.0022 | 0.000 | 0.988 |
| C_OHLC_moving_averages | test_held_out_2005 | h5_rel10 | +0.0007 | -0.0001 | 0.0068 | 0.000 | 0.811 |
| C_OHLC_moving_averages | test_held_out_2005 | l_rel5 | -0.0018 | -0.0001 | 0.0033 | 0.000 | 0.969 |
| C_OHLC_moving_averages | test_held_out_2005 | l5_rel10 | -0.0119 | +0.0003 | 0.0047 | 0.065 | 0.909 |
| C_OHLC_moving_averages | test_held_out_2005 | c_rel5 | +0.0022 | -0.0001 | 0.0034 | 0.000 | 0.976 |
| C_OHLC_moving_averages | test_held_out_2005 | c5_rel10 | +0.0065 | -0.0002 | 0.0027 | 0.000 | 0.958 |
| D_all_features | train_in_sample | close_ret | -0.0102 | +0.0016 | 0.0151 | 0.089 | 0.980 |
| D_all_features | train_in_sample | open_gap | -0.0110 | +0.0017 | 0.0165 | 0.090 | 0.964 |
| D_all_features | train_in_sample | high_range | -0.0181 | +0.0034 | 0.0161 | 0.069 | 0.960 |
| D_all_features | train_in_sample | low_range | -0.0170 | +0.0028 | 0.0186 | 0.109 | 0.960 |
| D_all_features | train_in_sample | candle_body | -0.0102 | +0.0010 | 0.0098 | 0.085 | 0.988 |
| D_all_features | train_in_sample | vol30 | -0.0462 | +0.0071 | 0.0450 | 0.263 | 0.610 |
| D_all_features | train_in_sample | log_vol | -0.0023 | +0.0014 | 0.0227 | 0.105 | 0.883 |
| D_all_features | train_in_sample | vol_rel5 | -0.0102 | +0.0014 | 0.0144 | 0.085 | 0.978 |
| D_all_features | train_in_sample | vol5_rel10 | -0.0145 | +0.0019 | 0.0146 | 0.100 | 0.971 |
| D_all_features | train_in_sample | o_rel5 | -0.0057 | +0.0006 | 0.0185 | 0.109 | 0.976 |
| D_all_features | train_in_sample | o5_rel10 | -0.0097 | +0.0008 | 0.0144 | 0.094 | 0.983 |
| D_all_features | train_in_sample | h_rel5 | -0.0148 | +0.0016 | 0.0127 | 0.092 | 0.984 |
| D_all_features | train_in_sample | h5_rel10 | -0.0097 | +0.0007 | 0.0231 | 0.139 | 0.965 |
| D_all_features | train_in_sample | l_rel5 | -0.0042 | +0.0014 | 0.0121 | 0.094 | 0.990 |
| D_all_features | train_in_sample | l5_rel10 | +0.0023 | +0.0003 | 0.0239 | 0.133 | 0.947 |
| D_all_features | train_in_sample | c_rel5 | +0.0035 | +0.0007 | 0.0157 | 0.141 | 0.974 |
| D_all_features | train_in_sample | c5_rel10 | -0.0009 | +0.0004 | 0.0201 | 0.133 | 0.973 |
| D_all_features | test_held_out_2005 | close_ret | -0.0009 | +0.0005 | 0.0025 | 0.000 | 1.000 |
| D_all_features | test_held_out_2005 | open_gap | -0.0040 | +0.0005 | 0.0029 | 0.000 | 0.998 |
| D_all_features | test_held_out_2005 | high_range | +0.0030 | -0.0040 | 0.0172 | 0.004 | 0.997 |
| D_all_features | test_held_out_2005 | low_range | +0.0102 | -0.0075 | 0.0367 | 0.032 | 0.985 |
| D_all_features | test_held_out_2005 | candle_body | +0.0010 | -0.0000 | 0.0018 | 0.000 | 1.000 |
| D_all_features | test_held_out_2005 | vol30 | +0.0207 | +0.0058 | 0.2609 | 1.000 | 0.701 |
| D_all_features | test_held_out_2005 | log_vol | -0.0026 | +0.0002 | 0.0012 | 0.000 | 1.000 |
| D_all_features | test_held_out_2005 | vol_rel5 | -0.0014 | +0.0003 | 0.0028 | 0.000 | 0.998 |
| D_all_features | test_held_out_2005 | vol5_rel10 | -0.0030 | +0.0001 | 0.0063 | 0.000 | 0.991 |
| D_all_features | test_held_out_2005 | o_rel5 | -0.0041 | +0.0002 | 0.0016 | 0.000 | 0.999 |
| D_all_features | test_held_out_2005 | o5_rel10 | -0.0098 | -0.0000 | 0.0043 | 0.000 | 0.996 |
| D_all_features | test_held_out_2005 | h_rel5 | -0.0012 | -0.0002 | 0.0040 | 0.004 | 0.999 |
| D_all_features | test_held_out_2005 | h5_rel10 | -0.0070 | +0.0008 | 0.0070 | 0.000 | 0.993 |
| D_all_features | test_held_out_2005 | l_rel5 | -0.0037 | +0.0000 | 0.0011 | 0.000 | 0.999 |
| D_all_features | test_held_out_2005 | l5_rel10 | -0.0094 | +0.0004 | 0.0088 | 0.000 | 0.989 |
| D_all_features | test_held_out_2005 | c_rel5 | -0.0044 | +0.0001 | 0.0034 | 0.000 | 0.998 |
| D_all_features | test_held_out_2005 | c5_rel10 | -0.0115 | -0.0003 | 0.0068 | 0.000 | 0.991 |

## Interpretation limits

A large negative delta_auc suggests the frozen model's ranking depends on that channel in this split; it does not prove the channel contains a stable market signal.
A train-versus-2005 difference indicates that the model's dependence on a channel is not transferring cleanly across these periods.
A single seed, one held-out year, and one-channel-at-a-time ablation are exploratory evidence only. Follow-up should test interactions and multiple rolling-origin years before drawing broad conclusions.
