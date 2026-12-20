# TAIEX CNN Four-Variant Feature Ablation

Same chronological train/test split, seed, architecture, optimizer, window and training procedure.
A: original five features. B: remove high/low range. C: add trailing 30-session close-return volatility.
D: divide each of the five original daily price features by trailing 30-session volatility.
Volatility uses information through the prediction date only; no future observations are used.
The 2005 period is held out from fitting, scaling and epoch selection.

## Test comparison

| Variant | Accuracy | Balanced accuracy | ROC-AUC | Brier | Predicted up | Mean p(up) | SD p(up) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_baseline_5 | 0.4939 | 0.5000 | 0.4536 | 0.2572 | 247 | 0.5739 | 0.0088 |
| B_no_high_low_range | 0.5101 | 0.5041 | 0.4803 | 0.2500 | 1 | 0.4952 | 0.0021 |
| C_plus_vol30 | 0.4939 | 0.5000 | 0.4913 | 0.2662 | 247 | 0.6138 | 0.0335 |
| D_vol_normalized | 0.4777 | 0.4787 | 0.4700 | 0.2524 | 143 | 0.4958 | 0.0255 |

## Interpretation caution

A single seed and a single test year are diagnostic, not conclusive. Repeat with multiple seeds and additional rolling-origin test periods before claiming a stable result.
D is a volatility-normalized feature ablation, not a claim that volatility has been perfectly removed.
