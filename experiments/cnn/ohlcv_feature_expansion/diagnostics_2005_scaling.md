# 2005 Input Scaling Diagnostic

Generated: 2026-12-20
Source run: TAIEX CNN OHLCV Feature Expansion, seed 42
Train label dates: 2000-01-04 to 2004-12-31
Test label dates: 2005-01-03 to 2005-12-30
Scaler: each variant's saved training-only mean and standard deviation; no refitting on 2005.

## Main finding

The dominant covariate shift is the `vol30` feature in variants B and D.

Using the saved scaler values for `vol30` (mean 0.01677646, scale 0.00511807), and a 30-session rolling sample standard deviation (pandas rolling std convention):

- Training feature rows: 1,291
- 2005 test feature rows: 247
- Training standardized range: -1.7023 to 3.8480
- 2005 standardized mean: -1.7268
- 2005 standardized standard deviation: 0.2372
- 2005 standardized range: -2.1043 to -1.1491
- 60.32% of 2005 observations fall below the training-period minimum
- 8.50% of 2005 observations are below -2 standard deviations
- 0% are below -3 standard deviations

The result is identical for B and D because both use the same `vol30` construction and training scaler parameters.

## Other features

For A and C (no volume/volatility features), none of the 2005 observations for any feature fall outside that feature's training-period standardized min/max range.

For B and D, the other features also remain within their training-period standardized min/max ranges. The only material range breach is `vol30`. A small number of ordinary OHLC observations exceed |z|=2, but they remain inside the much wider historical training min/max range.

## Interpretation

This is evidence of a substantial volatility-regime shift between 2000-2004 and 2005. It is not, by itself, proof that `vol30` caused the all-up predictions: A and C also predicted every 2005 sample up despite not containing `vol30`.

Therefore:
1. Do not conclude that the all-up behavior is explained by scaling alone.
2. Investigate model probability calibration and validation predictions separately.
3. Run controlled ablations: B/D with `vol30` removed, and optionally a volatility-normalized feature variant. Keep the original models unchanged.
4. Use later chronological test periods and rolling-origin evaluation before making claims about a structural break.

## Method notes

Features were reconstructed from the repository's source CSV and feature-engineering definitions. Training scaler parameters were taken from the committed `scaler.json` files. The test comparison uses the 247 unique 2005 prediction-date feature rows; rolling-window context overlaps across samples and is not treated as 247 independent 30-day windows. The rolling volatility calculation uses sample standard deviation (ddof=1), matching pandas `rolling().std()`.

This diagnostic checks input distribution only. It does not alter model weights, scalers, predictions, or the original experiment outputs.
