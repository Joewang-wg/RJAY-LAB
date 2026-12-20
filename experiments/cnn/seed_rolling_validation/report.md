# CNN multi-seed and rolling-origin volatility ablation

## Design

- Seeds: [42, 123, 456, 789, 2026]
- Held-out test years: [2005, 2010, 2015, 2020, 2025]
- Fixed rolling training window: 5 calendar years immediately before each test year.
- Models: 5 seeds × 5 years × 4 feature variants × 2 volatility conditions = 200 fits.
- Each with/without pair shares the same seed, year, architecture, window, optimizer, batch size and epoch-selection procedure.
- Volatility inputs removed only in no-volatility condition: vol30, high_range, low_range.
- Each model selects epochs on the chronological final 15% of its training interval, then is freshly initialized with the same seed and refit on the full training interval.
- Scalers are fit only on rows belonging to that training interval. Test-year labels are not used for fitting or epoch selection.
- This is fixed-window rolling-origin evaluation, not random train/test splitting.

## How to read

- AUC: ranking/discrimination; higher is better.
- Brier: probability error; lower is better.
- Positive delta AUC (without minus with) means no-volatility performed better.
- Negative delta Brier means no-volatility produced better probability scores.
- Seed variability is summarized by SD across seeds; year variability is visible across test years.
- Five test years are deliberately separated snapshots, not every single year. A consistent effect across them is stronger evidence than one 2005 result, but does not prove causality for all future markets.

## Paired effect summary

| Test year | Variant | Mean ΔAUC (no-vol − with-vol) | SD across seeds | Mean ΔBrier | No-vol AUC better fraction |
|---:|---|---:|---:|---:|---:|
| 2005 | A_baseline_5 | +0.0310 | 0.0252 | -0.0199 | 1.00 |
| 2005 | B_volatility_volume | -0.0352 | 0.0409 | -0.0179 | 0.20 |
| 2005 | C_OHLC_moving_averages | +0.0393 | 0.0266 | -0.0111 | 1.00 |
| 2005 | D_all_features | -0.0001 | 0.0341 | -0.0282 | 0.40 |
| 2010 | A_baseline_5 | +0.0026 | 0.0267 | -0.0004 | 0.40 |
| 2010 | B_volatility_volume | +0.0179 | 0.0529 | -0.0012 | 0.40 |
| 2010 | C_OHLC_moving_averages | -0.0130 | 0.0300 | +0.0002 | 0.20 |
| 2010 | D_all_features | -0.0085 | 0.0501 | +0.0002 | 0.40 |
| 2015 | A_baseline_5 | -0.0215 | 0.0229 | +0.0011 | 0.20 |
| 2015 | B_volatility_volume | +0.0135 | 0.0409 | +0.0019 | 0.80 |
| 2015 | C_OHLC_moving_averages | -0.0088 | 0.0253 | +0.0004 | 0.40 |
| 2015 | D_all_features | +0.0181 | 0.0237 | +0.0021 | 0.60 |
| 2020 | A_baseline_5 | -0.0048 | 0.0051 | +0.0005 | 0.20 |
| 2020 | B_volatility_volume | -0.0097 | 0.0311 | -0.0020 | 0.20 |
| 2020 | C_OHLC_moving_averages | +0.0081 | 0.0281 | -0.0004 | 0.60 |
| 2020 | D_all_features | -0.0076 | 0.0220 | -0.0106 | 0.40 |
| 2025 | A_baseline_5 | -0.0035 | 0.0285 | -0.0000 | 0.60 |
| 2025 | B_volatility_volume | +0.0099 | 0.0304 | -0.0005 | 0.80 |
| 2025 | C_OHLC_moving_averages | -0.0113 | 0.0605 | +0.0003 | 0.20 |
| 2025 | D_all_features | +0.0102 | 0.0233 | -0.0002 | 0.60 |

## Caveats

- A positive AUC difference is not by itself proof that volatility features are intrinsically harmful.
- Seeds quantify sensitivity to stochastic training; test years quantify sensitivity to market period.
- Read per-seed paired results as well as averages. Averages can hide mixed outcomes.
- The five-year training window is held fixed to make the training-history length comparable across test years.
