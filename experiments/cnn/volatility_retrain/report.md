# TAIEX CNN: Retrain With vs Without Volatility Features

## Experimental design

- Eight models: A/B/C/D feature variants, each trained from scratch with and without the volatility group.
- Volatility group removed: vol30, high_range, low_range.
- All other feature definitions are unchanged. Volume and OHLC moving-average features remain where included.
- Same chronological training interval (2000-01-01 to 2004-12-31), held-out test interval (2005-01-01 to 2005-12-31), 30-session window, CNN architecture, Adam optimizer, batch size, maximum epochs, validation fraction, patience and Seed 42.
- Each model independently selects its epoch count using the chronological validation tail, then is freshly initialized with the same seed and refit on the full training interval.
- Standardization is fit on training rows only. Test labels are not used for fitting, scaling or epoch selection.

No-volatility models intentionally have fewer channels. This is the intervention being tested.

## Paired held-out 2005 results

| Variant | AUC with | AUC without | ΔAUC (without − with) | Brier with | Brier without | ΔBrier | Balanced acc. with | Balanced acc. without |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A_baseline_5 | 0.4536 | 0.4803 | +0.0268 | 0.2572 | 0.2500 | -0.0071 | 0.5000 | 0.5041 |
| B_volatility_volume | 0.4668 | 0.4104 | -0.0564 | 0.2781 | 0.2506 | -0.0275 | 0.5000 | 0.4823 |
| C_OHLC_moving_averages | 0.4715 | 0.4949 | +0.0233 | 0.2510 | 0.2502 | -0.0007 | 0.5000 | 0.5206 |
| D_all_features | 0.4960 | 0.4521 | -0.0439 | 0.2661 | 0.2507 | -0.0153 | 0.5000 | 0.4508 |

## Interpretation

- Positive ΔAUC means the model trained without volatility features ranked 2005 Up/Down outcomes better.
- Negative ΔBrier means the model trained without volatility features produced better probability scores.
- Accuracy alone is insufficient; read AUC, Brier, balanced accuracy, prediction balance and probability distribution together.
- This is a controlled comparison for one seed and one held-out year. It cannot establish generalization across market eras.
- Follow-up confirmation should use multiple seeds and rolling-origin test periods.
