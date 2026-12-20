# CNN v2 Probability Distribution Analysis

## Scope

This report analyzes the saved v2 model outputs:
- Training predictions: 2000-01-04 to 2004-12-31 (1,262 samples; in-sample predictions from the final refit model).
- Held-out test predictions: 2005-01-03 to 2005-12-30 (247 samples).
- Later predictions: 2006-01-02 to 2026-12-18 (5,151 labeled samples plus the latest unlabeled row).

The model predicts whether the next session's close is higher than the current session's close. The default classification threshold is 0.50.

## 1. Probability distributions

| Set | Samples | Mean probability | Median | Min–max | Probability SD | Below 0.50 | Predicted up |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train 2000–2004 | 1,262 | 0.5023 | 0.5066 | 0.3942–0.5718 | 0.0366 | 551 | 711 |
| Test 2005 | 247 | 0.5739 | 0.5744 | 0.5502–0.5917 | 0.0088 | 0 | 247 |
| Later 2006–2026 | 5,151 | 0.5569 | 0.5666 | 0.3657–0.6341 | 0.0439 | 561 | 4,590 |

The 2005 output is not merely slightly bullish: all 247 probabilities are above 0.50 and are tightly concentrated between 0.550 and 0.592. Its probability standard deviation is only about one quarter of the training set's.

## 2. Test-set calibration

- Actual up rate in training: 48.02%.
- Actual up rate in 2005 test: 49.39%.
- Mean predicted up probability in 2005: 57.39%.

Thus, the test-set mean probability overstates the realized up frequency by about 8.0 percentage points. Since the actual up rate barely changed from training to test, a simple change in class balance does not explain the all-up output.

## 3. Input volatility regime shift

The five input features are close return, opening gap, high range, low range, and candle body. Comparing raw daily features:

| Feature | 2000–2004 SD | 2005 SD | 2005 / train SD |
|---|---:|---:|---:|
| Close return | 1.777% | 0.812% | 45.7% |
| Open gap | 1.105% | 0.473% | 42.8% |
| High range | 0.940% | 0.417% | 44.3% |
| Low range | 0.930% | 0.449% | 48.3% |
| Candle body | 1.534% | 0.692% | 45.1% |

All five 2005 feature standard deviations are less than half their 2000–2004 levels. In standardized coordinates, 2005 daily inputs therefore occupy a much narrower region than the training inputs. This is a substantial volatility-regime shift.

## 4. Relationship between 30-session volatility and model output

For each prediction date, 30-session close-return volatility was calculated and samples were split into three equal-sized volatility groups within each period.

| Period / volatility group | Mean 30-session vol | Mean predicted up probability | Realized next-session up rate |
|---|---:|---:|---:|
| Train: low vol | 1.118% | 52.54% | 52.14% |
| Train: middle vol | 1.641% | 48.58% | 42.52% |
| Train: high vol | 2.242% | 49.58% | 49.41% |
| 2005: low vol | 0.662% | 58.09% | 42.68% |
| 2005: middle vol | 0.756% | 57.41% | 48.78% |
| 2005: high vol | 0.922% | 56.68% | 56.63% |

Correlation between predicted probability and 30-session volatility:
- Train 2000–2004: -0.362
- Test 2005: -0.810

In the training sample, lower volatility tended to receive higher bullish probabilities, and the low-volatility group did have a higher up rate. In 2005, the model continued to assign higher probabilities to lower-volatility periods, but the realized relationship reversed: the low-volatility group had a 42.68% up rate, while the high-volatility group had a 56.63% up rate.

Notably, even the 2005 high-volatility group's mean 30-session volatility (0.922%) was below the training low-volatility group's mean (1.118%). This indicates that 2005 mostly occupied a volatility regime quieter than the training model's low-volatility region.

## 5. Interpretation

The evidence supports the following working explanation:

1. The model learned a bullish association with lower-volatility patterns in 2000–2004.
2. The 2005 feature distribution was much quieter than the training distribution.
3. The model extrapolated that learned association into 2005 and produced uniformly bullish probabilities.
4. In 2005, the relationship between volatility and next-session direction did not hold; the probability signal was therefore misleading.

This is a strong indication of distribution shift and poor out-of-period calibration. It is not yet proof that volatility alone caused the output collapse; correlated price-shape features may also contribute.

## 6. Next controlled experiments

1. Run a feature ablation: remove or neutralize the range/volatility-related inputs and compare train/test probability distributions.
2. Add explicit rolling-volatility features and test whether the model can distinguish low-volatility regimes without treating them as automatically bullish.
3. Use walk-forward evaluation across multiple consecutive test years, rather than relying on one 2005 test year.
4. Keep all model choices fixed before each held-out period; do not tune against the test labels.

No trading profitability claim is made. These are classification diagnostics only.
