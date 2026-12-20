# CNN training-history length × epoch-budget experiment

## Design
- Same seed (42), 30-session input window, architecture, feature definitions, optimizer, batch size and 2005 held-out test period.
- Factor 1: training history starts in 2000 (5 years) or 1995 (10 years); both end 2004-12-31.
- Factor 2: fixed final-refit training budgets of 60 or 120 epochs.
- For each model/history pair, a chronological final 15% validation tail is used to inspect learning curves and validation performance; the final test model is then refit on all training dates for exactly the stated epoch budget.
- No early stopping in the final refit: this deliberately tests 60 vs 120 epochs. Validation curves are retained to expose overfitting rather than silently selecting a preferred checkpoint.
- All four existing feature variants A–D are tested. 2005 is never used for fitting, scaling, or epoch selection.

## 2005 held-out comparison

| Model | History | Epochs | Train N | Val AUC | Test AUC | Test balanced acc. | Test Brier | Pred. Up | Mean p(Up) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A_baseline_5 | five_years | 60 | 1262 | 0.547 | 0.452 | 0.500 | 0.291 | 247 | 0.687 |
| A_baseline_5 | five_years | 120 | 1262 | 0.561 | 0.488 | 0.500 | 0.320 | 247 | 0.748 |
| A_baseline_5 | ten_years | 60 | 2611 | 0.535 | 0.464 | 0.504 | 0.271 | 246 | 0.618 |
| A_baseline_5 | ten_years | 120 | 2611 | 0.527 | 0.435 | 0.503 | 0.273 | 234 | 0.605 |
| B_volatility_volume | five_years | 60 | 1252 | 0.556 | 0.474 | 0.500 | 0.289 | 247 | 0.671 |
| B_volatility_volume | five_years | 120 | 1252 | 0.547 | 0.487 | 0.496 | 0.345 | 242 | 0.777 |
| B_volatility_volume | ten_years | 60 | 2581 | 0.512 | 0.489 | 0.487 | 0.303 | 234 | 0.699 |
| B_volatility_volume | ten_years | 120 | 2581 | 0.529 | 0.480 | 0.490 | 0.340 | 217 | 0.722 |
| C_OHLC_moving_averages | five_years | 60 | 1262 | 0.526 | 0.422 | 0.500 | 0.260 | 247 | 0.581 |
| C_OHLC_moving_averages | five_years | 120 | 1262 | 0.556 | 0.457 | 0.500 | 0.302 | 247 | 0.709 |
| C_OHLC_moving_averages | ten_years | 60 | 2611 | 0.513 | 0.455 | 0.496 | 0.274 | 238 | 0.619 |
| C_OHLC_moving_averages | ten_years | 120 | 2611 | 0.524 | 0.466 | 0.492 | 0.292 | 241 | 0.673 |
| D_all_features | five_years | 60 | 1252 | 0.571 | 0.494 | 0.500 | 0.267 | 247 | 0.620 |
| D_all_features | five_years | 120 | 1252 | 0.586 | 0.488 | 0.504 | 0.293 | 244 | 0.685 |
| D_all_features | ten_years | 60 | 2581 | 0.499 | 0.470 | 0.500 | 0.285 | 247 | 0.667 |
| D_all_features | ten_years | 120 | 2581 | 0.506 | 0.513 | 0.495 | 0.306 | 230 | 0.707 |

## Reading the experiment
- A consistent improvement from 5y to 10y at both epoch budgets supports the 'not enough historical variety' hypothesis.
- A consistent improvement from 60 to 120 epochs at both history lengths supports the 'not trained long enough' hypothesis.
- If validation loss improves while 2005 worsens, the extra epochs are overfitting or fitting relationships that do not transfer.
- If neither factor improves held-out discrimination, the cause may be feature/label/model limitations or non-stationary relationships; this experiment alone cannot identify which.
- Compare ROC-AUC and balanced accuracy, not accuracy alone. Also inspect prediction balance and probability distributions.
- This is one seed and one test year: diagnostic evidence, not a final generalization claim.
