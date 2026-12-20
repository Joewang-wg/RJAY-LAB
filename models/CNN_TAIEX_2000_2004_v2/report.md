# TAIEX Daily CNN Training Report

Training predictions are in-sample; test predictions are held out.

## Configuration

- Seed: 42
- Window: 30
- Training target dates: 2000-01-04 to 2004-12-31
- Test target dates: 2005-01-03 to 2005-12-30
- Selected epochs: 26
- TensorFlow: 2.16.2

## Training metrics

{
  "samples": 1262,
  "positive_rate": 0.48019017432646594,
  "accuracy": 0.5729001584786054,
  "balanced_accuracy": 0.5755302664412782,
  "precision": 0.5471167369901547,
  "recall": 0.641914191419142,
  "roc_auc": 0.6159341543910489,
  "brier_score": 0.24397556483745575,
  "threshold": 0.5,
  "confusion_matrix_actual_rows_predicted_columns": [
    [
      334,
      322
    ],
    [
      217,
      389
    ]
  ],
  "predicted_up_count": 711,
  "predicted_down_count": 551
}

## Held-out test metrics

{
  "samples": 247,
  "positive_rate": 0.4939271255060729,
  "accuracy": 0.4939271255060729,
  "balanced_accuracy": 0.5,
  "precision": 0.4939271255060729,
  "recall": 1.0,
  "roc_auc": 0.45357377049180325,
  "brier_score": 0.2571655809879303,
  "threshold": 0.5,
  "confusion_matrix_actual_rows_predicted_columns": [
    [
      0,
      125
    ],
    [
      0,
      122
    ]
  ],
  "predicted_up_count": 247,
  "predicted_down_count": 0
}

## Saved artifacts
- model.keras: model weights and architecture
- scaler.json: feature standardization parameters
- config.json: run configuration
- predictions_train.csv: per-session training predictions
- predictions_test.csv: per-session held-out predictions
- epoch_history.csv: validation/training history
- report.md: metrics report

Validation tail selects epoch count. Final model is refit on the full training interval.
