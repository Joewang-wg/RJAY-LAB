# CNN Direction Skill by Chronological Volatility Segments (2000-2004)

## Method

2000-2004 is divided into uninterrupted calendar-quarter segments. For each model variant, each quarter's mean trailing 30-session standard deviation of daily close-to-close returns (vol30) is compared with the full 2000-2004 daily vol30 median. A quarter above the median is high volatility; otherwise it is low volatility.
The quarter is the unit of analysis: dates are never pulled out of order or combined across separate episodes in the main results. Quarter boundaries are calendar boundaries, not selected after inspecting model performance.
Original saved CNN predictions and next-session close-to-close Up/Down labels are unchanged. No training, retraining, weight updates, or label changes occur.
Train predictions are in-sample and optimistic. Validation predictions are the chronological early-stopping validation tail and are the more informative diagnostic; only quarters containing validation samples appear for that split.

## Segment definitions

| Model | Quarter | Start | End | Days | Regime | Mean vol30 | Full-period median |
|---|---|---|---|---:|---|---:|---:|
| A_baseline_5 | 2000Q1 | 2000-01-04 | 2000-03-31 | 62 | low_volatility | 0.015202 | 0.016858 |
| A_baseline_5 | 2000Q2 | 2000-04-01 | 2000-06-30 | 69 | high_volatility | 0.020990 | 0.016858 |
| A_baseline_5 | 2000Q3 | 2000-07-03 | 2000-09-30 | 70 | low_volatility | 0.016381 | 0.016858 |
| A_baseline_5 | 2000Q4 | 2000-10-02 | 2000-12-30 | 70 | high_volatility | 0.028018 | 0.016858 |
| A_baseline_5 | 2001Q1 | 2001-01-02 | 2001-03-30 | 57 | high_volatility | 0.020900 | 0.016858 |
| A_baseline_5 | 2001Q2 | 2001-04-02 | 2001-06-29 | 62 | low_volatility | 0.015515 | 0.016858 |
| A_baseline_5 | 2001Q3 | 2001-07-02 | 2001-09-28 | 61 | high_volatility | 0.017198 | 0.016858 |
| A_baseline_5 | 2001Q4 | 2001-10-02 | 2001-12-31 | 64 | high_volatility | 0.021414 | 0.016858 |
| A_baseline_5 | 2002Q1 | 2002-01-02 | 2002-03-29 | 55 | high_volatility | 0.019678 | 0.016858 |
| A_baseline_5 | 2002Q2 | 2002-04-01 | 2002-06-28 | 63 | low_volatility | 0.015899 | 0.016858 |
| A_baseline_5 | 2002Q3 | 2002-07-01 | 2002-09-30 | 65 | high_volatility | 0.019014 | 0.016858 |
| A_baseline_5 | 2002Q4 | 2002-10-01 | 2002-12-31 | 65 | high_volatility | 0.018513 | 0.016858 |
| A_baseline_5 | 2003Q1 | 2003-01-02 | 2003-03-31 | 56 | low_volatility | 0.016011 | 0.016858 |
| A_baseline_5 | 2003Q2 | 2003-04-01 | 2003-06-30 | 63 | low_volatility | 0.015516 | 0.016858 |
| A_baseline_5 | 2003Q3 | 2003-07-01 | 2003-09-30 | 65 | low_volatility | 0.012443 | 0.016858 |
| A_baseline_5 | 2003Q4 | 2003-10-01 | 2003-12-31 | 65 | low_volatility | 0.009569 | 0.016858 |
| A_baseline_5 | 2004Q1 | 2004-01-02 | 2004-03-31 | 58 | low_volatility | 0.010759 | 0.016858 |
| A_baseline_5 | 2004Q2 | 2004-04-01 | 2004-06-30 | 64 | high_volatility | 0.021884 | 0.016858 |
| A_baseline_5 | 2004Q3 | 2004-07-01 | 2004-09-30 | 63 | low_volatility | 0.012933 | 0.016858 |
| A_baseline_5 | 2004Q4 | 2004-10-01 | 2004-12-31 | 65 | low_volatility | 0.010227 | 0.016858 |
| B_volatility_volume | 2000Q1 | 2000-01-04 | 2000-03-31 | 62 | low_volatility | 0.015202 | 0.016823 |
| B_volatility_volume | 2000Q2 | 2000-04-01 | 2000-06-30 | 69 | high_volatility | 0.020990 | 0.016823 |
| B_volatility_volume | 2000Q3 | 2000-07-03 | 2000-09-30 | 70 | low_volatility | 0.016381 | 0.016823 |
| B_volatility_volume | 2000Q4 | 2000-10-02 | 2000-12-30 | 60 | high_volatility | 0.027682 | 0.016823 |
| B_volatility_volume | 2001Q1 | 2001-01-02 | 2001-03-30 | 57 | high_volatility | 0.020900 | 0.016823 |
| B_volatility_volume | 2001Q2 | 2001-04-02 | 2001-06-29 | 62 | low_volatility | 0.015515 | 0.016823 |
| B_volatility_volume | 2001Q3 | 2001-07-02 | 2001-09-28 | 61 | high_volatility | 0.017198 | 0.016823 |
| B_volatility_volume | 2001Q4 | 2001-10-02 | 2001-12-31 | 64 | high_volatility | 0.021414 | 0.016823 |
| B_volatility_volume | 2002Q1 | 2002-01-02 | 2002-03-29 | 55 | high_volatility | 0.019678 | 0.016823 |
| B_volatility_volume | 2002Q2 | 2002-04-01 | 2002-06-28 | 63 | low_volatility | 0.015899 | 0.016823 |
| B_volatility_volume | 2002Q3 | 2002-07-01 | 2002-09-30 | 65 | high_volatility | 0.019014 | 0.016823 |
| B_volatility_volume | 2002Q4 | 2002-10-01 | 2002-12-31 | 65 | high_volatility | 0.018513 | 0.016823 |
| B_volatility_volume | 2003Q1 | 2003-01-02 | 2003-03-31 | 56 | low_volatility | 0.016011 | 0.016823 |
| B_volatility_volume | 2003Q2 | 2003-04-01 | 2003-06-30 | 63 | low_volatility | 0.015516 | 0.016823 |
| B_volatility_volume | 2003Q3 | 2003-07-01 | 2003-09-30 | 65 | low_volatility | 0.012443 | 0.016823 |
| B_volatility_volume | 2003Q4 | 2003-10-01 | 2003-12-31 | 65 | low_volatility | 0.009569 | 0.016823 |
| B_volatility_volume | 2004Q1 | 2004-01-02 | 2004-03-31 | 58 | low_volatility | 0.010759 | 0.016823 |
| B_volatility_volume | 2004Q2 | 2004-04-01 | 2004-06-30 | 64 | high_volatility | 0.021884 | 0.016823 |
| B_volatility_volume | 2004Q3 | 2004-07-01 | 2004-09-30 | 63 | low_volatility | 0.012933 | 0.016823 |
| B_volatility_volume | 2004Q4 | 2004-10-01 | 2004-12-31 | 65 | low_volatility | 0.010227 | 0.016823 |
| C_OHLC_moving_averages | 2000Q1 | 2000-01-04 | 2000-03-31 | 62 | low_volatility | 0.015202 | 0.016858 |
| C_OHLC_moving_averages | 2000Q2 | 2000-04-01 | 2000-06-30 | 69 | high_volatility | 0.020990 | 0.016858 |
| C_OHLC_moving_averages | 2000Q3 | 2000-07-03 | 2000-09-30 | 70 | low_volatility | 0.016381 | 0.016858 |
| C_OHLC_moving_averages | 2000Q4 | 2000-10-02 | 2000-12-30 | 70 | high_volatility | 0.028018 | 0.016858 |
| C_OHLC_moving_averages | 2001Q1 | 2001-01-02 | 2001-03-30 | 57 | high_volatility | 0.020900 | 0.016858 |
| C_OHLC_moving_averages | 2001Q2 | 2001-04-02 | 2001-06-29 | 62 | low_volatility | 0.015515 | 0.016858 |
| C_OHLC_moving_averages | 2001Q3 | 2001-07-02 | 2001-09-28 | 61 | high_volatility | 0.017198 | 0.016858 |
| C_OHLC_moving_averages | 2001Q4 | 2001-10-02 | 2001-12-31 | 64 | high_volatility | 0.021414 | 0.016858 |
| C_OHLC_moving_averages | 2002Q1 | 2002-01-02 | 2002-03-29 | 55 | high_volatility | 0.019678 | 0.016858 |
| C_OHLC_moving_averages | 2002Q2 | 2002-04-01 | 2002-06-28 | 63 | low_volatility | 0.015899 | 0.016858 |
| C_OHLC_moving_averages | 2002Q3 | 2002-07-01 | 2002-09-30 | 65 | high_volatility | 0.019014 | 0.016858 |
| C_OHLC_moving_averages | 2002Q4 | 2002-10-01 | 2002-12-31 | 65 | high_volatility | 0.018513 | 0.016858 |
| C_OHLC_moving_averages | 2003Q1 | 2003-01-02 | 2003-03-31 | 56 | low_volatility | 0.016011 | 0.016858 |
| C_OHLC_moving_averages | 2003Q2 | 2003-04-01 | 2003-06-30 | 63 | low_volatility | 0.015516 | 0.016858 |
| C_OHLC_moving_averages | 2003Q3 | 2003-07-01 | 2003-09-30 | 65 | low_volatility | 0.012443 | 0.016858 |
| C_OHLC_moving_averages | 2003Q4 | 2003-10-01 | 2003-12-31 | 65 | low_volatility | 0.009569 | 0.016858 |
| C_OHLC_moving_averages | 2004Q1 | 2004-01-02 | 2004-03-31 | 58 | low_volatility | 0.010759 | 0.016858 |
| C_OHLC_moving_averages | 2004Q2 | 2004-04-01 | 2004-06-30 | 64 | high_volatility | 0.021884 | 0.016858 |
| C_OHLC_moving_averages | 2004Q3 | 2004-07-01 | 2004-09-30 | 63 | low_volatility | 0.012933 | 0.016858 |
| C_OHLC_moving_averages | 2004Q4 | 2004-10-01 | 2004-12-31 | 65 | low_volatility | 0.010227 | 0.016858 |
| D_all_features | 2000Q1 | 2000-01-04 | 2000-03-31 | 62 | low_volatility | 0.015202 | 0.016823 |
| D_all_features | 2000Q2 | 2000-04-01 | 2000-06-30 | 69 | high_volatility | 0.020990 | 0.016823 |
| D_all_features | 2000Q3 | 2000-07-03 | 2000-09-30 | 70 | low_volatility | 0.016381 | 0.016823 |
| D_all_features | 2000Q4 | 2000-10-02 | 2000-12-30 | 60 | high_volatility | 0.027682 | 0.016823 |
| D_all_features | 2001Q1 | 2001-01-02 | 2001-03-30 | 57 | high_volatility | 0.020900 | 0.016823 |
| D_all_features | 2001Q2 | 2001-04-02 | 2001-06-29 | 62 | low_volatility | 0.015515 | 0.016823 |
| D_all_features | 2001Q3 | 2001-07-02 | 2001-09-28 | 61 | high_volatility | 0.017198 | 0.016823 |
| D_all_features | 2001Q4 | 2001-10-02 | 2001-12-31 | 64 | high_volatility | 0.021414 | 0.016823 |
| D_all_features | 2002Q1 | 2002-01-02 | 2002-03-29 | 55 | high_volatility | 0.019678 | 0.016823 |
| D_all_features | 2002Q2 | 2002-04-01 | 2002-06-28 | 63 | low_volatility | 0.015899 | 0.016823 |
| D_all_features | 2002Q3 | 2002-07-01 | 2002-09-30 | 65 | high_volatility | 0.019014 | 0.016823 |
| D_all_features | 2002Q4 | 2002-10-01 | 2002-12-31 | 65 | high_volatility | 0.018513 | 0.016823 |
| D_all_features | 2003Q1 | 2003-01-02 | 2003-03-31 | 56 | low_volatility | 0.016011 | 0.016823 |
| D_all_features | 2003Q2 | 2003-04-01 | 2003-06-30 | 63 | low_volatility | 0.015516 | 0.016823 |
| D_all_features | 2003Q3 | 2003-07-01 | 2003-09-30 | 65 | low_volatility | 0.012443 | 0.016823 |
| D_all_features | 2003Q4 | 2003-10-01 | 2003-12-31 | 65 | low_volatility | 0.009569 | 0.016823 |
| D_all_features | 2004Q1 | 2004-01-02 | 2004-03-31 | 58 | low_volatility | 0.010759 | 0.016823 |
| D_all_features | 2004Q2 | 2004-04-01 | 2004-06-30 | 64 | high_volatility | 0.021884 | 0.016823 |
| D_all_features | 2004Q3 | 2004-07-01 | 2004-09-30 | 63 | low_volatility | 0.012933 | 0.016823 |
| D_all_features | 2004Q4 | 2004-10-01 | 2004-12-31 | 65 | low_volatility | 0.010227 | 0.016823 |

## CNN results by uninterrupted segment

| Model | Split | Quarter | Regime | N | Actual Up | Accuracy | Balanced acc. | ROC-AUC | Brier | Pred Up | Mean p(Up) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A_baseline_5 | train_in_sample | 2000Q1 | low_volatility | 62 | 0.5645 | 0.5645 | 0.5042 | 0.5831 | 0.2465 | 60 | 0.5213 |
| A_baseline_5 | train_in_sample | 2000Q2 | high_volatility | 69 | 0.4348 | 0.5652 | 0.5577 | 0.5692 | 0.2470 | 30 | 0.4944 |
| A_baseline_5 | train_in_sample | 2000Q3 | low_volatility | 70 | 0.3857 | 0.5571 | 0.4604 | 0.5022 | 0.2439 | 6 | 0.4692 |
| A_baseline_5 | train_in_sample | 2000Q4 | high_volatility | 70 | 0.4000 | 0.6571 | 0.6190 | 0.6607 | 0.2386 | 20 | 0.4788 |
| A_baseline_5 | train_in_sample | 2001Q1 | high_volatility | 57 | 0.5088 | 0.5088 | 0.5160 | 0.6010 | 0.2475 | 5 | 0.4852 |
| A_baseline_5 | train_in_sample | 2001Q2 | low_volatility | 62 | 0.3710 | 0.4677 | 0.4788 | 0.5184 | 0.2474 | 34 | 0.4926 |
| A_baseline_5 | train_in_sample | 2001Q3 | high_volatility | 61 | 0.3934 | 0.6721 | 0.6712 | 0.7579 | 0.2297 | 28 | 0.4838 |
| A_baseline_5 | train_in_sample | 2001Q4 | high_volatility | 64 | 0.6406 | 0.6562 | 0.5217 | 0.6448 | 0.2399 | 63 | 0.5285 |
| A_baseline_5 | train_in_sample | 2002Q1 | high_volatility | 55 | 0.4727 | 0.6364 | 0.6432 | 0.6897 | 0.2447 | 34 | 0.5063 |
| A_baseline_5 | train_in_sample | 2002Q2 | low_volatility | 63 | 0.4444 | 0.5397 | 0.5393 | 0.5684 | 0.2481 | 31 | 0.5031 |
| A_baseline_5 | train_in_sample | 2002Q3 | high_volatility | 65 | 0.4000 | 0.4769 | 0.4551 | 0.5464 | 0.2455 | 26 | 0.4895 |
| A_baseline_5 | train_in_sample | 2002Q4 | high_volatility | 65 | 0.4308 | 0.5846 | 0.5222 | 0.6168 | 0.2407 | 3 | 0.4580 |
| A_baseline_5 | train_in_sample | 2003Q1 | low_volatility | 56 | 0.4286 | 0.5714 | 0.5000 | 0.6341 | 0.2441 | 0 | 0.4705 |
| A_baseline_5 | train_in_sample | 2003Q2 | low_volatility | 63 | 0.5714 | 0.6032 | 0.5787 | 0.6286 | 0.2419 | 43 | 0.5134 |
| A_baseline_5 | train_in_sample | 2003Q3 | low_volatility | 65 | 0.5231 | 0.5231 | 0.5057 | 0.4905 | 0.2495 | 57 | 0.5110 |
| A_baseline_5 | train_in_sample | 2003Q4 | low_volatility | 65 | 0.5538 | 0.5538 | 0.5000 | 0.5718 | 0.2466 | 65 | 0.5478 |
| A_baseline_5 | train_in_sample | 2004Q1 | low_volatility | 58 | 0.5862 | 0.5862 | 0.5000 | 0.5417 | 0.2432 | 58 | 0.5528 |
| A_baseline_5 | train_in_sample | 2004Q2 | high_volatility | 64 | 0.5312 | 0.5469 | 0.5304 | 0.5667 | 0.2488 | 49 | 0.5068 |
| A_baseline_5 | train_in_sample | 2004Q3 | low_volatility | 63 | 0.4127 | 0.6190 | 0.6299 | 0.6299 | 0.2401 | 34 | 0.4909 |
| A_baseline_5 | train_in_sample | 2004Q4 | low_volatility | 65 | 0.5692 | 0.5692 | 0.5000 | 0.4720 | 0.2460 | 65 | 0.5467 |
| A_baseline_5 | validation_early_stop | 2004Q2 | high_volatility | 61 | 0.5246 | 0.5082 | 0.5183 | 0.5216 | 0.2514 | 18 | 0.4844 |
| A_baseline_5 | validation_early_stop | 2004Q3 | low_volatility | 63 | 0.4127 | 0.5397 | 0.5223 | 0.5967 | 0.2425 | 25 | 0.4872 |
| A_baseline_5 | validation_early_stop | 2004Q4 | low_volatility | 65 | 0.5692 | 0.5077 | 0.4590 | 0.4122 | 0.2506 | 55 | 0.5198 |
| B_volatility_volume | train_in_sample | 2000Q1 | low_volatility | 62 | 0.5645 | 0.5645 | 0.5000 | 0.5471 | 0.2432 | 62 | 0.5586 |
| B_volatility_volume | train_in_sample | 2000Q2 | high_volatility | 69 | 0.4348 | 0.5652 | 0.5846 | 0.6462 | 0.2343 | 44 | 0.4870 |
| B_volatility_volume | train_in_sample | 2000Q3 | low_volatility | 70 | 0.3857 | 0.5429 | 0.5245 | 0.6012 | 0.2393 | 29 | 0.4848 |
| B_volatility_volume | train_in_sample | 2000Q4 | high_volatility | 60 | 0.4167 | 0.5833 | 0.6314 | 0.6743 | 0.2428 | 46 | 0.5406 |
| B_volatility_volume | train_in_sample | 2001Q1 | high_volatility | 57 | 0.5088 | 0.5263 | 0.5203 | 0.5739 | 0.2473 | 48 | 0.5312 |
| B_volatility_volume | train_in_sample | 2001Q2 | low_volatility | 62 | 0.3710 | 0.6129 | 0.4961 | 0.5875 | 0.2339 | 3 | 0.4413 |
| B_volatility_volume | train_in_sample | 2001Q3 | high_volatility | 61 | 0.3934 | 0.6066 | 0.6391 | 0.7680 | 0.2241 | 38 | 0.5139 |
| B_volatility_volume | train_in_sample | 2001Q4 | high_volatility | 64 | 0.6406 | 0.6562 | 0.5504 | 0.5801 | 0.2320 | 57 | 0.5685 |
| B_volatility_volume | train_in_sample | 2002Q1 | high_volatility | 55 | 0.4727 | 0.4727 | 0.5000 | 0.6366 | 0.2490 | 55 | 0.5431 |
| B_volatility_volume | train_in_sample | 2002Q2 | low_volatility | 63 | 0.4444 | 0.4444 | 0.4929 | 0.6224 | 0.2515 | 59 | 0.5359 |
| B_volatility_volume | train_in_sample | 2002Q3 | high_volatility | 65 | 0.4000 | 0.6000 | 0.5962 | 0.6282 | 0.2345 | 30 | 0.4597 |
| B_volatility_volume | train_in_sample | 2002Q4 | high_volatility | 65 | 0.4308 | 0.5846 | 0.5830 | 0.6139 | 0.2416 | 31 | 0.4855 |
| B_volatility_volume | train_in_sample | 2003Q1 | low_volatility | 56 | 0.4286 | 0.4643 | 0.4948 | 0.5495 | 0.2489 | 40 | 0.5039 |
| B_volatility_volume | train_in_sample | 2003Q2 | low_volatility | 63 | 0.5714 | 0.6667 | 0.6528 | 0.6481 | 0.2389 | 39 | 0.5120 |
| B_volatility_volume | train_in_sample | 2003Q3 | low_volatility | 65 | 0.5231 | 0.5231 | 0.5000 | 0.5370 | 0.2498 | 65 | 0.5403 |
| B_volatility_volume | train_in_sample | 2003Q4 | low_volatility | 65 | 0.5538 | 0.5538 | 0.5000 | 0.5584 | 0.2480 | 65 | 0.5974 |
| B_volatility_volume | train_in_sample | 2004Q1 | low_volatility | 58 | 0.5862 | 0.5862 | 0.5000 | 0.5331 | 0.2412 | 58 | 0.5607 |
| B_volatility_volume | train_in_sample | 2004Q2 | high_volatility | 64 | 0.5312 | 0.6094 | 0.5990 | 0.6500 | 0.2403 | 43 | 0.5271 |
| B_volatility_volume | train_in_sample | 2004Q3 | low_volatility | 63 | 0.4127 | 0.6032 | 0.6221 | 0.6320 | 0.2337 | 37 | 0.4877 |
| B_volatility_volume | train_in_sample | 2004Q4 | low_volatility | 65 | 0.5692 | 0.5692 | 0.5000 | 0.6593 | 0.2396 | 65 | 0.5846 |
| B_volatility_volume | validation_early_stop | 2004Q2 | high_volatility | 60 | 0.5167 | 0.5167 | 0.5311 | 0.6096 | 0.2498 | 4 | 0.4468 |
| B_volatility_volume | validation_early_stop | 2004Q3 | low_volatility | 63 | 0.4127 | 0.5556 | 0.5359 | 0.5956 | 0.2380 | 24 | 0.4571 |
| B_volatility_volume | validation_early_stop | 2004Q4 | low_volatility | 65 | 0.5692 | 0.5692 | 0.5000 | 0.5830 | 0.2440 | 65 | 0.5519 |
| C_OHLC_moving_averages | train_in_sample | 2000Q1 | low_volatility | 62 | 0.5645 | 0.5323 | 0.4841 | 0.4931 | 0.2482 | 54 | 0.5282 |
| C_OHLC_moving_averages | train_in_sample | 2000Q2 | high_volatility | 69 | 0.4348 | 0.5652 | 0.5000 | 0.5231 | 0.2468 | 0 | 0.4644 |
| C_OHLC_moving_averages | train_in_sample | 2000Q3 | low_volatility | 70 | 0.3857 | 0.5429 | 0.4556 | 0.5108 | 0.2435 | 9 | 0.4650 |
| C_OHLC_moving_averages | train_in_sample | 2000Q4 | high_volatility | 70 | 0.4000 | 0.6429 | 0.5714 | 0.5850 | 0.2352 | 9 | 0.4207 |
| C_OHLC_moving_averages | train_in_sample | 2001Q1 | high_volatility | 57 | 0.5088 | 0.5614 | 0.5653 | 0.5135 | 0.2503 | 16 | 0.4788 |
| C_OHLC_moving_averages | train_in_sample | 2001Q2 | low_volatility | 62 | 0.3710 | 0.6129 | 0.4872 | 0.5139 | 0.2433 | 1 | 0.4738 |
| C_OHLC_moving_averages | train_in_sample | 2001Q3 | high_volatility | 61 | 0.3934 | 0.6393 | 0.6588 | 0.7128 | 0.2415 | 34 | 0.4990 |
| C_OHLC_moving_averages | train_in_sample | 2001Q4 | high_volatility | 64 | 0.6406 | 0.5938 | 0.4920 | 0.4284 | 0.2455 | 55 | 0.5248 |
| C_OHLC_moving_averages | train_in_sample | 2002Q1 | high_volatility | 55 | 0.4727 | 0.4909 | 0.4715 | 0.5080 | 0.2490 | 8 | 0.4647 |
| C_OHLC_moving_averages | train_in_sample | 2002Q2 | low_volatility | 63 | 0.4444 | 0.5714 | 0.5321 | 0.5735 | 0.2449 | 9 | 0.4763 |
| C_OHLC_moving_averages | train_in_sample | 2002Q3 | high_volatility | 65 | 0.4000 | 0.5692 | 0.4744 | 0.4162 | 0.2481 | 2 | 0.4781 |
| C_OHLC_moving_averages | train_in_sample | 2002Q4 | high_volatility | 65 | 0.4308 | 0.6000 | 0.5748 | 0.6139 | 0.2453 | 20 | 0.4852 |
| C_OHLC_moving_averages | train_in_sample | 2003Q1 | low_volatility | 56 | 0.4286 | 0.5000 | 0.4844 | 0.4427 | 0.2505 | 22 | 0.4970 |
| C_OHLC_moving_averages | train_in_sample | 2003Q2 | low_volatility | 63 | 0.5714 | 0.5556 | 0.5648 | 0.5576 | 0.2482 | 28 | 0.5026 |
| C_OHLC_moving_averages | train_in_sample | 2003Q3 | low_volatility | 65 | 0.5231 | 0.4769 | 0.4587 | 0.4858 | 0.2500 | 58 | 0.5151 |
| C_OHLC_moving_averages | train_in_sample | 2003Q4 | low_volatility | 65 | 0.5538 | 0.5077 | 0.4617 | 0.4042 | 0.2503 | 60 | 0.5112 |
| C_OHLC_moving_averages | train_in_sample | 2004Q1 | low_volatility | 58 | 0.5862 | 0.5690 | 0.4853 | 0.5355 | 0.2464 | 57 | 0.5263 |
| C_OHLC_moving_averages | train_in_sample | 2004Q2 | high_volatility | 64 | 0.5312 | 0.5000 | 0.5078 | 0.5245 | 0.2521 | 24 | 0.4875 |
| C_OHLC_moving_averages | train_in_sample | 2004Q3 | low_volatility | 63 | 0.4127 | 0.5873 | 0.5800 | 0.6258 | 0.2412 | 28 | 0.4875 |
| C_OHLC_moving_averages | train_in_sample | 2004Q4 | low_volatility | 65 | 0.5692 | 0.5692 | 0.5000 | 0.5512 | 0.2480 | 65 | 0.5120 |
| C_OHLC_moving_averages | validation_early_stop | 2004Q2 | high_volatility | 61 | 0.5246 | 0.4590 | 0.4747 | 0.4935 | 0.2536 | 11 | 0.4755 |
| C_OHLC_moving_averages | validation_early_stop | 2004Q3 | low_volatility | 63 | 0.4127 | 0.5714 | 0.5322 | 0.6050 | 0.2422 | 17 | 0.4794 |
| C_OHLC_moving_averages | validation_early_stop | 2004Q4 | low_volatility | 65 | 0.5692 | 0.4308 | 0.4783 | 0.3890 | 0.2526 | 10 | 0.4914 |
| D_all_features | train_in_sample | 2000Q1 | low_volatility | 62 | 0.5645 | 0.6290 | 0.6079 | 0.6148 | 0.2424 | 42 | 0.5176 |
| D_all_features | train_in_sample | 2000Q2 | high_volatility | 69 | 0.4348 | 0.5942 | 0.5872 | 0.6385 | 0.2301 | 30 | 0.4277 |
| D_all_features | train_in_sample | 2000Q3 | low_volatility | 70 | 0.3857 | 0.6571 | 0.5693 | 0.5797 | 0.2298 | 7 | 0.3775 |
| D_all_features | train_in_sample | 2000Q4 | high_volatility | 60 | 0.4167 | 0.6167 | 0.5686 | 0.7257 | 0.2143 | 12 | 0.3949 |
| D_all_features | train_in_sample | 2001Q1 | high_volatility | 57 | 0.5088 | 0.5439 | 0.5456 | 0.5603 | 0.2475 | 23 | 0.4861 |
| D_all_features | train_in_sample | 2001Q2 | low_volatility | 62 | 0.3710 | 0.5968 | 0.5100 | 0.5585 | 0.2332 | 10 | 0.4185 |
| D_all_features | train_in_sample | 2001Q3 | high_volatility | 61 | 0.3934 | 0.5902 | 0.6256 | 0.7590 | 0.2159 | 39 | 0.5029 |
| D_all_features | train_in_sample | 2001Q4 | high_volatility | 64 | 0.6406 | 0.6406 | 0.5286 | 0.5557 | 0.2320 | 58 | 0.5695 |
| D_all_features | train_in_sample | 2002Q1 | high_volatility | 55 | 0.4727 | 0.6182 | 0.6101 | 0.6512 | 0.2431 | 19 | 0.5113 |
| D_all_features | train_in_sample | 2002Q2 | low_volatility | 63 | 0.4444 | 0.5238 | 0.5250 | 0.5888 | 0.2470 | 32 | 0.5030 |
| D_all_features | train_in_sample | 2002Q3 | high_volatility | 65 | 0.4000 | 0.5846 | 0.5833 | 0.6272 | 0.2350 | 31 | 0.4668 |
| D_all_features | train_in_sample | 2002Q4 | high_volatility | 65 | 0.4308 | 0.6308 | 0.6279 | 0.6380 | 0.2375 | 30 | 0.4922 |
| D_all_features | train_in_sample | 2003Q1 | low_volatility | 56 | 0.4286 | 0.5893 | 0.5885 | 0.6380 | 0.2443 | 27 | 0.5053 |
| D_all_features | train_in_sample | 2003Q2 | low_volatility | 63 | 0.5714 | 0.6984 | 0.6759 | 0.7212 | 0.2324 | 43 | 0.5019 |
| D_all_features | train_in_sample | 2003Q3 | low_volatility | 65 | 0.5231 | 0.4923 | 0.5104 | 0.5873 | 0.2495 | 7 | 0.4884 |
| D_all_features | train_in_sample | 2003Q4 | low_volatility | 65 | 0.5538 | 0.5538 | 0.5000 | 0.5565 | 0.2454 | 65 | 0.5579 |
| D_all_features | train_in_sample | 2004Q1 | low_volatility | 58 | 0.5862 | 0.5345 | 0.4865 | 0.5196 | 0.2443 | 45 | 0.5292 |
| D_all_features | train_in_sample | 2004Q2 | high_volatility | 64 | 0.5312 | 0.5781 | 0.5657 | 0.6049 | 0.2474 | 45 | 0.5109 |
| D_all_features | train_in_sample | 2004Q3 | low_volatility | 63 | 0.4127 | 0.5714 | 0.5722 | 0.6455 | 0.2280 | 31 | 0.4582 |
| D_all_features | train_in_sample | 2004Q4 | low_volatility | 65 | 0.5692 | 0.5692 | 0.5087 | 0.6380 | 0.2388 | 61 | 0.5711 |
| D_all_features | validation_early_stop | 2004Q2 | high_volatility | 60 | 0.5167 | 0.5833 | 0.5823 | 0.5551 | 0.2517 | 32 | 0.4822 |
| D_all_features | validation_early_stop | 2004Q3 | low_volatility | 63 | 0.4127 | 0.5714 | 0.5780 | 0.6071 | 0.2323 | 33 | 0.4621 |
| D_all_features | validation_early_stop | 2004Q4 | low_volatility | 65 | 0.5692 | 0.5692 | 0.5000 | 0.5367 | 0.2446 | 65 | 0.5587 |

## Interpretation cautions

- Compare adjacent quarters and the same model across time; a single quarter has fewer observations, so ROC-AUC and accuracy can be noisy.
- A quarter's high/low label is based on its mean vol30, not on each individual day's label. This preserves contiguous chronological periods.
- Train metrics are not out-of-sample evidence. Validation metrics cover only the chronological validation tail.
- These diagnostics show when the frozen CNN worked or failed; they do not prove volatility caused the change.
