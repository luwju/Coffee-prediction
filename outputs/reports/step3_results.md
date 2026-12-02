# Step 3 — Random Forest vs benchmarks (monthly aggregate branch)

## 1. Setup

| split | training rows | test rows | data |
|---|---|---|---|
| Primary | 21 (blocks 1 + 2: 2022-07..2023-09, 2024-07..2024-12) | 15 (block 3: 2025-07..2026-09) | all 28,529 records |
| Sensitivity A | 15 (block 1 only, 2024 removed) | 15 | all records |
| Sensitivity B | 21 | 15 | exact duplicates collapsed (27,181 records) |

Rows whose lag features are undefined (the first 3 months of every block) are dropped before fitting, so the RF trains on **15 rows** and is scored on **12 test months** (Sensitivity A: 12 training rows). Each prediction is one month ahead: lags come from observed earlier months of the same block.

RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42); price and volume fitted separately.
Features (as specified): time_index_within_block, lag_1_price, lag_2_price, lag_3_price, lag_1_volume, lag_2_volume, lag_3_volume, rolling_mean_3_price, rolling_mean_3_volume, price_change_vs_prev_month, is_partial_month, n_transactions, n_unique_destinations, n_unique_origins, month_of_year (one-hot), block_id (one-hot).

Benchmarks: Naive = last month in the block; Seasonal naive = same month one year earlier; Moving average 3 = mean of the previous 3 months in the block; Global mean = mean of the 21 training months.

## 2. Primary results

### Price (USD/kg)

Each model on every test month it can predict (the spec's effective n):

| model | coverage | MAE | RMSE | MAPE | R2 |
|---|---|---|---|---|---|
| RandomForest | 12/15 | 1.731 | 1.759 | 24.65% | -18.490 |
| Naive | 14/15 | 0.202 | 0.243 | 2.87% | +0.612 |
| Seasonal naive | 9/15 | 1.520 | 1.835 | 22.86% | -142.453 |
| Moving average 3 | 12/15 | 0.331 | 0.397 | 4.69% | +0.006 |
| Global mean | 15/15 | 1.712 | 1.753 | 24.49% | -20.673 |

Same 6 test months for every model (use this for comparisons):

| model | MAE | RMSE | MAPE | R2 |
|---|---|---|---|---|
| RandomForest | 1.503 | 1.523 | 22.56% | -93.170 |
| Naive | 0.119 | 0.165 | 1.80% | -0.110 |
| Seasonal naive | 1.155 | 1.584 | 17.55% | -100.810 |
| Moving average 3 | 0.245 | 0.285 | 3.68% | -2.296 |
| Global mean | 1.427 | 1.436 | 21.43% | -82.690 |

RF vs Naive on the 12 months both predict: MAE 1.731 vs 0.209 (-729.7% for RF); RF is closer in **0 of 12** months.

### Volume (kg)

Each model on every test month it can predict (the spec's effective n):

| model | coverage | MAE | RMSE | MAPE | R2 |
|---|---|---|---|---|---|
| RandomForest | 12/15 | 7.19 M | 9.19 M | 19.09% | +0.114 |
| Naive | 14/15 | 8.65 M | 11.35 M | 29.08% | -0.521 |
| Seasonal naive | 9/15 | 4.87 M | 6.79 M | 13.82% | +0.015 |
| Moving average 3 | 12/15 | 10.86 M | 12.41 M | 35.09% | -0.616 |
| Global mean | 15/15 | 10.06 M | 12.73 M | 26.86% | -1.040 |

Same 6 test months for every model (use this for comparisons):

| model | MAE | RMSE | MAPE | R2 |
|---|---|---|---|---|
| RandomForest | 7.38 M | 9.13 M | 19.21% | -0.427 |
| Naive | 7.65 M | 10.17 M | 20.86% | -0.769 |
| Seasonal naive | 5.39 M | 7.63 M | 14.08% | +0.004 |
| Moving average 3 | 9.03 M | 10.25 M | 25.68% | -0.798 |
| Global mean | 11.68 M | 13.96 M | 29.91% | -2.335 |

RF vs Naive on the 12 months both predict: MAE 7.19 M vs 8.75 M (+17.8% for RF); RF is closer in **8 of 12** months.

### Leakage check

`n_transactions`, `n_unique_destinations` and `n_unique_origins` are counted in the month being predicted, so they are not known at forecast time. Volume is roughly transactions × lot size, which makes the same-month count a near-copy of the target. The leakage-safe variant replaces them with last month's counts and drops `block_id` (the test block is a level the model never sees in training).

| variant | target | MAE | MAPE | R2 |
|---|---|---|---|---|
| spec features (same-month counts, block_id) | price | 1.731 | 24.65% | -18.490 |
| leakage-safe (lag-1 counts, no block_id) | price | 1.675 | 23.84% | -17.297 |
| spec features (same-month counts, block_id) | volume | 7.19 M | 19.09% | +0.114 |
| leakage-safe (lag-1 counts, no block_id) | volume | 9.00 M | 25.60% | -0.253 |

## 3. Sensitivity A — without the 2024 block

| split | target | n_train | MAE | MAPE | R2 | d_MAE_pct_vs_primary |
|---|---|---|---|---|---|---|
| primary | price | 15 | 1.731 | 24.65% | -18.490 | +0.0% |
| primary | volume | 15 | 7.19 M | 19.09% | +0.114 | +0.0% |
| A_no_2024 | price | 12 | 1.470 | 20.84% | -13.368 | -15.1% |
| A_no_2024 | volume | 12 | 7.81 M | 20.64% | +0.021 | +8.6% |

- price: removing 2024 lowers test MAE by 15.1% → the 2024 block hurts.
- volume: removing 2024 raises test MAE by 8.6% → the 2024 block helps.

Removing the block also removes 3 of the 15 usable training rows, so part of any change is simply less data.

## 4. Sensitivity B — exact duplicates collapsed

| split | target | n_train | MAE | MAPE | R2 | d_MAE_pct_vs_primary |
|---|---|---|---|---|---|---|
| primary | price | 15 | 1.731 | 24.65% | -18.490 | +0.0% |
| primary | volume | 15 | 7.19 M | 19.09% | +0.114 | +0.0% |
| B_dedup | price | 15 | 1.724 | 24.59% | -18.370 | -0.4% |
| B_dedup | volume | 15 | 6.16 M | 17.22% | +0.263 | -14.4% |

- price: dedup changes the test-month series by -0.11% on average and moves RF predictions by 0.76% → not significant (≤5%).
- volume: dedup changes the test-month series by -6.60% on average and moves RF predictions by 3.85% → not significant (≤5%).

Note: the dedup targets are themselves lower (fewer kg), so MAE is compared against a different truth; MAPE is the fairer comparison for volume.

## 5. Verdict

- **RF vs naive:** price -729.7% MAE (0/12 months), volume +17.8% (8/12 months). Positive = RF better.
- **Leakage-safe RF vs naive (same 12 months):** price -702.6%, volume -2.9%.
- **2024 block:** price hurts (-15.1% MAE without it), volume helps (+8.6%).
- **Duplicates:** volume series -6.60%, RF volume MAE -14.4%, RF price MAE -0.4%.
- **Why RF fails on price:** every training price lies in 4.27–6.08 USD/kg, and 15 of 15 test months lie above that range (6.46–7.73). A tree ensemble averages training targets and cannot predict outside them (its test predictions span 4.99–5.71), so a level shift between blocks is invisible to it. Naive carries last month's level forward and wins by construction.
- **Why RF looks good on volume:** with the specified same-month counts RF beats naive by +17.8%, but with last month's counts it scores -2.9%. The apparent gain comes from `n_transactions` of the month being predicted, which is not available at forecast time.

**Recommendation:** DO NOT CLAIM RF AS A CONTRIBUTION: the leakage-safe RF does not beat the naive benchmark; report the benchmarks and the data limitation instead.

With 12 test months, a difference of a few percent is within noise; the month-by-month win count is the more honest summary.
