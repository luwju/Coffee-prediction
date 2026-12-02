# Step #3 — World price in the structural model, and a readable baseline

## 0. Data alignment

- 27,664 lots (the primary model's matrix: 22,132 TRAIN_CV + 5,532 holdout), dates joined from `cleaned_coffee.csv` by `original_row_index`.
- `world_price_lag9` = world Arabica (Pink Sheet, US$/kg) of the month 9 months before the declaration month. Lags reaching before 2022-07 are read from the Pink Sheet's full history, not from `data/world_prices.csv` (which starts at 2022-07), so **0 lots have a missing lag**.
- Range 4.05–9.05 US$/kg, median 6.03 (units checked: US$/kg, all positive).
- Caveat: the 9-month lag was chosen in Step #2 by fit on all months, holdout included. That is a mild selection effect in favour of the extended model.

## 1. Sensitivity: adding the world price to CatBoost and XGBoost

Same GroupKFold-by-destination protocol, folds, encoders, hyper-parameters and monotone grade constraint as the primary run; the only change is one extra feature. Primary numbers are read from `modeling_results.csv`, which is not rewritten.

| model | split | variant | MAE USD/kg | RMSE | MAPE | R² (price) | R² (log) |
|---|---|---|---|---|---|---|---|
| CatBoost | CV_folds0-3 | primary (structural) | 2.265 | 19.219 | 18.00% | 0.2415 | 0.6994 |
| CatBoost | CV_folds0-3 | extended (+world_price_lag9) | 1.912 | 18.997 | 12.35% | 0.2590 | 0.7837 |
| CatBoost | HOLDOUT_FOLD5 | primary (structural) | 2.041 | 15.357 | 21.15% | 0.2675 | 0.6739 |
| CatBoost | HOLDOUT_FOLD5 | extended (+world_price_lag9) | 1.612 | 15.130 | 12.65% | 0.2889 | 0.8140 |
| XGBoost | CV_folds0-3 | primary (structural) | 2.265 | 18.459 | 20.79% | 0.3003 | 0.6851 |
| XGBoost | CV_folds0-3 | extended (+world_price_lag9) | 1.871 | 18.659 | 12.71% | 0.2850 | 0.7902 |
| XGBoost | HOLDOUT_FOLD5 | primary (structural) | 1.868 | 14.336 | 21.30% | 0.3616 | 0.6894 |
| XGBoost | HOLDOUT_FOLD5 | extended (+world_price_lag9) | 1.525 | 14.152 | 13.71% | 0.3779 | 0.7963 |

Holdout differences (extended − primary) and paired tests on the absolute residuals of the same 5,532 lots:

| model | ΔMAE USD/kg | ΔMAE % | ΔMAPE (pp) | paired t p | Wilcoxon p | extended better on |
|---|---|---|---|---|---|---|
| CatBoost | -0.429 | -21.0% | -8.50 | 1.01e-153 | 0.00e+00 | 72% of lots |
| XGBoost | -0.343 | -18.4% | -7.60 | 1.83e-71 | 1.01e-258 | 69% of lots |

Mean |SHAP| in the extended CatBoost (holdout): `world_price_lag9` ranks **1 of 19** (0.1313); `month` falls to 0.0137 (0.0439 in the primary model). Top 6: `world_price_lag9` 0.131, `grade_cat` 0.091, `grade_valid_numeric` 0.059, `qty_log` 0.055, `origin_single` 0.049, `origin_grade` 0.033.

## 2. Readable baseline: what each characteristic is worth

OLS on the 22,132 training lots: log(price) ~ grade + origin + process + log(lot size) + destination (destinations under 30 training lots pooled as OTHER). HC1 robust standard errors. A premium of +X% means an otherwise identical lot sells for X% more than the reference.

- R² = **0.633**, adjusted R² = **0.632** (70 parameters).
- On the untouched holdout it scores MAE 2.440 USD/kg, MAPE 25.80%, R² (log) 0.519 — compare CatBoost 2.041 / 21.15% and Ridge 2.228 / 25.04%.

**Grade** (reference: Grade 2)

| grade | premium | 95% CI | lots |
|---|---|---|---|
| G1 | +27.6% | [+26.0%, +29.2%] | 5,180 |
| G2 | reference | — | 4,987 |
| G3 | -4.9% | [-6.5%, -3.3%] | 968 |
| G4 | -22.3% | [-23.4%, -21.1%] | 4,603 |
| G5 | -26.4% | [-27.7%, -25.1%] | 4,307 |
| G6 | -31.4% | [-32.8%, -29.9%] | 1,033 |
| missing | -7.7% | [-10.6%, -4.6%] | 1,054 |

**Origin** (reference: sidamo); origins with ≥ 100 training lots:

| origin | premium | 95% CI | lots |
|---|---|---|---|
| bench_maji | +93.9% | [+77.1%, +112.3%] | 340 |
| harar | +5.4% | [+1.7%, +9.3%] | 441 |
| sheka | +2.1% | [-2.2%, +6.5%] | 103 |
| BLEND | -2.9% | [-5.0%, -0.8%] | 1,601 |
| guji | -3.0% | [-4.4%, -1.5%] | 2,710 |
| kochere | -3.4% | [-7.6%, +1.0%] | 101 |
| nekemte | -3.9% | [-6.1%, -1.7%] | 662 |
| gesha | -5.0% | [-7.7%, -2.1%] | 137 |
| yirgacheffe | -5.2% | [-6.5%, -3.8%] | 2,732 |
| NONE | -8.2% | [-9.7%, -6.7%] | 2,436 |
| limu | -12.2% | [-13.5%, -10.9%] | 1,391 |
| kaffa | -13.3% | [-16.5%, -10.0%] | 177 |
| lekempti | -15.4% | [-16.8%, -14.0%] | 2,260 |
| djimmah | -18.6% | [-20.0%, -17.2%] | 1,869 |

**Process** (reference: UNWASHED_NATURAL)

| process | premium | 95% CI | lots |
|---|---|---|---|
| ANAEROBIC | +77.3% | [+55.2%, +102.5%] | 56 |
| HONEY | +50.8% | [+23.4%, +84.3%] | 48 |
| MIXED | -5.3% | [-7.3%, -3.2%] | 838 |
| UNKNOWN | +12.2% | [+8.7%, +15.7%] | 1,639 |
| WASHED | -1.7% | [-3.0%, -0.4%] | 5,941 |

**Lot size:** a 10% larger lot is priced -0.96% (elasticity -0.101, 95% CI [-0.109, -0.094]).

**How much each characteristic explains** (loss of R² when the group is removed):

| group | ΔR² when removed |
|---|---|
| grade | 0.0925 |
| lot size | 0.0674 |
| origin | 0.0434 |
| destination | 0.0093 |
| process | 0.0080 |

## 3. Verdict

- **Adding the world price improves CatBoost by 21.0% MAE** (-0.429 USD/kg, MAPE -8.50 pp, Wilcoxon p = 0.0e+00); XGBoost -18.4% MAE (-0.343 USD/kg, Wilcoxon p = 1.0e-258).
- **Grade 1 earns +27.6% over Grade 2** (95% CI [+26.0%, +29.2%]), controlling for origin, process, lot size and destination.
- The readable baseline confirms the SHAP ordering grade > origin > destination. Lot size: between origin and destination in SHAP, and above origin in the regression (ΔR² 0.067 vs 0.043): the two methods agree on grade first and destination last, not on lot size vs origin.
- Hypothesis checks: grade premiums ordered G1 > G2 > G3 > G4 > G5: PASS; 95% CIs exclude zero for G1, G4, G5: PASS; SHAP: PASS; regression ΔR² orders grade > origin > destination: PASS.
- **Recommendation:** present both: keep the primary structural model as the main result (it needs no market data at prediction time) and report the world-price model as a sensitivity that shows how much of the remaining error is market timing.

## Files

- `outputs/tables/sensitivity_world_price.csv`
- `outputs/tables/baseline_grade_regression.csv`
- `outputs/figures/sensitivity_world_price.png`
- `outputs/figures/baseline_grade_premiums.png`
- `outputs/reports/step3_fx_models_report.md`

## § 5 — Lag-selection sensitivity

Step #2 chose a 9-month lag by fit on **all lots and months**, which includes the structural holdout (fold 4). The structural holdout is a set of destinations whose lots span every month, so the delay search is repeated without them:

| search | lots | months | best lag | β at best lag (cluster SE) | R² range across lags |
|---|---|---|---|---|---|
| A: TRAIN_CV lots, all months | 22,132 | 37 | **9** | 0.496 (0.028) | 0.6539–0.6848 |
| B: all lots, Blocks 1+2 months | 14,777 | 21 | **9** | 0.372 (0.056) | 0.7310–0.7358 |
| C: TRAIN_CV lots, Blocks 1+2 months | 11,603 | 21 | **9** | 0.421 (0.048) | 0.7286–0.7347 |

Search A is the decisive one (no holdout lot is used). Search B is the literal 'Blocks 1+2' request; it still contains holdout lots from those months and drops all 2025–26 training lots, so it is reported for comparison only.

**The 9-month lag is confirmed on training data only; the holdout caveat is eliminated.**

Is the extended model's gain robust to the lag? Holdout MAE, primary vs extended:

| model | world-price lag | source | extended MAE | primary MAE | ΔMAE | ΔMAE % |
|---|---|---|---|---|---|---|
| CatBoost | 0 | holdout refit (this addendum) | 1.659 | 2.041 | -0.382 | -18.7% |
| CatBoost | 6 | holdout refit (this addendum) | 1.606 | 2.041 | -0.435 | -21.3% |
| CatBoost | 9 | Step #3 run (CV + holdout) | 1.612 | 2.041 | -0.429 | -21.0% |
| CatBoost | 12 | holdout refit (this addendum) | 1.687 | 2.041 | -0.354 | -17.3% |
| XGBoost | 0 | holdout refit (this addendum) | 1.479 | 1.868 | -0.390 | -20.9% |
| XGBoost | 6 | holdout refit (this addendum) | 1.459 | 1.868 | -0.409 | -21.9% |
| XGBoost | 9 | Step #3 run (CV + holdout) | 1.525 | 1.868 | -0.343 | -18.4% |
| XGBoost | 12 | holdout refit (this addendum) | 1.510 | 1.868 | -0.358 | -19.2% |

Lags tested on the holdout: 0, 6, 9, 12 months (the selected lag plus a fixed spread of 0, 6, 12). The ΔMAE keeps the same sign across all of them — CatBoost -21.3% to -17.3%, XGBoost -21.9% to -18.4% — so the extended model's conclusion is **robust** to the lag choice; the size of the gain depends on it.

The primary model (structural features only) is unaffected by this caveat. The extended model's lag was originally selected using all months, holdout included; the training-only search (A) selects the same lag, so its holdout performance does not rest on a holdout-informed choice.

Note: R² differs little across lags in every search, so the delay itself is weakly identified; the robust quantity is the world-price elasticity β, which is positive and clearly non-zero at every lag.
