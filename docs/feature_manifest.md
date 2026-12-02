# Feature Manifest — cross-sectional coffee unit-value model

Built by `build_features.py` from `cleaned_coffee.csv` (28,529 rows) after collapsing 865 true duplicate copies.

- modeling universe: **27,664 rows** x **28 columns** (30 registered features incl. keys/target; the two fold columns live in `fold_assignments.csv`)
- primary target: `log_price`; back-transform with `price_usd_kg`
- fold assignment: `fold_assignments.csv`, GroupKFold by `destination_raw`, 5 folds
- the spec's `row_index` is spelled `original_row_index` in both files, so they join 1:1 on it

## RESIDUAL ORIGIN GAP (read before using `origin_single` / `origin_grade`)

Origin recovery matched **384** of the 3,943 rows that had no origin. **3,559 rows (12.5%) still match no dictionary entry** and are labelled `NONE`. That is above the 1,500-row limit, so this is flagged rather than absorbed silently.

The residual is **structural, not a regex bug**: the variant list comes from `cleaning_report.txt` section 4 (lines 78-80) and is applied verbatim, no further spelling is invented. Its 378 / 91 / 128 figures count rows whose brand merely *contains* a variant, so they bound what recovery can add rather than predict it. After the five named literals the leftovers are further spellings (YIGACHEFFE, YIRGACHEFFFEE, LEKEMPT, SIDAMPO, JIMMAH) plus pure boilerplate brands that state no origin at all.

Consequence: `origin_single=NONE` and `origin_grade=*_NONE` are a holder for "origin not stated in the register", not a measured origin. Treat the measured eta^2 = 0.333 for origin as an **upper bound that will attenuate** once NONE absorbs a quarter of the rows, and re-derive it after the data owner extends the dictionary. Section 0 of `feature_engineering_report.txt` lists the residual families and 10 example brands.

`used` values: **yes** = model input, **control** = retained but not expected to help, **key/target** = never a predictor, **no - diagnostic** = example column only.

| name | type | definition | source column | justification | encoding | fold-safe? | used |
|---|---|---|---|---|---|---|---|
| `original_row_index` | key | 0-based position in the raw CSV (audit STEP 0 proves file order == original order) | `cleaned_coffee.csv row order` | traceability to a real customs record; joins to cleaning_log.csv and audit_log.csv | integer | yes - static | key |
| `brand_raw` | key | cleaned brand string (whitespace collapsed, cert tokens intact) | `brand` | not a model input; kept so any row can be traced back to its text | string | yes - static | key |
| `destination_raw` | key | standardised destination label, 103 levels | `destination` | GROUPING key for GroupKFold (STEP 5) and the input to both fold-safe destination encoders | string | yes - static | key |
| `price_usd_kg` | target (back-transform) | CIF/FOB USD per kg | `value_usd / net_wt_kg` | the business-reportable unit; used only to back-transform exp(prediction) | float | n/a | target |
| `log_price` | target (primary) | ln(price_usd_kg) | `log_price` | primary target; MAE/R2 in this space, robust to the 0.31-1,459.61 USD/kg tail | float, no transform | n/a | target |
| `log_price_clip` | target (variant) | log_price clipped at the 1st/99th percentile | `log_price_clip` | training-only robustness variant; NOT the primary target | float | n/a | target-variant |
| `grade_numeric` | ordinal (1..6, -1 = missing) | 1 best .. 5 lowest graded, 6 = UG/under-grade, -1 = no grade parsed | `grade` | eta^2=0.442 on log_price - the strongest single feature in the audit (STEP 4 rank 1) | raw integer; monotone_constraint=+1 for grade 1..5 in modeling (see manifest note) | yes - static | yes |
| `grade_missing` | binary QA flag | 1 when grade could not be parsed | `grade_missing` | eta^2=0.001 - statistically indistinguishable from zero; audit B11 demotes it to QA | 0/1 integer | yes - static | control |
| `origin_single` | categorical (string) | the one matched origin; BLEND when n_origins>=2; NONE when nothing matched | `brand -> 19-origin dictionary + measured misspellings (STEP 0)` | eta^2=0.333 on single-origin rows (audit STEP 4 rank 2), origin set eta^2=0.323 | string column, native categorical (no one-hot here) | yes - static | yes |
| `blend_indicator` | binary | 1 when n_origins >= 2 (a multi-origin lot) | `n_origins` | audit B8: blend eta^2=0.024; blends price at a +2.19 USD/kg median premium, weak on its own but a useful interaction partner | 0/1 integer | yes - static | yes |
| `origin_grade` | categorical (string) | origin_single + '_' + grade label; labels with <30 rows pooled into OTHER | `origin_single x grade` | the audit's #1 recommendation: origin x grade eta^2=0.587 vs grade 0.442 and origin 0.333 (B3) | string column, native categorical; OUT-OF-FOLD smoothed target encoding recommended in modeling | yes - static | yes (with shrinkage) |
| `blend_yirgacheffe_guji` | binary one-hot | 1 when the origin set is exactly 'yirgacheffe + guji' | `origin_* flags` | audit STEP 3 top blend combinations; n=455 clears the 100-row floor | 0/1 integer | yes - static | yes |
| `blend_yirgacheffe_sidamo` | binary one-hot | 1 when the origin set is exactly 'yirgacheffe + sidamo' | `origin_* flags` | audit STEP 3 top blend combinations; n=253 clears the 100-row floor | 0/1 integer | yes - static | yes |
| `blend_sidamo_guji` | binary one-hot | 1 when the origin set is exactly 'sidamo + guji' | `origin_* flags` | audit STEP 3 top blend combinations; n=219 clears the 100-row floor | 0/1 integer | yes - static | yes |
| `blend_yirgacheffe_sidamo_guji` | binary one-hot | 1 when the origin set is exactly 'yirgacheffe + sidamo + guji' | `origin_* flags` | audit STEP 3 top blend combinations; n=174 clears the 100-row floor | 0/1 integer | yes - static | yes |
| `process_label` | categorical (string) | WASHED / UNWASHED_NATURAL / HONEY / ANAEROBIC / MIXED (conflict) / UNKNOWN (no flag) | `is_washed, is_unwashed, is_natural, is_honey, is_anaerobic, process_conflict` | eta^2=0.098 single-label partition (audit B6); MIXED rows price at 8.93 vs 6.72 for the rest | string column, native categorical | yes - static | yes |
| `qty_bucket` | categorical (string) | SMALL <5,000 kg / MEDIUM 5,000-19,199 / CONTAINER >=19,200 kg | `net_wt_kg` | eta^2=0.278 - higher than destination (0.144); lot size proxies buyer channel (B4) | string column, native categorical | yes - static | yes |
| `qty_log` | numeric (continuous) | log1p(net_wt_kg) | `net_wt_kg` | continuous control for the same signal as qty_bucket; keeps within-bucket variation | raw float; standardise inside the fold | yes - static | yes (control) |
| `qty_process` | categorical (string) | qty_bucket x process_label crossed label | `qty_bucket, process_label` | audit B4: qty eta^2=0.278 + process 0.098; the cross captures the speciality-lot washed premium | string column, native categorical | yes - static | yes |
| `cert_count` | numeric (control) | count of distinct 3-4 digit tokens in the brand (certificate numbers, but also year/gram tokens) | `cert_count` | eta^2=0.015 as a 3-level bucket - flat medians (6.85/6.70/6.73); audit B9: control only | raw integer; standardise inside the fold | yes - static | control |
| `is_organic` | binary (control) | 1 when the brand says ORGANIC | `is_organic` | eta^2=0.002 - audit B10 measured no usable premium; the organic x origin interaction is NOT engineered | 0/1 integer | yes - static | control |
| `is_roasted` | binary (control) | 1 for roasted/ground retail coffee, negation-aware (audit STEP 4 filtering) | `is_roasted` | eta^2=0.018; 371 retail rows - a different product class, so keep it as a control | 0/1 integer | yes - static | control |
| `is_peaberry` | binary (control) | 1 when the brand says PEABERRY | `is_peaberry` | verification in the audit: not priced on its own; retained so the model can absorb the 24 rows | 0/1 integer | yes - static | control |
| `is_gesha_flag` | binary (control) | 1 when GESHA/GEISHA appears among the origins (includes blends) | `is_gesha_flag` | variety flag, no eta^2 measured; it is NOT a duplicate of origin_single==gesha (312 flagged rows vs 161 single-origin gesha rows, so 151 are gesha inside a blend). Kept as a control because the audit measured no separate gesha effect | 0/1 integer | yes - static | control |
| `month` | categorical (string) | calendar month of ass_date, 1-12 | `ass_date` | eta^2=0.038; audit STEP 6 allows calendar LEVELS (942 dates, 61% calendar coverage) but not lags | string column, native categorical | yes - static | yes (weak) |
| `day_of_week` | categorical (string) | weekday of ass_date, 0=Mon | `ass_date` | CONTROL: the audit measured no weekday effect (no eta^2 for it in STEP 4). STEP 6's calendar argument covers LEVELS of the date, and weekday is the coarsest such level, so it is shipped so modeling can test and drop it without changing the schema | string column, native categorical | yes - static | control |
| `destination_target_enc` | numeric (fold-safe) | smoothed mean of log_price per destination, fitted on the training fold | `destination` | eta^2=0.144 but 103 levels - one-hot too wide, so target-encode instead (audit B5) | per-fold smoothed mean (k=10); the shipped column is dest_te_fold0_EXAMPLE | YES - fitted per fold, never on full data | yes |
| `destination_tier` | categorical (fold-safe) | 3 price tiers from training-fold destination medians | `destination` | eta^2=0.144 raw; the 3-tier collapse keeps most of it (audit B7 measured 0.086) | string column; the shipped column is destination_tier_fold0_EXAMPLE | YES - fitted per fold, never on full data | yes |
| `dest_te_fold0_EXAMPLE` | numeric (EXAMPLE ONLY) | fold-0 out-of-sample smoothed target encoding, shipped so modeling can verify fold-safety | `destination + log_price` | demonstrates the fold-safe encoder; the leakage guard itself | float, k=10 smoothing | honest for fold 0 only; recompute per fold | no - diagnostic |
| `destination_tier_fold0_EXAMPLE` | categorical (EXAMPLE ONLY) | fold-0 out-of-sample destination tier | `destination` | audit B7 tier fallback (eta^2 0.086 vs 0.144 raw) | string tier label | honest for fold 0 only; recompute per fold | no - diagnostic |

## Monotone constraint note

`grade_numeric` is shipped as the raw integer 1..6 with -1 for missing. For a monotone learner use
`monotone_constraints = +1` **only on the 1..5 axis**: the audit measured grade 5 (4.76 USD/kg) *below* grade 6 (4.79) on the full file, and the inversion survives dedup (grade 5 = 4.66, grade 6 = 4.89 on this universe), because grade 6 is UG/under-grade, a different
product class rather than a worse step. A single monotone 1->6 axis would therefore encode a
false ordering; split `is_ug = (grade_numeric == 6)` and constrain 1->5.

## Features DROPPED from the audit's candidate list

| candidate | why it is not built |
|---|---|
| is_organic x origin interaction | eta^2(is_organic) = 0.002; the audit's B10 measured a +1.13 USD/kg organic median that inverts inside guji (-0.60) and is driven by one ultra-expensive bench_maji lot. Kept as the single control flag is_organic instead. |
| grade_missing as a predictor | eta^2 = 0.001, median 6.44 vs 6.80 USD/kg between missing and graded rows. Keeping it in a model would fit template artefacts, not price. Retained as QA flag = control. |
| any time-series feature (lag, rolling mean, seasonality, trend) | audit STEP 6: 1,555 days but only 942 distinct transaction dates (61% of calendar days), 34 dates served by a single destination, per-date top-destination share median 22%. Not a fixed-frequency panel, so lags compare unrelated consignments. Calendar LEVELS only. |
| price per bag / per-shipment-count | no bag-count field that is independent of net_wt_kg; any such feature would duplicate qty_log. |
| destination one-hot over all 103 levels | eta^2=0.144 with 56 of 103 destinations under 30 rows; one-hot would create more column than signal. Replaced by the fold-safe smoothed target encoding + 3-tier fallback. |

## Features DEFERRED pending data-owner answers

| open question | blocks a feature? | consequence for this matrix |
|---|---|---|
| Are the price-identical duplicate rows separate certificates or repeat transactions? | no direct block | dedup policy applied as instructed (collapse copies, keep repeat transactions) |
| Is non-green-coffee (husk / pet flakes / one 0.40 USD/kg green-coffee row) excluded from the register? | YES | blocks an is_byproduct filter and any clean target definition |
| Do more origin spellings exist beyond the ones recovered in STEP 0? | YES | blocks treating origin as a headline feature while NONE is a residual bucket |
| Is there a source/template version that explains the 1,027 rows that failed both parsers? (1,027 in the full register, 997 in this deduped universe) | no direct block | the rows are carried as origin NONE + grade -1 and stay auditable |
| Is cert_count meant as a traceability proxy at all (it matches year and gram tokens)? | YES | blocks promoting cert_count from control to feature |
| Are the 985 washed+unwashed rows physically blended lots or data-entry artefacts? (985 in the full register, 981 in this deduped universe) | YES | MIXED is a workaround level; a real answer would let process be split cleanly |
| Was the per-row price basis CIF or FOB? | YES | blocks price-basis normalisation and adds unexplained variance to every cell |
| Can destination be enriched with an external market classification? | YES | blocks an external destination encoding that would avoid target encoding entirely |

## Encoding and fold-safety summary

| group | columns | treatment in this file | treatment in modeling |
|---|---|---|---|
| native categoricals | `origin_single`, `origin_grade`, `process_label`, `qty_bucket`, `qty_process`, `month`, `day_of_week` | stored as strings | consume natively, or one-hot / ordinal-encode per learner |
| numeric | `grade_numeric`, `qty_log`, `cert_count` | raw values | standardise with training-fold statistics |
| binaries | `grade_missing`, `blend_indicator`, `is_*`, `blend_*` | 0/1 integers | use as-is |
| fold-safe encodings | `dest_te_fold0_EXAMPLE`, `destination_tier_fold0_EXAMPLE` | fitted on folds 1-4 | REFIT inside each fold; the shipped columns exist only to verify fold-safety |

Nothing in this file is a lag, a rolling statistic, a synthetic row, or a full-data aggregate
of the target. The two example encoding columns are the only target-derived values here, and
they are marked diagnostic.
