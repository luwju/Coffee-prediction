# Missing-Data Handling — cross-sectional coffee unit-value model

Built by `prepare_model_ready.py` from `features_coffee.csv` (27,664 rows).
No model was fitted, no value was imputed, and every input file was opened read-only.

| item | value |
|---|---|
| output rows | 27,664 |
| output columns | 25 |
| NaN cells (all in `grade_valid_numeric`) | 1,711 |
| rows with no stated origin (`origin_single=NONE`) | 3,451 (12.47%) |
| rows with no parsed grade (`grade_cat=MISSING`) | 1,711 (6.18%) |
| imputation performed | **none** |
| spec issues raised | **GRADE_MONOTONE_SIGN** (see Section B.1): `+1` is written as agreed but is the wrong sign for price |

> **Read Section B.1 before using `grade_monotone_map.csv`.** The agreed `+1` direction is
> increasing in grade *number*, and grade 1 is the top grade, so price falls as the number
> rises (Spearman -0.816). Applied literally to `log_price` it inverts the
> strongest feature in the file. The file is shipped as agreed and carries the warning in a
> `note` column; modeling should use `-1`, or reverse-code as `7 - grade` and keep `+1`.

> **`split_assignments.csv` exists, but it is not a data-owner artifact:** its `derived_from_fold` column shows it was produced by an earlier run of this script.
> Rule applied: `role = HOLDOUT_FOLD5` where `fold_id == 4` (the 5th of five folds), else `TRAIN_CV`. This is the only mapping consistent
> with the name `HOLDOUT_FOLD5` and folds numbered 0–4. The role counts are 22,132 / 5,532.
> **Confirm this mapping before the modeling step** — it decides what counts as held out.

## Section A — Rule 1: `origin_single = "NONE"` is a valid category

- `origin_single == "NONE"`: **3,451 rows (12.47%)**
- Action taken: **none**. No imputation, no backfill, no drop, no fuzzy match.
- `NONE` is retained as a literal category value in `model_ready_coffee.csv`.

### Why the figure is 3,451 and not the expected ~3,559

The brief's 3,559 is the **full register** figure (28,529 rows) from `feature_engineering_report.txt` STEP 0. This matrix is the **deduped universe** (27,664 rows), so the NONE population shrinks by the NONE rows that were collapsed as
true duplicate copies:

| step | NONE rows |
|---|---|
| full register, expanded dictionary | 3,559 |
| minus NONE rows collapsed by dedup | −108 |
| **modeling universe (= this file)** | **3,451** |

This was verified rather than assumed: the origin labels were **re-derived from the raw
`brand` text** in `cleaned_coffee.csv` using the same 19 patterns plus the 8 measured
misspellings, and they reproduce `origin_single` on **100.00%** of rows (register NONE 3,559 → universe 3,451).

### NONE share per fold

| fold | rows | NONE rows | NONE share | flag |
|---|---|---|---|---|
| 0 | 5,533 | 567 | 10.25% | — |
| 1 | 5,533 | 656 | 11.86% | — |
| 2 | 5,533 | 717 | 12.96% | — |
| 3 | 5,533 | 496 | 8.96% | — |
| 4 | 5,532 | 1,015 | 18.35% | — |

`NONE_IMBALANCE` threshold is 20%; folds flagged: **0**. Spread is 8.96–18.35%.

### NONE share per role

| role | rows | NONE share |
|---|---|---|
| `TRAIN_CV` | 22,132 | 11.01% |
| `HOLDOUT_FOLD5` | 5,532 | 18.35% |

Holdout minus train: **+7.34 pp** (limit 10 pp) → `HOLDOUT_NONE_SKEW`: **NO**.

### The statement of record

> NONE is retained as its own category. No imputation was performed. origin η²=0.333 is
> reported as an unattainable upper bound because 12.9% of rows contribute zero origin signal.

One precision note, because the two denominators must not be mixed: the quoted 12.9% puts
the **full-register** NONE count (3,559) over the **deduped** universe (3,559 / 27,664 =
12.87%). The internally consistent figure for this matrix is
**3,451 / 27,664 = 12.47%**. The statement above is
reproduced verbatim as agreed; the corrected share changes the size of the penalty, not the
conclusion that origin η²=0.333 is an upper bound.

### The 5 most common brands among NONE rows

| rows | brand |
|---|---|
| 136 | `ETHIOPIAN COFFEE NATURAL DRY GODERE U.G` |
| 100 | `COFFEE UNWASHED JIMMA G/5` |
| 46 | `COFFEE, NOT ROASTED OR DECAFFEINATED` |
| 30 | `UNWASHED JIMMA COFFEE G-5` |
| 30 | `Unwashed Jimma Grade 5, COFFEE` |

These are boilerplate templates and place names the dictionary does not carry (`GODERE`, `JIMMA` with a double M, and the pure form `COFFEE, NOT ROASTED OR DECAFFEINATED`).
That is evidence the NONE bucket is **not recoverable** by better matching of this dictionary;
it needs new names from the data owner, which is exactly the open question the audit raised.

## Section B — Rule 2: `grade_missing` is a sentinel, not a numeric −1

- `grade_numeric == -1`: **1,711 rows (6.18%)**
- valid grades 1–6: **25,953 rows**
- `grade_cat` levels: '1' 6,167, '2' 6,181, '3' 1,220, '4' 5,726, '5' 5,244, '6' 1,415, 'MISSING' 1,711

### The two replacement columns

| column | type | value for a valid grade | value for a missing grade |
|---|---|---|---|
| `grade_cat` | categorical string | `"1"` … `"6"` | `"MISSING"` |
| `grade_valid_numeric` | float | `1.0` … `6.0` | `NaN` |

`grade_numeric` is **deleted from the output**, not overwritten. Leaving a −1 integer next to
`grade_valid_numeric` invites the exact bug this rule exists to prevent.

### Why a raw −1 is dangerous

Measured medians on this matrix: grade 1 9.97 USD/kg … grade 5 4.66, grade 6 4.89.
A raw −1 sorts *below* grade 1, so a monotone-increasing constraint would read “missing” as
the cheapest — i.e. the most valuable — coffee in the file. Six percent of rows would be
pushed to the most expensive end by an artefact of the encoding.

### The statement of record

> grade_numeric −1 is NOT a numeric value; it is re-encoded as grade_cat='MISSING' and
> grade_valid_numeric=NaN. The monotonic constraint applies only to grade_valid_numeric
> values 1..6. No grade value was imputed.

`grade_missing` remains in the matrix as a **QA flag only** — the audit measured η²=0.001, so
it is carried as a control and is not expected to carry signal.

`data/processed/grade_monotone_map.csv` records the single monotone row:

```
column,order_index,monotone_direction,note
grade_valid_numeric,0,+1,+1 = increasing in GRADE NUMBER, which is DECREASING in price ...
```

Note the grade-6 caveat carried over from the feature manifest: the measured ladder is not
monotone at the top (grade 5 is cheaper than grade 6, because grade 6 is UG/under-grade, a
different product class). The modeling step should split `is_ug = (grade_valid_numeric == 6)`.

### Section B.1 — SIGN ALERT: `+1` is the agreed direction, but it is the wrong sign for price

This was measured, not assumed, and it matters more than anything else in this section.
Grade 1 is the **top** grade, so price falls as the grade number rises:

| grade | rows | median USD/kg |
|---|---|---|
| 1 | 6,167 | 9.97 |
| 2 | 6,181 | 7.63 |
| 3 | 1,220 | 7.60 |
| 4 | 5,726 | 5.97 |
| 5 | 5,244 | 4.66 |
| 6 | 1,415 | 4.89 |

Spearman(grade, log_price) = **-0.816** row-level over 25,953 graded rows, and **-0.943** across the six level medians.

Consequence: a learner that takes `monotone_direction = +1` literally is forced to predict
**higher** prices for **worse** grades. That contradicts the register and would flatten the
strongest feature in the file (grade η²=0.442). The agreed artifact is still written as agreed
(one row, `+1`), so nothing silently changes the contract — but modeling must not apply it to
`log_price` unexamined. Two safe fixes, either is enough:

1. **Use `-1` for `log_price`** (`monotone_constraints = -1` on `grade_valid_numeric`), which
   matches the data; or
2. **Reverse-code the column** as `grade_rank = 7 - grade_valid_numeric` and keep `+1`.

The `note` column added to `grade_monotone_map.csv` carries this warning inside the file
itself, so it cannot be read as a clean instruction. The three agreed columns are unchanged.

The same sign error is inherited from `feature_manifest.md` (which says `monotone_constraints = +1` on the 1–5 axis); that file is a read-only input here, so it is
flagged rather than edited.

## Section C — Rule 3: no imputation of origin, grade or destination

> No imputation was performed on origin_single, grade_cat, or destination_raw. Missingness is
> represented as categories (NONE, MISSING, UNKNOWN), not filled.

Evidence, in the order it was checked:

1. **`origin_single`** — every value is one of the 19 dictionary origins, `BLEND`, `NONE` or
   `OTHER`; no `UNKNOWN`/`NA`/blank marker exists. Stronger: the labels were re-derived from
   the raw `brand` text and match the shipped column on 100.00% of rows, so the column is a
   parse result, not an inference.
2. **`grade_cat`** — values are exactly `{"1".."6","MISSING"}`; the `MISSING` count is
   identical to the −1 count (1,711), so not one sentinel was replaced by a
   guessed grade.
3. **`destination_raw`** — 0 nulls, 0 blank strings, no `UNKNOWN` marker. Every cell was
   already populated in the source register, so there was nothing to fill and no row was
   dropped. No most-frequent fill was applied.
4. **Positional equality** — 18 columns are carried with no transformation, and
   each is compared value-by-value against the input snapshot before saving. All match.

### Carried sparse but NOT imputed

| column | levels | why it stays sparse here |
|---|---|---|
| `destination_raw` | 103 | grouping key for GroupKFold; encoding deferred to fold-safe target encoding in modeling |
| `origin_grade` | 73 | already pooled into `OTHER` at feature engineering; re-bucketing now would change a justified feature |
| `origin_single` | 21 | `NONE`/`BLEND` are real categories, not holes |
| `qty_process` | 18 | crossed label; 4 thin cells, left as categories |

### `dest_te_fold0_EXAMPLE`

Shipped for fold-0 verification only. It is honest for fold 0 and **in-sample for folds 1–4**.
The name says `EXAMPLE`; modeling must **ignore it and recompute the encoding inside every
fold**. `destination_tier_fold0_EXAMPLE` is not shipped at all: a tier column that is valid
for one fold is a leak waiting to happen if anyone forgets which fold it belongs to.

## Section D — Rule 4: sparse cells are pooled, not replaced

### `origin_grade`

- cardinality: **73** labels
- `OTHER` bucket: **503 rows (1.82%)** (ceiling 15% — PASS)
- smallest retained cell: 30 rows (the 30-row floor applied at feature engineering)

### `destination_raw`

- cardinality: **103** levels
- destinations under 30 rows: 57; under 10 rows: 44

  (Note: `feature_manifest.md` states 56 destinations under 30 rows. Recomputed from
  the shipped `destination_raw` the figure is 57, which is also what
  `feature_engineering_report.txt` STEP 3 prints. The manifest prose is stale by one
  level; this report is the recomputed value.)
- NOT one-hot (103 levels would add 103 mostly-empty columns). NOT imputed.
- pooling plan: **fold-safe target encoding, smoothing k=10**, `te(level) = (sum_y + k·mean_y) / (count + k)`, fit on the training fold only, unseen
  destinations falling back to the training-fold mean. Computed in modeling, not here.

### `qty_process` thin cells

| cell | rows |
|---|---|
| `MEDIUM|HONEY` | 16 |
| `CONTAINER|ANAEROBIC` | 9 |
| `CONTAINER|HONEY` | 7 |
| `MEDIUM|ANAEROBIC` | 4 |

Kept as categories, not merged and not filled. A native-categorical learner smooths them
internally; a one-hot learner will fit noise on them. Stated so nobody is surprised later.

### The statement of record

> Sparse cells are pooled via bucketing (origin_grade OTHER) and smoothing (destination target
> encoding). No cell was filled with a synthetic price.

## Column inventory and disposition

| column | dtype | nulls | levels | disposition |
|---|---|---|---|---|
| `original_row_index` | int64 | 0 | 27664 | key - join back to cleaning_log / audit_log |
| `brand_raw` | str | 0 | 16527 | DROPPED - free text; it embeds the very tokens the origin and cert features parse |
| `destination_raw` | str | 0 | 103 | kept, no imputation - 103 levels, encoded per fold in modeling |
| `price_usd_kg` | float64 | 0 | 16600 | target back-transform - never a predictor |
| `log_price` | float64 | 0 | 16517 | primary target |
| `log_price_clip` | float64 | 0 | 16063 | DROPPED - training-only robustness variant, not shipped to the model |
| `grade_numeric` | int64 | 0 | 7 | REPLACED by grade_cat + grade_valid_numeric (the -1 sentinel is a footgun) |
| `grade_missing` | int64 | 0 | 2 | QA flag kept as control |
| `origin_single` | str | 0 | 21 | kept, 'NONE' retained as a literal category |
| `origin_grade` | str | 0 | 73 | kept, sparse cells already pooled into OTHER at feature engineering |
| `blend_indicator` | int64 | 0 | 2 | kept as-is |
| `process_label` | str | 0 | 6 | kept, MIXED/UNKNOWN are real categories |
| `qty_bucket` | str | 0 | 3 | kept as-is |
| `qty_log` | float64 | 0 | 3039 | kept raw - scaled inside the fold |
| `qty_process` | str | 0 | 18 | kept as-is |
| `blend_yirgacheffe_guji` | int64 | 0 | 2 | kept |
| `blend_yirgacheffe_sidamo` | int64 | 0 | 2 | kept |
| `blend_sidamo_guji` | int64 | 0 | 2 | kept |
| `blend_yirgacheffe_sidamo_guji` | int64 | 0 | 2 | kept |
| `dest_te_fold0_EXAMPLE` | float64 | 0 | 84 | EXAMPLE ONLY - modeling must ignore and recompute per fold |
| `destination_tier_fold0_EXAMPLE` | str | 0 | 3 | DROPPED - a tier column must be refitted per fold |
| `cert_count` | int64 | 0 | 14 | kept as control - scaled inside the fold |
| `is_organic` | int64 | 0 | 2 | control flag |
| `is_roasted` | int64 | 0 | 2 | control flag |
| `is_peaberry` | int64 | 0 | 2 | control flag |
| `is_gesha_flag` | int64 | 0 | 2 | control flag |
| `month` | str | 0 | 12 | kept as string category |
| `day_of_week` | str | 0 | 7 | kept as string category |

## What this step deliberately did NOT do

- no imputation of any kind (mean, median, mode, forward-fill, fuzzy match, model-based)
- no row dropped, no row added, no row duplicated
- no one-hot encoding, no scaling, no clipping — all of that is fold-safe work for modeling
- no target-derived column computed on full data (the two destination encoders are refit per fold)
- no time-series feature (the audit ruled the register is not a balanced panel)

## Honest limitations

1. **`NONE` is not a measurement.** It merges two different things that this file cannot
   distinguish: brands that state no origin at all (boilerplate) and brands that use a
   spelling the dictionary lacks. Both are honest about the register and both are unusable
   as origin signal, which is why origin η²=0.333 must be read as an upper bound, not a
   property of the column. 12.5% of rows contribute zero origin signal.
2. **The 3,559 → 3,451 deduction rests on the dedup policy**, not on the customs record.
   108 NONE rows were among the 865 collapsed copies because the audit
   classified their group as a true copy (same price-free key, identical price). If any of
   those groups were separate certificates, a small NONE population was lost.
3. **`grade_cat="MISSING"` is not a random hole.** It is largely the same template failures
   that also fail origin parsing; treating MISSING as an ignorable nuisance would assume
   missing-at-random, which this file cannot establish. η²(grade_missing)=0.001 is weak
   evidence that the missingness is benign, but it is not proof.
4. **The monotone constraint cannot order ~6% of rows.** With `grade_valid_numeric` NaN on
   1,711 rows, those rows are excluded from the monotone ordering by the
   learner. That is the intended behaviour, but it means the constraint is only enforced on
   the graded subset.
5. **Target encoding is a choice, not a measurement.** k=10 with 103 destination levels is a
   defensible default given 57 thin destinations, but it will shrink thin
   markets toward the global mean and therefore under-represent genuinely expensive small
   destinations. The k value should be tuned inside CV, never on the holdout.
6. **`qty_process` thin cells (min 4 rows) will fit noise** in a one-hot learner. They are
   left in place because merging them would hide a real compositional fact.
7. **`split_assignments.csv` is NOT a verified input.** 
   The file was DERIVED by an earlier run of this script, not handed over by the data
   owner: `role = HOLDOUT_FOLD5` where `fold_id == 4`, else `TRAIN_CV`, with the source
   fold kept in a `derived_from_fold` column. That is the only mapping consistent with
   'HOLDOUT_FOLD5' over fold_id 0..4, but it is still an assumption to confirm. 
   Either way the holdout is destination-disjoint from TRAIN_CV by construction, but
   whether fold 4 is the right holdout is a business decision, not a data property.
8. **Partial-identification limit.** Nothing here can recover a value that was never written.
   Three categories — NONE, MISSING, UNKNOWN — are the honest floor for this register.

## Files

| file | role |
|---|---|
| `data/processed/model_ready_coffee.csv` | model-ready matrix, 27,664 × 25 |
| `outputs/reports/missing_data_handling.md` | this document |
| `outputs/reports/missing_data_report.txt` | assertions, counts, flags |
| `data/processed/grade_monotone_map.csv` | monotone constraint mapping |
| `data/processed/split_assignments.csv` | role assignment ('TRAIN_CV' / 'HOLDOUT_FOLD5') |

