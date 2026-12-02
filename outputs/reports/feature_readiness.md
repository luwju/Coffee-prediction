# Feature-Engineering Readiness Report

Dataset: Ethiopian coffee export register, `cleaned_coffee.csv` (read-only for this audit).
Rows: **28,529**. Columns: **54**. Audit date: 2026-12-02.

| KPI | Value |
|---|---|
| Row-count integrity | **REAL** (raw_logical 28,529 → cleaned 28,529, dropped 0, expanded 0) |
| Price target | median 6.79 USD/kg, mean 8.52, min 0.31, max 1,459.61 |
| Variance explained — grade | **0.442** (strongest single feature) |
| Variance explained — origin (single-origin rows) | 0.333 |
| Variance explained — origin set (combo label, all rows) | 0.323 |
| Variance explained — qty bucket | 0.278 |
| Variance explained — destination | 0.144 |
| Variance explained — process | 0.098 |
| Variance explained — origin × grade label | **0.587** (single-origin rows) |
| Noise floor (within origin×grade cell, relative MAD) | **11.3%** |
| Noise floor (within grade cell / destination cell) | 17.5% / 21.6% |
| Leak-risk rows (dup brand+destination+price) | 6,316 (22.1% of rows) |
| Time span | 1,555 days, 942 distinct transaction dates |

## A. HEADLINE VERDICT

**VERDICT: YES — 28,529 rows are sufficient for a cross-sectional unit-value model, conditional on the clean-ups listed below.**

The verdict is driven by cell density and measured signal, not by the row count. Every grade level is ADEQUATE (7 of 7), 15 of 19 origins and 30 of 103 destinations clear the 100-row bar, and the leading features carry real variance — grade η²=0.442, origin η²=0.333, destination η²=0.144 — all above the 0.10 'matters a lot' threshold.

The noise floor is the binding number, and it is workable: inside an origin×grade cell the median absolute deviation is 11.3% of price, so a cell-median model is already close to the best achievable error and there is room for features to add signal on top.

What limits the model is cell structure, not sample size: 19 of 133 origin×grade cells are empty and 49 more hold fewer than 30 rows, so that interaction is only usable for the dense origins crossed with the dense grades; 56 of 103 destinations are too thin to model separately; and 6,316 rows are price-identical duplicates that will leak across a naive random split.

Conditions before modelling: (1) drop or group the 3,853 removable duplicate copies; (2) keep the 3,943 no-origin rows as an explicit `origin_none` level instead of imputing an origin; and (3) exclude the handful of non-green-coffee by-products, which the cleaning stage's IQR rule cannot catch because its low fence sits below the observed minimum price.

## B. WHAT TO ENGINEER (ranked)

Ranked by the variance the feature actually explains (η² on log_price, STEP 4 / STEP 7), discounted by the cell density it needs in order to be estimable at all (STEP 2). η² is a ceiling, not a promise: it is what the feature explains *alone*, before any interaction. 'Support' answers whether the data can estimate it, which is a different question from whether it helps.

| # | Feature | η² | Levels | Cell density | Support |
|---|---|---|---|---|---|
| 1 | grade ordinal 1→6 + `is_ug` | **0.442** | 7 (+ missing) | 7/7 ADEQUATE | YES |
| 2 | origin one-hot, single-label | 0.333 | 19 | 15 AD / 3 MARG / 1 SPARSE | YES for the dense levels |
| 3 | origin × grade label | 0.587 | 114 observed | 37 AD / 28 MARG / 49 SPARSE / 19 EMPTY | MARGINAL |
| 4 | qty bucket × process | 0.278 | 3 | 16 of 21 crossed cells ADEQUATE | YES |
| 5 | destination one-hot / target-encoded | 0.144 | 103 | 30 AD / 17 MARG / 56 SPARSE | YES for the dense levels |
| 6 | process single label | 0.098 | 8 | 6 AD / 0 MARG | YES |
| 7 | destination market tier | 0.086 | 3 | 361 rows in the smallest tier | FALLBACK only |
| 8 | blend indicator + top-blend one-hot | 0.024 | 2 | 1,816 blend rows in 138 combinations | YES but weak |
| 9 | cert_count bucket | 0.015 | 3 | 3/3 ADEQUATE | NO on value |
| 10 | is_organic × origin | 0.002 | 2 | 291 organic rows | MARGINAL |
| 11 | grade_missing indicator | 0.001 | 2 | 1,741 rows | NO — QA flag only |

Note the ranking: **grade and origin dominate, and destination is third-tier at η²=0.144** — a quarter of what grade explains. Any plan that starts with destination is starting in the wrong place.

### B1. Grade — ordinal, with a monotonic constraint

*What*: `grade` as an ordered integer 1→6, plus an `is_ug` indicator separating the under-grade bucket. *Why*: η²=0.442 makes it the strongest single feature in the data — it absorbs 44% of log-price variance on its own, and the median ladder is steep: G1=9.96, G2=7.63, G3=7.58, G4=5.99, G5=4.76, G6=4.79 USD/kg, Spearman(grade, median price)=-0.943.

*Support*: YES on density — all six numbered levels plus the missing bucket clear 100 rows — but the ladder is NOT strictly monotone: grade 5 (4.76) sits below grade 6 (4.79). Grade 6 means *under-grade* (UG), i.e. a different product class rather than a worse step on the 1–5 ladder, so do not force one monotone 1→6 axis; use grade 1–5 as the ordinal axis plus a separate `is_ug` indicator.

### B2. Origin — single-label one-hot for the dense origins

*What*: the 19 `origin_*` columns are multi-label, so a linear or tree model should not consume them as independent binaries. Build a single-label encoding (the one origin on single-origin rows) with one-hot for the 15 origins that clear 100 rows, plus explicit `origin_none` and `origin_other` levels. *Why*: η²=0.333 on the 22,770 single-origin rows, and the origin *set* as a whole (`origin_combo`) gives η²=0.323 across all 28,529 rows — so origin signal is not lost on blends.

*Support*: YES for 15 origins; 3 are MARGINAL (30–99 rows) and 1 holds fewer than 30 — pool those into `origin_other`. The 3,943 rows with no matched origin are a real level (`origin_none`), not an error to impute.

### B3. origin × grade interaction label

*What*: one crossed label `origin|grade` on single-origin rows. *Why*: η²=0.587 — the highest of any candidate here, well above grade alone (0.442) and origin alone (0.333). A washed yirgacheffe grade 1 and a natural sidamo grade 5 are different products, not two main effects.

*Support*: MARGINAL, and this is what holds it to 3rd despite the best η². Of 114 observed cells only 37 are ADEQUATE, 28 are MARGINAL, 49 are TOO_SPARSE, and 19 cells are hard-empty. Build it with out-of-fold shrinkage toward the grade median and a fallback to grade when a cell holds fewer than 30 rows. The payout is real though: the noise floor inside an origin×grade cell is 11.3% relative MAD, the tightest structure in the data.

### B4. qty bucket × process

*What*: `qty_small` (<5,000 kg) / `qty_mid` / `qty_container` (≥19,200 kg), crossed with the process partition. *Why*: qty bucket alone gives η²=0.278 — roughly twice destination — because lot size proxies the buyer channel (container = bulk green export, small lot = speciality/auction). *Support*: YES — 16 of 21 non-empty qty×process cells hold ≥100 rows and 2 more hold 30–99.

### B5. Destination — one-hot for dense levels, out-of-fold target encoding for the tail

*What*: destination as a categorical. *Why*: η²=0.144; weaker than grade and origin, but the level differences are economically large — median price by market runs 3.58 to 67.54 USD/kg — and the feature is the cleanest way to let the model express who the buyer is.

*Support*: YES for the 30 destinations with ≥100 rows out of 103. One-hot those and fold the 17 MARGINAL plus 56 TOO_SPARSE markets into `OTHER`. Do not one-hot all 103: two thirds of the columns would carry under 100 rows each. Any target encoding must be computed inside the training fold only (see D).

### B6. Process — one label, not five binaries

*What*: a single `process_label` partition (WASHED / UNWASHED / UNWASHED_NATURAL / NATURAL_ONLY / HONEY_ONLY / ANAEROBIC_ONLY / MIXED_WASHED_UNWASHED / UNSPECIFIED). *Why*: η²=0.098, just under the 0.10 bar, and the five binary flags overlap — 985 rows (3.45%) are flagged both washed and unwashed at 8.93 USD/kg median versus 6.72 for the rest, so treating the flags independently double-counts exactly the rows that carry the most signal.

*Support*: YES — median price by label: ANAEROBIC_ONLY=27.78, HONEY_ONLY=21.41, MIXED_WASHED_UNWASHED=8.93, WASHED=7.92, UNSPECIFIED=7.20, NATURAL_ONLY=6.75, UNWASHED_NATURAL=6.42, UNWASHED=5.95 USD/kg.

### B7. Destination market tier — a fallback, not a replacement

*What*: cluster the 103 destinations into 3 tiers by their median price (low / mid / high). *Why*: it collapses 103 columns to 3 and generalises to a market that has never appeared. *Cost*: η² drops from 0.144 to 0.086 — 40% of the destination signal is given up to save 100 columns.

*Support*: YES on density (n = 9,426 / 18,742 / 361 rows), but note the high tier packs 34 destinations into only 361 rows. Use the tier for the 56 thin markets, and the one-hot for the dense ones.

### B8. Blend indicator and the top blends

*What*: `is_blend = (n_origins ≥ 2)` plus one-hot for the 10 most common combinations. *Why*: blends price above single origins — median 8.99 versus 6.80 USD/kg — but η² is only 0.024, so the indicator earns a place mostly as an interaction partner for origin. *Support*: YES for the indicator (1,816 rows in 138 distinct combinations); the combination one-hots are sparse and need pooling into `blend_other`.

### B9. cert_count bucket — is traceability priced?

*What*: `cert_0` / `cert_1_2` / `cert_3_plus` from the existing `cert_count`. *Why it was worth testing*: traceability is a plausible quality signal. *Answer*: it is not priced here — η²=0.015 and the medians are cert_0=6.85, cert_1_2=6.70, cert_3_plus=6.73 USD/kg, i.e. flat.

*Support*: YES on density, NO on value. Keep it as a control at most. Caveat: `cert_count` also matches year tokens and gram weights, so even that role is noisy.

### B10. is_organic × origin

*What*: the `is_organic` binary, then an interaction with origin. *Why*: an organic premium that varies by region would be a genuine differentiator. *Measured*: 291 organic rows, median 7.88 versus 6.76 USD/kg for non-organic (+1.13), and η² of the flag alone is 0.002.

*Support*: MARGINAL — the premium is real but the split thins out fast: guji=99, sidamo=53, limu=49, yirgacheffe=19 organic rows by origin. Ship the binary first; add the interaction only for origins with ≥30 organic rows. Note the guji cell is negative and bench_maji is driven by one tiny ultra-expensive lot, so do not read the sub-cells as a stable premium.

### B11. grade_missing — a QA flag, not a feature

*What*: keep `grade_missing` as a control column and as a routing signal; do not build an informative-missingness feature on it. *Why*: 1,741 rows (6.1%) carry no parsed grade, but they price at 6.44 versus 6.80 USD/kg for graded rows and η²=0.001 — indistinguishable from zero at this sample size. The missingness is informative about *which template* produced the row (it clusters 4.3x with origin failure), not about price.

*Support*: NO as a predictor. Use it to route rows to the fallback encoder and to audit template coverage.

## C. WHAT NOT TO ENGINEER (and why)

1. **Any time-series feature (lags, rolling means, seasonality of price).** The records span 1,555 days and 942 distinct shipment dates, but these are consignment registrations, not a fixed-frequency series: only 61% of calendar days carry a record and 34 dates are served by a single destination. The flow is also lumpy inside a day — the top destination takes a median 22% of each date's rows. A 'lag by N days' would compare unrelated consignments to different buyers. Calendar *level* features (year, month) are defensible; lag/rolling/seasonality features are not.
2. **Any target-adjacent aggregate computed on the full data** — mean/median price by destination, origin or grade, or the destination price tiers in B7. These are leaky by construction: they embed the label of the row being predicted. If used at all they must be computed out-of-fold (fit on the training fold only) and smoothed. This is exactly why B5 prefers a plain one-hot or an out-of-fold target encoding to a full-data destination median.
3. **Synthetic rows of any kind.** Generating rows (SMOTE, copula sampling, interpolated lots) would violate the integrity property proved in STEP 0 — every one of the 28,529 rows currently traces back to a real customs record — and any metric computed on synthetic data is unverifiable against reality. If more data is needed, add real external series (section E).
4. **A 'price per bag' or per-shipment-count feature.** There is no bag-count or lot field that is independent of net weight; deriving one would just duplicate `qty_log`.

## D. VALIDATION PLAN

**Primary: GroupKFold by destination, 5 folds.** The reason is *cardinality plus price level*, not the η² ranking: destination has 103 levels and its median price runs 3.58 to 67.54 USD/kg, while contributing η²=0.144 of log-price variance on its own. That combination is precisely the leak risk — a random split lets the model memorize ~14% of the variance as market price level and then tests it on the same markets. Grouping by destination forces generalisation to an unseen importer, which is the deployment situation. Grade is the *strongest* feature (η²=0.442) but has only 7 levels and appears in every fold, so it cannot serve as a grouping key.

With 103 destinations, 5 folds put roughly 20 markets in each hold-out set; keep the largest markets (USA, Saudi Arabia, Germany, South Korea) from dominating a single fold by assigning folds greedily on row count rather than at random.

**Secondary: GroupKFold by origin.** Same logic at the origin level — tests generalization to an unseen washing station and is the stricter of the two for the origin features.

**Leakage diagnostic — random KFold vs GroupKFold.** Fit the identical model and splitter settings under both and report the gap. The gap is not noise: it is the share of performance that came from remembering destination price levels. Expected magnitude: up to roughly the destination η² (0.14 of log-price variance, i.e. an R² inflation of up to ~0.14); under the origin grouping the ceiling is higher at ~0.33, because origin is the stronger feature. Treat any random-KFold score that beats GroupKFold by more than that as a bug, not a result. Additionally, drop or group the 6,316 price-identical duplicate rows before splitting: leaving both copies in play guarantees train/test contamination.

**Expected realistic error.** From STEP 2's within-cell dispersion, the noise floor is a 11.3% relative MAD inside an origin×grade cell (grade alone 17.5%, origin alone 16.2%, process alone 26.2%, destination alone 21.6%, grade×destination 12.7%). A model that predicts a cell median cannot beat its own cell's dispersion, so plan on **MAPE ≈ 11%** on held-out destinations as the realistic band — and expect the upper tail to be worse, because the target spans 0.31 to 1,459.61 USD/kg and percentage errors on micro-lots are large by nature. Report MAE on log_price alongside MAPE.

**Metrics:** MAE and R² on log_price (primary, robust to the heavy right tail), MAPE on price_usd_kg (reportable to the business), and a calibration check of predicted vs actual median by destination.

## E. EXTERNAL DATA WISHLIST (real data only)

| Source | Key | Why it should help |
|---|---|---|
| ICE Arabica 'C' futures, daily settlement | join on `ass_date` | The world reference price moves independently of Ethiopian quality; it should absorb a large part of the price variance that destination/origin cannot explain, and it is genuinely out-of-row information. |
| NBE ETB/USD official rate, daily | join on `ass_date` | `value_etb` and `value_usd` are both present, so the implied FX rate is recoverable and a real USD price can be pinned; official vs parallel spreads also proxy for market stress. |
| ECX / EXPHOR commodity-grade reference prices | origin × grade × week | Provides an external anchor for the origin×grade cells that are currently too sparse to model on their own. |
| Destination import volume / tariff regime | destination × year | Explains level shifts between markets that a pure categorical cannot. |

Even an aggregate external series (a single daily futures price) adds real signal, because it varies within every cell. Synthetic rows add no signal and destroy the audit trail — they are excluded by design.

## Open questions for the data owner

1. Are the 6,316 price-identical duplicate rows separate certificates for the same physical shipment, or genuine repeat transactions? This decides whether they are collapsed or kept as grouped observations.
2. Six rows are by-products (husk / pet flakes) at 0.31–0.74 USD/kg, plus one row labelled green coffee at 0.40 USD/kg. Is non-green-coffee excluded from the export register, or should it be filtered downstream?
3. 3,943 rows (13.8%) match no origin pattern, largely because of spellings the dictionary misses (DJIMMA/DIJMAH, LEKEMET, YIRGACHFFEE). Extend the dictionary or accept the gap?
4. 1,027 rows failed both origin and grade parsing — is there a source system or template version that explains that cluster?
5. Is `cert_count` intended as a traceability proxy at all? It currently also matches year tokens and gram weights, so it is noisy.
6. Do the 985 mixed washed/unwashed rows describe physically blended lots, or are they data-entry artefacts from multi-lot certificates?
7. Was the price basis CIF or FOB per row? The column is a single merged 'CIF/FOB' field, and mixing the two bases adds unexplained variance to every cell.
8. Can the destination field be enriched with an external market classification (tier, tariff, GDP) so the destination effect can be encoded without target leakage?

