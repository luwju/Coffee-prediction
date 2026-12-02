# Exchange-rate audit and the 2024 currency reform

## 1. How USD values were produced

`value_usd` in the source sheet is `value_etb` divided by an exchange rate, so the rate can be recovered for every row (ETB value / USD value).

| regime | months | rate behaviour | weighted ETB per USD |
|---|---|---|---|
| R1 fixed rate | 2022-07 – 2023-06 (12) | one rate on every row (51.6694) | 51.67 |
| R2 managed rate | 2023-07 – 2024-07 (4) | varies by row | 54.43 – 61.65 |
| R3 post-reform | 2024-08 – 2026-10 (21) | varies by row | 110.85 – 162.58 |

The reform month is identified from the data as the largest one-month change in the implied rate: **2024-08**, when the rate moved from 61.65 to 110.85 ETB/USD (+79.8%). The month before (2024-07) already shows rows converted at 58.0–76.3 (5th–95th percentile), so the change began inside that month.

In R1 every one of 7,168 rows uses the same rate. Over 12 months a market rate would drift, so in this period USD is a bookkeeping conversion, not a price observed in dollars; USD price movements in R1 are ETB price movements.

In 1 months the 95th-percentile row rate is more than 5% above the median (2024-07): within one month some consignments are converted at a noticeably weaker birr. This could be the rate at contract date rather than declaration date, or a data-entry effect; it is reported, not corrected.

(1 row(s) without a finite ETB price left out of the ETB fit)

## 2. Was the 2024 dip real, or a change in what was shipped?

Hedonic time-dummy regression on 27,664 de-duplicated lots (R² = 0.697 in USD). Controls: grade, origin, process, lot size, destination (levels under 30 rows pooled), certificates and variety flags. The index is the price of an identical lot relative to 2022-07 (= 100).

| regime | raw USD index | quality-adjusted USD index | raw ETB index | adjusted ETB index |
|---|---|---|---|---|
| R1 fixed rate | 93.8 | 101.8 | 93.8 | 101.8 |
| R2 managed rate | 84.0 | 95.2 | 92.0 | 104.3 |
| R3 post-reform | 105.5 | 122.4 | 305.1 | 352.3 |

From the 2022–23 block to the 2024 block, the raw USD price changes by **-20.6%** and the quality-adjusted price by **-7.9%**. 
Only 38% of the dip survives the adjustment: most of it is a change in the mix of lots shipped (grades, origins, buyers), not a lower price for the same lot.
From the 2024 block to 2025–26 the adjusted USD price rises by +41.3%.

In birr the same comparison is +95.5%: the reform roughly doubled what exporters receive in ETB per kg while the dollar price of an identical lot fell.

## 3. Did the pricing structure change after the reform?

The hedonic model is refitted separately before (10,701 lots, 2022-07–2024-07) and after (16,963 lots, 2024-08–2026-10) the reform. Premiums are relative to the most common level: grade = G2, origin = sidamo, process = UNWASHED_NATURAL, lot size = CONTAINER. Levels with fewer than 30 lots in either period are not compared (arbegona, bale, gemadro, gesha, tepi, wolaita, ANAEROBIC, HONEY).

| term | premium before | premium after | change significant at 5%? |
|---|---|---|---|
| G1 | +34.2% | +26.8% | yes (z = -4.6) |
| G3 | -2.5% | -5.2% | no (z = -1.9) |
| G4 | -29.0% | -22.6% | yes (z = +6.1) |
| G5 | -36.6% | -27.1% | yes (z = +9.0) |
| G6 | -32.4% | -32.9% | no (z = -0.4) |
| missing | -14.9% | -13.8% | no (z = +0.3) |

Of the 19 origin, process and lot-size premiums estimated in both periods, 10 change significantly at 5%. The largest moves:

| term | lots before / after | before | after | z |
|---|---|---|---|---|
| origin_single=harar | 197 / 284 | +19.5% | -2.3% | -5.3 |
| process_label=UNKNOWN | 659 / 1,283 | +28.4% | +7.2% | -5.0 |
| origin_single=djimmah | 966 / 1,539 | -10.7% | -14.7% | -3.4 |
| origin_single=NONE | 1,196 / 2,255 | -6.0% | -11.0% | -3.3 |
| origin_single=yirgacheffe | 1,489 / 1,800 | -2.6% | -6.4% | -3.2 |
| origin_single=limu | 691 / 959 | -15.4% | -12.3% | +3.1 |
| process_label=WASHED | 3,348 / 4,157 | +0.8% | -2.7% | -2.8 |
| origin_single=BLEND | 854 / 962 | -0.7% | -2.8% | -2.6 |

With 25 comparisons, about 1 would cross |z| > 1.96 by chance alone; treat isolated significant terms with care.

## 4. Files

- `outputs/tables/fx_monthly.csv`
- `outputs/tables/hedonic_month_index.csv`
- `outputs/tables/premiums_pre_post.csv`
- `outputs/figures/fx_regimes.png`
- `outputs/figures/premiums_pre_post.png`

Caveats: the reform month is identified from the data alone; no external exchange-rate series or world coffee price is used yet, so a dollar-price change after the reform can still reflect world market moves. Adding the world arabica price is the next step.
