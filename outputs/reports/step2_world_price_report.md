# Step #2 — World coffee prices vs the 2024 currency reform

## 0. Pink Sheet fetch

- Source: World Bank Commodity Price Data (Pink Sheet), sheet *Monthly Prices*, updated on november 03, 2026; downloaded 2026-12-02 from the World Bank commodity-markets page.
- Series: *Coffee, Arabica* and *Coffee, Robusta*, both in **US$/kg** (the sheet's own unit, not cents/lb); cents/lb columns are derived for reference only.
- Window 2022-07–2026-10: 52 months, 52 with an Arabica price; covers 37 of the 37 months with customs data.
- Exchange rate: the Pink Sheet has none. The official ETB/USD (WDI `PA.NUS.FCRF`, annual average) is attached per year; 2022 = 51.76, 2023 = 54.60, 2024 = 82.60; 2025–26 not yet published.

First and last 5 months (US$/kg):

| month | Arabica | Robusta |
|---|---|---|
| 2022-07 | 5.64 | 2.21 |
| 2022-08 | 5.92 | 2.42 |
| 2022-09 | 5.90 | 2.46 |
| 2022-10 | 5.29 | 2.27 |
| 2022-11 | 4.72 | 2.04 |
| 2026-06 | 6.79 | 3.73 |
| 2026-07 | 7.91 | 4.07 |
| 2026-08 | 7.97 | 3.98 |
| 2026-09 | 7.26 | 3.69 |
| 2026-10 | 7.40 | 3.63 |

## 1. ETB/USD validation

| year | months in data | data mean rate | WB official (annual) | gap |
|---|---|---|---|---|
| 2022 | 6 | 51.67 | 51.76 | -0.2% |
| 2023 | 9 | 52.85 | 54.60 | -3.2% |
| 2024 | 6 | 110.82 | 82.60 | +34.2% |

- **2022:** the fixed rate 51.6694 is -0.17% from the official 2022 average (51.76): the data's USD is the official birr rate, frozen.
- **2023:** the data averages 52.85 against 54.60 (-3.2%). Jan–Jun 2023 still use the frozen 51.67 while the official rate kept depreciating, so USD values in that half-year are overstated by a few percent.
- **2024:** the data has Jul–Dec only (mean 110.82). For the official annual average of 82.60 to hold, Jan–Jun 2024 must have averaged **54.4** ETB/USD — in line with the late-2023 level in the data (55.7 in 2023-09) and below July 2024 (61.6, the month the change began). A mid-year jump from about 54 to about 121 is exactly what the data shows. (The +34% gap in the 2024 row only reflects that the data holds the post-reform half of the year.)

**Verdict: MATCH.** The data's exchange rates are official-rate conversions (no sign of a parallel-market rate); `value_usd` is a birr value converted at the official rate, frozen for FY2022/23.

## 2. Decomposing the price rise

Pooled hedonic regression on 27,664 lots: log(USD price) on log(world Arabica price), a post-reform indicator (from 2024-08) and the Step #1 controls (grade, origin, process, lot size, destination, certificates). Standard errors are clustered by month (37 clusters), because every lot in a month shares one world price.

| term | estimate | cluster SE | reading |
|---|---|---|---|
| log world Arabica | 0.505 | 0.151 | a 10% world-price rise moves an identical Ethiopian lot by +4.9% |
| post-reform | -0.002 | 0.089 | identical lot, same world price: -0.2% after the reform |

### Which world price matters: same month or earlier?

Export contracts are usually priced before the shipment is declared at customs, so the world price of earlier months may matter more. Same model, world price lagged 0–12 months:

| world price lag | β (log Arabica) | cluster SE | post-reform | model R² |
|---|---|---|---|---|
| 0 months | 0.505 | 0.151 | -0.002 (0.089) | 0.6585 |
| 1 months | 0.644 | 0.121 | -0.038 (0.068) | 0.6695 |
| 2 months | 0.675 | 0.098 | -0.036 (0.051) | 0.6752 |
| 3 months | 0.620 | 0.079 | -0.001 (0.043) | 0.6756 |
| 4 months | 0.597 | 0.069 | -0.012 (0.033) | 0.6787 |
| 5 months | 0.518 | 0.054 | +0.018 (0.029) | 0.6792 |
| 6 months | 0.502 | 0.043 | +0.023 (0.026) | 0.6825 |
| 7 months | 0.500 | 0.034 | +0.036 (0.022) | 0.6855 |
| 8 months | 0.520 | 0.029 | +0.035 (0.016) | 0.6899 |
| 9 months **(best fit)** | 0.498 | 0.029 | +0.061 (0.017) | 0.6902 |
| 10 months | 0.467 | 0.031 | +0.087 (0.019) | 0.6883 |
| 11 months | 0.439 | 0.033 | +0.105 (0.020) | 0.6856 |
| 12 months | 0.409 | 0.043 | +0.119 (0.024) | 0.6805 |

The fit is best with the world price of **9 months earlier** (β = 0.498, SE 0.029): a 10% world-price rise then moves an identical Ethiopian lot by +4.9%. The lag was chosen among 13 candidates on the same data, so treat it as an estimate of the contract delay, not a test of it. R² ranges only from 0.6585 to 0.6902 across lags: the timing is weakly identified, while β is positive and clearly non-zero at every lag (0.41–0.67).

Decomposition of the quality-adjusted USD price change (log points; shares sum to 100% by construction):

| window | world lag | adjusted price change | world Arabica change | world share | reform share | residual share |
|---|---|---|---|---|---|---|
| 2024 block -> 2025-26 block | 0 | +41.3% | +23.2% | 30% | -0% | 70% |
| 2022-23 block -> 2025-26 block | 0 | +30.1% | +59.1% | 89% | -1% | 12% |
| 2022-23 block -> 2024 block | 0 | -7.9% | +29.2% | -157% | 2% | 255% |
| 2024 block -> 2025-26 block | 9 | +41.3% | +81.6% | 86% | 3% | 11% |
| 2022-23 block -> 2025-26 block | 9 | +30.1% | +43.9% | 69% | 23% | 8% |
| 2022-23 block -> 2024 block | 9 | -7.9% | -20.7% | 141% | -62% | 21% |

The task's window (2024 → 2025–26) compares two periods that are both almost entirely after the reform (post-reform share changes by only 0.17), so the reform cannot explain much of that rise by construction. The 2022–23 → 2025–26 row is the one where the reform switches on and is the cleaner test of a reform effect.

Caution: the world price and the reform indicator both move only over time, across 37 months in three blocks. The split between them rests on few independent observations; report the shares with their uncertainty, not as exact.

## 3. Time-series re-test with the world price

Block 3 test, the 12 months where every variant can predict (lags complete); RF configuration as in Step 3. 'vs naive' is the MAE gain over last month's price.

| model | MAE (USD/kg) | MAPE | vs naive | months better than naive | prediction range |
|---|---|---|---|---|---|
| Naive (last month) | 0.209 | 2.94% | +0.0% | 0/12 | 6.46–7.73 |
| RF, no world price (Step 3) | 1.731 | 24.65% | -729.7% | 0/12 | 4.99–5.71 |
| RF + world price lag 0 (nowcast) | 1.749 | 24.89% | -738.5% | 0/12 | 5.01–5.61 |
| RF + world price lag 1 | 1.739 | 24.75% | -733.7% | 0/12 | 5.02–5.63 |
| RF + world price lags 1-3 | 1.797 | 25.57% | -761.4% | 0/12 | 4.95–5.56 |
| RF on price / world ratio (lag 1) | 0.688 | 10.03% | -229.6% | 3/12 | 6.30–7.72 |
| Naive ratio x world (lag 1) | 0.487 | 6.92% | -133.4% | 4/12 | 6.20–8.11 |

- Test prices: 6.46–7.73 USD/kg; training prices: 4.27–6.08.
- World Arabica (lag 1) in the test block: 6.79–9.05 US$/kg vs 4.12–6.72 in training; 12 of 12 test months are above the training range. Adding the world price as a feature cannot help a tree where the feature itself is out of range.
- The Ethiopian / world price ratio: 0.73–1.09 in the test block vs 0.64–1.22 in training; 12 of 12 test months lie inside the training range. Modelling the ratio removes the level shift.

## 4. Verdict

- **The +41% rise (2024 → 2025–26) is 86% world price, 3% reform, 11% residual** with the world price lagged 9 months (same-month world price: 30% / -0% / 70%).
- Over the full span (2022–23 → 2025–26, +30%): world price 69%, reform 23%, residual 8%.
- **Reform effect on dollar prices (world price held fixed):** +6.3% at the best-fitting 9-month lag (cluster SE 0.017, z = +3.6, significant at 5%). But the estimate depends on the assumed contract delay: it ranges from -3.7% to +12.6% across lags 0–12, and is significant only at lags [8, 9, 10, 11, 12]. A reform effect on the dollar price is therefore **not robust**; the robust result is that the reform doubled what exporters receive in birr while the dollar price followed the world market.
- **The RF failure on price is explained by the world price**: the level shift is a world-market move, but adding the world price as a feature does not fix a tree model (12/12 test months have a world price above anything in training). Modelling the Ethiopian/world ratio removes the extrapolation problem — the predictions now span the test range and MAE falls from 1.73 to 0.69 USD/kg — but the best RF ('RF on price / world ratio (lag 1)') is still -229.6% vs naive (3/12 months) → RF still does NOT beat naive. Month-to-month, last month's price remains the best one-step forecast.
- **Recommendation:** add log world Arabica price as a control in the structural model, and in the time-series branch model the price *relative to* the world price (the differential) rather than the level.
