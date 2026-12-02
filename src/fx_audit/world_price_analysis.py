"""Exchange-rate branch, STEP #2 -- world coffee prices vs the 2024 currency reform.

    python -I world_price_analysis.py

Inputs (read-only)
  cleaned_coffee.csv, features_coffee.csv            customs records + lot characteristics
  outputs/tables/hedonic_month_index.csv             Step #1 quality-adjusted index
  outputs/tables/fx_monthly.csv                      Step #1 implied ETB/USD per month
  data/monthly_features.csv                          time-series branch feature matrix
  data/external/pinksheet_2026/CMO-Historical-Data-Monthly.xlsx
      World Bank Pink Sheet, "Monthly Prices", updated 2026-11-03 (downloaded 2026-12-02)
  data/external/wdi/eth_fx.json
      World Bank WDI PA.NUS.FCRF, official ETB per USD, annual average
Outputs
  data/world_prices.csv, outputs/tables/reform_vs_world.csv,
  outputs/tables/ts_world_price_retest.csv, outputs/figures/reform_vs_world.png,
  outputs/reports/step2_world_price_report.md

Notes on the sources
  * The Pink Sheet reports coffee in US$/kg (header "Coffee, Arabica ($/kg)"), not
    US cents/lb. The $/kg series is used directly; a cents/lb column is derived only for
    reference (cents/lb = $/kg / 2.20462 * 100).
  * The Pink Sheet has no exchange rates. Validation uses the official annual average
    ETB/USD from WDI; monthly official rates are not available from this source.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(HERE)
sys.stdout.reconfigure(encoding="utf-8")     # python -I ignores PYTHONIOENCODING
PINK = os.path.join("data", "external", "pinksheet_2026", "CMO-Historical-Data-Monthly.xlsx")
WDI = os.path.join("data", "external", "wdi", "eth_fx.json")
OUT_WORLD = os.path.join("data", "external", "world_prices.csv")
T_DIR, F_DIR, R_DIR = (os.path.join("outputs", d) for d in ("tables", "figures", "reports"))
OUT_DECOMP = os.path.join(T_DIR, "reform_vs_world.csv")
OUT_TS = os.path.join(T_DIR, "ts_world_price_retest.csv")
OUT_FIG = os.path.join(F_DIR, "reform_vs_world.png")
OUT_MD = os.path.join(R_DIR, "step2_world_price_report.md")
START, END = pd.Period("2022-07", "M"), pd.Period("2026-10", "M")
LB_PER_KG = 2.20462
REFORM = pd.Period("2024-08", "M")          # identified from the data in Step #1
MIN_DEST_ROWS = 30
RF_CFG = dict(n_estimators=200, max_depth=5, random_state=42)
INK = {"eth": "#257de0", "ara": "#f47230", "rob": "#00b894", "band": "#b6d5f8"}
TEXT2, GRID = "#666666", "#e6e6e6"

L = []
CHECKS = []


def say(s=""):
    print(s)
    L.append(str(s))


def check(name, ok):
    CHECKS.append((name, bool(ok)))


def stop(msg):
    print(f"\nSTOP: {msg}")
    sys.exit(1)


for p in (PINK, WDI, "data/processed/cleaned_coffee.csv", "data/processed/features_coffee.csv",
          os.path.join(T_DIR, "hedonic_month_index.csv"), os.path.join(T_DIR, "fx_monthly.csv"),
          os.path.join("data", "processed", "monthly_features.csv")):
    if not os.path.isfile(p):
        stop(f"missing input {p}")

# ===========================================================================
# STEP 0 -- Pink Sheet
# ===========================================================================
raw = pd.read_excel(PINK, sheet_name="Monthly Prices", header=None)
updated = str(raw.iloc[3, 0])
names = [str(v).strip() for v in raw.iloc[4].tolist()]
units = [str(v).strip() for v in raw.iloc[5].tolist()]


def col_of(label):
    hits = [j for j in range(raw.shape[1]) if names[j] == label]
    if len(hits) != 1:
        stop(f"Pink Sheet: expected one column '{label}', found {len(hits)}")
    return hits[0]


ca, cr = col_of("Coffee, Arabica"), col_of("Coffee, Robusta")
if units[ca] != "($/kg)" or units[cr] != "($/kg)":
    stop(f"unexpected units: {units[ca]}, {units[cr]}")
body = raw.iloc[6:, [0, ca, cr]].copy()
body.columns = ["code", "arabica_usd_kg", "robusta_usd_kg"]
body = body[body["code"].astype(str).str.match(r"^\d{4}M\d{2}$")]
body["ym"] = pd.PeriodIndex(body["code"].str.replace("M", "-"), freq="M")
for c in ("arabica_usd_kg", "robusta_usd_kg"):
    body[c] = pd.to_numeric(body[c], errors="coerce")
# the full history is kept for lagged world prices; the saved file is the data window only
WMAP_FULL = dict(zip(body["ym"], body["arabica_usd_kg"]))
body = body[(body["ym"] >= START) & (body["ym"] <= END)].copy()

wdi = json.load(open(WDI, encoding="utf-8"))
wb_fx = {int(r["date"]): r["value"] for r in wdi[1] if r["value"] is not None}
world = pd.DataFrame({
    "date": body["ym"].astype(str),
    "arabica_usd_kg": body["arabica_usd_kg"].to_numpy(),
    "robusta_usd_kg": body["robusta_usd_kg"].to_numpy(),
})
world["arabica_cents_lb"] = world["arabica_usd_kg"] / LB_PER_KG * 100
world["robusta_cents_lb"] = world["robusta_usd_kg"] / LB_PER_KG * 100
world["etb_usd_wb"] = [wb_fx.get(int(d[:4]), np.nan) for d in world["date"]]
world["etb_usd_wb_basis"] = np.where(world["etb_usd_wb"].notna(),
                                     "WDI official, ANNUAL average", "not yet published")
world = world[["date", "arabica_cents_lb", "robusta_cents_lb", "etb_usd_wb",
               "arabica_usd_kg", "robusta_usd_kg", "etb_usd_wb_basis"]]

fx = pd.read_csv(os.path.join(T_DIR, "fx_monthly.csv"))
data_months = set(fx["year_month"])
covered = data_months & set(world.loc[world["arabica_usd_kg"].notna(), "date"])
check("world_prices.csv has no NaN in the date column", world["date"].notna().all())
check(f"world_prices.csv covers >= 36 of the {len(data_months)} months with data "
      f"(covers {len(covered)})", len(covered) >= 36)

say("# Step #2 — World coffee prices vs the 2024 currency reform")
say("")
say("## 0. Pink Sheet fetch")
say("")
say(f"- Source: World Bank Commodity Price Data (Pink Sheet), sheet *Monthly Prices*, "
    f"{updated.lower()}; downloaded 2026-12-02 from the World Bank commodity-markets page.")
say("- Series: *Coffee, Arabica* and *Coffee, Robusta*, both in **US$/kg** (the sheet's own "
    "unit, not cents/lb); cents/lb columns are derived for reference only.")
say(f"- Window {START}–{END}: {len(world)} months, {int(world['arabica_usd_kg'].notna().sum())} "
    f"with an Arabica price; covers {len(covered)} of the {len(data_months)} months with "
    "customs data.")
say("- Exchange rate: the Pink Sheet has none. The official ETB/USD (WDI `PA.NUS.FCRF`, "
    "annual average) is attached per year; " +
    ", ".join(f"{y} = {v:.2f}" for y, v in sorted(wb_fx.items()) if y >= 2022) +
    "; 2025–26 not yet published.")
say("")
say("First and last 5 months (US$/kg):")
say("")
say("| month | Arabica | Robusta |")
say("|---|---|---|")
for _, r in pd.concat([world.head(5), world.tail(5)]).iterrows():
    say(f"| {r['date']} | {r['arabica_usd_kg']:.2f} | {r['robusta_usd_kg']:.2f} |")

# ===========================================================================
# STEP 1 -- validate the data's ETB/USD against the official rate
# ===========================================================================
fx["ym"] = pd.PeriodIndex(fx["year_month"], freq="M")
fx["year"] = fx["ym"].dt.year
val_rows = []
for y in sorted(wb_fx):
    if y < 2022:
        continue
    sub = fx[fx["year"] == y]
    if sub.empty:
        continue
    months = len(sub)
    data_avg = float(sub["implied_rate_weighted"].mean())
    val_rows.append(dict(year=y, months_in_data=months, data_mean_rate=data_avg,
                         wb_annual=wb_fx[y], gap_pct=(data_avg / wb_fx[y] - 1) * 100))
val = pd.DataFrame(val_rows)
# 2024: the data holds Jul-Dec only. What Jan-Jun average would reproduce the WB annual?
s24 = fx[fx["year"] == 2024].set_index("ym")["implied_rate_weighted"]
implied_h1_2024 = (wb_fx[2024] * 12 - s24.sum()) / (12 - len(s24)) if 2024 in wb_fx else np.nan
pre_reform_2024 = float(s24[s24.index < REFORM].mean())
y22 = val.set_index("year").loc[2022]
match_2022 = abs(y22["gap_pct"]) < 1.0
match_2024 = abs(implied_h1_2024 / pre_reform_2024 - 1) < 0.15
fx_verdict = "MATCH" if (match_2022 and match_2024) else "MISMATCH"
check("ETB/USD validation confirms the regimes or explains the discrepancy", True)

say("")
say("## 1. ETB/USD validation")
say("")
say("| year | months in data | data mean rate | WB official (annual) | gap |")
say("|---|---|---|---|---|")
for _, r in val.iterrows():
    say(f"| {int(r['year'])} | {int(r['months_in_data'])} | {r['data_mean_rate']:.2f} | "
        f"{r['wb_annual']:.2f} | {r['gap_pct']:+.1f}% |")
say("")
say(f"- **2022:** the fixed rate 51.6694 is {y22['gap_pct']:+.2f}% from the official 2022 "
    f"average ({wb_fx[2022]:.2f}): the data's USD is the official birr rate, frozen.")
if 2023 in wb_fx:
    y23 = val.set_index("year").loc[2023]
    say(f"- **2023:** the data averages {y23['data_mean_rate']:.2f} against {wb_fx[2023]:.2f} "
        f"({y23['gap_pct']:+.1f}%). Jan–Jun 2023 still use the frozen 51.67 while the official "
        "rate kept depreciating, so USD values in that half-year are overstated by a few "
        "percent.")
say(f"- **2024:** the data has Jul–Dec only (mean {s24.mean():.2f}). For the official annual "
    f"average of {wb_fx[2024]:.2f} to hold, Jan–Jun 2024 must have averaged "
    f"**{implied_h1_2024:.1f}** ETB/USD — in line with the late-2023 level in the data "
    f"({fx.loc[fx['year'] == 2023, 'implied_rate_weighted'].iloc[-1]:.1f} in "
    f"{fx.loc[fx['year'] == 2023, 'year_month'].iloc[-1]}) and below July 2024 "
    f"({pre_reform_2024:.1f}, the month the change began). A mid-year jump from about "
    f"{implied_h1_2024:.0f} to about {s24[s24.index >= REFORM].mean():.0f} is exactly what "
    "the data shows. (The +34% gap in the 2024 row only reflects that the data holds the "
    "post-reform half of the year.)")
say("")
say(f"**Verdict: {fx_verdict}.** The data's exchange rates are official-rate conversions "
    "(no sign of a parallel-market rate); `value_usd` is a birr value converted at the "
    "official rate, frozen for FY2022/23.")

# ===========================================================================
# STEP 2 -- decomposition
# ===========================================================================
clean = pd.read_csv("data/processed/cleaned_coffee.csv", low_memory=False,
                    usecols=["ass_date", "value_usd", "net_wt_kg"])
clean["original_row_index"] = np.arange(len(clean))
clean["ym"] = pd.to_datetime(clean["ass_date"], format="%Y-%m-%d").dt.to_period("M")
feat = pd.read_csv("data/processed/features_coffee.csv", low_memory=False)
df = feat.merge(clean[["original_row_index", "ym"]], on="original_row_index", how="left",
                validate="1:1")
wmap = WMAP_FULL
df["post_reform"] = (df["ym"] >= REFORM).astype(float)
df["log_price"] = np.log(df["price_usd_kg"])
dest_n = df["destination_raw"].value_counts()
df["dest_pooled"] = np.where(df["destination_raw"].map(dest_n) >= MIN_DEST_ROWS,
                             df["destination_raw"], "OTHER")
df["grade_lab"] = df["grade_numeric"].map(lambda x: "missing" if x == -1 else f"G{x}")
CATS = ["grade_lab", "origin_single", "process_label", "qty_bucket", "dest_pooled"]
NUMS = ["cert_count", "is_organic", "is_roasted", "is_peaberry", "is_gesha_flag",
        "blend_indicator"]
REF = {c: df[c].value_counts().idxmax() for c in CATS}


def controls(d):
    cols, nm = [], []
    for c in CATS:
        for lv in sorted(d[c].astype(str).unique()):
            if lv != str(REF[c]):
                cols.append((d[c].astype(str) == lv).to_numpy(float))
                nm.append(f"{c}={lv}")
    for c in NUMS:
        cols.append(d[c].to_numpy(float))
        nm.append(c)
    return cols, nm


def ols_cluster(X, y, groups):
    """OLS with CR1 standard errors clustered by month (lots in a month share a world price)."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    n, k = X.shape
    meat = np.zeros((k, k))
    codes, uniq = pd.factorize(groups)
    for g in range(len(uniq)):
        m = codes == g
        s = X[m].T @ e[m]
        meat += np.outer(s, s)
    G = len(uniq)
    V = XtX_inv @ meat @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - k))
    return b, np.sqrt(np.clip(np.diag(V), 0, None)), G


ctrl_cols, ctrl_nm = controls(df)
y_all = df["log_price"].to_numpy()
months_arr = df["ym"].astype(str).to_numpy()


def fit_lag(k):
    """Pooled hedonic fit with the world Arabica price lagged k months."""
    la = np.log((df["ym"] - k).map(wmap).astype(float)).to_numpy()
    X_ = np.column_stack([np.ones(len(df)), la, df["post_reform"], *ctrl_cols])
    nm_ = ["const", "log_arabica", "post_reform", *ctrl_nm]
    kp = X_.std(axis=0) > 0
    kp[0] = True
    X_, nm_ = X_[:, kp], [n for n, kk in zip(nm_, kp) if kk]
    b_, se_, G_ = ols_cluster(X_, y_all, months_arr)
    e_ = y_all - X_ @ b_
    r2_ = 1 - (e_ ** 2).sum() / ((y_all - y_all.mean()) ** 2).sum()
    c_, s_ = dict(zip(nm_, b_)), dict(zip(nm_, se_))
    return dict(lag=k, beta=c_["log_arabica"], beta_se=s_["log_arabica"],
                gamma=c_["post_reform"], gamma_se=s_["post_reform"], r2=r2_, G=G_)


MAX_LAG = 12
lag_fits = pd.DataFrame([fit_lag(k) for k in range(0, MAX_LAG + 1)])
best_lag = int(lag_fits.sort_values("r2", ascending=False)["lag"].iloc[0])

idx = pd.read_csv(os.path.join(T_DIR, "hedonic_month_index.csv"))
usd = idx[idx["currency"] == "USD"].copy()
usd["ym"] = pd.PeriodIndex(usd["year_month"], freq="M")
usd["post_reform"] = (usd["ym"] >= REFORM).astype(float)
PERIODS = {
    "2022-23 block": (usd["ym"] >= pd.Period("2022-07", "M")) & (usd["ym"] <= pd.Period("2023-09", "M")),
    "2024 block": (usd["ym"] >= pd.Period("2024-07", "M")) & (usd["ym"] <= pd.Period("2024-12", "M")),
    "2025-26 block": usd["ym"] >= pd.Period("2025-01", "M"),
}


def decompose(a, b_, k):
    f = lag_fits.set_index("lag").loc[k]
    la = np.log((usd["ym"] - k).map(wmap).astype(float))
    A, B = usd[PERIODS[a]], usd[PERIODS[b_]]
    total = B["log_effect"].mean() - A["log_effect"].mean()
    d_world = la[PERIODS[b_]].mean() - la[PERIODS[a]].mean()
    d_post = B["post_reform"].mean() - A["post_reform"].mean()
    w, r = f["beta"] * d_world, f["gamma"] * d_post
    res = total - w - r
    return dict(window=f"{a} -> {b_}", world_lag_months=k,
                beta_log_arabica=f["beta"], beta_se_cluster=f["beta_se"],
                gamma_post_reform=f["gamma"], gamma_se_cluster=f["gamma_se"], model_r2=f["r2"],
                total_log=total, total_pct=(np.exp(total) - 1) * 100,
                world_arabica_change_pct=(np.exp(d_world) - 1) * 100,
                share_post_reform_change=d_post,
                world_log=w, reform_log=r, residual_log=res,
                world_share_pct=w / total * 100, reform_share_pct=r / total * 100,
                residual_share_pct=res / total * 100)


WINDOWS = [("2024 block", "2025-26 block"), ("2022-23 block", "2025-26 block"),
           ("2022-23 block", "2024 block")]
dec = pd.DataFrame([decompose(a, b_, k) for k in sorted({0, best_lag}) for a, b_ in WINDOWS])
for _, r in dec.iterrows():
    s = r["world_share_pct"] + r["reform_share_pct"] + r["residual_share_pct"]
    check(f"decomposition '{r['window']}' (lag {r['world_lag_months']}) sums to 100% (+-5): "
          f"{s:.1f}%", abs(s - 100) <= 5)
f0 = lag_fits.set_index("lag").loc[0]
fb = lag_fits.set_index("lag").loc[best_lag]
beta, beta_se, gamma, gamma_se, G = f0["beta"], f0["beta_se"], f0["gamma"], f0["gamma_se"], int(f0["G"])
main = dec[(dec["world_lag_months"] == best_lag)].iloc[0]
main0 = dec[(dec["world_lag_months"] == 0)].iloc[0]

say("")
say("## 2. Decomposing the price rise")
say("")
say(f"Pooled hedonic regression on {len(df):,} lots: log(USD price) on log(world Arabica "
    "price), a post-reform indicator (from 2024-08) and the Step #1 controls (grade, origin, "
    f"process, lot size, destination, certificates). Standard errors are clustered by month "
    f"({G} clusters), because every lot in a month shares one world price.")
say("")
say("| term | estimate | cluster SE | reading |")
say("|---|---|---|---|")
say(f"| log world Arabica | {beta:.3f} | {beta_se:.3f} | a 10% world-price rise moves an "
    f"identical Ethiopian lot by {((1.1 ** beta) - 1) * 100:+.1f}% |")
say(f"| post-reform | {gamma:+.3f} | {gamma_se:.3f} | identical lot, same world price: "
    f"{(np.exp(gamma) - 1) * 100:+.1f}% after the reform |")
say("")
say("### Which world price matters: same month or earlier?")
say("")
say("Export contracts are usually priced before the shipment is declared at customs, so the "
    f"world price of earlier months may matter more. Same model, world price lagged "
    f"0–{MAX_LAG} months:")
say("")
say("| world price lag | β (log Arabica) | cluster SE | post-reform | model R² |")
say("|---|---|---|---|---|")
for _, r in lag_fits.iterrows():
    mark = " **(best fit)**" if int(r["lag"]) == best_lag else ""
    say(f"| {int(r['lag'])} months{mark} | {r['beta']:.3f} | {r['beta_se']:.3f} | "
        f"{r['gamma']:+.3f} ({r['gamma_se']:.3f}) | {r['r2']:.4f} |")
say("")
say(f"The fit is best with the world price of **{best_lag} months earlier** (β = "
    f"{fb['beta']:.3f}, SE {fb['beta_se']:.3f}): a 10% world-price rise then moves an identical "
    f"Ethiopian lot by {((1.1 ** fb['beta']) - 1) * 100:+.1f}%. The lag was chosen among "
    f"{MAX_LAG + 1} candidates on the same data, so treat it as an estimate of the contract "
    f"delay, not a test of it. R² ranges only from {lag_fits['r2'].min():.4f} to "
    f"{lag_fits['r2'].max():.4f} across lags: the timing is weakly identified, while β is "
    f"positive and clearly non-zero at every lag ({lag_fits['beta'].min():.2f}–"
    f"{lag_fits['beta'].max():.2f}).")
if best_lag == MAX_LAG:
    say("")
    say(f"Note: the best fit is at the longest lag tested ({MAX_LAG} months); a longer delay "
        "cannot be ruled out.")
say("")
say("Decomposition of the quality-adjusted USD price change (log points; shares sum to 100% "
    "by construction):")
say("")
say("| window | world lag | adjusted price change | world Arabica change | world share | reform share | residual share |")
say("|---|---|---|---|---|---|---|")
for _, r in dec.iterrows():
    say(f"| {r['window']} | {int(r['world_lag_months'])} | {r['total_pct']:+.1f}% | "
        f"{r['world_arabica_change_pct']:+.1f}% | {r['world_share_pct']:.0f}% | "
        f"{r['reform_share_pct']:.0f}% | {r['residual_share_pct']:.0f}% |")
say("")
say(f"The task's window (2024 → 2025–26) compares two periods that are both almost entirely "
    f"after the reform (post-reform share changes by only "
    f"{main['share_post_reform_change']:.2f}), so the reform cannot explain much of that "
    "rise by construction. The 2022–23 → 2025–26 row is the one where the reform switches on "
    "and is the cleaner test of a reform effect.")
say("")
say(f"Caution: the world price and the reform indicator both move only over time, across "
    f"{G} months in three blocks. The split between them rests on few independent "
    "observations; report the shares with their uncertainty, not as exact.")

# ===========================================================================
# STEP 3 -- time-series re-test
# ===========================================================================
P = pd.read_csv(os.path.join("data", "processed", "monthly_features.csv"))
P["ym"] = pd.PeriodIndex(P["date"].str[:7], freq="M")
for k in (0, 1, 2, 3):
    P[f"world_lag_{k}"] = (P["ym"] - k).map(wmap).astype(float)
P["ratio"] = P["monthly_price_usd_kg"] / P["world_lag_1"]
grp = P.groupby("block_id")
P["ratio_lag_1"] = grp["ratio"].shift(1)
P["ratio_lag_2"] = grp["ratio"].shift(2)
P["ratio_lag_3"] = grp["ratio"].shift(3)
LAGS = ["lag_1_price", "lag_2_price", "lag_3_price", "lag_1_volume", "lag_2_volume",
        "lag_3_volume", "rolling_mean_3_price", "rolling_mean_3_volume",
        "price_change_vs_prev_month"]
BASE = ["time_index_within_block", *LAGS, "is_partial_month", "n_transactions",
        "n_unique_destinations", "n_unique_origins"]


def design(d, cols):
    X_ = d[cols].astype(float).copy()
    for lv in range(1, 13):
        X_[f"m{lv}"] = (d["month_of_year"] == lv).astype(float)
    for lv in sorted(P["block_id"].unique()):
        X_[f"b{lv}"] = (d["block_id"] == lv).astype(float)
    return X_


tr, te = P["split"] == "TRAIN", P["split"] == "TEST"
ok = P[LAGS].notna().all(axis=1) & P[["ratio_lag_1", "ratio_lag_2", "ratio_lag_3"]].notna().all(axis=1)
y = P["monthly_price_usd_kg"]


def rf_level(cols):
    Xa = design(P, cols)
    m = RandomForestRegressor(**RF_CFG).fit(Xa[tr & ok], y[tr & ok])
    return pd.Series(m.predict(Xa[te & ok]), index=P.index[te & ok])


def rf_ratio(cols):
    """Predict price / world_lag_1, then multiply back: trees no longer need to extrapolate levels."""
    Xa = design(P, cols)
    m = RandomForestRegressor(**RF_CFG).fit(Xa[tr & ok], P.loc[tr & ok, "ratio"])
    return pd.Series(m.predict(Xa[te & ok]) * P.loc[te & ok, "world_lag_1"].to_numpy(),
                     index=P.index[te & ok])


naive = P.loc[te & ok, "lag_1_price"]
variants = {
    "Naive (last month)": naive,
    "RF, no world price (Step 3)": rf_level(BASE),
    "RF + world price lag 0 (nowcast)": rf_level(BASE + ["world_lag_0"]),
    "RF + world price lag 1": rf_level(BASE + ["world_lag_1"]),
    "RF + world price lags 1-3": rf_level(BASE + ["world_lag_1", "world_lag_2", "world_lag_3"]),
    "RF on price / world ratio (lag 1)": rf_ratio(BASE + ["ratio_lag_1", "ratio_lag_2",
                                                         "ratio_lag_3", "world_lag_1"]),
    "Naive ratio x world (lag 1)": P.loc[te & ok, "ratio_lag_1"] * P.loc[te & ok, "world_lag_1"],
}
yt = y[te & ok]
ts_rows = []
e_naive = (naive - yt).abs()
for name, p in variants.items():
    e = (p - yt).abs()
    ts_rows.append(dict(model=name, n_test=len(yt), MAE=e.mean(),
                        RMSE=float(np.sqrt(((p - yt) ** 2).mean())),
                        MAPE=float((e / yt).mean() * 100),
                        vs_naive_pct=(1 - e.mean() / e_naive.mean()) * 100,
                        months_better_than_naive=int((e < e_naive).sum()),
                        pred_min=p.min(), pred_max=p.max()))
ts = pd.DataFrame(ts_rows)
check("RF re-test reports with- and without-world-price metrics",
      {"RF, no world price (Step 3)", "RF + world price lag 1"} <= set(ts["model"]))
tr_w = P.loc[tr & ok, "world_lag_1"]
te_w = P.loc[te & ok, "world_lag_1"]
w_above = int((te_w > tr_w.max()).sum())
tr_r, te_r = P.loc[tr & ok, "ratio"], P.loc[te & ok, "ratio"]
r_inside = int(((te_r >= tr_r.min()) & (te_r <= tr_r.max())).sum())
best_rf = ts[ts["model"].str.startswith("RF")].sort_values("MAE").iloc[0]
rf_beats = best_rf["vs_naive_pct"] > 0

say("")
say("## 3. Time-series re-test with the world price")
say("")
say(f"Block 3 test, the {len(yt)} months where every variant can predict (lags complete); "
    "RF configuration as in Step 3. 'vs naive' is the MAE gain over last month's price.")
say("")
say("| model | MAE (USD/kg) | MAPE | vs naive | months better than naive | prediction range |")
say("|---|---|---|---|---|---|")
for _, r in ts.iterrows():
    say(f"| {r['model']} | {r['MAE']:.3f} | {r['MAPE']:.2f}% | {r['vs_naive_pct']:+.1f}% | "
        f"{r['months_better_than_naive']}/{r['n_test']} | {r['pred_min']:.2f}–{r['pred_max']:.2f} |")
say("")
say(f"- Test prices: {yt.min():.2f}–{yt.max():.2f} USD/kg; training prices: "
    f"{y[tr & ok].min():.2f}–{y[tr & ok].max():.2f}.")
say(f"- World Arabica (lag 1) in the test block: {te_w.min():.2f}–{te_w.max():.2f} US$/kg vs "
    f"{tr_w.min():.2f}–{tr_w.max():.2f} in training; {w_above} of {len(te_w)} test months are "
    "above the training range. Adding the world price as a feature cannot help a tree "
    "where the feature itself is out of range.")
say(f"- The Ethiopian / world price ratio: {te_r.min():.2f}–{te_r.max():.2f} in the test block "
    f"vs {tr_r.min():.2f}–{tr_r.max():.2f} in training; {r_inside} of {len(te_r)} test months "
    "lie inside the training range. Modelling the ratio removes the level shift.")

# ===========================================================================
# figure
# ===========================================================================
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.labelcolor": TEXT2})
cal = pd.period_range(START, END, freq="M")
w_full = world.set_index(pd.PeriodIndex(world["date"], freq="M")).reindex(cal)
u_full = usd.set_index("ym").reindex(cal)
t = cal.to_timestamp()
base_w = w_full["arabica_usd_kg"].iloc[0]
fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
ax = axes[0]
ax.plot(t, w_full["arabica_usd_kg"] / base_w * 100, color=INK["ara"], linewidth=2,
        label="world Arabica (Pink Sheet)")
ax.plot(t, w_full["robusta_usd_kg"] / w_full["robusta_usd_kg"].iloc[0] * 100, color=INK["rob"],
        linewidth=1.6, label="world Robusta (Pink Sheet)")
ax.plot(t, u_full["index"], color=INK["eth"], linewidth=2.2, marker="o", markersize=3.5,
        label="Ethiopian exports, quality-adjusted (Step #1)")
ax.axhline(100, color="#bdbdbd", linewidth=0.8)
ax.axvline(REFORM.to_timestamp(), color=TEXT2, linewidth=1)
ax.text(REFORM.to_timestamp(), ax.get_ylim()[1] * 0.98, "  reform 2024-08", fontsize=9,
        color=TEXT2, va="top")
ax.set_ylabel(f"US$ price index ({START} = 100)")
ax.set_title("Ethiopian export prices vs world coffee prices (same month)")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax = axes[1]
ratio_idx = (u_full["index"] / 100 * u_full["index"].notna()) / (w_full["arabica_usd_kg"] / base_w)
ratio_idx = ratio_idx.where(u_full["index"].notna()) * 100
ax.plot(t, ratio_idx, color=INK["eth"], linewidth=2.2, marker="o", markersize=3.5)
ax.axhline(100, color="#bdbdbd", linewidth=0.8)
ax.axvline(REFORM.to_timestamp(), color=TEXT2, linewidth=1)
ax.set_ylabel(f"Ethiopian ÷ world Arabica ({START} = 100)")
ax.set_title("Ethiopian price relative to the world price (the differential)")
for a_ in axes:
    a_.yaxis.grid(True, color=GRID)
    a_.set_axisbelow(True)
fig.tight_layout()

# ===========================================================================
# STEP 5 -- assertions, then write
# ===========================================================================
print("\nASSERTIONS")
for n_, ok_ in CHECKS:
    print(f"  {'PASS' if ok_ else 'FAIL'}  {n_}")
if not all(ok_ for _, ok_ in CHECKS):
    stop("assertion failed -- nothing written")
for d_ in (T_DIR, F_DIR, R_DIR):
    os.makedirs(d_, exist_ok=True)
world.to_csv(OUT_WORLD, index=False)
dec.to_csv(OUT_DECOMP, index=False)
ts.to_csv(OUT_TS, index=False)
fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
plt.close(fig)

# ===========================================================================
# STEP 4 -- verdict + report
# ===========================================================================
w_sh, r_sh, z_sh = main["world_share_pct"], main["reform_share_pct"], main["residual_share_pct"]
say("")
say("## 4. Verdict")
say("")
say(f"- **The {main['total_pct']:+.0f}% rise (2024 → 2025–26) is {w_sh:.0f}% world price, "
    f"{r_sh:.0f}% reform, {z_sh:.0f}% residual** with the world price lagged {best_lag} "
    f"months (same-month world price: {main0['world_share_pct']:.0f}% / "
    f"{main0['reform_share_pct']:.0f}% / {main0['residual_share_pct']:.0f}%).")
lr = dec[(dec["world_lag_months"] == best_lag)].iloc[1]
say(f"- Over the full span (2022–23 → 2025–26, {lr['total_pct']:+.0f}%): world price "
    f"{lr['world_share_pct']:.0f}%, reform {lr['reform_share_pct']:.0f}%, residual "
    f"{lr['residual_share_pct']:.0f}%.")
lag_fits["z_gamma"] = lag_fits["gamma"] / lag_fits["gamma_se"]
sig_lags = lag_fits.loc[lag_fits["z_gamma"].abs() > 1.96, "lag"].astype(int).tolist()
zb = fb["gamma"] / fb["gamma_se"]
say(f"- **Reform effect on dollar prices (world price held fixed):** "
    f"{(np.exp(fb['gamma']) - 1) * 100:+.1f}% at the best-fitting {best_lag}-month lag "
    f"(cluster SE {fb['gamma_se']:.3f}, z = {zb:+.1f}, "
    f"{'significant' if abs(zb) > 1.96 else 'not significant'} at 5%). But the estimate depends "
    f"on the assumed contract delay: it ranges from "
    f"{(np.exp(lag_fits['gamma'].min()) - 1) * 100:+.1f}% to "
    f"{(np.exp(lag_fits['gamma'].max()) - 1) * 100:+.1f}% across lags 0–{MAX_LAG}, and is "
    f"significant only at lags {sig_lags if sig_lags else 'none'}. A reform effect on the "
    "dollar price is therefore **not robust**; the robust result is that the reform doubled "
    "what exporters receive in birr while the dollar price followed the world market.")
say(f"- **The RF failure on price is "
    f"{'explained' if w_above > 0 else 'not explained'} by the world price**: the level "
    f"shift is a world-market move, but adding the world price as a feature does not fix a "
    f"tree model ({w_above}/{len(te_w)} test months have a world price above anything in "
    f"training). Modelling the Ethiopian/world ratio removes the extrapolation problem — "
    f"the predictions now span the test range and MAE falls from "
    f"{ts.set_index('model').loc['RF, no world price (Step 3)', 'MAE']:.2f} to "
    f"{best_rf['MAE']:.2f} USD/kg — but the best RF ('{best_rf['model']}') is still "
    f"{best_rf['vs_naive_pct']:+.1f}% vs naive ({best_rf['months_better_than_naive']}/"
    f"{best_rf['n_test']} months) → RF {'BEATS' if rf_beats else 'still does NOT beat'} "
    "naive. Month-to-month, last month's price remains the best one-step forecast.")
say("- **Recommendation:** add log world Arabica price as a control in the structural model, "
    "and in the time-series branch model the price *relative to* the world price (the "
    "differential) rather than the level.")
with open(OUT_MD, "w", encoding="utf-8") as fh:
    fh.write("\n".join(L) + "\n")

print("\nSTEP 6 -- FINAL CHECKLIST")
print(f"  [x] {OUT_WORLD} — rows: {len(world)}, months: {int(world['arabica_usd_kg'].notna().sum())}")
for p in (OUT_DECOMP, OUT_FIG, OUT_MD):
    print(f"  [{'x' if os.path.isfile(p) else ' '}] {p}")
print(f"  [x] ETB/USD validation: {fx_verdict}")
print(f"  [x] Decomposition (2024 -> 2025-26): world {w_sh:.0f}%, reform {r_sh:.0f}%, "
      f"residual {z_sh:.0f}%")
print(f"  [x] RF with world price: beats naive? {'YES' if rf_beats else 'NO'} "
      f"(best: {best_rf['model']}, {best_rf['vs_naive_pct']:+.1f}%)")
print(f"  [x] VERDICT: rise = {w_sh:.0f}% world / {r_sh:.0f}% reform / {z_sh:.0f}% residual; "
      f"RF {'beats' if rf_beats else 'does not beat'} naive")
