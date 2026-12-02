"""Exchange-rate audit and the 2024 currency-reform analysis.

    python fx_reform_analysis.py

Inputs (read-only): cleaned_coffee.csv (dates, ETB and USD values, all 28,529 rows)
                    features_coffee.csv (lot characteristics, 27,664 de-duplicated rows)
Outputs: outputs/tables/fx_monthly.csv          implied ETB/USD rate per month, regime
         outputs/tables/hedonic_month_index.csv quality-adjusted monthly price index
         outputs/tables/premiums_pre_post.csv   grade / origin / process premiums by regime
         outputs/figures/fx_regimes.png          rate, USD price, ETB price by month
         outputs/figures/premiums_pre_post.png   premiums before vs after the reform
         outputs/reports/fx_reform_report.md
Nothing is modified. No external data is used: the reform month is read off the data.

Method
  Hedonic time-dummy index: log(price) = month effect + grade + origin + process
  + lot size + destination + certificates/flags. exp(month effect) is the price of an
  identical lot in that month, relative to the first month, so changes in what was
  shipped (more Commercial grades, other buyers) are held fixed. OLS with HC1
  heteroskedasticity-robust standard errors, solved with numpy.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
T_DIR, F_DIR, R_DIR = (os.path.join("outputs", d) for d in ("tables", "figures", "reports"))
for d_ in (T_DIR, F_DIR, R_DIR):
    os.makedirs(d_, exist_ok=True)
INK = {"usd": "#257de0", "etb": "#f47230", "adj": "#191919", "band": "#b6d5f8"}
TEXT2, GRID = "#666666", "#e6e6e6"
MIN_DEST_ROWS = 30
LINES = []


def say(s=""):
    print(s)
    LINES.append(str(s))


def stop(msg):
    print(f"STOP: {msg}")
    sys.exit(1)


# ---------------------------------------------------------------------------
# 1. load and join
# ---------------------------------------------------------------------------
clean = pd.read_csv("data/processed/cleaned_coffee.csv", low_memory=False,
                    usecols=["ass_date", "value_etb", "value_usd", "net_wt_kg"])
if len(clean) != 28_529:
    stop(f"cleaned_coffee.csv has {len(clean):,} rows")
clean["original_row_index"] = np.arange(len(clean))
clean["dt"] = pd.to_datetime(clean["ass_date"], format="%Y-%m-%d")
clean["ym"] = clean["dt"].dt.to_period("M")
clean["rate"] = clean["value_etb"] / clean["value_usd"]

feat = pd.read_csv("data/processed/features_coffee.csv", low_memory=False)
df = feat.merge(clean[["original_row_index", "ym", "value_etb", "value_usd", "net_wt_kg",
                       "rate"]], on="original_row_index", how="left", validate="1:1")
if df["ym"].isna().any():
    stop("some feature rows did not join to cleaned_coffee.csv")
chk = np.allclose(df["price_usd_kg"], df["value_usd"] / df["net_wt_kg"], rtol=1e-9)
if not chk:
    stop("price_usd_kg in features_coffee.csv does not equal value_usd / net_wt_kg")
df["log_price_usd"] = np.log(df["price_usd_kg"])
df["log_price_etb"] = np.log(df["value_etb"] / df["net_wt_kg"])

# ---------------------------------------------------------------------------
# 2. exchange-rate audit (all 28,529 rows)
# ---------------------------------------------------------------------------
g = clean.groupby("ym")
fx = pd.DataFrame({
    "n_rows": g.size(),
    "implied_rate_weighted": g["value_etb"].sum() / g["value_usd"].sum(),
    "rate_median": g["rate"].median(),
    "rate_p05": g["rate"].quantile(0.05),
    "rate_p95": g["rate"].quantile(0.95),
    "n_distinct_rates_4dp": g["rate"].apply(lambda s: s.round(4).nunique()),
    "usd_per_kg": g["value_usd"].sum() / g["net_wt_kg"].sum(),
    "etb_per_kg": g["value_etb"].sum() / g["net_wt_kg"].sum(),
})
fx["mom_rate_change_pct"] = fx["implied_rate_weighted"].pct_change() * 100
# regimes, read off the data
fixed = fx["n_distinct_rates_4dp"] == 1
jump = fx["mom_rate_change_pct"]
reform = jump.idxmax()                                   # the largest one-month devaluation
fx["regime"] = np.where(fixed, "R1 fixed rate",
                        np.where(fx.index < reform, "R2 managed rate", "R3 post-reform"))
fx.index.name = "year_month"
fx.reset_index().assign(year_month=lambda x: x["year_month"].astype(str)) \
    .to_csv(os.path.join(T_DIR, "fx_monthly.csv"), index=False)

say("# Exchange-rate audit and the 2024 currency reform")
say("")
say("## 1. How USD values were produced")
say("")
say("`value_usd` in the source sheet is `value_etb` divided by an exchange rate, so the rate "
    "can be recovered for every row (ETB value / USD value).")
say("")
r1 = fx[fx["regime"] == "R1 fixed rate"]
r2 = fx[fx["regime"] == "R2 managed rate"]
r3 = fx[fx["regime"] == "R3 post-reform"]
say("| regime | months | rate behaviour | weighted ETB per USD |")
say("|---|---|---|---|")
say(f"| R1 fixed rate | {r1.index.min()} – {r1.index.max()} ({len(r1)}) | one rate on every row "
    f"({r1['rate_median'].iloc[0]:.4f}) | {r1['implied_rate_weighted'].min():.2f} |")
say(f"| R2 managed rate | {r2.index.min()} – {r2.index.max()} ({len(r2)}) | varies by row | "
    f"{r2['implied_rate_weighted'].min():.2f} – {r2['implied_rate_weighted'].max():.2f} |")
say(f"| R3 post-reform | {r3.index.min()} – {r3.index.max()} ({len(r3)}) | varies by row | "
    f"{r3['implied_rate_weighted'].min():.2f} – {r3['implied_rate_weighted'].max():.2f} |")
say("")
say(f"The reform month is identified from the data as the largest one-month change in the "
    f"implied rate: **{reform}**, when the rate moved from "
    f"{fx['implied_rate_weighted'].shift(1)[reform]:.2f} to "
    f"{fx.loc[reform, 'implied_rate_weighted']:.2f} ETB/USD "
    f"({jump[reform]:+.1f}%). The month before ({reform - 1}) already shows rows converted at "
    f"{fx.loc[reform - 1, 'rate_p05']:.1f}–{fx.loc[reform - 1, 'rate_p95']:.1f} (5th–95th "
    "percentile), so the change began inside that month.")
say("")
say(f"In R1 every one of {int(r1['n_rows'].sum()):,} rows uses the same rate. Over 12 months "
    "a market rate would drift, so in this period USD is a bookkeeping conversion, not a "
    "price observed in dollars; USD price movements in R1 are ETB price movements.")
wide = fx[(fx["rate_p95"] / fx["rate_median"] - 1) > 0.05]
if len(wide):
    say("")
    say(f"In {len(wide)} months the 95th-percentile row rate is more than 5% above the "
        "median (" + ", ".join(str(i) for i in wide.index) + "): within one month some "
        "consignments are converted at a noticeably weaker birr. This could be the rate at "
        "contract date rather than declaration date, or a data-entry effect; it is reported, "
        "not corrected.")

# ---------------------------------------------------------------------------
# 3. hedonic time-dummy index
# ---------------------------------------------------------------------------
dest_n = df["destination_raw"].value_counts()
df["dest_pooled"] = np.where(df["destination_raw"].map(dest_n) >= MIN_DEST_ROWS,
                             df["destination_raw"], "OTHER")
df["grade_lab"] = df["grade_numeric"].map(lambda x: "missing" if x == -1 else f"G{x}")
CATS = ["grade_lab", "origin_single", "process_label", "qty_bucket", "dest_pooled"]
NUMS = ["cert_count", "is_organic", "is_roasted", "is_peaberry", "is_gesha_flag",
        "blend_indicator"]
REF = {c: df[c].value_counts().idxmax() for c in CATS}      # most common level = reference


def design(d, with_month=True, months=None):
    cols, names = [np.ones(len(d))], ["const"]
    if with_month:
        for m in months[1:]:
            cols.append((d["ym"] == m).to_numpy(float))
            names.append(f"month={m}")
    for c in CATS:
        for lv in sorted(d[c].astype(str).unique()):
            if lv == str(REF[c]):
                continue
            cols.append((d[c].astype(str) == lv).to_numpy(float))
            names.append(f"{c}={lv}")
    for c in NUMS:
        cols.append(d[c].to_numpy(float))
        names.append(c)
    X = np.column_stack(cols)
    keep = X.std(axis=0) > 0
    keep[0] = True
    return X[:, keep], [n for n, k in zip(names, keep) if k]


def ols_hc1(X, y):
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    n, k = X.shape
    meat = (X * (e ** 2)[:, None]).T @ X
    V = XtX_inv @ meat @ XtX_inv * n / (n - k)
    r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b, np.sqrt(np.clip(np.diag(V), 0, None)), r2


months = sorted(df["ym"].unique())
X, names = design(df, months=months)
idx_rows = []
fits = {}
for cur in ("usd", "etb"):
    yv = df[f"log_price_{cur}"].to_numpy()
    ok = np.isfinite(yv)                       # value_etb is missing on 1 row
    if (~ok).any():
        say(f"\n({int((~ok).sum())} row(s) without a finite {cur.upper()} price left out of the "
            f"{cur.upper()} fit)")
    b, se, r2 = ols_hc1(X[ok], yv[ok])
    fits[cur] = (b, se, r2)
    coef = dict(zip(names, b))
    secs = dict(zip(names, se))
    for m in months:
        k = f"month={m}"
        c, s = (coef[k], secs[k]) if k in coef else (0.0, 0.0)
        idx_rows.append(dict(year_month=str(m), currency=cur.upper(), log_effect=c, se=s,
                             index=np.exp(c) * 100, lo95=np.exp(c - 1.96 * s) * 100,
                             hi95=np.exp(c + 1.96 * s) * 100))
idx = pd.DataFrame(idx_rows)
raw = df.groupby("ym").apply(lambda x: x["value_usd"].sum() / x["net_wt_kg"].sum(),
                             include_groups=False)
raw_etb = df.groupby("ym").apply(lambda x: x["value_etb"].sum() / x["net_wt_kg"].sum(),
                                 include_groups=False)
idx["raw_index"] = np.nan
for cur, series in (("USD", raw), ("ETB", raw_etb)):
    m_ = idx["currency"] == cur
    idx.loc[m_, "raw_index"] = [series[pd.Period(p)] / series.iloc[0] * 100
                                for p in idx.loc[m_, "year_month"]]
idx["regime"] = idx["year_month"].map(lambda p: fx.loc[pd.Period(p), "regime"])
idx.to_csv(os.path.join(T_DIR, "hedonic_month_index.csv"), index=False)

usd = idx[idx.currency == "USD"].set_index("year_month")
etb = idx[idx.currency == "ETB"].set_index("year_month")


def period_mean(frame, regime, col):
    return frame.loc[frame["regime"] == regime, col].mean()


say("")
say("## 2. Was the 2024 dip real, or a change in what was shipped?")
say("")
say(f"Hedonic time-dummy regression on {len(df):,} de-duplicated lots (R² = "
    f"{fits['usd'][2]:.3f} in USD). Controls: grade, origin, process, lot size, destination "
    f"(levels under {MIN_DEST_ROWS} rows pooled), certificates and variety flags. The index is "
    f"the price of an identical lot relative to {months[0]} (= 100).")
say("")
say("| regime | raw USD index | quality-adjusted USD index | raw ETB index | adjusted ETB index |")
say("|---|---|---|---|---|")
for reg in ("R1 fixed rate", "R2 managed rate", "R3 post-reform"):
    say(f"| {reg} | {period_mean(usd, reg, 'raw_index'):.1f} | "
        f"{period_mean(usd, reg, 'index'):.1f} | {period_mean(etb, reg, 'raw_index'):.1f} | "
        f"{period_mean(etb, reg, 'index'):.1f} |")
say("")
blk2 = [str(p) for p in months if str(p).startswith("2024")]
blk1 = [str(p) for p in months if str(p) < "2023-10"]
blk3 = [str(p) for p in months if str(p) >= "2025"]
d_raw = (usd.loc[blk2, "raw_index"].mean() / usd.loc[blk1, "raw_index"].mean() - 1) * 100
d_adj = (usd.loc[blk2, "index"].mean() / usd.loc[blk1, "index"].mean() - 1) * 100
share = d_adj / d_raw * 100 if d_raw else float("nan")
say(f"From the 2022–23 block to the 2024 block, the raw USD price changes by **{d_raw:+.1f}%** "
    f"and the quality-adjusted price by **{d_adj:+.1f}%**. ")
if abs(d_adj) >= 0.5 * abs(d_raw):
    say(f"Most of the dip ({share:.0f}%) survives the adjustment: identical lots really sold "
        "for fewer dollars, so it is not explained by a shift towards cheaper grades, origins "
        "or buyers.")
else:
    say(f"Only {share:.0f}% of the dip survives the adjustment: most of it is a change in the "
        "mix of lots shipped (grades, origins, buyers), not a lower price for the same lot.")
d3 = (usd.loc[blk3, "index"].mean() / usd.loc[blk2, "index"].mean() - 1) * 100
say(f"From the 2024 block to 2025–26 the adjusted USD price rises by {d3:+.1f}%.")
say("")
e_r3 = (etb.loc[blk2, "index"].mean() / etb.loc[blk1, "index"].mean() - 1) * 100
say(f"In birr the same comparison is {e_r3:+.1f}%: the reform roughly doubled what exporters "
    "receive in ETB per kg while the dollar price of an identical lot "
    f"{'fell' if d_adj < 0 else 'rose'}.")

# ---------------------------------------------------------------------------
# 4. did the pricing STRUCTURE change after the reform?
# ---------------------------------------------------------------------------
pre = df[df["ym"] < reform]
post = df[df["ym"] >= reform]
prem_rows = []
for label, d_ in (("pre-reform", pre), ("post-reform", post)):
    ms = sorted(d_["ym"].unique())
    Xp, nm = design(d_, months=ms)
    b, se, r2 = ols_hc1(Xp, d_["log_price_usd"].to_numpy())
    for n_, bb, ss in zip(nm, b, se):
        var = n_.split("=")[0]
        if var in ("grade_lab", "origin_single", "process_label", "qty_bucket"):
            lots = int((d_[var].astype(str) == n_.split("=", 1)[1]).sum())
            prem_rows.append(dict(period=label, term=n_, log_coef=bb, se=ss,
                                  premium_pct=(np.exp(bb) - 1) * 100, lots=lots, r2=r2))
prem = pd.DataFrame(prem_rows)
wide_p = prem.pivot(index="term", columns="period",
                    values=["log_coef", "se", "premium_pct", "lots"])
both = wide_p.dropna()
MIN_TERM_LOTS = 30
thin = both[(both[("lots", "pre-reform")] < MIN_TERM_LOTS)
            | (both[("lots", "post-reform")] < MIN_TERM_LOTS)].index.tolist()
both = both.drop(index=thin)
diff = both[("log_coef", "post-reform")] - both[("log_coef", "pre-reform")]
dse = np.sqrt(both[("se", "post-reform")] ** 2 + both[("se", "pre-reform")] ** 2)
cmp_ = pd.DataFrame({
    "term": both.index,
    "lots_pre": both[("lots", "pre-reform")].astype(int).to_numpy(),
    "lots_post": both[("lots", "post-reform")].astype(int).to_numpy(),
    "premium_pre_pct": both[("premium_pct", "pre-reform")].to_numpy(),
    "premium_post_pct": both[("premium_pct", "post-reform")].to_numpy(),
    "change_log": diff.to_numpy(), "z": (diff / dse).to_numpy()})
cmp_["significant_5pct"] = cmp_["z"].abs() > 1.96
cmp_.to_csv(os.path.join(T_DIR, "premiums_pre_post.csv"), index=False)

say("")
say("## 3. Did the pricing structure change after the reform?")
say("")
say(f"The hedonic model is refitted separately before ({len(pre):,} lots, "
    f"{pre['ym'].min()}–{pre['ym'].max()}) and after ({len(post):,} lots, "
    f"{post['ym'].min()}–{post['ym'].max()}) the reform. Premiums are relative to the most "
    "common level: " + ", ".join(f"{lab} = {REF[c]}" for c, lab in
                                   (("grade_lab", "grade"), ("origin_single", "origin"),
                                    ("process_label", "process"), ("qty_bucket", "lot size")))
    + f". Levels with fewer than {MIN_TERM_LOTS} lots in either period are not compared"
    + (f" ({', '.join(t.split('=')[1] for t in thin)})" if thin else "") + ".")
say("")
grade_tbl = cmp_[cmp_["term"].str.startswith("grade_lab")].copy()
grade_tbl["order"] = grade_tbl["term"].str.extract(r"G(\d)").astype(float).fillna(9)[0]
grade_tbl = grade_tbl.sort_values("order")
say("| term | premium before | premium after | change significant at 5%? |")
say("|---|---|---|---|")
for _, r in grade_tbl.iterrows():
    say(f"| {r['term'].split('=')[1]} | {r['premium_pre_pct']:+.1f}% | "
        f"{r['premium_post_pct']:+.1f}% | {'yes' if r['significant_5pct'] else 'no'} (z = {r['z']:+.1f}) |")
others = cmp_[~cmp_["term"].str.startswith("grade_lab")]
n_sig = int(others["significant_5pct"].sum())
say("")
say(f"Of the {len(others)} origin, process and lot-size premiums estimated in both periods, "
    f"{n_sig} change significantly at 5%. The largest moves:")
say("")
say("| term | lots before / after | before | after | z |")
say("|---|---|---|---|---|")
for _, r in others.reindex(others["z"].abs().sort_values(ascending=False).index).head(8).iterrows():
    say(f"| {r['term']} | {r['lots_pre']:,} / {r['lots_post']:,} | {r['premium_pre_pct']:+.1f}% | "
        f"{r['premium_post_pct']:+.1f}% | {r['z']:+.1f} |")
say("")
say(f"With {len(cmp_)} comparisons, about {0.05 * len(cmp_):.0f} would cross |z| > 1.96 by "
    "chance alone; treat isolated significant terms with care.")

# ---------------------------------------------------------------------------
# 5. figures
# ---------------------------------------------------------------------------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.labelcolor": TEXT2})
# reindex to the full calendar so empty months are NaN: lines break at the data gaps
cal = pd.period_range(fx.index.min(), fx.index.max(), freq="M")
fx = fx.reindex(cal)
usd = usd.reindex([str(p) for p in cal])
etb = etb.reindex([str(p) for p in cal])
t = fx.index.to_timestamp()
fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
ax = axes[0]
ax.fill_between(t, fx["rate_p05"], fx["rate_p95"], color=INK["band"], linewidth=0,
                label="5th–95th percentile of row rates")
ax.plot(t, fx["implied_rate_weighted"], color=INK["usd"], linewidth=2, marker="o",
        markersize=4, label="value-weighted rate")
ax.axvline(reform.to_timestamp(), color=TEXT2, linewidth=1)
ax.text(reform.to_timestamp(), ax.get_ylim()[1] * 0.97, f"  reform month {reform}",
        fontsize=9, color=TEXT2, va="top")
ax.set_ylabel("ETB per USD")
ax.set_title("Implied exchange rate in the customs records")
ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.85))
ax = axes[1]
ax.plot(pd.PeriodIndex(usd.index, freq="M").to_timestamp(), usd["raw_index"], color=TEXT2,
        linewidth=1.6, marker="o", markersize=3.5, label="raw (mix changes included)")
ax.plot(pd.PeriodIndex(usd.index, freq="M").to_timestamp(), usd["index"], color=INK["usd"],
        linewidth=2.2, marker="o", markersize=4, label="quality-adjusted (same lot)")
ax.fill_between(pd.PeriodIndex(usd.index, freq="M").to_timestamp(), usd["lo95"], usd["hi95"],
                color=INK["band"], linewidth=0, alpha=0.7)
ax.axhline(100, color="#bdbdbd", linewidth=0.8)
ax.axvline(reform.to_timestamp(), color=TEXT2, linewidth=1)
ax.set_ylabel(f"USD price index ({months[0]} = 100)")
ax.set_title("Dollar price of coffee exports")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax = axes[2]
ax.plot(pd.PeriodIndex(etb.index, freq="M").to_timestamp(), etb["index"], color=INK["etb"],
        linewidth=2.2, marker="o", markersize=4, label="quality-adjusted (same lot)")
ax.axhline(100, color="#bdbdbd", linewidth=0.8)
ax.axvline(reform.to_timestamp(), color=TEXT2, linewidth=1)
ax.set_ylabel(f"ETB price index ({months[0]} = 100)")
ax.set_title("Birr price of coffee exports")
ax.legend(frameon=False, fontsize=9, loc="upper left")
for a_ in axes:
    a_.yaxis.grid(True, color=GRID)
    a_.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(F_DIR, "fx_regimes.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.2))
ys = np.arange(len(grade_tbl))[::-1]
for y_, (_, r) in zip(ys, grade_tbl.iterrows()):
    ax.plot([r["premium_pre_pct"], r["premium_post_pct"]], [y_, y_], color="#cfcfcf",
            linewidth=2, zorder=1)
ax.scatter(grade_tbl["premium_pre_pct"], ys, s=60, color=INK["usd"], zorder=2,
           edgecolor="white", linewidth=1.5, label="before reform")
ax.scatter(grade_tbl["premium_post_pct"], ys, s=60, color=INK["etb"], zorder=2,
           edgecolor="white", linewidth=1.5, label="after reform")
ax.set_yticks(ys, [r.split("=")[1] for r in grade_tbl["term"]])
ax.axvline(0, color="#bdbdbd", linewidth=0.8)
ax.set_xlabel(f"USD price premium vs grade {str(REF['grade_lab'])}, % (same origin, "
              "process, size, buyer)")
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, fontsize=9, loc="lower right")
ax.set_title("Grade premiums before and after the currency reform")
fig.tight_layout()
fig.savefig(os.path.join(F_DIR, "premiums_pre_post.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

say("")
say("## 4. Files")
say("")
for f in ["outputs/tables/fx_monthly.csv", "outputs/tables/hedonic_month_index.csv",
          "outputs/tables/premiums_pre_post.csv", "outputs/figures/fx_regimes.png",
          "outputs/figures/premiums_pre_post.png"]:
    say(f"- `{f}`")
say("")
say("Caveats: the reform month is identified from the data alone; no external exchange-rate "
    "series or world coffee price is used yet, so a dollar-price change after the reform can "
    "still reflect world market moves. Adding the world arabica price is the next step.")
with open(os.path.join(R_DIR, "fx_reform_report.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(LINES) + "\n")
print("\nwrote outputs/reports/fx_reform_report.md")
