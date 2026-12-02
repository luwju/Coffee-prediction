"""Time-series branch, STEP 3 -- Random Forest vs 4 benchmarks on the monthly panel.

    python ts_step3_models.py

Inputs (read-only): data/monthly_features.csv, data/monthly_features_dedup.csv,
                    outputs/reports/step2_feature_report.txt
Outputs: outputs/tables/rf_results.csv, benchmark_results.csv, sensitivity_results.csv,
         rf_leakage_check.csv, outputs/figures/rf_vs_benchmarks.png,
         predictions_vs_actual.png, outputs/reports/step3_results.md
No ARIMA / LSTM / GRU: Step 1 found the longest unbroken run is 16 months.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
F_PRIMARY = os.path.join("data", "processed", "monthly_features.csv")
F_DEDUP = os.path.join("data", "processed", "monthly_features_dedup.csv")
F_STEP2 = os.path.join("outputs", "reports", "step2_feature_report.txt")
T_DIR, FIG_DIR, R_DIR = (os.path.join("outputs", d) for d in ("tables", "figures", "reports"))
OUT_RF = os.path.join(T_DIR, "rf_results.csv")
OUT_BM = os.path.join(T_DIR, "benchmark_results.csv")
OUT_SENS = os.path.join(T_DIR, "sensitivity_results.csv")
OUT_LEAK = os.path.join(T_DIR, "rf_leakage_check.csv")
OUT_FIG = os.path.join(FIG_DIR, "rf_vs_benchmarks.png")
OUT_FIG2 = os.path.join(FIG_DIR, "predictions_vs_actual.png")
OUT_MD = os.path.join(R_DIR, "step3_results.md")

TARGETS = {"price": "monthly_price_usd_kg", "volume": "monthly_volume_kg"}
UNIT = {"price": "USD/kg", "volume": "kg"}
RF_CFG = dict(n_estimators=200, max_depth=5, random_state=42)
LAG_COLS = ["lag_1_price", "lag_2_price", "lag_3_price", "lag_1_volume", "lag_2_volume",
            "lag_3_volume", "rolling_mean_3_price", "rolling_mean_3_volume",
            "price_change_vs_prev_month"]
NUM_SPEC = ["time_index_within_block", *LAG_COLS, "is_partial_month", "n_transactions",
            "n_unique_destinations", "n_unique_origins"]
CAT_SPEC = ["month_of_year", "block_id"]
# leakage-safe variant: counts known at forecast time (last month's), no block_id
NUM_SAFE = ["time_index_within_block", *LAG_COLS, "is_partial_month", "lag_1_n_transactions",
            "lag_1_n_unique_destinations", "lag_1_n_unique_origins"]
CAT_SAFE = ["month_of_year"]
BENCH = ["Naive", "Seasonal naive", "Moving average 3", "Global mean"]
RF_INK, BM_INK, TEXT2, GRID = "#257de0", "#9e9e9e", "#666666", "#e6e6e6"


def stop(msg):
    print(f"\nSTOP: {msg}")
    sys.exit(1)


# ---------------------------------------------------------------------------
# STEP 0 -- load and assert
# ---------------------------------------------------------------------------
print("STEP 0 -- LOAD AND ASSERT")
for p in (F_PRIMARY, F_DEDUP, F_STEP2):
    if not os.path.isfile(p):
        stop(f"missing input {p} -- run ts_step2_features.py first")
P = pd.read_csv(F_PRIMARY)
D = pd.read_csv(F_DEDUP)
SPLITS = {
    "primary": (P, P["split"] == "TRAIN", P["split"] == "TEST"),
    "A_no_2024": (P, P["block_id"] == 1, P["split"] == "TEST"),
    "B_dedup": (D, D["split"] == "TRAIN", D["split"] == "TEST"),
}
EXPECT = {"primary": (21, 15), "A_no_2024": (15, 15), "B_dedup": (21, 15)}
checks = []
for name, (df, tr, te) in SPLITS.items():
    checks.append((f"{name}: train = {EXPECT[name][0]} (got {int(tr.sum())}), "
                   f"test = {EXPECT[name][1]} (got {int(te.sum())})",
                   (int(tr.sum()), int(te.sum())) == EXPECT[name]))
for name, df in (("primary", P), ("dedup", D)):
    first = df["block_id"] != df["block_id"].shift(1)
    checks.append((f"{name}: no lag feature has a value where block_id changed",
                   bool(df.loc[first, LAG_COLS].isna().all().all())))
    checks.append((f"{name}: 2024 block is block_id 2",
                   set(df.loc[df["block_id"] == 2, "date"].str[:4]) == {"2024"}))
checks.append(("primary and dedup cover the same months",
               P["date"].tolist() == D["date"].tolist()))
for n_, ok in checks:
    print(f"  {'PASS' if ok else 'FAIL'}  {n_}")
if not all(ok for _, ok in checks):
    stop("STEP 0 assertion failed")


# ---------------------------------------------------------------------------
def design(df, num, cat):
    X = df[num].astype(float).copy()
    for c in cat:
        levels = range(1, 13) if c == "month_of_year" else sorted(P["block_id"].unique())
        for lv in levels:
            X[f"{c}={lv}"] = (df[c] == lv).astype(float)
    return X


def metrics(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = yhat - y
    ss_tot = ((y - y.mean()) ** 2).sum()
    return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                MAPE=float((np.abs(e) / y).mean() * 100),
                R2=float(1 - (e ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
                n_test_effective=int(len(y)))


def fit_rf(df, tr, te, target, num, cat):
    """RF on rows with a target and complete lag features. Returns (pred Series on test, n_train)."""
    col = TARGETS[target]
    ok = df[col].notna() & df[LAG_COLS].notna().all(axis=1)
    X = design(df, num, cat)
    trm, tem = tr & ok, te & ok
    m = RandomForestRegressor(**RF_CFG).fit(X[trm], df.loc[trm, col])
    return pd.Series(m.predict(X[tem]), index=df.index[tem]), int(trm.sum())


def benchmarks(df, tr, te, target):
    col = TARGETS[target]
    dates = pd.to_datetime(df["date"])
    by_date = dict(zip(dates, df[col]))
    out = {
        "Naive": df[f"lag_1_{target}"],
        "Seasonal naive": pd.Series([by_date.get(d - pd.DateOffset(years=1), np.nan)
                                     for d in dates], index=df.index),
        "Moving average 3": df[f"rolling_mean_3_{target}"],
        "Global mean": pd.Series(df.loc[tr, col].mean(), index=df.index),
    }
    return {k: v[te].dropna() for k, v in out.items()}


# ---------------------------------------------------------------------------
# STEPS 1-3 -- primary RF and benchmarks
# ---------------------------------------------------------------------------
print("\nSTEPS 1-3 -- RANDOM FOREST AND BENCHMARKS (primary split)")
df, tr, te = SPLITS["primary"]
rf_rows, bm_rows, common_rows, preds = [], [], [], {}
for t, col in TARGETS.items():
    rf_pred, n_tr = fit_rf(df, tr, te, t, NUM_SPEC, CAT_SPEC)
    y = df[col]
    rf_rows.append(dict(model="RandomForest", target=t, n_train=n_tr,
                        **metrics(y[rf_pred.index], rf_pred)))
    bms = benchmarks(df, tr, te, t)
    preds[t] = {"RandomForest": rf_pred, **bms}
    for b in BENCH:
        p = bms[b]
        bm_rows.append(dict(model=b, target=t, coverage=f"{len(p)}/{int(te.sum())}",
                            **metrics(y[p.index], p)))
    # fair comparison: the months every model can predict
    common = rf_pred.index
    for b in BENCH:
        common = common.intersection(bms[b].index)
    for name, p in preds[t].items():
        common_rows.append(dict(model=name, target=t, **metrics(y[common], p[common])))
    preds[t]["_common"] = common
rf_res, bm_res, cm_res = pd.DataFrame(rf_rows), pd.DataFrame(bm_rows), pd.DataFrame(common_rows)
pd.set_option("display.width", 160)
print(rf_res.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
print(bm_res.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

# naive vs RF on the RF months (seasonal naive does not cover them all, so pairwise)
pair = {}
for t, col in TARGETS.items():
    idx = preds[t]["RandomForest"].index.intersection(preds[t]["Naive"].index)
    y = df.loc[idx, col]
    e_rf = (preds[t]["RandomForest"][idx] - y).abs()
    e_nv = (preds[t]["Naive"][idx] - y).abs()
    pair[t] = dict(n=len(idx), rf_mae=e_rf.mean(), nv_mae=e_nv.mean(),
                   gain=(1 - e_rf.mean() / e_nv.mean()) * 100, wins=int((e_rf < e_nv).sum()))

# ---------------------------------------------------------------------------
# leakage check
# ---------------------------------------------------------------------------
leak_rows = []
for t, col in TARGETS.items():
    for label, num, cat in [("spec features (same-month counts, block_id)", NUM_SPEC, CAT_SPEC),
                            ("leakage-safe (lag-1 counts, no block_id)", NUM_SAFE, CAT_SAFE)]:
        p, n_tr = fit_rf(df, tr, te, t, num, cat)
        leak_rows.append(dict(variant=label, target=t, n_train=n_tr,
                              **metrics(df.loc[p.index, col], p)))
        if label.startswith("leakage-safe"):
            preds[t]["RF (leakage-safe)"] = p
leak = pd.DataFrame(leak_rows)

# ---------------------------------------------------------------------------
# STEP 4 -- sensitivity
# ---------------------------------------------------------------------------
print("\nSTEP 4 -- SENSITIVITY")
sens_rows, sens_pred = [], {}
for name, (sdf, s_tr, s_te) in SPLITS.items():
    for t, col in TARGETS.items():
        p, n_tr = fit_rf(sdf, s_tr, s_te, t, NUM_SPEC, CAT_SPEC)
        sens_pred[(name, t)] = p
        sens_rows.append(dict(split=name, target=t, n_train=n_tr,
                              **metrics(sdf.loc[p.index, col], p)))
sens = pd.DataFrame(sens_rows)
base = sens[sens.split == "primary"].set_index("target")
for m in ["MAE", "RMSE", "MAPE", "R2"]:
    sens[f"d_{m}_vs_primary"] = [r[m] - base.loc[r["target"], m] for _, r in sens.iterrows()]
sens["d_MAE_pct_vs_primary"] = [(r["MAE"] / base.loc[r["target"], "MAE"] - 1) * 100
                                for _, r in sens.iterrows()]
print(sens[["split", "target", "n_train", "MAE", "MAPE", "R2", "d_MAE_pct_vs_primary"]]
      .to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

# dedup: change in the series and in RF predictions
dd = {}
for t, col in TARGETS.items():
    idx = sens_pred[("primary", t)].index
    dd[t] = dict(
        series_pct=float(((D.loc[P["split"] == "TEST", col] / P.loc[P["split"] == "TEST", col])
                          - 1).mean() * 100),
        pred_pct=float(((sens_pred[("B_dedup", t)][idx] / sens_pred[("primary", t)][idx]) - 1)
                       .abs().mean() * 100),
        mae_pct=float(sens.loc[(sens.split == "B_dedup") & (sens.target == t),
                               "d_MAE_pct_vs_primary"].iloc[0]))
a24 = {t: float(sens.loc[(sens.split == "A_no_2024") & (sens.target == t),
                         "d_MAE_pct_vs_primary"].iloc[0]) for t in TARGETS}

# ---------------------------------------------------------------------------
# STEP 7 -- assertions (before anything is written)
# ---------------------------------------------------------------------------
print("\nSTEP 7 -- ASSERTIONS")
mcols = ["MAE", "RMSE", "MAPE", "R2"]
finite_bm = bm_res.groupby("model")[mcols].apply(lambda g: np.isfinite(g.to_numpy()).all())
a_checks = [
    ("RF metrics finite", bool(np.isfinite(rf_res[mcols].to_numpy()).all())),
    (f"at least 2 benchmarks with all-finite metrics ({int(finite_bm.sum())})",
     int(finite_bm.sum()) >= 2),
    ("n_test_effective > 0 for RF and all benchmarks",
     bool((rf_res.n_test_effective > 0).all() and (bm_res.n_test_effective > 0).all())),
    (f"rf_results has 2 rows ({len(rf_res)})", len(rf_res) == 2),
    (f"benchmark_results has 8 rows ({len(bm_res)})", len(bm_res) == 8),
    (f"sensitivity_results has 6 rows ({len(sens)})", len(sens) == 6),
    ("sensitivity metrics finite", bool(np.isfinite(sens[mcols].to_numpy()).all())),
]
for n_, ok in a_checks:
    print(f"  {'PASS' if ok else 'FAIL'}  {n_}")
if not all(ok for _, ok in a_checks):
    stop("STEP 7 assertion failed -- nothing written")

for d in (T_DIR, FIG_DIR, R_DIR):
    os.makedirs(d, exist_ok=True)
rf_res.to_csv(OUT_RF, index=False)
bm_res.to_csv(OUT_BM, index=False)
sens.to_csv(OUT_SENS, index=False)
leak.to_csv(OUT_LEAK, index=False)

# ---------------------------------------------------------------------------
# STEP 5 -- figures
# ---------------------------------------------------------------------------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.labelcolor": TEXT2})
order = ["RandomForest", *BENCH]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
for ax, t in zip(axes, TARGETS):
    sub = cm_res[cm_res.target == t].set_index("model").loc[order]
    vals = sub["MAPE"].to_numpy()
    ys = np.arange(len(order))[::-1]
    ax.barh(ys, vals, height=0.6, color=[RF_INK] + [BM_INK] * len(BENCH), linewidth=0)
    for yy, v in zip(ys, vals):
        ax.text(v + vals.max() * 0.015, yy, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_yticks(ys, order)
    ax.set_xlim(0, vals.max() * 1.2)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("test MAPE, % (lower is better)")
    ax.set_title(f"Monthly {t}")
n_common = len(preds["price"]["_common"])
fig.suptitle(f"Random Forest vs benchmarks on block 3 (the same {n_common} test months for "
             "every model)", x=0.01, ha="left", fontweight="bold", fontsize=11.5)
fig.tight_layout()
fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(2, 1, figsize=(9.5, 7), sharex=True)
test_dates = pd.to_datetime(df.loc[te, "date"])
for ax, t in zip(axes, TARGETS):
    col = TARGETS[t]
    scale = 1e6 if t == "volume" else 1
    ax.plot(test_dates, df.loc[te, col] / scale, color="#191919", linewidth=2, marker="o",
            markersize=5, label="actual")
    for name, ink, ls in [("RandomForest", RF_INK, "-"), ("Naive", "#f47230", "-")]:
        p = preds[t][name]
        ax.plot(pd.to_datetime(df.loc[p.index, "date"]), p / scale, color=ink, linewidth=2,
                linestyle=ls, marker="o", markersize=4, label=name)
    ax.set_ylabel(f"{t} ({'million kg' if t == 'volume' else 'USD/kg'})")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"Monthly {t}: actual vs one-month-ahead predictions (block 3)")
fig.tight_layout()
fig.savefig(OUT_FIG2, dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# STEP 6 -- report
# ---------------------------------------------------------------------------
def tbl(frame, cols, fmt):
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(fmt.get(c, str)(r[c]) for c in cols) + " |")
    return out


def num_fmt(t):
    if t == "volume":
        return lambda x: f"{x / 1e6:,.2f} M"
    return lambda x: f"{x:.3f}"


L = []
a = L.append
a("# Step 3 — Random Forest vs benchmarks (monthly aggregate branch)")
a("")
a("## 1. Setup")
a("")
a("| split | training rows | test rows | data |")
a("|---|---|---|---|")
a("| Primary | 21 (blocks 1 + 2: 2022-07..2023-09, 2024-07..2024-12) | 15 (block 3: 2025-07..2026-09) | all 28,529 records |")
a("| Sensitivity A | 15 (block 1 only, 2024 removed) | 15 | all records |")
a("| Sensitivity B | 21 | 15 | exact duplicates collapsed (27,181 records) |")
a("")
a("Rows whose lag features are undefined (the first 3 months of every block) are dropped "
  f"before fitting, so the RF trains on **{int(rf_res.n_train.iloc[0])} rows** and is scored on "
  f"**{int(rf_res.n_test_effective.iloc[0])} test months** (Sensitivity A: "
  f"{int(sens.loc[sens.split == 'A_no_2024', 'n_train'].iloc[0])} training rows). "
  "Each prediction is one month ahead: lags come from observed earlier months of the same block.")
a("")
a(f"RandomForestRegressor(n_estimators={RF_CFG['n_estimators']}, max_depth={RF_CFG['max_depth']}, "
  f"random_state={RF_CFG['random_state']}); price and volume fitted separately.")
a("Features (as specified): " + ", ".join(NUM_SPEC) + ", month_of_year (one-hot), block_id (one-hot).")
a("")
a("Benchmarks: Naive = last month in the block; Seasonal naive = same month one year earlier; "
  "Moving average 3 = mean of the previous 3 months in the block; Global mean = mean of the "
  "21 training months.")
a("")
a("## 2. Primary results")
a("")
for t in TARGETS:
    f_ = num_fmt(t)
    a(f"### {t.capitalize()} ({UNIT[t]})")
    a("")
    a("Each model on every test month it can predict (the spec's effective n):")
    a("")
    both = pd.concat([rf_res.assign(coverage=f"{int(rf_res.n_test_effective.iloc[0])}/15")
                      [rf_res.target == t], bm_res[bm_res.target == t]])
    a("\n".join(tbl(both, ["model", "coverage", "MAE", "RMSE", "MAPE", "R2"],
                    {"MAE": f_, "RMSE": f_, "MAPE": lambda x: f"{x:.2f}%",
                     "R2": lambda x: f"{x:+.3f}"})))
    a("")
    a(f"Same {len(preds[t]['_common'])} test months for every model (use this for comparisons):")
    a("")
    a("\n".join(tbl(cm_res[cm_res.target == t], ["model", "MAE", "RMSE", "MAPE", "R2"],
                    {"MAE": f_, "RMSE": f_, "MAPE": lambda x: f"{x:.2f}%",
                     "R2": lambda x: f"{x:+.3f}"})))
    a("")
    pr = pair[t]
    a(f"RF vs Naive on the {pr['n']} months both predict: MAE {f_(pr['rf_mae'])} vs "
      f"{f_(pr['nv_mae'])} ({pr['gain']:+.1f}% for RF); RF is closer in **{pr['wins']} of "
      f"{pr['n']}** months.")
    a("")
a("### Leakage check")
a("")
a("`n_transactions`, `n_unique_destinations` and `n_unique_origins` are counted in the month "
  "being predicted, so they are not known at forecast time. Volume is roughly transactions × "
  "lot size, which makes the same-month count a near-copy of the target. The leakage-safe "
  "variant replaces them with last month's counts and drops `block_id` (the test block is a "
  "level the model never sees in training).")
a("")
a("\n".join(tbl(leak, ["variant", "target", "MAE", "MAPE", "R2"],
                {"MAE": lambda x: f"{x:,.3f}" if x < 1e3 else f"{x / 1e6:,.2f} M",
                 "MAPE": lambda x: f"{x:.2f}%", "R2": lambda x: f"{x:+.3f}"})))
a("")
a("## 3. Sensitivity A — without the 2024 block")
a("")
a("\n".join(tbl(sens[sens.split.isin(["primary", "A_no_2024"])],
                ["split", "target", "n_train", "MAE", "MAPE", "R2", "d_MAE_pct_vs_primary"],
                {"MAE": lambda x: f"{x:,.3f}" if x < 1e3 else f"{x / 1e6:,.2f} M",
                 "MAPE": lambda x: f"{x:.2f}%", "R2": lambda x: f"{x:+.3f}",
                 "n_train": lambda x: str(int(x)),
                 "d_MAE_pct_vs_primary": lambda x: f"{x:+.1f}%"})))
a("")
for t in TARGETS:
    a(f"- {t}: removing 2024 {'raises' if a24[t] > 0 else 'lowers'} test MAE by "
      f"{abs(a24[t]):.1f}% → the 2024 block {'helps' if a24[t] > 0 else 'hurts'}.")
a("")
a("Removing the block also removes 3 of the 15 usable training rows, so part of any change is "
  "simply less data.")
a("")
a("## 4. Sensitivity B — exact duplicates collapsed")
a("")
a("\n".join(tbl(sens[sens.split.isin(["primary", "B_dedup"])],
                ["split", "target", "n_train", "MAE", "MAPE", "R2", "d_MAE_pct_vs_primary"],
                {"MAE": lambda x: f"{x:,.3f}" if x < 1e3 else f"{x / 1e6:,.2f} M",
                 "MAPE": lambda x: f"{x:.2f}%", "R2": lambda x: f"{x:+.3f}",
                 "n_train": lambda x: str(int(x)),
                 "d_MAE_pct_vs_primary": lambda x: f"{x:+.1f}%"})))
a("")
for t in TARGETS:
    a(f"- {t}: dedup changes the test-month series by {dd[t]['series_pct']:+.2f}% on average and "
      f"moves RF predictions by {dd[t]['pred_pct']:.2f}% → "
      f"{'**significant (>5%)**' if dd[t]['pred_pct'] > 5 else 'not significant (≤5%)'}.")
a("")
a("Note: the dedup targets are themselves lower (fewer kg), so MAE is compared against a "
  "different truth; MAPE is the fairer comparison for volume.")
a("")
a("## 5. Verdict")
a("")
pg, vg = pair["price"]["gain"], pair["volume"]["gain"]
safe = leak[leak.variant.str.startswith("leakage")].set_index("target")
spec = leak[leak.variant.str.startswith("spec")].set_index("target")
nv_c = cm_res[cm_res.model == "Naive"].set_index("target")


def gain_vs_naive(t, p):
    """% MAE gain of prediction p over Naive on the months both cover (positive = p better)."""
    idx = p.index.intersection(preds[t]["Naive"].index)
    y = df.loc[idx, TARGETS[t]]
    return (1 - (p[idx] - y).abs().mean() / (preds[t]["Naive"][idx] - y).abs().mean()) * 100


safe_vs_naive = {t: gain_vs_naive(t, preds[t]["RF (leakage-safe)"]) for t in TARGETS}
a(f"- **RF vs naive:** price {pg:+.1f}% MAE ({pair['price']['wins']}/{pair['price']['n']} months), "
  f"volume {vg:+.1f}% ({pair['volume']['wins']}/{pair['volume']['n']} months). Positive = RF better.")
a(f"- **Leakage-safe RF vs naive (same {pair['price']['n']} months):** price {safe_vs_naive['price']:+.1f}%, "
  f"volume {safe_vs_naive['volume']:+.1f}%.")
a(f"- **2024 block:** price {'helps' if a24['price'] > 0 else 'hurts'} ({a24['price']:+.1f}% MAE "
  f"without it), volume {'helps' if a24['volume'] > 0 else 'hurts'} ({a24['volume']:+.1f}%).")
a(f"- **Duplicates:** volume series {dd['volume']['series_pct']:+.2f}%, RF volume MAE "
  f"{dd['volume']['mae_pct']:+.1f}%, RF price MAE {dd['price']['mae_pct']:+.1f}%.")
beats = (safe_vs_naive["price"] > 0) and (safe_vs_naive["volume"] > 0)
any_beat = (safe_vs_naive["price"] > 0) or (safe_vs_naive["volume"] > 0)
if beats:
    verdict = ("KEEP RF as a secondary contribution: the leakage-safe RF beats the naive "
               "benchmark on both targets, with the small-sample caveat stated.")
elif any_beat:
    better = "price" if safe_vs_naive["price"] > 0 else "volume"
    verdict = (f"KEEP RF ONLY AS A DESCRIPTIVE SECONDARY RESULT: the leakage-safe RF beats naive "
               f"on {better} only; report the benchmark comparison, not a forecasting claim.")
else:
    verdict = ("DO NOT CLAIM RF AS A CONTRIBUTION: the leakage-safe RF does not beat the naive "
               "benchmark; report the benchmarks and the data limitation instead.")
tr_p = df.loc[tr, TARGETS["price"]]
te_p = df.loc[te, TARGETS["price"]]
n_above = int((te_p > tr_p.max()).sum())
rf_p = preds["price"]["RandomForest"]
a(f"- **Why RF fails on price:** every training price lies in {tr_p.min():.2f}–{tr_p.max():.2f} "
  f"USD/kg, and {n_above} of {len(te_p)} test months lie above that range "
  f"({te_p.min():.2f}–{te_p.max():.2f}). A tree ensemble averages training targets and cannot "
  f"predict outside them (its test predictions span {rf_p.min():.2f}–{rf_p.max():.2f}), so a "
  "level shift between blocks is invisible to it. Naive carries last month's level forward and "
  "wins by construction.")
spec_vs_naive_vol = gain_vs_naive("volume", preds["volume"]["RandomForest"])
a(f"- **Why RF looks good on volume:** with the specified same-month counts RF beats naive by "
  f"{spec_vs_naive_vol:+.1f}%, but with last month's counts it scores "
  f"{safe_vs_naive['volume']:+.1f}%. The apparent gain comes from `n_transactions` of the month "
  "being predicted, which is not available at forecast time.")
a("")
a(f"**Recommendation:** {verdict}")
a("")
a(f"With {pair['price']['n']} test months, a difference of a few percent is within noise; "
  "the month-by-month win count is the more honest summary.")
with open(OUT_MD, "w", encoding="utf-8") as fh:
    fh.write("\n".join(L) + "\n")

# ---------------------------------------------------------------------------
# STEP 8 -- checklist
# ---------------------------------------------------------------------------
print("\nSTEP 8 -- FINAL CHECKLIST")
for p in (OUT_RF, OUT_BM, OUT_SENS, OUT_FIG, OUT_MD):
    print(f"  [{'x' if os.path.isfile(p) else ' '}] {p}")
print(f"  [x] RF beats naive by {pg:+.1f}% on price, {vg:+.1f}% on volume (same months; "
      f"leakage-safe: {safe_vs_naive['price']:+.1f}% / {safe_vs_naive['volume']:+.1f}%)")
print(f"  [x] 2024 block: price {'helps' if a24['price'] > 0 else 'hurts'} by "
      f"{abs(a24['price']):.1f}%, volume {'helps' if a24['volume'] > 0 else 'hurts'} by "
      f"{abs(a24['volume']):.1f}%")
print(f"  [x] Duplicates: change volume by {dd['volume']['series_pct']:+.2f}%, change RF MAE by "
      f"{dd['volume']['mae_pct']:+.1f}% (volume) / {dd['price']['mae_pct']:+.1f}% (price)")
print(f"  [x] VERDICT: {verdict}")
