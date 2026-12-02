"""Time-series branch, STEP 2 -- monthly feature matrix (primary + dedup variant).

    python ts_step2_features.py

Inputs (read-only): cleaned_coffee.csv, data/monthly_aggregated.csv (Step 1)
Outputs           : data/monthly_features.csv          (all 28,529 records)
                    data/monthly_features_dedup.csv    (exact duplicates collapsed to one copy)
                    outputs/reports/step2_feature_report.txt

Design (every choice is written to the report):
  * Only months WITH data become rows; the three blocks found in Step 1 are kept apart.
      block 1 = 2022-07..2023-09, block 2 = 2024-07..2024-12, block 3 = 2025-07..2026-10
  * 2026-10 is dropped: it covers 1-10 October only, so its price and volume are not
    a month's outcome. This makes the test block 15 months (2025-07..2026-09).
  * Split: TRAIN = blocks 1+2 (21 rows), TEST = block 3 (15 rows).
  * Every lag / rolling / change feature uses PAST months of the SAME block only:
      lag_k            = value k months earlier in the block (NaN for the first k rows)
      rolling_mean_3_* = mean of lag_1..lag_3 (the current month is NOT included)
      price_change_vs_prev_month = lag_1_price - lag_2_price (last month's change)
  * n_transactions / n_unique_destinations / n_unique_origins are the SAME-month counts
    the Step 3 spec names. They are only known once the month is over, so lag_1_ versions
    are also provided for a leakage-safe comparison.
  * Dedup: cleaned_coffee.csv flags EVERY copy of an exact duplicate (keep=False). The
    dedup variant keeps the first copy of each group, using the cleaning step's own key
    (ass_date, brand, value_usd, net_wt_kg, destination).
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(HERE)
sys.path.insert(0, os.path.join(HERE, "src", "models"))
sys.path.insert(0, os.path.join(HERE, "src", "features"))
import build_features as bf  # noqa: E402

CLEAN = "data/processed/cleaned_coffee.csv"
STEP1 = os.path.join("data", "processed", "monthly_aggregated.csv")
OUT_PRIMARY = os.path.join("data", "processed", "monthly_features.csv")
OUT_DEDUP = os.path.join("data", "processed", "monthly_features_dedup.csv")
OUT_REPORT = os.path.join("outputs", "reports", "step2_feature_report.txt")
EXACT_KEY = ["ass_date", "brand", "value_usd", "net_wt_kg", "destination"]
DROP_MONTHS = ["2026-10"]                       # partial: 1-10 October only
TEST_BLOCK = 3
LAGS = (1, 2, 3)

LINES = []


def say(msg=""):
    print(msg)
    LINES.append(str(msg))


def head(t):
    say("")
    say("=" * 78)
    say(t)
    say("=" * 78)


def stop(msg):
    say(f"STOP: {msg}")
    sys.exit(1)


def aggregate(df):
    """Same aggregation as ts_step1_aggregate.py, on months with data only."""
    U = df["brand"].astype(str).str.upper()
    mat = np.column_stack([U.str.contains(bf.origin_pattern(n, b), regex=True, na=False)
                           .to_numpy() for n, b in bf.BASE_ORIGIN_PATTERNS]).astype(int)
    n_orig = mat.sum(axis=1)
    lab = np.array(["BLEND"] * len(df), dtype=object)
    lab[n_orig == 0] = "NONE"
    one = n_orig == 1
    lab[one] = np.array(bf.ORIGIN_NAMES, dtype=object)[np.argmax(mat[one], axis=1)]
    df = df.assign(origin_single=lab, destination_raw=df["destination"].astype(str),
                   ym=pd.to_datetime(df["ass_date"], format="%Y-%m-%d").dt.to_period("M"))
    g = df.groupby("ym")
    out = pd.DataFrame({
        "value_usd": g["value_usd"].sum(),
        "monthly_volume_kg": g["net_wt_kg"].sum(),
        "n_transactions": g.size(),
        "n_unique_destinations": g["destination_raw"].nunique(),
        "n_unique_origins": df[df["origin_single"] != "NONE"].groupby("ym")["origin_single"]
        .nunique()})
    out["monthly_price_usd_kg"] = out["value_usd"] / out["monthly_volume_kg"]
    out["n_unique_origins"] = out["n_unique_origins"].fillna(0).astype(int)
    out["first_day"] = g["ass_date"].min()
    out["last_day"] = g["ass_date"].max()
    return out.drop(columns="value_usd")


def features(agg):
    m = agg.copy()
    m.index.name = "ym"
    m = m.reset_index().sort_values("ym")
    # blocks = runs of consecutive calendar months
    gap = m["ym"].astype("int64").diff().fillna(1) != 1
    gap.iloc[0] = True                                    # first month opens block 1
    m["block_id"] = gap.cumsum().astype(int)
    # a month is partial when a data extract cut it: only possible at a block edge.
    # first month of a block that starts after day 5, or last month that ends before
    # day (days_in_month - 5). Mid-block months with few trading days are real activity.
    first_d = pd.to_datetime(m["first_day"]).dt.day
    last_d = pd.to_datetime(m["last_day"]).dt.day
    days = m["ym"].dt.days_in_month
    is_first = m["block_id"] != m["block_id"].shift(1)
    is_last = m["block_id"] != m["block_id"].shift(-1)
    m["is_partial_month"] = ((is_first & (first_d > 5)) | (is_last & (last_d < days - 5))
                             ).astype(int)
    m["date"] = m["ym"].dt.to_timestamp().dt.strftime("%Y-%m-%d")
    m = m[~m["ym"].astype(str).isin(DROP_MONTHS)].copy()
    m["month_of_year"] = m["ym"].dt.month
    m["time_index_within_block"] = m.groupby("block_id").cumcount() + 1
    grp = m.groupby("block_id")
    for k in LAGS:
        m[f"lag_{k}_price"] = grp["monthly_price_usd_kg"].shift(k)
        m[f"lag_{k}_volume"] = grp["monthly_volume_kg"].shift(k)
    m["rolling_mean_3_price"] = m[[f"lag_{k}_price" for k in LAGS]].mean(axis=1, skipna=False)
    m["rolling_mean_3_volume"] = m[[f"lag_{k}_volume" for k in LAGS]].mean(axis=1, skipna=False)
    m["price_change_vs_prev_month"] = m["lag_1_price"] - m["lag_2_price"]
    for c in ["n_transactions", "n_unique_destinations", "n_unique_origins"]:
        m[f"lag_1_{c}"] = grp[c].shift(1)
    m["split"] = np.where(m["block_id"] == TEST_BLOCK, "TEST", "TRAIN")
    cols = ["date", "block_id", "split", "month_of_year", "time_index_within_block",
            "is_partial_month", "monthly_price_usd_kg", "monthly_volume_kg",
            *[f"lag_{k}_price" for k in LAGS], *[f"lag_{k}_volume" for k in LAGS],
            "rolling_mean_3_price", "rolling_mean_3_volume", "price_change_vs_prev_month",
            "n_transactions", "n_unique_destinations", "n_unique_origins",
            "lag_1_n_transactions", "lag_1_n_unique_destinations", "lag_1_n_unique_origins"]
    return m[cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
head("STEP 2 -- MONTHLY FEATURE MATRIX")
clean = pd.read_csv(CLEAN, low_memory=False)
if len(clean) != 28_529:
    stop(f"cleaned_coffee.csv has {len(clean):,} rows, expected 28,529")
say(f"  loaded {CLEAN}: {len(clean):,} rows (read-only)")

head("A. Primary aggregation, cross-checked against Step 1")
agg_p = aggregate(clean)
s1 = pd.read_csv(STEP1)
s1 = s1[s1["n_transactions"] > 0].copy()
s1["ym"] = pd.to_datetime(s1["date"]).dt.to_period("M")
s1 = s1.set_index("ym")
same = (len(s1) == len(agg_p)
        and np.allclose(s1["monthly_price_usd_kg"], agg_p.loc[s1.index, "monthly_price_usd_kg"],
                        rtol=1e-12)
        and np.allclose(s1["monthly_volume_kg"], agg_p.loc[s1.index, "monthly_volume_kg"],
                        rtol=1e-12)
        and (s1[["n_transactions", "n_unique_destinations", "n_unique_origins"]].to_numpy()
             == agg_p.loc[s1.index, ["n_transactions", "n_unique_destinations",
                                      "n_unique_origins"]].to_numpy()).all())
say(f"  {'PASS' if same else 'FAIL'}  re-aggregation equals {STEP1} on all {len(s1)} months")
if not same:
    stop("primary aggregation does not reproduce Step 1")

head("B. Dedup aggregation")
dup_extra = clean.duplicated(EXACT_KEY, keep="first")
flag_all = clean["is_exact_duplicate"].astype(bool)
say(f"  is_exact_duplicate flags {int(flag_all.sum()):,} rows = every copy in "
    f"{int(clean.loc[flag_all, EXACT_KEY].drop_duplicates().shape[0]):,} groups")
say(f"  {'PASS' if (flag_all == clean.duplicated(EXACT_KEY, keep=False)).all() else 'FAIL'}"
    f"  the flag equals duplicated(key, keep=False) on the cleaning key")
say(f"  dedup keeps the first copy: drops {int(dup_extra.sum()):,} rows "
    f"({clean.loc[dup_extra, 'net_wt_kg'].sum() / clean['net_wt_kg'].sum():.2%} of kg), "
    f"keeps {int((~dup_extra).sum()):,}")
agg_d = aggregate(clean[~dup_extra].copy())

head("C. Features")
fp, fd = features(agg_p), features(agg_d)
say(f"  dropped month(s): {', '.join(DROP_MONTHS)} (partial: 1-10 October only)")
for b, g in fp.groupby("block_id"):
    say(f"  block {b}: {g['date'].iloc[0][:7]} .. {g['date'].iloc[-1][:7]}  {len(g):>2d} rows  "
        f"split {g['split'].iloc[0]}")
say(f"  partial months kept and flagged: "
    f"{', '.join(fp.loc[fp['is_partial_month'] == 1, 'date'].str[:7]) or 'none'}")
say("  lag features use the same block only; rolling means and price change use past months only")

head("D. Assertions")
checks = []
for name, f in [("primary", fp), ("dedup", fd)]:
    tr, te = (f["split"] == "TRAIN").sum(), (f["split"] == "TEST").sum()
    checks += [(f"{name}: train = 21 rows (got {tr})", tr == 21),
               (f"{name}: test = 15 rows (got {te})", te == 15),
               (f"{name}: no-2024 train (block 1) = 15 rows",
                int((f["block_id"] == 1).sum()) == 15)]
    lag_cols = [c for c in f.columns if c.startswith("lag_") or c.startswith("rolling")
                or c == "price_change_vs_prev_month"]
    first = f.groupby("block_id").head(1)
    checks.append((f"{name}: no lag/rolling/change value on the first row of any block",
                   bool(first[lag_cols].isna().all().all())))
    leak = False
    for k in LAGS:
        for v in ["price", "volume"]:
            col = "monthly_price_usd_kg" if v == "price" else "monthly_volume_kg"
            exp = f.groupby("block_id")[col].shift(k)
            leak |= not np.allclose(f[f"lag_{k}_{v}"].fillna(-1), exp.fillna(-1))
    checks.append((f"{name}: every lag equals the value k months earlier in the same block",
                   not leak))
    checks.append((f"{name}: targets finite and > 0",
                   bool((f[["monthly_price_usd_kg", "monthly_volume_kg"]] > 0).all().all())))
checks.append(("dedup volume <= primary volume every month",
               bool((fd["monthly_volume_kg"] <= fp["monthly_volume_kg"] + 1e-6).all())))
for n_, ok in checks:
    say(f"  {'PASS' if ok else 'FAIL'}  {n_}")
if not all(ok for _, ok in checks):
    stop("assertion failure -- nothing saved")

head("E. Effect of dedup on the monthly series")
dv = (fd["monthly_volume_kg"] / fp["monthly_volume_kg"] - 1) * 100
dp = (fd["monthly_price_usd_kg"] / fp["monthly_price_usd_kg"] - 1) * 100
say(f"  volume change: mean {dv.mean():+.2f}%, min {dv.min():+.2f}%, max {dv.max():+.2f}%")
say(f"  price  change: mean {dp.mean():+.2f}%, min {dp.min():+.2f}%, max {dp.max():+.2f}%")

os.makedirs("data", exist_ok=True)
os.makedirs(os.path.dirname(OUT_REPORT), exist_ok=True)
fp.to_csv(OUT_PRIMARY, index=False, encoding="utf-8")
fd.to_csv(OUT_DEDUP, index=False, encoding="utf-8")
head("F. Saved")
say(f"  {OUT_PRIMARY}: {fp.shape[0]} rows x {fp.shape[1]} cols")
say(f"  {OUT_DEDUP}: {fd.shape[0]} rows x {fd.shape[1]} cols")
with open(OUT_REPORT, "w", encoding="utf-8") as fh:
    fh.write((__doc__ or "") + "\n" + "\n".join(LINES) + "\n")
print(f"  wrote {OUT_REPORT}")
