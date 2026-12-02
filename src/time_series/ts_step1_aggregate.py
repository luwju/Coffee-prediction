"""Time-series branch, STEP 1 -- monthly aggregation of the cleaned customs records.

    python ts_step1_aggregate.py

Input  (read-only): cleaned_coffee.csv (28,529 rows, verified by verify.py)
Output            : data/monthly_aggregated.csv
                    outputs/reports/step1_aggregation_report.txt

cleaned_coffee.csv has no destination_raw / origin_single columns: those names are
created by build_features.py. They are derived here the SAME way, so both branches
of the thesis count destinations and origins identically:
    destination_raw = cleaned `destination` (build_features.py line 447)
    origin_single   = the one origin matched by build_features' expanded origin
                      dictionary on `brand`; BLEND if >= 2 match, NONE if none
                      (build_features.py step0 + lines 488-497)
The structural matrix itself (features_coffee.csv) cannot be joined in: it holds
27,664 de-duplicated rows, and this step must account for all 28,529.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(HERE)
sys.path.insert(0, os.path.join(HERE, "src", "models"))
sys.path.insert(0, os.path.join(HERE, "src", "features"))
import build_features as bf  # noqa: E402  (only constants + pure functions are used)

IN_CSV = "data/processed/cleaned_coffee.csv"
OUT_CSV = os.path.join("data", "processed", "monthly_aggregated.csv")
OUT_REPORT = os.path.join("outputs", "reports", "step1_aggregation_report.txt")
EXPECTED_ROWS = 28_529
OUT_COLS = ["date", "monthly_price_usd_kg", "monthly_volume_kg", "n_transactions",
            "n_unique_destinations", "n_unique_origins"]

SECTIONS = {}           # section title -> list of lines
_cur = None


def section(title):
    global _cur
    _cur = title
    SECTIONS[title] = []
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def say(msg=""):
    print(msg)
    SECTIONS[_cur].append(str(msg))


def stop(msg):
    say("")
    say(f"STOP: {msg}")
    say("Nothing was saved.")
    sys.exit(1)


# ---------------------------------------------------------------------------
section("SECTION 0: Input verification")
df = pd.read_csv(IN_CSV, low_memory=False)
n, k = df.shape
if n != EXPECTED_ROWS:
    stop(f"cleaned_coffee.csv has {n:,} rows, expected {EXPECTED_ROWS:,}")
need = ["ass_date", "value_usd", "net_wt_kg", "price_usd_kg", "destination", "brand"]
miss = [c for c in need if c not in df.columns]
if miss:
    stop(f"missing columns: {miss}")
for c in ["value_usd", "net_wt_kg"]:
    if df[c].isna().any():
        stop(f"{c} has {int(df[c].isna().sum())} NaN values")
    if not (df[c] > 0).all():
        stop(f"{c} has {int((df[c] <= 0).sum())} values <= 0")
say(f"Loaded {n:,} rows, {k} columns. Input verified.")
say("  PASS  row count == 28,529")
say("  PASS  ass_date, value_usd, net_wt_kg present")
say("  PASS  no NaN in value_usd, net_wt_kg")
say("  PASS  all value_usd > 0 and all net_wt_kg > 0")
say("")
say("Columns named in the task but absent from cleaned_coffee.csv, and how they are built:")
say("  destination_raw : = cleaned `destination` (as build_features.py does)")
say("  origin_single   : build_features.py expanded origin dictionary applied to `brand`;")
say("                    one match -> that origin, >= 2 -> BLEND, 0 -> NONE")
say("  grade_cat, process_label : not needed by this step, not derived")

df["destination_raw"] = df["destination"].astype(str)
U = df["brand"].astype(str).str.upper()
mat = np.column_stack([U.str.contains(bf.origin_pattern(name, base), regex=True, na=False)
                       .to_numpy() for name, base in bf.BASE_ORIGIN_PATTERNS]).astype(int)
n_orig = mat.sum(axis=1)
names = np.array(bf.ORIGIN_NAMES, dtype=object)
lab = np.array(["BLEND"] * n, dtype=object)
lab[n_orig == 0] = "NONE"
single = n_orig == 1
lab[single] = names[np.argmax(mat[single], axis=1)]
df["origin_single"] = lab
vc = pd.Series(lab).value_counts()
say(f"  origin_single: {len(vc)} labels | NONE {int(vc.get('NONE', 0)):,} rows | "
    f"BLEND {int(vc.get('BLEND', 0)):,} rows | single-origin {int(single.sum()):,} rows")
say(f"  destination_raw: {df['destination_raw'].nunique()} distinct destinations")

# data-quality flags carried by the cleaned file (all rows are kept, as the task requires)
flag_lines = []
for c in ["is_exact_duplicate", "is_near_duplicate", "price_extreme_high"]:
    if c in df.columns:
        m = df[c].astype(bool)
        flag_lines.append(f"  {c:<20s}: {int(m.sum()):>6,} rows, "
                          f"{df.loc[m, 'net_wt_kg'].sum() / df['net_wt_kg'].sum():.2%} of total kg")
if flag_lines:
    say("")
    say("Rows flagged by the cleaning step (KEPT here, every row is aggregated):")
    for line in flag_lines:
        say(line)

# ---------------------------------------------------------------------------
section("SECTION 1: Date range and calendar size")
raw_dates = df["ass_date"]
dt = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
if dt.isna().any():
    dt2 = pd.to_datetime(raw_dates, format="%d/%m/%Y", errors="coerce")
    dt = dt.fillna(dt2)
    say(f"  {int(dt2.notna().sum()):,} dates parsed day-first (%d/%m/%Y)")
if dt.isna().any():
    stop(f"{int(dt.isna().sum())} dates could not be parsed, e.g. "
         f"{raw_dates[dt.isna()].head(3).tolist()}")
df["year_month"] = dt.dt.to_period("M")
min_d, max_d = dt.min(), dt.max()
min_m, max_m = df["year_month"].min(), df["year_month"].max()
cal_size = (max_m - min_m).n + 1
say(f"  date format       : ISO %Y-%m-%d (all {n:,} parsed)")
say(f"  min date          : {min_d:%Y-%m-%d}")
say(f"  max date          : {max_d:%Y-%m-%d}")
say(f"  distinct months with data : {df['year_month'].nunique()}")
say(f"  calendar months {min_m} .. {max_m} inclusive : {cal_size}")

# ---------------------------------------------------------------------------
section("SECTION 2: Aggregation summary (months with data)")
g = df.groupby("year_month")
agg = pd.DataFrame({
    "value_usd": g["value_usd"].sum(),
    "monthly_volume_kg": g["net_wt_kg"].sum(),
    "n_transactions": g.size(),
    "n_unique_destinations": g["destination_raw"].nunique(),
    "n_unique_origins": df[df["origin_single"] != "NONE"].groupby("year_month")["origin_single"]
    .nunique(),
})
agg["monthly_price_usd_kg"] = agg["value_usd"] / agg["monthly_volume_kg"]
agg["n_unique_origins"] = agg["n_unique_origins"].fillna(0).astype(int)
say(f"  months with at least one transaction : {len(agg)}")
say("  monthly_price_usd_kg = sum(value_usd) / sum(net_wt_kg)   (volume-weighted unit value)")
say("  n_unique_origins counts distinct origin_single labels except NONE (BLEND counts as one)")

# ---------------------------------------------------------------------------
section("SECTION 3: Full calendar table")
cal = pd.period_range(min_m, max_m, freq="M")
out = pd.DataFrame(index=cal).join(agg, how="left")
out.index.name = "year_month"
out["n_transactions"] = out["n_transactions"].fillna(0).astype(int)
for c in ["n_unique_destinations", "n_unique_origins"]:
    out[c] = out[c].fillna(0).astype(int)
out["date"] = out.index.to_timestamp().strftime("%Y-%m-%d")       # first day of the month
out = out.reset_index(drop=True)[OUT_COLS]
empty = out["n_transactions"] == 0
months_with_data = int((~empty).sum())
months_no_data = int(empty.sum())
say(f"  months in calendar  : {len(out)}")
say(f"  months with data    : {months_with_data}")
say(f"  months with no data : {months_no_data}")
say("")
say("  months with 0 transactions:")
for d in out.loc[empty, "date"]:
    say(f"    {d[:7]}")
# gap runs
runs, run = [], []
for e, d in zip(empty, out["date"]):
    if e:
        run.append(d[:7])
    elif run:
        runs.append(run)
        run = []
if run:
    runs.append(run)
say("")
say(f"  gap runs (consecutive empty months): {len(runs)}; longest = "
    f"{max((len(r) for r in runs), default=0)} months")
for r in runs:
    say(f"    {r[0]} .. {r[-1]}  ({len(r)} months)")
# contiguous runs of months WITH data (what ARIMA / LSTM can actually use)
data_runs, run = [], []
for e, d in zip(empty, out["date"]):
    if not e:
        run.append(d[:7])
    elif run:
        data_runs.append(run)
        run = []
if run:
    data_runs.append(run)
longest_data_run = max(len(r) for r in data_runs)
say(f"  unbroken runs of months WITH data: {len(data_runs)}; longest = {longest_data_run} months")
for r in data_runs:
    say(f"    {r[0]} .. {r[-1]}  ({len(r)} months)")

# partial months: the series starts and ends on a day that is not the month edge
say("")
say("  day coverage of the first and last month with data:")
partial = []
for per in [df["year_month"].min(), df["year_month"].max()]:
    days = dt[df["year_month"] == per]
    first, last = days.min(), days.max()
    span = (last - first).days + 1
    full = per.days_in_month
    is_partial = span < full * 0.8
    if is_partial:
        partial.append(str(per))
    say(f"    {per}: {first:%Y-%m-%d} .. {last:%Y-%m-%d} = {span} of {full} days"
        + ("  <- PARTIAL MONTH: its volume is not comparable to a full month" if is_partial else ""))
say("")
say(f"  {'date':<9s} {'n_trans':>8s} {'price USD/kg':>13s} {'volume kg':>16s}")
for _, r in out.iterrows():
    mark = "*" if r["n_transactions"] == 0 else " "
    p = "" if pd.isna(r["monthly_price_usd_kg"]) else f"{r['monthly_price_usd_kg']:.3f}"
    v = "" if pd.isna(r["monthly_volume_kg"]) else f"{r['monthly_volume_kg']:,.0f}"
    say(f"{mark} {r['date'][:7]:<9s} {r['n_transactions']:>8,} {p:>13s} {v:>16s}")
say("  * = month with no transactions (price and volume are NaN, counts are 0)")

# ---------------------------------------------------------------------------
section("SECTION 4: describe() for price and volume (months with data only)")
desc = out[["monthly_price_usd_kg", "monthly_volume_kg"]].describe()
for line in desc.to_string(float_format=lambda x: f"{x:,.3f}").splitlines():
    say("  " + line)

# ---------------------------------------------------------------------------
section("SECTION 5: First 10 and last 10 rows")
fmt = {"monthly_price_usd_kg": "{:.4f}".format, "monthly_volume_kg": "{:,.1f}".format}
say("first 10:")
for line in out.head(10).to_string(index=False, formatters=fmt, na_rep="NaN").splitlines():
    say("  " + line)
say("last 10:")
for line in out.tail(10).to_string(index=False, formatters=fmt, na_rep="NaN").splitlines():
    say("  " + line)

# ---------------------------------------------------------------------------
section("SECTION 6: Assertions")
has = out["n_transactions"] > 0
checks = [
    ("no NaN in the date column", bool(out["date"].notna().all())),
    ("n_transactions is integer and >= 0",
     pd.api.types.is_integer_dtype(out["n_transactions"]) and bool((out["n_transactions"] >= 0).all())),
    ("monthly_price_usd_kg > 0 wherever n_transactions > 0",
     bool((out.loc[has, "monthly_price_usd_kg"] > 0).all())),
    ("monthly_volume_kg > 0 wherever n_transactions > 0",
     bool((out.loc[has, "monthly_volume_kg"] > 0).all())),
    ("price and volume are NaN wherever n_transactions == 0",
     bool(out.loc[~has, ["monthly_price_usd_kg", "monthly_volume_kg"]].isna().all().all())),
    (f"sum(n_transactions) == {EXPECTED_ROWS:,} (got {int(out['n_transactions'].sum()):,})",
     int(out["n_transactions"].sum()) == EXPECTED_ROWS),
    ("sum(monthly_volume_kg) == sum(net_wt_kg) of the input",
     bool(np.isclose(out["monthly_volume_kg"].sum(), df["net_wt_kg"].sum(), rtol=1e-12))),
    (f"calendar rows == (max_month - min_month) + 1 = {cal_size}", len(out) == cal_size),
    ("calendar rows == the calendar size reported in SECTION 1", len(out) == cal_size),
    ("dates are unique and strictly increasing", bool(out["date"].is_unique and
                                                     out["date"].is_monotonic_increasing)),
    ("months with data == distinct months in the input",
     months_with_data == df["year_month"].nunique()),
]
failed = [name for name, ok in checks if not ok]
for name, ok in checks:
    say(f"  {'PASS' if ok else 'FAIL'}  {name}")
if failed:
    stop(f"{len(failed)} assertion(s) failed: {failed}")
say(f"  all {len(checks)} assertions passed")

# ---------------------------------------------------------------------------
section("SECTION 7: VERDICT")
if months_with_data >= 40:
    verdict = "TIME-SERIES VIABLE (>=40 months with data). Proceed to step2."
elif months_with_data >= 20:
    verdict = ("TIME-SERIES MARGINAL (20-39 months with data). ARIMA/LSTM will struggle. "
               "Consider Random Forest + benchmarks only.")
else:
    verdict = ("TIME-SERIES NOT VIABLE (<20 months with data). Recommend pivoting to "
               "structural model only.")
say(f"  months_with_data      = {months_with_data}")
say(f"  months_with_no_data   = {months_no_data}")
say(f"  total_calendar_months = {len(out)}")
longest = max((len(r) for r in runs), default=0)
say(f"  longest gap           = {longest} consecutive months")
say("")
say(f"  VERDICT: {verdict}")
say(f"  longest unbroken run  = {longest_data_run} months with data")
if runs:
    say("")
    say("  Note: the gaps are not random single months. A model that needs an unbroken")
    say("  series (ARIMA, LSTM, seasonal decomposition) cannot use the months on either")
    say("  side of a long gap as one sequence without imputing the gap; the usable")
    say(f"  unbroken history is {longest_data_run} months, not {months_with_data}.")
if partial:
    say(f"  Partial month(s) {', '.join(partial)}: price is usable, volume is not comparable")
    say("  to full months -- drop or scale it before forecasting volume.")

# ---------------------------------------------------------------------------
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
os.makedirs(os.path.dirname(OUT_REPORT), exist_ok=True)
out.to_csv(OUT_CSV, index=False, encoding="utf-8")
with open(OUT_REPORT, "w", encoding="utf-8") as fh:
    fh.write("TIME-SERIES BRANCH -- STEP 1 AGGREGATION REPORT\n")
    fh.write(f"input: {IN_CSV} (read-only)   output: {OUT_CSV}\n")
    for title, lines in SECTIONS.items():
        fh.write("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78 + "\n")
        fh.write("\n".join(lines) + "\n")

print("\n" + "=" * 78 + "\nSTEP 8 -- FINAL CHECKLIST\n" + "=" * 78)
saved = pd.read_csv(OUT_CSV)
print(f"  [x] {OUT_CSV}  — rows: {len(saved)}, cols: {saved.shape[1]}")
print(f"  [x] {OUT_REPORT}")
print(f"  [x] Input verified: {n:,} rows")
print(f"  [x] Calendar months: {len(out)}")
print(f"  [x] Months with data: {months_with_data}")
print(f"  [x] Months with no data: {months_no_data}")
print(f"  [x] VERDICT: {verdict}")
