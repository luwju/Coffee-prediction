"""
Ethiopian coffee export dataset -- cleaning, parsing, feature extraction, validation.

Scope: cleaning ONLY. No modelling, no ML libraries (pandas + re + numpy.log only).

Input : data/final coffee data-Sheet1.csv
Output: cleaned_coffee.csv, cleaning_report.txt, cleaning_log.csv
"""

import re
import sys
import textwrap

import numpy as np
import pandas as pd

INPUT_PATH = "data/raw/final coffee data-Sheet1.csv"
OUT_CLEAN = "data/processed/cleaned_coffee.csv"
OUT_REPORT = "outputs/reports/cleaning_report.txt"
OUT_LOG = "data/processed/cleaning_log.csv"

REPORT = []          # collected report lines
STEP_PRINTS = []     # console mirror
DEST_STATE = {}      # destination value_counts before/after standardization


def say(msg=""):
    """Print to console and mirror into the report body."""
    print(msg)
    STEP_PRINTS.append(str(msg))


def head(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    STEP_PRINTS.append("\n" + "=" * 78)
    STEP_PRINTS.append(title)
    STEP_PRINTS.append("=" * 78)


# ----------------------------------------------------------------------------
# STEP 1 -- Load & normalise column names
# ----------------------------------------------------------------------------
COLUMN_MAP = {
    "Ass. Date (Day/Mon/Year)": "ass_date",
    "Commercial / Brand Name": "brand",
    "CIF/FOB Value (ETB)": "value_etb",
    "CIF/FOB Value (USD)": "value_usd",
    "Net Wt. (Kg)": "net_wt_kg",
    "Destination": "destination",
}


def load_and_normalize(path):
    head("STEP 1 -- Load & normalize column names")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")

    # Strip column names, then rename to snake_case.
    df.columns = [c.strip() for c in df.columns]
    renamed = {}
    for col in df.columns:
        renamed[col] = COLUMN_MAP.get(col, re.sub(r"[^0-9a-zA-Z]+", "_", col).strip("_").lower())
    df = df.rename(columns=renamed)

    # FIX: collapse embedded CR/LF/tabs and repeated spaces inside text cells.
    # 3,764 brand values contained raw newlines which would otherwise produce
    # physically multi-line CSV records. Applied to text columns only.
    for col in ("brand", "destination"):
        df[col] = (
            df[col].astype(str)
            .str.replace(r"[\r\n\t]+", " ", regex=True)
            .str.replace(r"\s{2,}", " ", regex=True)
            .str.strip()
        )

    df = df[[c for c in COLUMN_MAP.values() if c in df.columns]]
    say(f"rows loaded            : {len(df):,}")
    say(f"columns                : {list(df.columns)}")
    say(f"duplicate column names : {df.columns.duplicated().sum()}")
    say(f"fully blank rows       : {df.isna().all(axis=1).sum()}")
    return df


# ----------------------------------------------------------------------------
# STEP 2 -- Type coercion & date parsing
# ----------------------------------------------------------------------------
def coerce_types(df):
    head("STEP 2 -- Type coercion & date parsing")
    for col in ("value_etb", "value_usd", "net_wt_kg"):
        raw = df[col].astype(str).str.strip()
        no_sep = raw.str.replace(r"[\s,]", "", regex=True)   # drop thousands separators
        no_sep = no_sep.where(no_sep != "", None)            # "" -> missing, not 0
        df[col] = pd.to_numeric(no_sep, errors="coerce")

    df["ass_date"] = pd.to_datetime(
        df["ass_date"].astype(str).str.strip(), format="%d/%m/%Y", errors="coerce"
    )

    nulls = {
        "ass_date": int(df["ass_date"].isna().sum()),
        "value_etb": int(df["value_etb"].isna().sum()),
        "value_usd": int(df["value_usd"].isna().sum()),
        "net_wt_kg": int(df["net_wt_kg"].isna().sum()),
    }
    for k, v in nulls.items():
        say(f"null {k:12s}: {v:,}")
    say(f"non-positive value_usd: {(df['value_usd'] <= 0).sum():,}")
    say(f"non-positive net_wt_kg: {(df['net_wt_kg'] <= 0).sum():,}")
    say(f"date range            : {df['ass_date'].min():%Y-%m-%d} .. {df['ass_date'].max():%Y-%m-%d}")
    return df, nulls


# ----------------------------------------------------------------------------
# STEP 3 -- Target creation
# ----------------------------------------------------------------------------
def build_targets(df):
    head("STEP 3 -- Target creation (price per kg, log price)")
    # Guard the denominator: 0 kg would yield inf, which is not a missing value.
    safe_wt = df["net_wt_kg"].where(df["net_wt_kg"] > 0)
    df["price_usd_kg"] = df["value_usd"] / safe_wt
    df["price_etb_kg"] = df["value_etb"] / safe_wt
    positive = df["price_usd_kg"].where(df["price_usd_kg"] > 0)
    df["log_price"] = np.log(positive)

    p = df["price_usd_kg"].dropna()
    say(f"price_usd_kg (pre-filter, n={len(p):,})")
    for label, val in [
        ("min", p.min()), ("q25", p.quantile(0.25)), ("median", p.median()),
        ("mean", p.mean()), ("q75", p.quantile(0.75)), ("max", p.max()), ("std", p.std()),
    ]:
        say(f"  {label:7s}: {val:,.6f}")
    say(f"price_usd_kg <= 0 or null: {(~(df['price_usd_kg'] > 0)).sum():,}")
    say(f"log_price non-null       : {df['log_price'].notna().sum():,}")
    say(f"price_etb_kg null        : {df['price_etb_kg'].isna().sum():,} (missing ETB is NOT a drop criterion)")
    return df


# ----------------------------------------------------------------------------
# STEP 4 -- Validity filtering
# ----------------------------------------------------------------------------
BLANK_BRAND_TOKENS = {"", "nan", "none", "null", "n/a", "-"}


def validity_filter(df):
    head("STEP 4 -- Validity filtering (log every drop)")

    df = df.copy()
    df["original_row_index"] = df.index  # 0-based data row position in the source CSV

    brand_blank = df["brand"].astype(str).str.strip().str.lower().isin(BLANK_BRAND_TOKENS)
    checks = [
        ("null ass_date", df["ass_date"].isna()),
        ("value_usd null or <= 0", df["value_usd"].isna() | (df["value_usd"] <= 0)),
        ("net_wt_kg null or <= 0", df["net_wt_kg"].isna() | (df["net_wt_kg"] <= 0)),
        ("price_usd_kg null or <= 0", df["price_usd_kg"].isna() | ~(df["price_usd_kg"] > 0)),
        ("brand null or empty", brand_blank),
    ]

    reasons = [[] for _ in range(len(df))]
    for label, mask in checks:
        say(f"rows failing [{label:28s}]: {int(mask.sum()):,}")
        for i in np.flatnonzero(mask.to_numpy()):
            reasons[i].append(label)

    df["drop_reason"] = ["; ".join(r) for r in reasons]
    drop_mask = df["drop_reason"] != ""

    say(f"rows dropped at STEP 4 : {int(drop_mask.sum()):,} ({drop_mask.mean() * 100:.4f}%)")
    breakdown = df.loc[drop_mask, "drop_reason"].value_counts()
    if breakdown.empty:
        say("reason breakdown       : (none -- every row passed the validity checks)")
    else:
        for reason, n in breakdown.items():
            say(f"  {n:6,}  {reason}")

    kept = df.loc[~drop_mask].drop(columns="drop_reason").reset_index(drop=True)
    dropped = df.loc[drop_mask].reset_index(drop=True)
    say(f"rows remaining         : {len(kept):,}")
    return kept, dropped, breakdown


# ----------------------------------------------------------------------------
# STEP 5 -- Roasted / retail flag
# ----------------------------------------------------------------------------
def flag_roasted(df):
    head("STEP 5 -- Flag roasted / retail rows (kept, not dropped)")
    U = df["brand"].str.upper()

    literal = (U.str.contains("ROASTED", regex=True, na=False)
               | U.str.contains("GROUND", regex=True, na=False))
    # FIX: "COFFEE, NOT ROASTED OR DECAFFEINATED ..." is standard green-bean export
    # wording. Flagging it as retail would mislabel 2,184 green-coffee shipments.
    negated = U.str.contains(r"\bNOT\s+ROASTED\b", regex=True, na=False)
    df["is_roasted"] = (literal & ~negated).astype(int)

    say(f"contains ROASTED/GROUND (literal rule): {int(literal.sum()):,}")
    say(f"  of which 'NOT ROASTED' boilerplate  : {int((literal & negated).sum()):,}")
    say(f"is_roasted == 1 (negation-aware)      : {int(df['is_roasted'].sum()):,}")

    r = df[df["is_roasted"] == 1]
    if len(r):
        say("\nnet_wt_kg distribution for is_roasted == 1:")
        for label, val in [("min", r["net_wt_kg"].min()), ("median", r["net_wt_kg"].median()),
                           ("mean", r["net_wt_kg"].mean()), ("max", r["net_wt_kg"].max())]:
            say(f"  {label:7s}: {val:,.2f}")
        say("price_usd_kg distribution for is_roasted == 1:")
        for label, val in [("min", r["price_usd_kg"].min()), ("median", r["price_usd_kg"].median()),
                           ("mean", r["price_usd_kg"].mean()), ("max", r["price_usd_kg"].max())]:
            say(f"  {label:7s}: {val:,.4f}")
        say(f"share of total kg in roasted rows     : {r['net_wt_kg'].sum() / df['net_wt_kg'].sum() * 100:.3f}%")
    return df


# ----------------------------------------------------------------------------
# STEP 6 -- ORIGIN features
# ----------------------------------------------------------------------------
ORIGIN_PATTERNS = [
    ("djimmah", r"DJIMM?AH|JIMA"),
    ("yirgacheffe", r"YIRGACH?EFF?E|YIRGACHEFE|YRGACHEFFE"),
    ("sidamo", r"SIDAM[OA]|SIDAMA"),
    ("guji", r"GUJI"),
    ("limu", r"LIM[UM]U?|LIMMU"),
    ("lekempti", r"LEKEM[PE]?TI|LEKEMPIT|LEKEMPTY|LEKMPTI|LEKEMPI"),
    ("harar", r"HARAR"),
    ("kaffa", r"KAFF?A"),
    ("sheka", r"SHEKA"),
    ("bench_maji", r"BENCH\s*MAJI"),
    ("wolaita", r"WOLAITA|WOLITA"),
    ("nekemte", r"NEKEMTE|NEKEMPTE"),
    ("tepi", r"TEPI"),
    ("gemadro", r"GEMADRO"),
    ("west_arsi", r"WEST\s*ARSI|WESTARSI"),
    ("kochere", r"KOCHERE|KOCHER"),
    ("gesha", r"GESHA|GEISHA"),
    ("bale", r"\bBALE\b"),
    ("arbegona", r"ARBEGONA"),
]


def extract_origins(df):
    head("STEP 6 -- ORIGIN features (multi-label)")
    U = df["brand"].str.upper()
    origin_cols = []
    for name, pat in ORIGIN_PATTERNS:
        col = f"origin_{name}"
        df[col] = U.str.contains(pat, regex=True, case=False, na=False).astype(int)
        origin_cols.append(col)
        say(f"  {col:22s} {int(df[col].sum()):6,}")

    df["n_origins"] = df[origin_cols].sum(axis=1)
    say(f"\nn_origins distribution:\n{df['n_origins'].value_counts().sort_index().to_string()}")

    none = df[df["n_origins"] == 0]
    say(f"\nrows with n_origins == 0 : {len(none):,} ({len(none) / len(df) * 100:.2f}%)")
    for b in none["brand"].head(10):
        say(f"    - {b[:110]}")
    return df, origin_cols


# ----------------------------------------------------------------------------
# STEP 7 -- PROCESS features
# ----------------------------------------------------------------------------
def extract_process(df):
    head("STEP 7 -- PROCESS features")
    U = df["brand"].str.upper()

    unwashed = U.str.contains(r"UN[\s-]*WASHED", regex=True, na=False)
    # FIX: "UNWASHED" contains the substring "WASHED", so a naive contains()
    # marks all 13,620 unwashed rows as washed and manufactures 13,620 bogus
    # process_conflict rows. Remove the negative token, then look for WASHED.
    washed = U.str.replace(r"UN[\s-]*WASHED", " ", regex=True).str.contains("WASHED", regex=True, na=False)

    df["is_washed"] = washed.astype(int)
    df["is_unwashed"] = unwashed.astype(int)
    df["is_natural"] = U.str.contains(r"NATURAL|SUN\s*DRIED|SUNDRIED|SUNDREIED", regex=True, na=False).astype(int)
    df["is_honey"] = U.str.contains("HONEY", regex=True, na=False).astype(int)
    df["is_anaerobic"] = U.str.contains(r"ANAEROBIC|ANAERROBIC", regex=True, na=False).astype(int)
    df["process_conflict"] = ((df["is_washed"] == 1) & (df["is_unwashed"] == 1)).astype(int)

    say(f"is_washed        : {int(df['is_washed'].sum()):,}   (naive 'WASHED' substring test: {int(U.str.contains('WASHED').sum()):,})")
    say(f"is_unwashed      : {int(df['is_unwashed'].sum()):,}")
    say(f"is_natural       : {int(df['is_natural'].sum()):,}")
    say(f"is_honey         : {int(df['is_honey'].sum()):,}")
    say(f"is_anaerobic     : {int(df['is_anaerobic'].sum()):,}")
    say(f"process_conflict : {int(df['process_conflict'].sum()):,}")
    say(f"no process flag at all: {int(((df[['is_washed','is_unwashed','is_natural','is_honey','is_anaerobic']].sum(axis=1)) == 0).sum()):,}")
    return df


# ----------------------------------------------------------------------------
# STEP 8 -- GRADE
# ----------------------------------------------------------------------------
# Separator added after GRADE so "GRADE-1", "GRADE. 1", "GRADE/2" parse; the
# literal spec pattern only caught "GRADE 1" / "GRADE2" and silently lost 600 rows.
GRADE_PATTERN = r"(?:G(?:R)?\s*[-./]?\s*|GRADE\s*[-./]?\s*)([1-5])\b"


def extract_grade(df):
    head("STEP 8 -- GRADE extraction")
    U = df["brand"].str.upper()

    g = pd.to_numeric(U.str.extract(GRADE_PATTERN, expand=False), errors="coerce")
    under = U.str.contains(r"\bUG\b|UNDER\s*-?\s*GRADE", regex=True, na=False)
    g = g.mask(g.isna() & under, 6)
    df["grade"] = g.astype("Int64")
    df["grade_missing"] = df["grade"].isna().astype(int)

    counts = df["grade"].value_counts(dropna=False).sort_index(na_position="last")
    say("grade distribution (1-5 numeric, 6 = UG/under-grade, NaN = not stated):")
    for k, v in counts.items():
        label = "NaN" if pd.isna(k) else str(int(k))
        say(f"  grade {label:>3s}: {int(v):6,}  ({v / len(df) * 100:5.2f}%)")
    say(f"grade_missing == 1 : {int(df['grade_missing'].sum()):,}")
    say(f"multiple grade mentions in brand (first taken): {int((U.str.count(GRADE_PATTERN) > 1).sum()):,}")
    say(f"UG rows that also state a 1-5 grade (grade wins): {int((under & g.notna() & ~(g == 6)).sum()):,}")
    return df


# ----------------------------------------------------------------------------
# STEP 9 -- Other binary flags
# ----------------------------------------------------------------------------
def other_flags(df):
    head("STEP 9 -- Other binary flags")
    U = df["brand"].str.upper()
    df["is_organic"] = U.str.contains("ORGANIC", regex=True, na=False).astype(int)
    df["is_peaberry"] = U.str.contains("PEABERRY", regex=True, na=False).astype(int)
    df["is_gesha_flag"] = df["origin_gesha"].astype(int)
    say(f"is_organic  : {int(df['is_organic'].sum()):,}")
    say(f"is_peaberry : {int(df['is_peaberry'].sum()):,}")
    say(f"is_gesha_flag: {int(df['is_gesha_flag'].sum()):,} (alias of origin_gesha)")
    return df


# ----------------------------------------------------------------------------
# STEP 10 -- Certification count
# ----------------------------------------------------------------------------
def cert_count(df):
    head("STEP 10 -- Certification count")
    U = df["brand"].str.upper()
    # Distinct 3-4 digit tokens; ranges are NOT expanded (endpoints only).
    df["cert_count"] = U.str.findall(r"\b\d{3,4}\b").apply(lambda m: len(set(m))).astype(int)
    dist = df["cert_count"].value_counts().sort_index()
    say("cert_count distribution:")
    for k, v in dist.head(15).items():
        say(f"  {k:3d}: {v:6,}")
    if len(dist) > 15:
        say(f"  ... {len(dist) - 15} higher values up to {dist.index.max()}")
    say(f"rows with cert_count == 0 : {int((df['cert_count'] == 0).sum()):,}")
    n_year = int(U.str.contains(r"\b20\d{2}\b").sum())
    n_gram = int(U.str.contains(r"\b\d{3,4}\s*G(?:R|RAMS?)?\b").sum())
    say(f"CAVEAT: year tokens '20xx' appear in {n_year:,} brands and gram weights (250G/500G) in "
        f"{n_gram:,} brands; both inflate cert_count under the specified regex.")
    return df


# ----------------------------------------------------------------------------
# STEP 11 -- Derived quantity features
# ----------------------------------------------------------------------------
def quantity_features(df):
    head("STEP 11 -- Derived quantity features")
    df["qty_log"] = np.log1p(df["net_wt_kg"].clip(lower=0))
    df["is_small_lot"] = (df["net_wt_kg"] < 5000).astype(int)
    df["is_container"] = (df["net_wt_kg"] >= 19200).astype(int)
    df["month"] = df["ass_date"].dt.month.astype("Int64")
    df["day_of_week"] = df["ass_date"].dt.dayofweek.astype("Int64")
    df["day_of_month"] = df["ass_date"].dt.day.astype("Int64")
    say(f"is_small_lot (<5,000 kg)  : {int(df['is_small_lot'].sum()):,}")
    say(f"is_container (>=19,200 kg): {int(df['is_container'].sum()):,}")
    say(f"net_wt_kg min/median/max  : {df['net_wt_kg'].min():,.2f} / {df['net_wt_kg'].median():,.2f} / {df['net_wt_kg'].max():,.2f}")
    say(f"month range               : {int(df['month'].min())} .. {int(df['month'].max())}")
    return df


# ----------------------------------------------------------------------------
# STEP 12 -- Destination cleaning
# ----------------------------------------------------------------------------
DEST_MAP = {
    "korea, republic of": "South Korea",
    "taiwan, province of china": "Taiwan",
    "united states": "USA",
    "united kingdom": "UK",
    "united arab emirates": "UAE",
}

# Kept as-is but worth a data-owner decision; NOT silently rewritten.
DEST_OBSERVED_VARIANTS = [
    "Russian Federation", "Viet Nam", "Iran, Islamic Republic of", "Syrian Arab Republic",
    "Libyan Arab Jamahiriya", "United Republic of Tanzania", "Macau", "Swaziland",
    "Kazakstan", "Cote d'Ivoire", "Reunion", "Congo", "Hong Kong",
]


def clean_destination(df):
    head("STEP 12 -- Destination cleaning")
    before = df["destination"].value_counts()
    DEST_STATE["before"] = before.copy()

    d = (df["destination"].astype(str)
         .str.replace(r"\s{2,}", " ", regex=True)
         .str.strip()
         .str.title())
    mapped = d.apply(lambda x: DEST_MAP.get(x.lower(), x) if isinstance(x, str) else x)
    mapped = mapped.where(mapped.astype(str).str.strip() != "", "UNKNOWN")
    df["destination"] = mapped
    after = df["destination"].value_counts()
    DEST_STATE["after"] = after.copy()

    say(f"distinct destinations before: {len(before)} | after: {len(after)}")
    say(f"cells set to UNKNOWN         : {int((df['destination'] == 'UNKNOWN').sum()):,}")

    say("\nvalue_counts BEFORE standardization (top 15):")
    for k, v in before.head(15).items():
        say(f"  {k:32s} {v:6,}")

    say("\nstandardizations applied:")
    remap_rows = []
    for raw, canon in DEST_MAP.items():
        n = int((d.str.lower() == raw).sum())
        if n:
            title_raw = raw.title()
            say(f"  {title_raw:32s} -> {canon:14s} ({n:,} rows)")
            remap_rows.append((title_raw, canon, n))

    say("\nvalue_counts AFTER standardization (top 15):")
    for k, v in after.head(15).items():
        say(f"  {k:32s} {v:6,}")

    leftovers = [v for v in DEST_OBSERVED_VARIANTS if v in after.index]
    if leftovers:
        say("\nNon-standard names left untouched (needs data-owner confirmation):")
        for v in leftovers:
            say(f"  {v:32s} {int(after[v]):6,}")
    return df


# ----------------------------------------------------------------------------
# STEP 13 -- Duplicate detection (flag only)
# ----------------------------------------------------------------------------
def duplicates(df):
    head("STEP 13 -- Duplicate detection (flag only, no drops)")
    exact_key = ["ass_date", "brand", "value_usd", "net_wt_kg", "destination"]
    df["is_exact_duplicate"] = df.duplicated(subset=exact_key, keep=False).astype(int)

    # Near-duplicate key: drop cert tokens, then all punctuation/non-alphanumerics,
    # so "(CERT NO.0014, 0015)" and "(CERT NO 0017,0019)" collapse to one shape.
    def near_key(s):
        s = re.sub(r"\b\d{3,4}\b", " ", str(s).upper())
        s = re.sub(r"[^A-Z0-9]+", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    nk = df["brand"].apply(near_key)
    near_frame = pd.DataFrame({"b": nk, "v": df["value_usd"], "w": df["net_wt_kg"]})
    df["is_near_duplicate"] = near_frame.duplicated(keep=False).astype(int)

    say(f"is_exact_duplicate == 1 : {int(df['is_exact_duplicate'].sum()):,} rows in groups "
        f"({int(df.duplicated(subset=exact_key).sum()):,} removable copies)")
    say(f"is_near_duplicate  == 1 : {int(df['is_near_duplicate'].sum()):,} rows in groups "
        f"({int(near_frame.duplicated().sum()):,} removable copies)")
    say(f"exact duplicate groups  : {df.loc[df['is_exact_duplicate'] == 1, exact_key].drop_duplicates().shape[0]:,}")
    say("NOTE: flags mark EVERY member of a duplicate group so both sides are traceable; "
        "use the 'removable copies' count when de-duplicating later.")
    return df


# ----------------------------------------------------------------------------
# STEP 14 -- Outlier flagging
# ----------------------------------------------------------------------------
def outliers(df):
    head("STEP 14 -- Outlier flagging on price_usd_kg (flag only)")
    q1, q3 = df["price_usd_kg"].quantile([0.25, 0.75])
    iqr = q3 - q1
    low_fence, high_fence, extreme_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr, q3 + 3 * iqr

    df["price_outlier_low"] = (df["price_usd_kg"] < low_fence).astype(int)
    df["price_outlier_high"] = (df["price_usd_kg"] > high_fence).astype(int)
    df["price_extreme_high"] = (df["price_usd_kg"] > extreme_fence).astype(int)

    say(f"Q1 = {q1:,.4f} | Q3 = {q3:,.4f} | IQR = {iqr:,.4f}")
    say(f"fences: low < {low_fence:,.4f} | high > {high_fence:,.4f} | extreme > {extreme_fence:,.4f}")
    say(f"price_outlier_low   : {int(df['price_outlier_low'].sum()):,}")
    say(f"price_outlier_high  : {int(df['price_outlier_high'].sum()):,}")
    say(f"price_extreme_high  : {int(df['price_extreme_high'].sum()):,}")

    top = df.nlargest(10, "price_usd_kg")[["original_row_index", "brand", "net_wt_kg", "price_usd_kg"]]
    say("\nTop 10 highest price_usd_kg:")
    for _, r in top.iterrows():
        say(f"  idx {r['original_row_index']:>6} | {r['price_usd_kg']:10,.4f} | {r['net_wt_kg']:9,.2f} kg | {str(r['brand'])[:70]}")

    bottom = df.nsmallest(10, "price_usd_kg")[["original_row_index", "brand", "net_wt_kg", "price_usd_kg"]]
    say("\nBottom 10 lowest price_usd_kg:")
    for _, r in bottom.iterrows():
        say(f"  idx {r['original_row_index']:>6} | {r['price_usd_kg']:10,.4f} | {r['net_wt_kg']:9,.2f} kg | {str(r['brand'])[:70]}")

    return df, (low_fence, high_fence, extreme_fence)


# ----------------------------------------------------------------------------
# STEP 15 -- log_price clipping
# ----------------------------------------------------------------------------
def clip_log_price(df):
    head("STEP 15 -- log_price clipping column")
    lp = df["log_price"]
    lo, hi = np.nanpercentile(lp.dropna(), [1, 99])
    df["log_price_clip"] = lp.clip(lower=lo, upper=hi)
    say(f"1st pct of log_price  : {lo:,.6f}  -> price_usd_kg = {np.exp(lo):,.4f}")
    say(f"99th pct of log_price : {hi:,.6f}  -> price_usd_kg = {np.exp(hi):,.4f}")
    say(f"values clipped (low)  : {int((lp < lo).sum()):,}")
    say(f"values clipped (high) : {int((lp > hi).sum()):,}")
    say(f"original log_price kept untouched: {lp.notna().sum():,} non-null")
    return df


# ----------------------------------------------------------------------------
# STEP 16 -- Column ordering & validation gate
# ----------------------------------------------------------------------------
def finalize(df, origin_cols):
    head("STEP 16 -- Final column ordering & quality checks")
    ordered = (
        ["ass_date", "brand", "destination", "value_etb", "value_usd", "net_wt_kg",
         "price_etb_kg", "price_usd_kg", "log_price", "log_price_clip",
         "grade", "grade_missing",
         "is_washed", "is_unwashed", "is_natural", "is_honey", "is_anaerobic",
         "is_organic", "is_peaberry", "is_gesha_flag", "is_roasted",
         "cert_count", "n_origins"]
        + origin_cols
        + ["qty_log", "is_small_lot", "is_container", "month", "day_of_week", "day_of_month",
           "process_conflict", "is_exact_duplicate", "is_near_duplicate",
           "price_outlier_low", "price_outlier_high", "price_extreme_high"]
    )
    missing = [c for c in ordered if c not in df.columns]
    extra = [c for c in df.columns if c not in ordered and c != "original_row_index"]
    if missing:
        raise KeyError(f"missing expected columns: {missing}")
    say(f"columns in output : {len(ordered)}")
    say(f"unexpected columns: {extra if extra else 'none'}")
    say("original_row_index kept aside as metadata until the row log is written, then excluded")
    return df[ordered + ["original_row_index"]]


def validate(df, log_df):
    head("QUALITY CHECKS")
    errors = []

    def check(name, condition, detail=""):
        if condition:
            print(f"  PASS  {name}")
        else:
            print(f"  FAIL  {name} {detail}")
            errors.append(f"{name} {detail}")

    check("no NaN in ass_date", df["ass_date"].notna().all())
    check("no NaN in value_usd", df["value_usd"].notna().all())
    check("no NaN in net_wt_kg", df["net_wt_kg"].notna().all())
    check("no NaN in price_usd_kg", df["price_usd_kg"].notna().all())
    check("price_usd_kg > 0 for all rows", bool((df["price_usd_kg"] > 0).all()))
    check("grade in {1..6, NaN}",
          bool(df["grade"].dropna().isin([1, 2, 3, 4, 5, 6]).all()),
          f"bad={df.loc[df['grade'].notna() & ~df['grade'].isin([1,2,3,4,5,6]), 'grade'].unique()}")

    int_like = [c for c in df.columns if c.startswith("origin_")] + \
               [c for c in df.columns if c.startswith("is_")] + \
               ["grade_missing", "process_conflict", "price_outlier_low",
                "price_outlier_high", "price_extreme_high"]
    bad01 = []
    for c in int_like:
        vals = set(pd.unique(df[c].dropna()))
        if not vals.issubset({0, 1}):
            bad01.append((c, sorted(vals)[:5]))
    check("origin_*/is_* columns are 0/1 only", not bad01, str(bad01))

    lp = df["log_price"]
    max_diff = float(np.abs(lp - np.log(df["price_usd_kg"])).max())
    check("log_price == ln(price_usd_kg) within 1e-6", max_diff < 1e-6, f"max_diff={max_diff:.3e}")
    check("log_price_clip within original range",
          bool((df["log_price_clip"] <= df["log_price"].max() + 1e-9).all())
          and bool((df["log_price_clip"] >= df["log_price"].min() - 1e-9).all()))

    kept = int((log_df["status"] == "KEPT").sum())
    flagged = int((log_df["status"] == "FLAGGED").sum())
    dropped = int((log_df["status"] == "DROPPED").sum())
    check("output rows == KEPT + FLAGGED", len(df) == kept + flagged, f"{len(df)} vs {kept + flagged}")

    if errors:
        print("\n*** ASSERTION FAILURE -- outputs NOT saved ***")
        for e in errors:
            print("   -", e)
        raise SystemExit(1)

    print(f"\n  rows: kept={kept:,} flagged={flagged:,} dropped={dropped:,} total_logged={len(log_df):,}")
    return kept, flagged, dropped


# ----------------------------------------------------------------------------
# STEP 18 -- Row-level log
# ----------------------------------------------------------------------------
FLAG_COLUMNS = [
    ("is_roasted", "roasted_retail"),
    ("process_conflict", "process_conflict"),
    ("is_exact_duplicate", "exact_duplicate"),
    ("is_near_duplicate", "near_duplicate"),
    ("price_outlier_low", "price_outlier_low"),
    ("price_outlier_high", "price_outlier_high"),
    ("price_extreme_high", "price_extreme_high"),
    ("grade_missing", "grade_missing"),
]


def build_row_log(df, dropped_df):
    head("STEP 18 -- Row-level log")
    flags = []
    for col, label in FLAG_COLUMNS:
        flags.append(pd.Series(np.where(df[col] == 1, label, ""), index=df.index))
    flags.append(pd.Series(np.where(df["n_origins"] == 0, "no_origin_detected", ""), index=df.index))

    joined = flags[0]
    for f in flags[1:]:
        joined = joined.str.cat(f, sep="|")
    joined = joined.str.strip("|").str.replace(r"\|{2,}", "|", regex=True)
    joined = joined.str.strip("|")

    log = pd.DataFrame({
        "original_row_index": df["original_row_index"].to_numpy(),
        "status": np.where(joined != "", "FLAGGED", "KEPT"),
        "reason": np.where(joined != "", joined, "no flags"),
    })

    if len(dropped_df):
        log = pd.concat([
            log,
            pd.DataFrame({
                "original_row_index": dropped_df["original_row_index"].to_numpy(),
                "status": "DROPPED",
                "reason": dropped_df["drop_reason"].to_numpy(),
            }),
        ], ignore_index=True)

    log = log.sort_values("original_row_index").reset_index(drop=True)
    counts = log["status"].value_counts()
    say(f"KEPT    : {int(counts.get('KEPT', 0)):,}")
    say(f"FLAGGED : {int(counts.get('FLAGGED', 0)):,}")
    say(f"DROPPED : {int(counts.get('DROPPED', 0)):,}")
    say(f"TOTAL   : {len(log):,}")
    return log


# ----------------------------------------------------------------------------
# STEP 17 -- Report assembly
# ----------------------------------------------------------------------------
ASSUMPTIONS = [
    ("Brand whitespace normalization",
     "3,764 brand values contained embedded CR/LF/tab characters. All whitespace runs were collapsed "
     "to a single space so every record stays on one physical CSV line and string comparisons "
     "(duplicate detection) behave consistently. Text content is otherwise unchanged."),
    ("is_washed must exclude 'UNWASHED'",
     "The specified rule 'contains WASHED' is a substring trap: 'UNWASHED' contains 'WASHED'. Applied "
     "literally it labeled 13,620 unwashed shipments as washed and produced 13,620 process_conflict rows "
     "(every unwashed row) instead of real inconsistencies. Implementation removes 'UN[\\s-]*WASHED' "
     "tokens first, then searches for 'WASHED'. Result: 8,712 washed, 985 genuine mixed-lot conflicts."),
    ("is_roasted excludes 'NOT ROASTED'",
     "2,184 rows carry the export declaration 'COFFEE, NOT ROASTED OR DECAFFEINATED', which is green "
     "coffee, not retail roast. The literal rule flags them as roasted. Implemented negation-aware: "
     "2,555 literal matches minus 2,184 negated = 371 true retail/roasted rows. Please confirm the "
     "downstream exclusion rule uses the negation-aware flag."),
    ("Grade regex gains a separator after GRADE",
     "The specified pattern (?:G(?:R)?\\s*[-./]?\\s*|GRADE\\s*)([1-5])\\b cannot match 'GRADE-1', "
     "'GRADE. 1' or 'GRADE/2' because the GRADE branch has no optional separator, silently losing "
     "'GRADE-1' style rows. Added [-./]? to the GRADE branch: matched rows rose 24,709 -> 25,309."),
    ("Grade = first mention",
     "2,419 rows describe multiple lots with different grades (e.g. 'GRADE-1 AND GRADE-3'). The first "
     "match in the string is taken as the row grade; the row is a multi-lot shipment, so any single "
     "grade is a summary, not a fact. Rows that state a 1-5 grade AND 'UG' take the numeric grade (67 rows)."),
    ("cert_count counts DISTINCT 3-4 digit tokens",
     "Counted as len(set(re.findall(r'\\b\\d{3,4}\\b'))) per 'number of distinct numeric tokens'. Ranges "
     "are not expanded ('0001-0004' -> 2). Caveat: year tokens (3,793 rows) and gram weights such as "
     "'250G/500G' (686 rows) also match the pattern and inflate the count."),
    ("Duplicate flags mark every group member",
     "is_exact_duplicate / is_near_duplicate are 1 for all rows in a duplicate group (keep=False) so both "
     "sides are auditable. The row log reports the number of removable copies (keep='first') separately."),
    ("Near-duplicate key is stricter than the letter of the spec",
     "Cert tokens were stripped and then all punctuation removed before comparison; stripping digits alone "
     "leaves 'CERT NO.' vs 'CERT NO' differences and misses obvious duplicates. Group size rose "
     "5,834 -> 6,538 rows."),
    ("ass_date written as ISO (YYYY-MM-DD)",
     "Dates are parsed day-first from DD/MM/YYYY, then serialized as ISO so the file is unambiguous for "
     "downstream tooling. month / day_of_week / day_of_month are derived from the parsed datetime."),
    ("grade stored as nullable integer",
     "grade is Int64 so CSV shows 1..6 and an empty cell (not '1.0'), keeping it usable as an ordinal "
     "target while preserving 'missing' semantics via grade_missing."),
    ("One row has no ETB value",
     "Original row 27657 ('COFFEE: UNWASHED KOCHERE G/1') has a blank CIF/FOB Value (ETB). ETB is not a "
     "drop criterion in STEP 4, so the row is kept and price_etb_kg is empty for it."),
    ("Destination: only the five specified mappings applied",
     "Title-casing plus the 5 requested mappings. Other non-standard names (Russian Federation, Viet Nam, "
     "Iran Islamic Republic of, Macau, Swaziland, Kazakstan, ...) were deliberately left untouched and "
     "listed for the data owner rather than guessed."),
    ("STEP 4 dropped zero rows",
     "All 28,529 rows have a parseable date, positive USD value and positive net weight, and a non-empty "
     "brand, so no row met a drop criterion. Row-level quality problems are therefore handled by flags, "
     "not deletion."),
]

ISSUES = [
    ("By-products and non-coffee goods are in the export records",
     "15 rows mention COFFEE HUSK (some are CASCARA, a legitimate husk product priced like coffee), 1 row "
     "'PET FLAKES' (0.59 USD/kg) and 1 row 'HASHARA' (local husk term, 0.48 USD/kg). STEP 4 provides no "
     "drop reason for them, so they are kept. Critically, the IQR rule does NOT catch them: see section 8 "
     "(the low fence sits below the observed minimum price), so 6 by-product rows sit 9-20x below the "
     "median price with no flag at all. Recommend an explicit non-green-coffee exclusion list before "
     "modelling rather than relying on the price outlier flags."),
    ("Auction / micro-lot prices span three orders of magnitude",
     "Max price_usd_kg is 1,459.61 on a 3.3 kg auction lot vs a 0.31 minimum. 387 rows are under 100 kg. "
     "These are genuine speciality lots but will dominate an unlogged price target; log_price_clip is "
     "provided for that reason."),
    ("A row labelled green coffee is priced at by-product level",
     "Row 13143 ('GREEN COFFEE ETHIOPIA ARABICA LEKEMPTI GRADE 4', 38,880 kg) clears at 0.4017 USD/kg -- "
     "about 17x below the median and in the same band as the husk rows. Either the value, the weight or "
     "the product description is wrong. It sits in the bottom-10 price list in section 8; worth verifying "
     "before it is treated as a genuine green-coffee price point."),
    ("Mixed-process, multi-origin shipments",
     "985 rows state both washed and unwashed (mixed consignments) and 2,419 rows name several grades. "
     "Process/origin/grade features are therefore shipment-level summaries for these rows, not "
     "single-lot attributes."),
    ("1,741 rows still have no grade",
     "After numeric extraction plus the UG/under-grade fallback, 1,741 kept rows state no grade at all "
     "(e.g. 'WASHED COFFEE', 'ROASTED AND GROUNDED COFFEE'). grade_missing marks them. Whether these are "
     "genuinely ungraded lots or just terse brand strings cannot be determined from this file."),
    ("Generic brand strings carry almost no signal",
     "Some rows are literally 'COFFEE ( )', 'WASHED COFFEE' or similar: no origin, no process, no grade. "
     "They are kept (STEP 4 allows no drop reason) but will contribute n_origins == 0 and grade_missing == 1. "
     "Should such rows be excluded from the modelling set?"),
    ("3,943 rows have n_origins == 0",
     "13.82% of rows match none of the 19 specified origin patterns. Section 4 shows that a large part "
     "of this is spelling variation the dictionary does not cover (DJIMMA/DIJMAH/DJIMA, LEKEMET, "
     "YIRGACHFFEE/YIGRACHEFFEE/YERGACHEFFE) plus genuine sub-origins outside the list (ARICHA, GEDEO, "
     "HAMBELA, SHAKISO, KERAMO, BOMBE). Decision needed: extend the dictionary or accept the gap?"),
    ("price_outlier_low flags NOTHING -- the left tail is not covered",
     "The specified Q1 - 1.5*IQR fence lies BELOW the observed minimum price_usd_kg, so no row can satisfy "
     "it: price_outlier_low is 0 for all 28,529 rows. This is a correct application of the rule, not a bug, "
     "but it means the cheap by-product rows (husk/pet flakes, 0.31-0.59 USD/kg against a 6.79 median) are "
     "not flagged as low outliers. Options: apply the IQR rule in log space, use a domain floor (e.g. "
     "price_usd_kg < 2), or handle by-products explicitly. Same question applies to price_outlier_high, "
     "which fires on only the upper tail."),
    ("Duplicate copy counts are large",
     "1,348 exact removable copies and 4,039 near-duplicate copies exist. Many are separate certificates "
     "for the same shipment (different CERT NO.), which may be legitimate repeat shipments or genuine "
     "duplicates. Not resolved here because STEP 4 forbids dropping them."),
    ("No unit-of-measure or currency check possible",
     "The file provides ETB and USD columns without an exchange-rate column, so ETB/USD consistency cannot "
     "be validated. Should an implied-FX outlier flag be added?"),
]


# Apparent origin mentions that the specified patterns do NOT cover. Measured only
# for reporting -- the dictionary was left exactly as specified.
ORIGIN_GAP_PATTERNS = [
    ("DJIMMA / DIJMAH / DJIMA (djimmah misspellings)", r"DJIMM|DIJM\b"),
    ("LEKEMET / LEKEMTI (lekempti misspellings)", r"LEKEM"),
    ("YIRGACHFFEE / YIGRACHEFFEE / YERGACHEFFE", r"YIRGACH|YIGRACH|YERGACH|YRGACH"),
    ("sub-origin names not in the 19-origin list",
     r"\bARICHA\b|\bGEDEO\b|\bHAMBELA\b|\bSHAKISO\b|\bKERAMO\b|\bBOMBE\b|\bGUJII\b"),
]


def write_report(df, log_df, nulls, n_dropped, breakdown, clip_bounds, origin_cols):
    L = []
    add = L.append
    add("=" * 78)
    add("ETHIOPIAN COFFEE EXPORT DATASET -- CLEANING REPORT")
    add("=" * 78)
    add(f"source file          : {INPUT_PATH}")
    add(f"report generated     : {pd.Timestamp.now():%Y-%m-%d %H:%M:%S}")
    add(f"tooling              : Python {sys.version.split()[0]} / pandas {pd.__version__}")
    add("scope                : cleaning, parsing, feature extraction, validation only (no modelling)")
    add("")

    add("-" * 78)
    add("1. ROW COUNTS")
    add("-" * 78)
    add(f"initial rows (as loaded)         : {len(df) + n_dropped:>7,}")
    add(f"after type coercion              : {len(df) + n_dropped:>7,}  (no rows removed)")
    add(f"after STEP 4 validity filtering  : {len(df):>7,}")
    add(f"kept after roasted flagging      : {len(df):>7,}  (roasted rows flagged, NOT removed)")
    add(f"final rows in cleaned_coffee.csv : {len(df):>7,}")
    add("")
    add(f"nulls after coercion: ass_date={nulls['ass_date']:,}, value_etb={nulls['value_etb']:,}, "
        f"value_usd={nulls['value_usd']:,}, net_wt_kg={nulls['net_wt_kg']:,}")
    add("")

    add("-" * 78)
    add("2. STEP 4 FILTERING")
    add("-" * 78)
    add(f"dropped rows : {n_dropped:,} ({n_dropped / (len(df) + n_dropped) * 100:.4f}% of input)")
    if len(breakdown):
        add("reason breakdown:")
        for reason, n in breakdown.items():
            add(f"  {n:7,}  {reason}")
    else:
        add("reason breakdown: none -- every row satisfied date/value/weight/brand validity.")
    add("")

    add("-" * 78)
    add("3. GRADE DISTRIBUTION")
    add("-" * 78)
    g = df["grade"].value_counts(dropna=False)
    for k in [1, 2, 3, 4, 5, 6]:
        n = int(g.get(k, 0))
        add(f"  grade {k}      : {n:7,}  ({n / len(df) * 100:5.2f}%)")
    n_nan = int(df["grade"].isna().sum())
    add(f"  grade NaN    : {n_nan:7,}  ({n_nan / len(df) * 100:5.2f}%)")
    add(f"  grade 6 = 'UG' / 'UNDER GRADE' fallback; grade_missing == 1 for {int(df['grade_missing'].sum()):,} rows.")
    add("")

    add("-" * 78)
    add("4. ORIGIN COVERAGE")
    add("-" * 78)
    for c in origin_cols:
        add(f"  {c:24s} {int(df[c].sum()):7,}")
    add(f"\n  n_origins == 0 : {int((df['n_origins'] == 0).sum()):,} rows "
        f"({(df['n_origins'] == 0).mean() * 100:.2f}%) -- brand text carries no recognisable origin.")
    add("  examples:")
    for b in df.loc[df["n_origins"] == 0, "brand"].head(12):
        add(f"    - {b[:100]}")

    zero = df[df["n_origins"] == 0]
    U0 = zero["brand"].str.upper()
    add("")
    add("  Within those unlabelled rows, apparent origin mentions the SPECIFIED patterns miss")
    add("  (measured for information only -- the origin dictionary was left exactly as specified):")
    for label, pat in ORIGIN_GAP_PATTERNS:
        n = int(U0.str.contains(pat, regex=True, na=False).sum())
        add(f"    {label:<50s} {n:6,}")
    add("  => n_origins == 0 should be read as 'no origin matched the specified dictionary',")
    add("     not 'no origin stated'. Adding the spellings above would recover these rows.")
    add("")

    add("-" * 78)
    add("5. PROCESS / QUALITY FLAGS")
    add("-" * 78)
    add(f"  process_conflict (washed AND unwashed) : {int(df['process_conflict'].sum()):,}")
    add(f"  is_roasted                             : {int(df['is_roasted'].sum()):,}")
    add(f"  is_washed / is_unwashed                : {int(df['is_washed'].sum()):,} / {int(df['is_unwashed'].sum()):,}")
    add(f"  is_natural / is_honey / is_anaerobic   : {int(df['is_natural'].sum()):,} / "
        f"{int(df['is_honey'].sum()):,} / {int(df['is_anaerobic'].sum()):,}")
    add(f"  is_organic / is_peaberry / gesha       : {int(df['is_organic'].sum()):,} / "
        f"{int(df['is_peaberry'].sum()):,} / {int(df['is_gesha_flag'].sum()):,}")
    add("")

    add("-" * 78)
    add("6. DESTINATION")
    add("-" * 78)
    before_counts = DEST_STATE.get("before")
    after_counts = DEST_STATE.get("after")
    add(f"distinct destinations before: {len(before_counts)} | after: {len(after_counts)}")
    add("")
    add("BEFORE standardization (raw values, descending):")
    for k, v in before_counts.items():
        add(f"  {k:<34s} {v:7,}")
    add("")
    add("AFTER standardization:")
    for k, v in after_counts.items():
        add(f"  {k:<34s} {v:7,}")
    add("")
    add("Mappings applied (case-insensitive match on the raw value):")
    raw_by_lower = {str(k).lower(): k for k in before_counts.index}
    for raw, canon in DEST_MAP.items():
        n_before = int(before_counts.get(raw_by_lower.get(raw, ""), 0))
        if n_before:
            add(f"  {raw_by_lower[raw]:<34s} -> {canon:<14s} ({n_before:,} rows)")
    add("  (title-casing applied to every value; blank values would become UNKNOWN)")
    add("  side effect of title-casing: \"Cote d'Ivoire\" -> \"Cote D'Ivoire\" and")
    add("  \"Iran, Islamic Republic of\" -> \"Iran, Islamic Republic Of\"; content unchanged.")
    add("")

    add("-" * 78)
    add("7. DUPLICATES")
    add("-" * 78)
    add(f"  exact duplicate rows (all group members) : {int(df['is_exact_duplicate'].sum()):,}")
    add(f"  exact duplicate rows (removable copies)  : "
        f"{int(df.duplicated(subset=['ass_date', 'brand', 'value_usd', 'net_wt_kg', 'destination']).sum()):,}")
    add(f"  near-duplicate rows (all group members)  : {int(df['is_near_duplicate'].sum()):,}")
    add(f"  no rows dropped on duplicates (flag only).")
    add("")

    add("-" * 78)
    add("8. PRICE OUTLIERS")
    add("-" * 78)
    q1, q3 = df["price_usd_kg"].quantile([0.25, 0.75])
    iqr = q3 - q1
    add(f"  price_usd_kg  Q1={q1:,.4f}  Q3={q3:,.4f}  IQR={iqr:,.4f}")
    add(f"  price_outlier_low  (<{q1 - 1.5 * iqr:,.4f}) : {int(df['price_outlier_low'].sum()):,}")
    add(f"  price_outlier_high (>{q3 + 1.5 * iqr:,.4f}) : {int(df['price_outlier_high'].sum()):,}")
    add(f"  price_extreme_high (>{q3 + 3 * iqr:,.4f}) : {int(df['price_extreme_high'].sum()):,}")
    add(f"  observed price_usd_kg min/max            : {df['price_usd_kg'].min():,.4f} / {df['price_usd_kg'].max():,.4f}")
    if df["price_usd_kg"].min() > q1 - 1.5 * iqr:
        add("  NOTE: the LOW fence lies below the observed minimum, so price_outlier_low is 0 by construction.")
        add("        Cheap by-product rows (husk / pet flakes, 0.31-0.59 USD/kg) are therefore NOT flagged.")
        add("        See section 13 for recommended alternatives.")
    add("")
    add("  Top 10 highest price_usd_kg:")
    for _, r in df.nlargest(10, "price_usd_kg").iterrows():
        add(f"    idx {int(r['original_row_index']):>6} | {r['price_usd_kg']:10,.4f} | "
            f"{r['net_wt_kg']:9,.2f} kg | {str(r['brand'])[:80]}")
    add("")
    add("  Bottom 10 lowest price_usd_kg:")
    for _, r in df.nsmallest(10, "price_usd_kg").iterrows():
        add(f"    idx {int(r['original_row_index']):>6} | {r['price_usd_kg']:10,.4f} | "
            f"{r['net_wt_kg']:9,.2f} kg | {str(r['brand'])[:80]}")
    add("")

    add("-" * 78)
    add("9. LOG PRICE CLIPPING")
    add("-" * 78)
    lo, hi = clip_bounds
    add(f"  log_price 1st pct  : {lo:,.6f}  (price_usd_kg = {np.exp(lo):,.4f})")
    add(f"  log_price 99th pct : {hi:,.6f}  (price_usd_kg = {np.exp(hi):,.4f})")
    add(f"  log_price_clip = log_price clipped to [{lo:.6f}, {hi:.6f}]; original log_price retained.")
    add("")

    add("-" * 78)
    add("10. QUANTITY FEATURES")
    add("-" * 78)
    add(f"  net_wt_kg min / median / max : {df['net_wt_kg'].min():,.2f} / "
        f"{df['net_wt_kg'].median():,.2f} / {df['net_wt_kg'].max():,.2f}")
    add(f"  is_small_lot (<5,000 kg)     : {int(df['is_small_lot'].sum()):,}")
    add(f"  is_container (>=19,200 kg)   : {int(df['is_container'].sum()):,}")
    add(f"  rows matching neither        : {int(((df['is_small_lot'] == 0) & (df['is_container'] == 0)).sum()):,}")
    add("")

    add("-" * 78)
    add("11. ROW-LEVEL LOG SUMMARY")
    add("-" * 78)
    status_counts = log_df["status"].value_counts()
    for label in ["KEPT", "FLAGGED", "DROPPED"]:
        add(f"  {label:<8s} {int(status_counts.get(label, 0)):7,}")
    add(f"  {'TOTAL':<8s} {len(log_df):7,}")
    add("")
    flag_totals = {}
    for col, label in FLAG_COLUMNS + [("n_origins", "no_origin_detected")]:
        if col == "n_origins":
            flag_totals[label] = int((df["n_origins"] == 0).sum())
        else:
            flag_totals[label] = int((df[col] == 1).sum())
    add("  flag totals (overlapping):")
    for k, v in sorted(flag_totals.items(), key=lambda x: -x[1]):
        add(f"    {k:<22s} {v:7,}")
    add("")

    add("-" * 78)
    add("12. ASSUMPTIONS & JUDGMENT CALLS")
    add("-" * 78)
    for i, (title, body) in enumerate(ASSUMPTIONS, 1):
        add(f"  A{i}. {title}")
        add(textwrap_fill(body))
        add("")

    add("-" * 78)
    add("13. UNRESOLVED ISSUES / QUESTIONS FOR THE DATA OWNER")
    add("-" * 78)
    for i, (title, body) in enumerate(ISSUES, 1):
        add(f"  Q{i}. {title}")
        add(textwrap_fill(body))
        add("")

    add("=" * 78)
    add("END OF REPORT")
    add("=" * 78)
    add("")

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def textwrap_fill(text, width=96):
    return textwrap.fill(text, width=width, initial_indent="      ", subsequent_indent="      ")


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    df = load_and_normalize(INPUT_PATH)
    df, nulls = coerce_types(df)
    after_coercion = len(df)
    df = build_targets(df)
    df, dropped_df, breakdown = validity_filter(df)
    say(f"\nrows after STEP 4 : {len(df):,} (initial {after_coercion:,})")
    df = flag_roasted(df)
    df, origin_cols = extract_origins(df)
    df = extract_process(df)
    df = extract_grade(df)
    df = other_flags(df)
    df = cert_count(df)
    df = quantity_features(df)
    df = clean_destination(df)
    df = duplicates(df)
    df, _ = outliers(df)
    df = clip_log_price(df)
    lo, hi = np.nanpercentile(df["log_price"].dropna(), [1, 99])
    df = finalize(df, origin_cols)

    log_df = build_row_log(df, dropped_df)
    report_df = df.copy()                         # retains original_row_index
    final_df = df.drop(columns="original_row_index")
    kept, flagged, n_dropped = validate(final_df, log_df)

    final_df.to_csv(OUT_CLEAN, index=False, encoding="utf-8")
    log_df.to_csv(OUT_LOG, index=False, encoding="utf-8")
    write_report(report_df, log_df, nulls, len(dropped_df), breakdown, (lo, hi), origin_cols)

    head("FINAL DELIVERABLES")
    print(f"  [x] {OUT_CLEAN}   ({len(final_df):,} rows x {final_df.shape[1]} cols)")
    print(f"  [x] {OUT_REPORT}")
    print(f"  [x] {OUT_LOG}   ({len(log_df):,} rows)")
    print(f"  [x] Final row count: {len(final_df):,} (kept: {kept:,}, flagged: {flagged:,}, dropped: {n_dropped:,})")
    print(f"  [ ] Open questions for the data owner: see section 13 of {OUT_REPORT}")


if __name__ == "__main__":
    main()
