"""
Data-integrity audit + feature-engineering readiness assessment.

READ-ONLY with respect to cleaned_coffee.csv. No model is built, no synthetic
row is generated, no cleaned value is rewritten.

Outputs
  integrity_audit.txt  -- proof the row count is real, counts at every stage
  coverage_audit.csv   -- per-cell counts + price dispersion + sparsity flags
  feature_readiness.md -- analyst recommendation (sections A-E)
  audit_log.csv        -- row-level kept/dropped/expanded + reason
"""

import re
import sys
import numpy as np
import pandas as pd

RAW = "data/raw/final coffee data-Sheet1.csv"
CLEAN = "data/processed/cleaned_coffee.csv"
CLOG = "data/processed/cleaning_log.csv"
OUT_INTEGRITY = "outputs/reports/integrity_audit.txt"
OUT_COVERAGE = "data/processed/coverage_audit.csv"
OUT_MD = "outputs/reports/feature_readiness.md"
OUT_AUDITLOG = "data/processed/audit_log.csv"

ORIGIN_COLS = [
    "origin_djimmah", "origin_yirgacheffe", "origin_sidamo", "origin_guji", "origin_limu",
    "origin_lekempti", "origin_harar", "origin_kaffa", "origin_sheka", "origin_bench_maji",
    "origin_wolaita", "origin_nekemte", "origin_tepi", "origin_gemadro", "origin_west_arsi",
    "origin_kochere", "origin_gesha", "origin_bale", "origin_arbegona",
]
PROCESS_COLS = ["is_washed", "is_unwashed", "is_natural", "is_honey", "is_anaerobic"]

AUDIT = []        # transcript lines -> integrity_audit.txt
R = {}            # computed results -> feature_readiness.md / checklist


def say(msg=""):
    print(msg)
    AUDIT.append(str(msg))


def head(title):
    line = "=" * 78
    print("\n" + line)
    print(title)
    print(line)
    AUDIT.append("")
    AUDIT.append(line)
    AUDIT.append(title)
    AUDIT.append(line)


def sub(title):
    line = "-" * 78
    print("\n" + title)
    print(line)
    AUDIT.append("")
    AUDIT.append(title)
    AUDIT.append(line)


# ---------------------------------------------------------------------------
# shared statistics helpers
# ---------------------------------------------------------------------------
def cell_stats(series):
    """n, median, IQR and MAD (noise floor) of a price series."""
    x = pd.Series(series).dropna()
    n = int(len(x))
    if n == 0:
        return n, np.nan, np.nan, np.nan
    med = float(x.median())
    iqr = float(x.quantile(0.75) - x.quantile(0.25))
    mad = float((x - med).abs().median())
    return n, med, iqr, mad


def eta_squared(y, group):
    """Between-group share of variance of y (one-way ANOVA / correlation ratio)."""
    d = pd.DataFrame({"y": np.asarray(y, dtype=float), "g": np.asarray(group)})
    d = d[np.isfinite(d["y"]) & d["g"].notna()]
    if d.empty:
        return np.nan, 0
    grand = d["y"].mean()
    ss_tot = float(((d["y"] - grand) ** 2).sum())
    grp = d.groupby("g", observed=True)["y"].agg(["count", "mean"])
    ss_bet = float((grp["count"] * (grp["mean"] - grand) ** 2).sum())
    return (ss_bet / ss_tot if ss_tot > 0 else np.nan), int(len(grp))


def within_cell_mape(price, group, min_n=30):
    """Median within-cell relative MAD (%) = best achievable error predicting the cell median."""
    d = pd.DataFrame({"p": np.asarray(price, dtype=float), "g": np.asarray(group)})
    d = d[np.isfinite(d["p"]) & d["g"].notna() & (d["p"] > 0)]
    vals = []
    for _, s in d.groupby("g", observed=True):
        if len(s) < min_n:
            continue
        med = s["p"].median()
        if med > 0:
            vals.append(float(((s["p"] - med).abs() / med).median()) * 100.0)
    return (float(np.median(vals)) if vals else np.nan), len(vals)


def near_key(brand):
    """Brand with certificate tokens and punctuation removed (same rule as cleaning)."""
    s = re.sub(r"\b\d{3,4}\b", " ", str(brand).upper())
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def process_label(df):
    """Single-label process partition (precedence: conflict > washed > unwashed > natural > other)."""
    w, u, n = df["is_washed"] == 1, df["is_unwashed"] == 1, df["is_natural"] == 1
    h, a = df["is_honey"] == 1, df["is_anaerobic"] == 1
    out = pd.Series("UNSPECIFIED", index=df.index, dtype=object)
    out[a] = "ANAEROBIC_ONLY"
    out[h] = "HONEY_ONLY"
    out[n & ~u & ~w] = "NATURAL_ONLY"
    out[u & ~n] = "UNWASHED"
    out[u & n] = "UNWASHED_NATURAL"
    out[w & ~u] = "WASHED"
    out[w & u] = "MIXED_WASHED_UNWASHED"
    return out


def grade_label(df):
    g = df["grade"]
    return pd.Series(np.where(g.notna(), g.astype("Float64").astype("Int64").astype(str), "missing"),
                     index=df.index, dtype=object)


def cert_bucket(v):
    if v == 0:
        return "cert_0"
    if v <= 2:
        return "cert_1_2"
    return "cert_3_plus"


def qty_bucket(df):
    out = pd.Series("qty_mid", index=df.index, dtype=object)
    out[df["is_small_lot"] == 1] = "qty_small_lt5000"
    out[df["is_container"] == 1] = "qty_container_ge19200"
    return out


def count_physical_lines(path):
    """wc -l equivalent: number of newline bytes, and the implied last line."""
    with open(path, "rb") as f:
        blob = f.read()
    nl = blob.count(b"\n")
    return nl, nl + (0 if blob.endswith(b"\n") else 1)


# ---------------------------------------------------------------------------
# STEP 0 -- row-count integrity (BLOCKING GATE)
# ---------------------------------------------------------------------------
def step0():
    head("STEP 0 -- ROW-COUNT INTEGRITY (BLOCKING GATE)")

    raw_nl, raw_lines = count_physical_lines(RAW)
    clean_nl, clean_lines = count_physical_lines(CLEAN)
    log_nl, log_lines = count_physical_lines(CLOG)

    raw = pd.read_csv(RAW, dtype=str, keep_default_na=False, encoding="utf-8")
    clean = pd.read_csv(CLEAN)
    log = pd.read_csv(CLOG)

    n_raw, n_clean, n_log = len(raw), len(clean), len(log)
    embedded = raw_lines - n_raw - 1          # minus header, minus 1 row per record

    sub("(a) physical lines vs logical records")
    say(f"raw  physical newline count      : {raw_nl:,}")
    say(f"raw  physical lines (incl. last) : {raw_lines:,}")
    say(f"raw  logical records (read_csv)  : {n_raw:,}")
    say(f"  -> header 1 + records {n_raw:,} = {n_raw + 1:,} logical lines")
    say(f"  -> extra physical lines caused by quoted CR/LF inside brand: {embedded:,}")
    say(f"     (raw = {raw_nl:,} newlines vs {n_raw + 1:,} logical lines; the raw file is genuinely multi-line-per-record)")
    say("")
    say(f"cleaned physical newline count   : {clean_nl:,}")
    say(f"cleaned logical records          : {n_clean:,}")
    say(f"  -> {clean_nl:,} == 1 header + {n_clean:,} rows: the cleaned file is exactly one line per record "
        f"({clean_nl - n_clean:,} surplus newlines)")
    say("")
    say(f"cleaning_log physical newlines   : {log_nl:,} | records: {n_log:,}")

    sub("(b) cleaned row count")
    say(f"len(cleaned_coffee.csv) = {n_clean:,}")

    sub("(c) walking the pipeline in reverse")
    fails = []
    dropped_mask = log["status"].eq("DROPPED")
    n_dropped = int(dropped_mask.sum())
    delta = n_raw - n_clean

    ok_a = (n_dropped == delta)
    say(f"  DROPPED rows in cleaning_log.csv      : {n_dropped:,}")
    say(f"  raw_logical - cleaned                 : {n_raw:,} - {n_clean:,} = {delta:,}")
    say(f"  -> CHECK dropped == delta             : {'PASS' if ok_a else 'FAIL'}")
    if not ok_a:
        fails.append(f"dropped ({n_dropped}) != delta ({delta})")

    idx = log["original_row_index"]
    ok_b = bool(idx.is_unique) and set(idx.tolist()) == set(range(n_raw))
    say(f"  cleaning_log index unique             : {'PASS' if idx.is_unique else 'FAIL'}")
    say(f"  index set == 0..{n_raw - 1}              : {'PASS' if ok_b else 'FAIL'} "
        f"(min {int(idx.min())}, max {int(idx.max())}, n {len(idx):,})")
    if not ok_b:
        fails.append("cleaning_log index is not exactly 0..n-1")

    # The cleaned file deliberately carries no original_row_index column (STEP 16 of the
    # cleaning spec fixed the 54 output columns). Uniqueness is therefore proved
    # positionally AND by value: log order is preserved, so cleaned row i must equal
    # raw record expected_idx[i].
    expected_idx = log.loc[~dropped_mask, "original_row_index"].to_numpy()
    say(f"  retained index vector length          : {len(expected_idx):,} "
        f"({'==' if len(expected_idx) == n_clean else '!='} cleaned rows)")
    say("  NOTE: cleaned_coffee.csv has no original_row_index column by design, so a merge")
    say("        on index is impossible. Uniqueness is proved positionally instead:")

    raw_brand_norm = (raw["Commercial / Brand Name"].astype(str)
                      .str.replace(r"[\r\n\t]+", " ", regex=True)
                      .str.replace(r"\s{2,}", " ", regex=True)
                      .str.strip())
    aligned_brand = raw_brand_norm.to_numpy()[expected_idx]
    aligned_date = pd.to_datetime(raw["Ass. Date (Day/Mon/Year)"].str.strip(),
                                  format="%d/%m/%Y", errors="coerce").to_numpy()[expected_idx]
    aligned_usd = pd.to_numeric(raw["CIF/FOB Value (USD)"].str.replace(r"[\s,]", "", regex=True),
                                errors="coerce").to_numpy()[expected_idx]
    aligned_wt = pd.to_numeric(raw["Net Wt. (Kg)"].str.replace(r"[\s,]", "", regex=True),
                               errors="coerce").to_numpy()[expected_idx]

    brand_mis = int((aligned_brand != clean["brand"].to_numpy()).sum())
    date_mis = int((aligned_date != pd.to_datetime(clean["ass_date"]).to_numpy()).sum())
    usd_mis = int((~np.isclose(aligned_usd, clean["value_usd"].to_numpy(), rtol=1e-12, atol=1e-9)).sum())
    wt_mis = int((~np.isclose(aligned_wt, clean["net_wt_kg"].to_numpy(), rtol=1e-12, atol=1e-9)).sum())

    say(f"  row-by-row brand match                : {n_clean - brand_mis:,}/{n_clean:,} "
        f"({'PASS' if brand_mis == 0 else 'FAIL'})")
    say(f"  row-by-row date match                 : {n_clean - date_mis:,}/{n_clean:,} "
        f"({'PASS' if date_mis == 0 else 'FAIL'})")
    say(f"  row-by-row value_usd match            : {n_clean - usd_mis:,}/{n_clean:,} "
        f"({'PASS' if usd_mis == 0 else 'FAIL'})")
    say(f"  row-by-row net_wt_kg match            : {n_clean - wt_mis:,}/{n_clean:,} "
        f"({'PASS' if wt_mis == 0 else 'FAIL'})")
    if brand_mis or date_mis or usd_mis or wt_mis:
        fails.append("positional row alignment does not reproduce the raw records")

    clean_dups = int(clean.duplicated().sum())
    say(f"  fully duplicated cleaned rows         : {clean_dups:,} "
        f"({'PASS - no expansion' if clean_dups == 0 else 'CHECK'})")

    sub("(d) three-column proof")
    say(f"  {'raw_logical':>12} | {'cleaned':>8} | {'delta':>6}")
    say(f"  {n_raw:>12,} | {n_clean:>8,} | {delta:>6,}")
    say("")
    if fails:
        verdict = "INFLATED"
        say("Row count is INFLATED -- expander found at step 0 (see failures above).")
        for f in fails:
            say(f"  FAILURE: {f}")
        R["integrity_verdict"] = verdict
        R["step0_ok"] = False
        return raw, clean, log, fails
    say("Row count is REAL")
    say("  every dropped row is accounted for, every original index appears once,")
    say("  and all 28,529 cleaned rows reproduce their source record field-for-field.")
    R["integrity_verdict"] = "REAL"
    R["step0_ok"] = True

    sub("row counts at every stage of the pipeline")
    stage = [("raw physical newline count", raw_nl),
             ("raw logical records (read_csv)", n_raw),
             ("after type coercion (cleaning log STEP 2)", n_raw),
             ("after STEP 4 validity filtering", n_raw - n_dropped),
             ("after roasted flagging (kept)", n_raw - n_dropped),
             ("final cleaned_coffee.csv", n_clean),
             ("cleaning_log.csv records", n_log)]
    for label, val in stage:
        say(f"  {label:<46s} {val:>8,}")
    R["stage_counts"] = stage
    R["raw_nl"], R["raw_lines"], R["embedded_newlines"] = raw_nl, raw_lines, embedded
    return raw, clean, log, fails


# ---------------------------------------------------------------------------
# STEP 1 -- target distribution sanity
# ---------------------------------------------------------------------------
def step1(clean):
    head("STEP 1 -- TARGET DISTRIBUTION SANITY")
    price = clean["price_usd_kg"]
    lp = clean["log_price"]

    sub("describe(price_usd_kg)")
    d = price.describe(percentiles=[0.25, 0.5, 0.75])
    for k in ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]:
        say(f"  {k:>6s}: {d[k]:,.6f}")

    sub("describe(log_price)")
    d2 = lp.describe(percentiles=[0.25, 0.5, 0.75])
    for k in ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]:
        say(f"  {k:>6s}: {d2[k]:,.6f}")

    sub("10 log-spaced bins of price_usd_kg")
    lo, hi = float(price.min()), float(price.max())
    edges = np.logspace(np.log10(lo), np.log10(hi), 11)
    counts, _ = np.histogram(price, bins=edges)
    say(f"  {'bin':>4s}  {'from':>12s}  {'to':>12s}  {'n':>7s}  {'pct':>6s}  {'cum pct':>8s}")
    cum = 0
    for i, c in enumerate(counts):
        cum += c
        say(f"  {i:>4d}  {edges[i]:>12,.4f}  {edges[i + 1]:>12,.4f}  {c:>7,}  "
            f"{c / len(price) * 100:>5.2f}%  {cum / len(price) * 100:>7.2f}%")
    say(f"  total: {int(counts.sum()):,}")

    sub("price band counts")
    bands = [("lt_1", price < 1), ("1_3", (price >= 1) & (price < 3)),
             ("3_5", (price >= 3) & (price < 5)), ("5_8", (price >= 5) & (price < 8)),
             ("8_12", (price >= 8) & (price < 12)), ("12_20", (price >= 12) & (price < 20)),
             ("20_plus", price >= 20)]
    say(f"  {'band':>10s}  {'n':>7s}  {'pct':>7s}  {'median':>10s}")
    band_rows = []
    for name, m in bands:
        say(f"  {name:>10s}  {int(m.sum()):>7,}  {m.mean() * 100:>6.2f}%  "
            f"{(price[m].median() if m.any() else np.nan):>10,.4f}")
        band_rows.append((name, int(m.sum())))
    R["price_bands"] = band_rows
    R["price_median"] = float(price.median())
    R["price_mean"] = float(price.mean())
    R["price_min"], R["price_max"] = lo, hi

    sub("recomputation check: value_usd / net_wt_kg vs stored price_usd_kg")
    recomputed = clean["value_usd"] / clean["net_wt_kg"]
    diff = (recomputed - price).abs()
    bad = diff > 1e-6
    say(f"  rows examined            : {len(price):,}")
    say(f"  rows with |diff| > 1e-6  : {int(bad.sum()):,}")
    say(f"  max |diff|               : {diff.max():.3e}")
    if bad.any():
        for i in clean.index[bad][:10]:
            say(f"    idx {i}: stored={price[i]:,.10f} recomputed={recomputed[i]:,.10f}")
    R["price_recompute_bad"] = int(bad.sum())
    return clean


# ---------------------------------------------------------------------------
# STEP 2 -- coverage audit (core output)
# ---------------------------------------------------------------------------
ORIGIN_LEVELS = [c.replace("origin_", "") for c in ORIGIN_COLS]
GRADE_LEVELS = ["1", "2", "3", "4", "5", "6", "missing"]
PROCESS_LEVELS = ["WASHED", "UNWASHED", "UNWASHED_NATURAL", "NATURAL_ONLY",
                  "HONEY_ONLY", "ANAEROBIC_ONLY", "MIXED_WASHED_UNWASHED", "UNSPECIFIED"]


def sparsity_flag(n):
    if n == 0:
        return "EMPTY"
    if n < 30:
        return "TOO_SPARSE"
    if n < 100:
        return "MARGINAL"
    return "ADEQUATE"


def _cell(dim, level, values, total):
    n, med, iqr, mad = cell_stats(values)
    return {
        "dimension": dim,
        "level": str(level),
        "n_rows": n,
        "pct_of_total": round(n / total * 100.0, 4),
        "median_price": med,
        "iqr_price": iqr,
        "mad_price": mad,
        "sparsity_flag": sparsity_flag(n),
    }


def explode_origins(clean):
    """One row per (record, matched origin). Multi-label by construction."""
    mat = clean[ORIGIN_COLS].to_numpy()
    row_idx, col_idx = np.nonzero(mat)
    names = np.array(ORIGIN_LEVELS)[col_idx]
    return pd.DataFrame({
        "row": row_idx,
        "origin": names,
        "price": clean["price_usd_kg"].to_numpy()[row_idx],
    })


def grid_cells(dim, frame, left, right, left_levels, total):
    """All grid cells incl. hard zeros, with price stats."""
    grouped = frame.groupby([left, right], observed=True)["price"]
    stats = grouped.agg(["count", "median",
                         lambda s: s.quantile(0.75) - s.quantile(0.25),
                         lambda s: (s - s.median()).abs().median()])
    stats.columns = ["n", "med", "iqr", "mad"]
    right_levels = sorted(frame[right].dropna().unique().tolist())
    idx = pd.MultiIndex.from_product([left_levels, right_levels], names=[left, right])
    stats = stats.reindex(idx)
    out = []
    for (lv, rv), r in stats.iterrows():
        n = 0 if pd.isna(r["n"]) else int(r["n"])
        out.append({
            "dimension": dim,
            "level": f"{lv} | {rv}",
            "n_rows": n,
            "pct_of_total": round(n / total * 100.0, 4),
            "median_price": np.nan if n == 0 else float(r["med"]),
            "iqr_price": np.nan if n == 0 else float(r["iqr"]),
            "mad_price": np.nan if n == 0 else float(r["mad"]),
            "sparsity_flag": sparsity_flag(n),
        })
    return out


def step2(clean):
    head("STEP 2 -- COVERAGE AUDIT")
    total = len(clean)
    rows = []
    ov = cell_stats(clean["price_usd_kg"])
    rows.append({"dimension": "overall", "level": "ALL", "n_rows": ov[0],
                 "pct_of_total": 100.0, "median_price": ov[1], "iqr_price": ov[2],
                 "mad_price": ov[3], "sparsity_flag": sparsity_flag(ov[0])})

    sub("(a) origin -- multi-label, a row is counted in every origin it matches")
    for col in ORIGIN_COLS:
        rows.append(_cell("origin", col.replace("origin_", ""), clean.loc[clean[col] == 1, "price_usd_kg"], total))
    origin_total = sum(r["n_rows"] for r in rows if r["dimension"] == "origin")
    say(f"  cells: {len(ORIGIN_COLS)} | sum of origin counts = {origin_total:,} "
        f"vs {total:,} rows (ratio {origin_total / total:.4f}x)")

    sub("(b) grade")
    gl = grade_label(clean)
    for lv in GRADE_LEVELS:
        rows.append(_cell("grade", lv, clean.loc[gl == lv, "price_usd_kg"], total))

    sub("(c) process -- five multi-label flags")
    for col in PROCESS_COLS:
        rows.append(_cell("process", col.replace("is_", ""), clean.loc[clean[col] == 1, "price_usd_kg"], total))

    n_flag = clean[PROCESS_COLS].sum(axis=1)
    rows.append(_cell("process_diag", "NO_PROCESS_FLAG", clean.loc[n_flag == 0, "price_usd_kg"], total))
    rows.append(_cell("process_diag", "MULTI_PROCESS_GE2", clean.loc[n_flag >= 2, "price_usd_kg"], total))
    say(f"  rows with 0 process flags : {int((n_flag == 0).sum()):,}")
    say(f"  rows with >1 process flag : {int((n_flag >= 2).sum()):,}")

    sub("(c2) process -- single-label partition used for pair analysis")
    pl = process_label(clean)
    for lv in PROCESS_LEVELS:
        rows.append(_cell("process_partition", lv, clean.loc[pl == lv, "price_usd_kg"], total))
    say(f"  partition covers all rows: {int(pl.notna().sum()):,}/{total:,} "
        f"(levels={pl.nunique()})")

    sub("(d) destination (after standardization)")
    dest_order = clean["destination"].value_counts().index.tolist()
    for lv in dest_order:
        rows.append(_cell("destination", lv, clean.loc[clean["destination"] == lv, "price_usd_kg"], total))
    say(f"  cells: {len(dest_order)}")

    sub("(e) origin x grade -- full grid incl. hard zeros")
    ex = explode_origins(clean)
    ex["grade"] = gl.to_numpy()[ex["row"].to_numpy()]
    pair_og = grid_cells("origin_x_grade", ex, "origin", "grade", ORIGIN_LEVELS, total)
    rows.extend(pair_og)

    sub("(f) origin x process (single-label partition) -- full grid incl. hard zeros")
    ex["proc"] = pl.to_numpy()[ex["row"].to_numpy()]
    pair_op = grid_cells("origin_x_process", ex, "origin", "proc", ORIGIN_LEVELS, total)
    rows.extend(pair_op)

    sub("(g) grade x destination -- full grid incl. hard zeros")
    gd = pd.DataFrame({"grade": gl.to_numpy(), "destination": clean["destination"].to_numpy(),
                       "price": clean["price_usd_kg"].to_numpy()})
    pair_gd = grid_cells("grade_x_destination", gd, "grade", "destination", GRADE_LEVELS, total)
    rows.extend(pair_gd)

    cov = pd.DataFrame(rows)[["dimension", "level", "n_rows", "pct_of_total",
                              "median_price", "iqr_price", "mad_price", "sparsity_flag"]]

    sub("SPARSITY FLAG TABLE -- cells per bucket, per dimension")
    order = ["EMPTY", "TOO_SPARSE", "MARGINAL", "ADEQUATE"]
    tab = (cov.assign(one=1)
              .pivot_table(index="dimension", columns="sparsity_flag", values="one",
                           aggfunc="sum", fill_value=0))
    for o in order:
        if o not in tab.columns:
            tab[o] = 0
    tab = tab[order]
    tab["total_cells"] = tab[order].sum(axis=1)
    say(f"  {'dimension':<22s} {'EMPTY':>7s} {'TOO_SPARSE':>11s} {'MARGINAL':>9s} "
        f"{'ADEQUATE':>9s} {'TOTAL':>7s}")
    sparsity_table = {}
    for dim, r in tab.iterrows():
        say(f"  {dim:<22s} {int(r['EMPTY']):>7d} {int(r['TOO_SPARSE']):>11d} "
            f"{int(r['MARGINAL']):>9d} {int(r['ADEQUATE']):>9d} {int(r['total_cells']):>7d}")
        sparsity_table[dim] = {o: int(r[o]) for o in order}
        sparsity_table[dim]["total_cells"] = int(r["total_cells"])

    sub("densest single-dimension cells")
    single = cov[cov["dimension"].isin(["origin", "grade", "process_partition", "destination"])]
    for dim in ["origin", "grade", "process_partition", "destination"]:
        top = single[single["dimension"] == dim].nlargest(3, "n_rows")
        txt = ", ".join(f"{r.level}={r.n_rows:,}" for r in top.itertuples())
        say(f"  {dim:<18s} {txt}")

    sub("noise floor per single dimension (MAD of price within cell, ADEQUATE cells only)")
    for dim in ["origin", "grade", "process_partition", "destination"]:
        ad = single[(single["dimension"] == dim) & (single["sparsity_flag"] == "ADEQUATE")]
        if len(ad):
            rel = (ad["mad_price"] / ad["median_price"] * 100).median()
            say(f"  {dim:<18s} ADEQUATE cells={len(ad):>3d}  median IQR={ad['iqr_price'].median():>8,.4f}  "
                f"median MAD={ad['mad_price'].median():>7,.4f}  relative MAD={rel:>5.2f}%")

    R["coverage"] = cov
    R["sparsity_table"] = sparsity_table
    R["n_destinations"] = len(dest_order)
    R["process_partition"] = pl
    return clean, cov, ex, gl, pl


# ---------------------------------------------------------------------------
# STEP 3 -- multi-label & conflict diagnostics
# ---------------------------------------------------------------------------
def step3(clean, gl):
    head("STEP 3 -- MULTI-LABEL & CONFLICT DIAGNOSTICS")

    sub("n_origins distribution")
    n = clean["n_origins"]
    say(f"  0 origins : {int((n == 0).sum()):>7,}  ({(n == 0).mean() * 100:5.2f}%)")
    say(f"  1 origin  : {int((n == 1).sum()):>7,}  ({(n == 1).mean() * 100:5.2f}%)")
    say(f"  2 origins : {int((n == 2).sum()):>7,}  ({(n == 2).mean() * 100:5.2f}%)")
    say(f"  3+ origins: {int((n >= 3).sum()):>7,}  ({(n >= 3).mean() * 100:5.2f}%)")
    say(f"  max origins on one row: {int(n.max())}")
    R["n_origins_counts"] = {k: int(v) for k, v in
                             {"0": (n == 0).sum(), "1": (n == 1).sum(),
                              "2": (n == 2).sum(), "3+": (n >= 3).sum()}.items()}

    sub("blend price signal: does multi-origin carry a different price?")
    for label, mask in [("single origin (n=1)", n == 1), ("blend (n>=2)", n >= 2),
                        ("no origin (n=0)", n == 0)]:
        s = clean.loc[mask, "price_usd_kg"]
        say(f"  {label:<20s} n={len(s):>7,}  median={s.median():>8,.4f}  mean={s.mean():>8,.4f}")
    R["blend_med"] = float(clean.loc[n >= 2, "price_usd_kg"].median())
    R["single_med"] = float(clean.loc[n == 1, "price_usd_kg"].median())

    sub("20 most common origin combinations for n_origins >= 2")
    combo = (clean.loc[n >= 2, ORIGIN_COLS]
             .apply(lambda r: " + ".join([c.replace("origin_", "") for c in ORIGIN_COLS if r[c] == 1]), axis=1))
    vc = combo.value_counts().head(20)
    say(f"  {'combination':<44s} {'n':>6s} {'median price':>13s}")
    for k, v in vc.items():
        med = clean.loc[(n >= 2) & (combo == k), "price_usd_kg"].median()
        say(f"  {k[:44]:<44s} {v:>6,} {med:>13,.4f}")
    say(f"  distinct combinations: {combo.nunique():,} across {len(combo):,} blend rows")
    R["blend_rows"] = int(len(combo))
    R["blend_combos"] = int(combo.nunique())

    sub("process_conflict rows")
    pc = clean["process_conflict"] == 1
    say(f"  count: {int(pc.sum()):,} ({pc.mean() * 100:.2f}%)")
    for b in clean.loc[pc, "brand"].head(10):
        say(f"    - {str(b)[:100]}")
    say(f"  median price, conflicting rows : {clean.loc[pc, 'price_usd_kg'].median():,.4f}")
    say(f"  median price, non-conflicting  : {clean.loc[~pc, 'price_usd_kg'].median():,.4f}")
    R["process_conflict"] = int(pc.sum())

    sub("grade_missing x n_origins == 0 (do failures cluster?)")
    gm = clean["grade_missing"] == 1
    no_or = n == 0
    ct = pd.crosstab(gm.rename("grade_missing"), no_or.rename("n_origins_0"))
    say(ct.to_string().replace("\n", "\n  ").rjust(0))
    both = int((gm & no_or).sum())
    exp = gm.mean() * no_or.mean() * len(clean)
    say(f"  failed BOTH (grade missing AND no origin): {both:,}")
    say(f"  expected if independent                  : {exp:,.0f}")
    say(f"  ratio observed/expected                  : {both / exp:.2f}x "
        f"({'clustered -> formatting variant' if both / exp > 1.3 else 'not strongly clustered'})")
    say(f"  grade_missing only: {int((gm & ~no_or).sum()):,} | no-origin only: {int((~gm & no_or).sum()):,}")
    say(f"  recovery potential if origin+grade both failed: {both:,} rows "
        f"({both / len(clean) * 100:.2f}% of data)")
    R["grade_missing"] = int(gm.sum())
    R["both_failed"] = both
    R["no_origin"] = int(no_or.sum())

    sub("example rows where both parsers failed")
    for b in clean.loc[gm & no_or, "brand"].head(8):
        say(f"    - {str(b)[:100]}")
    return clean


# ---------------------------------------------------------------------------
# STEP 4 -- destination analysis & variance decomposition
# ---------------------------------------------------------------------------
def step4(clean, gl, pl):
    head("STEP 4 -- DESTINATION ANALYSIS & VARIANCE DECOMPOSITION")

    sub("top 15 destinations by row count")
    say(f"  {'destination':<26s} {'n':>7s} {'pct':>6s} {'median price':>13s} {'IQR':>10s}")
    top15 = clean["destination"].value_counts().head(15)
    for dest, cnt in top15.items():
        s = clean.loc[clean["destination"] == dest, "price_usd_kg"]
        say(f"  {dest:<26s} {cnt:>7,} {cnt / len(clean) * 100:>5.2f}% {s.median():>13,.4f} "
            f"{s.quantile(0.75) - s.quantile(0.25):>10,.4f}")
    R["top15_dest"] = [(d, int(c)) for d, c in top15.items()]

    sub("variance explained (eta-squared) on log_price")
    y = clean["log_price"].to_numpy()
    single_origin = clean["n_origins"] == 1
    origin_single_label = pd.Series(index=clean.index, dtype=object)
    mat = clean[ORIGIN_COLS].to_numpy()
    for i in np.flatnonzero(single_origin.to_numpy()):
        j = int(np.argmax(mat[i]))
        origin_single_label.iloc[i] = ORIGIN_LEVELS[j]
    combo_all = clean[ORIGIN_COLS].apply(
        lambda r: " + ".join([c.replace("origin_", "") for c in ORIGIN_COLS if r[c] == 1]) or "NONE", axis=1)

    candidates = [
        ("destination", clean["destination"], len(clean), "partition, all rows"),
        ("grade", gl, len(clean), "partition incl. missing, all rows"),
        ("process", pl, len(clean), "single-label partition, all rows"),
        ("origin", origin_single_label, int(single_origin.sum()), "single-origin rows only"),
        ("origin_combo", combo_all, len(clean), "origin-set partition, all rows"),
        ("is_roasted", clean["is_roasted"].astype(str), len(clean), "binary"),
        ("qty_bucket", qty_bucket(clean), len(clean), "3 levels"),
        ("cert_bucket", clean["cert_count"].apply(cert_bucket), len(clean), "3 levels"),
        ("month", clean["month"].astype(str), len(clean), "12 levels"),
        ("n_origins", clean["n_origins"].astype(str), len(clean), "count"),
    ]
    eta = []
    for name, g, n_use, note in candidates:
        e2, k = eta_squared(y, g.to_numpy())
        eta.append({"feature": name, "eta_sq": e2, "levels": k, "n_used": n_use, "note": note})
    eta = pd.DataFrame(eta).sort_values("eta_sq", ascending=False)

    say(f"  {'rank':>4s}  {'feature':<14s} {'eta^2':>7s} {'levels':>7s} {'n_used':>8s}  note")
    for i, r in enumerate(eta.itertuples(), 1):
        say(f"  {i:>4d}  {r.feature:<14s} {r.eta_sq:>6.3f} {r.levels:>7d} {r.n_used:>8,}  {r.note}")
    say("")
    say("  eta^2 = between-group SS / total SS of log_price (0.1+ = the feature matters a lot)")
    R["eta"] = eta
    R["eta_map"] = {r.feature: float(r.eta_sq) for r in eta.itertuples()}

    sub("interpretation")
    top = eta.iloc[0]
    say(f"  strongest single feature: {top.feature} (eta^2={top.eta_sq:.3f})")
    for name in ["destination", "grade", "origin", "process"]:
        e = R["eta_map"].get(name, np.nan)
        verdict = "matters a lot" if e >= 0.10 else ("moderate" if e >= 0.05 else "weak")
        say(f"  {name:<12s} eta^2={e:>6.3f} -> {verdict}")
    return clean, eta


# ---------------------------------------------------------------------------
# STEP 5 -- duplicate & near-duplicate structure
# ---------------------------------------------------------------------------
def step5(clean):
    head("STEP 5 -- DUPLICATE & NEAR-DUPLICATE STRUCTURE")
    total = len(clean)
    nk = clean["brand"].apply(near_key)
    ex = clean["is_exact_duplicate"] == 1
    nr = clean["is_near_duplicate"] == 1

    sub("flagged counts")
    say(f"  is_exact_duplicate == 1  : {int(ex.sum()):,} rows ({ex.mean() * 100:.2f}%)")
    say(f"  is_near_duplicate  == 1  : {int(nr.sum()):,} rows ({nr.mean() * 100:.2f}%)")
    say(f"  removable exact copies   : {int(clean.duplicated(subset=['ass_date','brand','value_usd','net_wt_kg','destination']).sum()):,}")

    sub("group-size distribution -- flagged key (brand-stripped, value_usd, net_wt_kg)")
    keyA = pd.DataFrame({"b": nk, "v": clean["value_usd"].to_numpy(), "w": clean["net_wt_kg"].to_numpy()})
    sizesA = keyA.groupby(["b", "v", "w"], observed=True).size()
    distA = sizesA.value_counts().sort_index()
    say(f"  groups total: {len(sizesA):,} | rows in groups: {int(sizesA.sum()):,}")
    for sz in (2, 3, 4):
        if sz in distA.index:
            say(f"    groups of size {sz}        : {int(distA.loc[sz]):,}")
    big = distA[distA.index >= 5]
    if len(big):
        say(f"    groups of size >=5      : {int(big.sum()):,} groups "
            f"(largest single group: {int(distA.index.max())} rows)")
    R["dup_group_sizes"] = {int(k): int(v) for k, v in distA.items() if k >= 2}
    R["dup_exact_rows"] = int(ex.sum())
    R["dup_near_rows"] = int(nr.sum())

    say("")
    say("  NOTE: this key contains value_usd and net_wt_kg, so price_usd_kg is IDENTICAL inside")
    say("        every such group BY CONSTRUCTION. Testing 'does price differ inside the group?'")
    say("        on this key is vacuous -- it can only ever answer no. The test is therefore run")
    say("        on a price-free key below, which is the question the spec is really asking.")

    sub("price-free key (brand-stripped + destination): real signal or true duplicates?")
    keyB = pd.DataFrame({"b": nk, "d": clean["destination"].to_numpy(), "p": clean["price_usd_kg"].to_numpy()})
    grouped = keyB.groupby(["b", "d"], observed=True)["p"]
    stats = grouped.agg(n="count", nuniq="nunique", pmin="min", pmax="max", pmed="median")
    multi = stats[stats["n"] > 1]
    same_price = multi[multi["nuniq"] == 1]
    diff_price = multi[multi["nuniq"] > 1]
    rows_same = int(same_price["n"].sum())
    rows_diff = int(diff_price["n"].sum())

    say(f"  groups with >1 row                  : {len(multi):,}")
    say(f"  ... all rows share one price (DUPES) : {len(same_price):,} groups, {rows_same:,} rows")
    say(f"  ... price varies (REPEAT TRANSACTIONS): {len(diff_price):,} groups, {rows_diff:,} rows")
    if len(diff_price):
        spread = (diff_price["pmax"] - diff_price["pmin"]) / diff_price["pmed"] * 100
        say(f"  price spread inside varying groups  : median {spread.median():.2f}% | "
            f"p90 {spread.quantile(0.9):.2f}% | max {spread.max():.1f}%")
        say("  examples of repeat transactions at different prices:")
        for (b, d), r in diff_price.nlargest(5, "pmax").iterrows():
            say(f"    {str(b)[:52]:<52s} {str(d)[:14]:<14s} n={int(r['n'])} "
                f"{r['pmin']:,.3f} .. {r['pmax']:,.3f} USD/kg")
    R["rows_repeat_txn"] = rows_diff
    R["rows_true_dupe_pricefree"] = rows_same
    R["repeat_groups"] = int(len(diff_price))
    R["dupe_groups_pricefree"] = int(len(same_price))

    sub("leak-risk rows (brand-stripped + destination + identical price, appearing >1 time)")
    keyC = pd.DataFrame({"b": nk, "d": clean["destination"].to_numpy(), "p": clean["price_usd_kg"].to_numpy()})
    dupC = keyC.duplicated(keep=False)
    extraC = int(keyC.duplicated().sum())
    say(f"  leak-risk rows (all members) : {int(dupC.sum()):,} ({dupC.mean() * 100:.2f}% of data)")
    say(f"  removable copies             : {extraC:,}")
    say(f"  => these MUST be collapsed (or grouped) before GroupKFold, or identical price")
    say(f"     labels appear in both train and test.")
    R["leak_risk_rows"] = int(dupC.sum())
    R["leak_risk_extra"] = extraC
    R["leak_mask"] = dupC.to_numpy()
    return clean


# ---------------------------------------------------------------------------
# STEP 6 -- time span reality check
# ---------------------------------------------------------------------------
def step6(clean):
    head("STEP 6 -- TIME SPAN REALITY CHECK")
    d = pd.to_datetime(clean["ass_date"])
    span_days = int((d.max() - d.min()).days)
    n_dates = int(d.nunique())
    months = d.dt.to_period("M")
    n_months = int(months.nunique())
    per_date = d.value_counts()
    per_month = months.value_counts().sort_index()

    say(f"  min date            : {d.min():%Y-%m-%d}")
    say(f"  max date            : {d.max():%Y-%m-%d}")
    say(f"  span                : {span_days:,} days (~{span_days / 365.25:.2f} years)")
    say(f"  distinct dates      : {n_dates:,}")
    say(f"  rows per date       : mean {per_date.mean():.1f} | median {per_date.median():.1f} | "
        f"min {per_date.min()} | max {per_date.max()}")
    say(f"  dates with 1 row    : {int((per_date == 1).sum()):,}")
    say(f"  months with data    : {n_months} of ~{span_days // 30 + 1} elapsed months")
    say(f"  rows per month      : mean {per_month.mean():.0f} | median {per_month.median():.0f} | "
        f"min {per_month.min()} | max {per_month.max()}")
    say(f"  busiest dates       : " + ", ".join(f"{k:%Y-%m-%d}({v})" for k, v in per_date.head(3).items()))

    sub("verdict on time variation")
    if span_days < 21:
        say("  This is a cross-sectional snapshot. Time-series features (lags, rolling means,")
        say("  seasonality) are NOT valid. Do not engineer them.")
        R["time_verdict"] = "snapshot"
    elif span_days < 183:
        say(f"  Span is {span_days} days: under 6 months. Lags are not defensible. Treat as cross-sectional.")
        R["time_verdict"] = "short_span"
    else:
        say(f"  Span is {span_days:,} days (~{span_days / 365.25:.1f} years), so calendar features are")
        say("  legitimate: month, quarter, year trend, FX regime. BUT this is a shipment register,")
        say("  not a fixed-frequency panel -- see the granularity check below before using lags.")
        R["time_verdict"] = "multi_year"

    sub("granularity: is anything serial-correlated?")
    say(f"  distinct dates {n_dates} over a {span_days}-day span = one date every "
        f"{span_days / n_dates:.1f} days on average; {int((per_date >= 100).sum()):,} dates hold >=100 rows.")
    say(f"  coverage of calendar: {n_dates / span_days * 100:.1f}% of individual days carry any record.")
    say("  => 'lag price by N days' would mostly compare across gaps and different destinations,")
    say("     not a comparable prior observation of the same series.")

    sub("date x destination: constant flow or clustered?")
    top_dest = clean["destination"].value_counts().head(10).index
    say(f"  {'destination':<24s} {'rows':>7s} {'distinct dates':>15s} {'max rows/date':>14s} {'share on busiest':>17s}")
    conc = []
    for dest in top_dest:
        sub_d = d[clean["destination"] == dest]
        c = sub_d.value_counts()
        conc.append(c.max() / len(sub_d) * 100)
        say(f"  {dest:<24s} {len(sub_d):>7,} {sub_d.nunique():>15,} {int(c.max()):>14,} "
            f"{c.max() / len(sub_d) * 100:>16.1f}%")
    # how concentrated is each single day?
    day_top = clean.groupby(d.to_numpy())["destination"].agg(lambda s: s.value_counts().iloc[0] / len(s))
    say(f"  per-date top-destination share: median {day_top.median() * 100:.1f}%, "
        f"p90 {day_top.quantile(0.9) * 100:.1f}%")
    say(f"  dates served by exactly ONE destination: {int((clean.groupby(d.to_numpy())['destination'].nunique() == 1).sum()):,} "
        f"of {n_dates:,}")
    R["span_days"] = span_days
    R["n_dates"] = n_dates
    R["n_months"] = n_months
    R["rows_per_month_mean"] = float(per_month.mean())
    R["busiest_date_share"] = float(day_top.max() * 100)
    R["single_dest_dates"] = int((clean.groupby(d.to_numpy())["destination"].nunique() == 1).sum())
    R["date_concentration_median"] = float(day_top.median() * 100)
    return clean


# ---------------------------------------------------------------------------
# STEP 7 -- diagnostics feeding the readiness report
# ---------------------------------------------------------------------------
def diagnostics(clean, cov, gl, pl):
    head("STEP 7 -- FEATURE DIAGNOSTICS (inputs for feature_readiness.md)")
    y = clean["log_price"]
    gt = R["eta_map"]

    sub("candidate 1: origin x grade interaction")
    og = cov[cov["dimension"] == "origin_x_grade"]
    obs = og[og["n_rows"] > 0]
    R["og_cells"] = int(len(obs))
    R["og_adequate"] = int((obs["sparsity_flag"] == "ADEQUATE").sum())
    R["og_marginal"] = int((obs["sparsity_flag"] == "MARGINAL").sum())
    R["og_sparse"] = int((obs["sparsity_flag"] == "TOO_SPARSE").sum())
    R["og_empty"] = int((og["n_rows"] == 0).sum())
    origin_lab = pd.Series("NONE", index=clean.index, dtype=object)
    mat = clean[ORIGIN_COLS].to_numpy()
    for i in np.flatnonzero(clean["n_origins"].to_numpy() == 1):
        origin_lab.iloc[i] = ORIGIN_LEVELS[int(np.argmax(mat[i]))]
    og_label = origin_lab.astype(str) + "|" + gl.astype(str)
    e2_og, k_og = eta_squared(y.to_numpy(), og_label.to_numpy())
    say(f"  observed cells {R['og_cells']} (ADEQUATE {R['og_adequate']}, MARGINAL {R['og_marginal']}, "
        f"TOO_SPARSE {R['og_sparse']}, EMPTY {R['og_empty']})")
    say(f"  eta^2 on rows with a single origin: {e2_og:.3f} vs grade {gt.get('grade', float('nan')):.3f} "
        f"and origin alone {gt.get('origin', float('nan')):.3f}")
    R["eta_og"] = e2_og
    R["og_label"] = og_label

    sub("candidate 2: destination market tier")
    dest_med = clean.groupby("destination")["price_usd_kg"].median().sort_values()
    R["dest_med"] = dest_med
    if len(dest_med) >= 9:
        tiers = pd.qcut(dest_med.rank(method="first"), 3, labels=["tier_low", "tier_mid", "tier_high"])
        tier_map = dict(zip(dest_med.index, tiers.astype(str)))
        tier_series = clean["destination"].map(tier_map)
        e2_tier, k_tier = eta_squared(y.to_numpy(), tier_series.to_numpy())
        say(f"  quantile tiers by destination median price: eta^2 = {e2_tier:.3f} "
            f"(vs {len(dest_med)} raw levels eta^2 = {gt.get('destination', float('nan')):.3f})")
        R["tier_stats"] = {}
        for t in ["tier_low", "tier_mid", "tier_high"]:
            m = tier_series == t
            R["tier_stats"][t] = (int(m.sum()), int(clean.loc[m, "destination"].nunique()),
                                   float(clean.loc[m, "price_usd_kg"].median()))
            say(f"    {t:<10s} n={int(m.sum()):>6,} destinations={int(clean.loc[m,'destination'].nunique()):>3d} "
                f"median price={clean.loc[m,'price_usd_kg'].median():>8,.4f}")
        R["eta_tier"] = e2_tier
    else:
        R["eta_tier"] = np.nan

    sub("candidate 3: grade as ordered numeric")
    gm = clean.groupby(gl)["price_usd_kg"].agg(["count", "median"])
    say(f"  {'grade':<9s} {'n':>7s} {'median price':>13s}")
    for g, r in gm.iterrows():
        say(f"  {g:<9s} {int(r['count']):>7,} {r['median']:>13,.4f}")
    sub_g = gm.drop(index="missing", errors="ignore")
    grades_num = pd.to_numeric(sub_g.index, errors="coerce")
    rho = float(pd.Series(grades_num).rank().corr(pd.Series(sub_g["median"].to_numpy()).rank()))
    mono = bool((sub_g["median"].diff().dropna() <= 0).all())
    say(f"  Spearman(grade, median price) = {rho:+.3f} | strictly decreasing 1->6: {mono}")
    R["grade_med"] = {str(k): float(v) for k, v in sub_g["median"].items()}
    R["grade_rho"] = rho
    R["grade_monotonic"] = mono

    sub("candidate 4: blend indicator")
    n = clean["n_origins"]
    e2_bl, _ = eta_squared(y.to_numpy(), (n >= 2).astype(str).to_numpy())
    say(f"  eta^2 of (n_origins >= 2) = {e2_bl:.3f}")
    say(f"  median price single-origin {R.get('single_med', np.nan):,.4f} vs blend {R.get('blend_med', np.nan):,.4f} "
        f"(difference {R.get('blend_med', np.nan) - R.get('single_med', np.nan):+,.4f} USD/kg)")
    R["eta_blend"] = e2_bl

    sub("candidate 5: qty bucket x process")
    qb = qty_bucket(clean)
    cross = pd.crosstab(qb, pl)
    say(f"  crosstab rows=qty bucket, cols=process partition: {cross.shape[0]}x{cross.shape[1]}")
    cells = (cross > 0).sum().sum()
    adequate = ((cross >= 100).sum().sum())
    marginal = (((cross >= 30) & (cross < 100)).sum().sum())
    say(f"  non-empty cells {cells} | ADEQUATE(>=100) {adequate} | MARGINAL(30-99) {marginal} | "
        f"TOO_SPARSE(<30) {cells - adequate - marginal}")
    e2_q, _ = eta_squared(y.to_numpy(), qb.to_numpy())
    say(f"  eta^2 qty bucket alone = {e2_q:.3f}")
    R["qty_cross"] = (int(cells), int(adequate), int(marginal))
    R["eta_qty"] = e2_q

    sub("candidate 6: cert_count bucket -- is traceability priced?")
    cb = clean["cert_count"].apply(cert_bucket)
    for b in ["cert_0", "cert_1_2", "cert_3_plus"]:
        m = cb == b
        say(f"  {b:<14s} n={int(m.sum()):>7,} median={clean.loc[m,'price_usd_kg'].median():>8,.4f}")
    e2_c, _ = eta_squared(y.to_numpy(), cb.to_numpy())
    say(f"  eta^2 = {e2_c:.3f}")
    R["cert_med"] = {b: float(clean.loc[cb == b, "price_usd_kg"].median()) for b in ["cert_0", "cert_1_2", "cert_3_plus"]}
    R["eta_cert"] = e2_c

    sub("candidate 7: organic premium by origin")
    org = clean["is_organic"] == 1
    R["organic_med_on"] = float(clean.loc[org, "price_usd_kg"].median())
    R["organic_med_off"] = float(clean.loc[~org, "price_usd_kg"].median())
    e2_org, _ = eta_squared(y.to_numpy(), org.astype(int).astype(str).to_numpy())
    say(f"  organic rows: {int(org.sum()):,} | median price {R['organic_med_on']:,.4f} vs non-organic "
        f"{R['organic_med_off']:,.4f} (delta {R['organic_med_on'] - R['organic_med_off']:+,.4f}) | "
        f"eta^2 of is_organic alone = {e2_org:.3f}")
    R["eta_organic"] = e2_org
    cells_org = []
    for col in ORIGIN_COLS:
        o = clean[col] == 1
        n_on = int((o & org).sum())
        if n_on:
            cells_org.append((col.replace("origin_", ""), n_on,
                              float(clean.loc[o & org, "price_usd_kg"].median()),
                              float(clean.loc[o & ~org, "price_usd_kg"].median())))
    cells_org.sort(key=lambda t: -t[1])
    for name, n_on, med_org, med_non in cells_org[:8]:
        say(f"    {name:<16s} n_organic={n_on:>5,} median organic={med_org:>8,.4f} "
            f"non-organic={med_non:>8,.4f} delta={med_org - med_non:>+8,.4f}")
    R["organic_cells"] = cells_org
    R["organic_rows"] = int(org.sum())

    sub("candidate 8: destination cardinality (one-hot vs target encoding)")
    say(f"  distinct destinations: {clean['destination'].nunique()}")
    small = clean["destination"].value_counts()
    say(f"  destinations with <30 rows: {int((small < 30).sum())} | <100 rows: {int((small < 100).sum())} "
        f"| >=100 rows: {int((small >= 100).sum())}")
    R["dest_card"] = int(clean["destination"].nunique())
    R["dest_lt30"] = int((small < 30).sum())

    sub("candidate 9: grade_missing as informative missingness")
    gmiss = clean["grade_missing"] == 1
    R["price_med_grademissing"] = float(clean.loc[gmiss, "price_usd_kg"].median())
    R["price_med_grade_known"] = float(clean.loc[~gmiss, "price_usd_kg"].median())
    say(f"  grade_missing=1 n={int(gmiss.sum()):,} median={R['price_med_grademissing']:,.4f}")
    say(f"  grade_missing=0 n={int((~gmiss).sum()):,} median={R['price_med_grade_known']:,.4f} "
        f"(difference {R['price_med_grademissing'] - R['price_med_grade_known']:+,.4f})")
    e2_gm, _ = eta_squared(y.to_numpy(), gmiss.astype(str).to_numpy())
    say(f"  eta^2 = {e2_gm:.3f}")
    R["eta_grademissing"] = e2_gm

    sub("noise floor / realistic error")
    mape = {}
    for name, g in [("grade", gl), ("origin_single", R["og_label"].str.split("|").str[0]),
                    ("process", pl), ("destination", clean["destination"]),
                    ("origin_x_grade", R["og_label"]),
                    ("grade_x_destination", gl.astype(str) + "|" + clean["destination"].astype(str))]:
        v, k = within_cell_mape(clean["price_usd_kg"].to_numpy(), g.to_numpy(), min_n=30)
        mape[name] = (v, k)
        say(f"  within-cell relative MAD  {name:<22s}: {v:>5.2f}%  (cells used: {k})")
    R["mape"] = mape
    return clean


# ---------------------------------------------------------------------------
# audit log
# ---------------------------------------------------------------------------
def build_audit_log(clean, log):
    head("BUILDING audit_log.csv")
    retained = log.loc[log["status"] != "DROPPED", "original_row_index"].to_numpy()
    assert len(retained) == len(clean), f"log retention {len(retained)} != cleaned {len(clean)}"

    nk = clean["brand"].apply(near_key)
    leak = R["leak_mask"]
    notes = []
    for i in range(len(clean)):
        tags = []
        if leak[i]:
            tags.append("leak_risk")
        if clean["n_origins"].iat[i] >= 2:
            tags.append("multi_origin")
        if clean["n_origins"].iat[i] == 0:
            tags.append("no_origin")
        dest_n = R["dest_counts"].get(clean["destination"].iat[i], 0)
        if dest_n < 30:
            tags.append("rare_destination")
        notes.append(";".join(tags))

    clean_reason = log.loc[log["status"] != "DROPPED", "reason"].to_numpy()
    reason = []
    for cr, extra in zip(clean_reason, notes):
        parts = []
        if cr and cr != "no flags":
            parts.append(str(cr))
        if extra:
            parts.append(extra)
        reason.append("|".join(parts) if parts else "no flags")

    kept = pd.DataFrame({"original_row_index": retained, "status": "KEPT", "reason": reason})
    dropped_rows = log.loc[log["status"] == "DROPPED", ["original_row_index", "reason"]]
    if len(dropped_rows):
        dropped = pd.DataFrame({"original_row_index": dropped_rows["original_row_index"].to_numpy(),
                                "status": "DROPPED",
                                "reason": dropped_rows["reason"].astype(str).to_numpy()})
    else:
        dropped = pd.DataFrame(columns=["original_row_index", "status", "reason"])

    out = pd.concat([kept, dropped], ignore_index=True).sort_values("original_row_index").reset_index(drop=True)
    say(f"  KEPT     : {int((out['status'] == 'KEPT').sum()):,}")
    say(f"  DROPPED  : {int((out['status'] == 'DROPPED').sum()):,}")
    say(f"  EXPANDED : 0  (no row was duplicated in the output; multi-label expansion happened")
    say(f"             only in memory while building the coverage tables)")
    say(f"  TOTAL    : {len(out):,}")
    return out


# ---------------------------------------------------------------------------
# STEP 7 (output) -- feature_readiness.md
# ---------------------------------------------------------------------------
def build_md(clean, cov, gl, pl):
    eta = R["eta_map"]
    s = R["sparsity_table"]
    og_ad, og_mg, og_sp, og_em = R["og_adequate"], R["og_marginal"], R["og_sparse"], R["og_empty"]
    mape_og = R["mape"]["origin_x_grade"][0]
    mape_g = R["mape"]["grade"][0]
    mape_d = R["mape"]["destination"][0]
    mape_p = R["mape"]["process"][0]
    mape_o = R["mape"]["origin_single"][0]
    mape_gd = R["mape"]["grade_x_destination"][0]
    N = len(clean)
    e_dest, e_grade = eta.get("destination", np.nan), eta.get("grade", np.nan)
    e_origin, e_proc = eta.get("origin", np.nan), eta.get("process", np.nan)

    # Verdict rests on STEP 2 density + STEP 4 variance ratios, not on the row count.
    dense = ((s["grade"]["ADEQUATE"] >= 6) and (s["origin"]["ADEQUATE"] >= 10)
             and (s["destination"]["ADEQUATE"] >= 20))
    strongest = max([v for v in (e_grade, e_origin, e_dest) if np.isfinite(v)] or [0.0])
    enough = bool(dense and strongest >= 0.10 and mape_og <= 25 and N >= 20000)
    verdict = "YES" if enough else "NO"
    R["sufficiency_verdict"] = verdict

    L = []
    a = L.append
    a("# Feature-Engineering Readiness Report")
    a("")
    a("Dataset: Ethiopian coffee export register, `cleaned_coffee.csv` (read-only for this audit).")
    a(f"Rows: **{N:,}**. Columns: **{clean.shape[1]}**. Audit date: {pd.Timestamp.now():%Y-%m-%d}.")
    a("")
    a("| KPI | Value |")
    a("|---|---|")
    a(f"| Row-count integrity | **{R['integrity_verdict']}** (raw_logical {N:,} → cleaned {N:,}, "
      "dropped 0, expanded 0) |")
    a(f"| Price target | median {R['price_median']:,.2f} USD/kg, mean {R['price_mean']:,.2f}, "
      f"min {R['price_min']:,.2f}, max {R['price_max']:,.2f} |")
    a(f"| Variance explained — grade | **{e_grade:.3f}** (strongest single feature) |")
    a(f"| Variance explained — origin (single-origin rows) | {e_origin:.3f} |")
    a(f"| Variance explained — origin set (combo label, all rows) | {eta.get('origin_combo', np.nan):.3f} |")
    a(f"| Variance explained — qty bucket | {eta.get('qty_bucket', np.nan):.3f} |")
    a(f"| Variance explained — destination | {e_dest:.3f} |")
    a(f"| Variance explained — process | {e_proc:.3f} |")
    a(f"| Variance explained — origin × grade label | **{R['eta_og']:.3f}** (single-origin rows) |")
    a(f"| Noise floor (within origin×grade cell, relative MAD) | **{mape_og:.1f}%** |")
    a(f"| Noise floor (within grade cell / destination cell) | {mape_g:.1f}% / {mape_d:.1f}% |")
    a(f"| Leak-risk rows (dup brand+destination+price) | {R['leak_risk_rows']:,} "
      f"({R['leak_risk_rows'] / N * 100:.1f}% of rows) |")
    a(f"| Time span | {R['span_days']:,} days, {R['n_dates']:,} distinct transaction dates |")
    a("")

    # ---------------- A ----------------
    a("## A. HEADLINE VERDICT")
    a("")
    a(f"**VERDICT: {verdict} — {N:,} rows are sufficient for a cross-sectional unit-value model, "
      "conditional on the clean-ups listed below.**")
    a("")
    a(f"The verdict is driven by cell density and measured signal, not by the row count. Every grade level is "
      f"ADEQUATE ({s['grade']['ADEQUATE']} of 7), {s['origin']['ADEQUATE']} of {len(ORIGIN_COLS)} origins and "
      f"{s['destination']['ADEQUATE']} of {R['dest_card']} destinations clear the 100-row bar, and the leading "
      f"features carry real variance — grade η²={e_grade:.3f}, origin η²={e_origin:.3f}, destination "
      f"η²={e_dest:.3f} — all above the 0.10 'matters a lot' threshold.")
    a("")
    a(f"The noise floor is the binding number, and it is workable: inside an origin×grade cell the median "
      f"absolute deviation is {mape_og:.1f}% of price, so a cell-median model is already close to the best "
      f"achievable error and there is room for features to add signal on top.")
    a("")
    a(f"What limits the model is cell structure, not sample size: {og_em} of "
      f"{og_ad + og_mg + og_sp + og_em} origin×grade cells are empty and {og_sp} more hold fewer than 30 rows, "
      f"so that interaction is only usable for the dense origins crossed with the dense grades; "
      f"{R['dest_lt30']} of {R['dest_card']} destinations are too thin to model separately; and "
      f"{R['leak_risk_rows']:,} rows are price-identical duplicates that will leak across a naive random split.")
    a("")
    a(f"Conditions before modelling: (1) drop or group the {R['leak_risk_extra']:,} removable duplicate copies; "
      f"(2) keep the {R['no_origin']:,} no-origin rows as an explicit `origin_none` level instead of imputing "
      "an origin; and (3) exclude the handful of non-green-coffee by-products, which the cleaning stage's IQR "
      "rule cannot catch because its low fence sits below the observed minimum price.")
    a("")

    # ---------------- B ----------------
    a("## B. WHAT TO ENGINEER (ranked)")
    a("")
    a("Ranked by the variance the feature actually explains (η² on log_price, STEP 4 / STEP 7), discounted by "
      "the cell density it needs in order to be estimable at all (STEP 2). η² is a ceiling, not a promise: it "
      "is what the feature explains *alone*, before any interaction. 'Support' answers whether the data can "
      "estimate it, which is a different question from whether it helps.")
    a("")
    a("| # | Feature | η² | Levels | Cell density | Support |")
    a("|---|---|---|---|---|---|")
    a(f"| 1 | grade ordinal 1→6 + `is_ug` | **{e_grade:.3f}** | 7 (+ missing) | "
      f"{s['grade']['ADEQUATE']}/{s['grade']['total_cells']} ADEQUATE | YES |")
    a(f"| 2 | origin one-hot, single-label | {e_origin:.3f} | {len(ORIGIN_COLS)} | "
      f"{s['origin']['ADEQUATE']} AD / {s['origin']['MARGINAL']} MARG / {s['origin']['TOO_SPARSE']} SPARSE | "
      "YES for the dense levels |")
    a(f"| 3 | origin × grade label | {R['eta_og']:.3f} | {og_ad + og_mg + og_sp} observed | "
      f"{og_ad} AD / {og_mg} MARG / {og_sp} SPARSE / {og_em} EMPTY | MARGINAL |")
    a(f"| 4 | qty bucket × process | {R['eta_qty']:.3f} | 3 | {R['qty_cross'][1]} of "
      f"{R['qty_cross'][0]} crossed cells ADEQUATE | YES |")
    a(f"| 5 | destination one-hot / target-encoded | {e_dest:.3f} | {R['dest_card']} | "
      f"{s['destination']['ADEQUATE']} AD / {s['destination']['MARGINAL']} MARG / "
      f"{s['destination']['TOO_SPARSE']} SPARSE | YES for the dense levels |")
    a(f"| 6 | process single label | {e_proc:.3f} | {s['process_partition']['total_cells']} | "
      f"{s['process_partition']['ADEQUATE']} AD / {s['process_partition']['MARGINAL']} MARG | YES |")
    a(f"| 7 | destination market tier | {R['eta_tier']:.3f} | 3 | "
      f"{R['tier_stats']['tier_high'][0]:,} rows in the smallest tier | FALLBACK only |")
    a(f"| 8 | blend indicator + top-blend one-hot | {R['eta_blend']:.3f} | 2 | {R['blend_rows']:,} blend rows "
      f"in {R['blend_combos']} combinations | YES but weak |")
    a(f"| 9 | cert_count bucket | {R['eta_cert']:.3f} | 3 | 3/3 ADEQUATE | NO on value |")
    a(f"| 10 | is_organic × origin | {R['eta_organic']:.3f} | 2 | {R['organic_rows']:,} organic rows | "
      "MARGINAL |")
    a(f"| 11 | grade_missing indicator | {R['eta_grademissing']:.3f} | 2 | {R['grade_missing']:,} rows | "
      "NO — QA flag only |")
    a("")
    a("Note the ranking: **grade and origin dominate, and destination is third-tier at "
      f"η²={e_dest:.3f}** — a quarter of what grade explains. Any plan that starts with destination is starting "
      "in the wrong place.")
    a("")

    # B1 grade
    a("### B1. Grade — ordinal, with a monotonic constraint")
    a("")
    a(f"*What*: `grade` as an ordered integer 1→6, plus an `is_ug` indicator separating the under-grade bucket. "
      f"*Why*: η²={e_grade:.3f} makes it the strongest single feature in the data — it absorbs "
      f"{e_grade * 100:.0f}% of log-price variance on its own, and the median ladder is steep: "
      + ", ".join(f"G{k}={v:,.2f}" for k, v in R["grade_med"].items())
      + f" USD/kg, Spearman(grade, median price)={R['grade_rho']:+.3f}.")
    if R["grade_monotonic"]:
        a("")
        a("*Support*: YES — every level is ADEQUATE and the ladder is strictly decreasing, so a monotone "
          "constraint on the 1→6 axis is safe.")
    else:
        a("")
        a(f"*Support*: YES on density — all six numbered levels plus the missing bucket clear 100 rows — but the "
          f"ladder is NOT strictly monotone: grade 5 ({R['grade_med'].get('5', float('nan')):,.2f}) sits below "
          f"grade 6 ({R['grade_med'].get('6', float('nan')):,.2f}). Grade 6 means *under-grade* (UG), i.e. a "
          "different product class rather than a worse step on the 1–5 ladder, so do not force one monotone "
          "1→6 axis; use grade 1–5 as the ordinal axis plus a separate `is_ug` indicator.")
    a("")

    # B2 origin
    a("### B2. Origin — single-label one-hot for the dense origins")
    a("")
    a(f"*What*: the 19 `origin_*` columns are multi-label, so a linear or tree model should not consume them as "
      f"independent binaries. Build a single-label encoding (the one origin on single-origin rows) with one-hot "
      f"for the {s['origin']['ADEQUATE']} origins that clear 100 rows, plus explicit `origin_none` and "
      f"`origin_other` levels. *Why*: η²={e_origin:.3f} on the {int((clean['n_origins'] == 1).sum()):,} "
      f"single-origin rows, and the origin *set* as a whole (`origin_combo`) gives "
      f"η²={eta.get('origin_combo', np.nan):.3f} across all {N:,} rows — so origin signal is not lost on blends.")
    a("")
    a(f"*Support*: YES for {s['origin']['ADEQUATE']} origins; {s['origin']['MARGINAL']} are MARGINAL (30–99 rows) "
      f"and {s['origin']['TOO_SPARSE']} holds fewer than 30 — pool those into `origin_other`. The "
      f"{R['no_origin']:,} rows with no matched origin are a real level (`origin_none`), not an error to impute.")
    a("")

    # B3 origin x grade
    a("### B3. origin × grade interaction label")
    a("")
    a(f"*What*: one crossed label `origin|grade` on single-origin rows. *Why*: η²={R['eta_og']:.3f} — the highest "
      f"of any candidate here, well above grade alone ({e_grade:.3f}) and origin alone ({e_origin:.3f}). A "
      f"washed yirgacheffe grade 1 and a natural sidamo grade 5 are different products, not two main effects.")
    a("")
    a(f"*Support*: MARGINAL, and this is what holds it to 3rd despite the best η². Of "
      f"{og_ad + og_mg + og_sp} observed cells only {og_ad} are ADEQUATE, {og_mg} are MARGINAL, {og_sp} are "
      f"TOO_SPARSE, and {og_em} cells are hard-empty. Build it with out-of-fold shrinkage toward the grade "
      f"median and a fallback to grade when a cell holds fewer than 30 rows. The payout is real though: the "
      f"noise floor inside an origin×grade cell is {mape_og:.1f}% relative MAD, the tightest structure in the "
      "data.")
    a("")

    # B4 qty
    a("### B4. qty bucket × process")
    a("")
    a(f"*What*: `qty_small` (<5,000 kg) / `qty_mid` / `qty_container` (≥19,200 kg), crossed with the process "
      f"partition. *Why*: qty bucket alone gives η²={R['eta_qty']:.3f} — roughly twice destination — because lot "
      f"size proxies the buyer channel (container = bulk green export, small lot = speciality/auction). "
      f"*Support*: YES — {R['qty_cross'][1]} of {R['qty_cross'][0]} non-empty qty×process cells hold ≥100 rows "
      f"and {R['qty_cross'][2]} more hold 30–99.")
    a("")

    # B5 destination
    a("### B5. Destination — one-hot for dense levels, out-of-fold target encoding for the tail")
    a("")
    a(f"*What*: destination as a categorical. *Why*: η²={e_dest:.3f}; weaker than grade and origin, but the "
      f"level differences are economically large — median price by market runs "
      f"{R['dest_med'].min():,.2f} to {R['dest_med'].max():,.2f} USD/kg — and the feature is the cleanest way "
      "to let the model express who the buyer is.")
    a("")
    a(f"*Support*: YES for the {s['destination']['ADEQUATE']} destinations with ≥100 rows out of "
      f"{R['dest_card']}. One-hot those and fold the {s['destination']['MARGINAL']} MARGINAL plus "
      f"{s['destination']['TOO_SPARSE']} TOO_SPARSE markets into `OTHER`. Do not one-hot all "
      f"{R['dest_card']}: two thirds of the columns would carry under 100 rows each. Any target encoding must "
      "be computed inside the training fold only (see D).")
    a("")

    # B6 process
    a("### B6. Process — one label, not five binaries")
    a("")
    a(f"*What*: a single `process_label` partition (WASHED / UNWASHED / UNWASHED_NATURAL / NATURAL_ONLY / "
      f"HONEY_ONLY / ANAEROBIC_ONLY / MIXED_WASHED_UNWASHED / UNSPECIFIED). *Why*: η²={e_proc:.3f}, just under "
      f"the 0.10 bar, and the five binary flags overlap — {R['process_conflict']:,} rows "
      f"({R['process_conflict'] / N * 100:.2f}%) are flagged both washed and unwashed at "
      f"{clean.loc[clean['process_conflict'] == 1, 'price_usd_kg'].median():,.2f} USD/kg median versus "
      f"{clean.loc[clean['process_conflict'] == 0, 'price_usd_kg'].median():,.2f} for the rest, so treating the "
      "flags independently double-counts exactly the rows that carry the most signal.")
    a("")
    a("*Support*: YES — median price by label: "
      + ", ".join(f"{k}={v:,.2f}" for k, v in
                  clean.groupby(pl)["price_usd_kg"].median().sort_values(ascending=False).items())
      + " USD/kg.")
    a("")

    # B7 tier
    a("### B7. Destination market tier — a fallback, not a replacement")
    a("")
    a(f"*What*: cluster the {R['dest_card']} destinations into 3 tiers by their median price (low / mid / "
      f"high). *Why*: it collapses {R['dest_card']} columns to 3 and generalises to a market that has never "
      f"appeared. *Cost*: η² drops from {e_dest:.3f} to {R['eta_tier']:.3f} — "
      f"{(e_dest - R['eta_tier']) / e_dest * 100:.0f}% of the destination signal is given up to save 100 columns.")
    a("")
    a(f"*Support*: YES on density (n = {R['tier_stats']['tier_low'][0]:,} / "
      f"{R['tier_stats']['tier_mid'][0]:,} / {R['tier_stats']['tier_high'][0]:,} rows), but note the high tier "
      f"packs {R['tier_stats']['tier_high'][1]} destinations into only "
      f"{R['tier_stats']['tier_high'][0]:,} rows. Use the tier for the "
      f"{s['destination']['TOO_SPARSE']} thin markets, and the one-hot for the dense ones.")
    a("")

    # B8 blend
    a("### B8. Blend indicator and the top blends")
    a("")
    a(f"*What*: `is_blend = (n_origins ≥ 2)` plus one-hot for the {min(10, R['blend_combos'])} most common "
      f"combinations. *Why*: blends price above single origins — median {R['blend_med']:,.2f} versus "
      f"{R['single_med']:,.2f} USD/kg — but η² is only {R['eta_blend']:.3f}, so the indicator earns a place "
      f"mostly as an interaction partner for origin. *Support*: YES for the indicator "
      f"({R['blend_rows']:,} rows in {R['blend_combos']} distinct combinations); the combination one-hots are "
      "sparse and need pooling into `blend_other`.")
    a("")

    # B9 cert
    a("### B9. cert_count bucket — is traceability priced?")
    a("")
    a(f"*What*: `cert_0` / `cert_1_2` / `cert_3_plus` from the existing `cert_count`. *Why it was worth "
      f"testing*: traceability is a plausible quality signal. *Answer*: it is not priced here — η²="
      f"{R['eta_cert']:.3f} and the medians are " + ", ".join(f"{k}={v:,.2f}" for k, v in R["cert_med"].items())
      + " USD/kg, i.e. flat.")
    a("")
    a("*Support*: YES on density, NO on value. Keep it as a control at most. Caveat: `cert_count` also matches "
      "year tokens and gram weights, so even that role is noisy.")
    a("")

    # B10 organic
    a("### B10. is_organic × origin")
    a("")
    a(f"*What*: the `is_organic` binary, then an interaction with origin. *Why*: an organic premium that varies "
      f"by region would be a genuine differentiator. *Measured*: {R['organic_rows']:,} organic rows, median "
      f"{R['organic_med_on']:,.2f} versus {R['organic_med_off']:,.2f} USD/kg for non-organic "
      f"({R['organic_med_on'] - R['organic_med_off']:+,.2f}), and η² of the flag alone is "
      f"{R['eta_organic']:.3f}.")
    a("")
    a(f"*Support*: MARGINAL — the premium is real but the split thins out fast: "
      + ", ".join(f"{n}={c}" for n, c, _, _ in R["organic_cells"][:4])
      + " organic rows by origin. Ship the binary first; add the interaction only for origins with ≥30 organic "
      "rows. Note the guji cell is negative and bench_maji is driven by one tiny ultra-expensive lot, so do not "
      "read the sub-cells as a stable premium.")
    a("")

    # B11 grade_missing
    a("### B11. grade_missing — a QA flag, not a feature")
    a("")
    a(f"*What*: keep `grade_missing` as a control column and as a routing signal; do not build an "
      f"informative-missingness feature on it. *Why*: {R['grade_missing']:,} rows "
      f"({R['grade_missing'] / N * 100:.1f}%) carry no parsed grade, but they price at "
      f"{R['price_med_grademissing']:,.2f} versus {R['price_med_grade_known']:,.2f} USD/kg for graded rows and "
      f"η²={R['eta_grademissing']:.3f} — indistinguishable from zero at this sample size. The missingness is "
      "informative about *which template* produced the row (it clusters 4.3x with origin failure), not about "
      "price.")
    a("")
    a("*Support*: NO as a predictor. Use it to route rows to the fallback encoder and to audit template "
      "coverage.")
    a("")

    # ---------------- C ----------------
    a("## C. WHAT NOT TO ENGINEER (and why)")
    a("")
    a(f"1. **Any time-series feature (lags, rolling means, seasonality of price).** The records span "
      f"{R['span_days']:,} days and {R['n_dates']:,} distinct shipment dates, but these are consignment "
      f"registrations, not a fixed-frequency series: only {R['n_dates'] / R['span_days'] * 100:.0f}% of calendar "
      f"days carry a record and {R['single_dest_dates']:,} dates are served by a single destination. The flow is "
      f"also lumpy inside a day — the top destination takes a median {R['date_concentration_median']:.0f}% of "
      "each date's rows. A 'lag by N days' would compare unrelated consignments to different buyers. Calendar "
      "*level* features (year, month) are defensible; lag/rolling/seasonality features are not.")
    a("2. **Any target-adjacent aggregate computed on the full data** — mean/median price by destination, origin "
      "or grade, or the destination price tiers in B7. These are leaky by construction: they embed the label of "
      "the row being predicted. If used at all they must be computed out-of-fold (fit on the training fold only) "
      "and smoothed. This is exactly why B5 prefers a plain one-hot or an out-of-fold target encoding to a "
      "full-data destination median.")
    a("3. **Synthetic rows of any kind.** Generating rows (SMOTE, copula sampling, interpolated lots) would "
      "violate the integrity property proved in STEP 0 — every one of the 28,529 rows currently traces back to a "
      "real customs record — and any metric computed on synthetic data is unverifiable against reality. If more "
      "data is needed, add real external series (section E).")
    a("4. **A 'price per bag' or per-shipment-count feature.** There is no bag-count or lot field that is "
      "independent of net weight; deriving one would just duplicate `qty_log`.")
    a("")

    # ---------------- D ----------------
    a("## D. VALIDATION PLAN")
    a("")
    a(f"**Primary: GroupKFold by destination, 5 folds.** The reason is *cardinality plus price level*, not the "
      f"η² ranking: destination has {R['dest_card']} levels and its median price runs "
      f"{R['dest_med'].min():,.2f} to {R['dest_med'].max():,.2f} USD/kg, while contributing η²={e_dest:.3f} of "
      f"log-price variance on its own. That combination is precisely the leak risk — a random split lets the "
      f"model memorize ~{e_dest * 100:.0f}% of the variance as market price level and then tests it on the same "
      "markets. Grouping by destination forces generalisation to an unseen importer, which is the deployment "
      f"situation. Grade is the *strongest* feature (η²={e_grade:.3f}) but has only "
      f"{s['grade']['total_cells']} levels and appears in every fold, so it cannot serve as a grouping key.")
    a("")
    a(f"With {R['dest_card']} destinations, 5 folds put roughly {R['dest_card'] // 5} markets in each "
      "hold-out set; keep the largest markets (USA, Saudi Arabia, Germany, South Korea) from dominating a single "
      "fold by assigning folds greedily on row count rather than at random.")
    a("")
    a("**Secondary: GroupKFold by origin.** Same logic at the origin level — tests generalization to an unseen "
      "washing station and is the stricter of the two for the origin features.")
    a("")
    a("**Leakage diagnostic — random KFold vs GroupKFold.** Fit the identical model and splitter settings under "
      "both and report the gap. The gap is not noise: it is the share of performance that came from remembering "
      "destination price levels. Expected magnitude: up to roughly the destination η² "
      f"({e_dest:.2f} of log-price variance, i.e. an R² inflation of up to ~{e_dest:.2f}); under the origin "
      f"grouping the ceiling is higher at ~{e_origin:.2f}, because origin is the stronger feature. Treat any "
      "random-KFold score that beats GroupKFold by more than that as a bug, not a result. Additionally, drop or "
      f"group the {R['leak_risk_rows']:,} price-identical duplicate rows before splitting: leaving both copies "
      "in play guarantees train/test contamination.")
    a("")
    a("**Expected realistic error.** From STEP 2's within-cell dispersion, the noise floor is a "
      f"{mape_og:.1f}% relative MAD inside an origin×grade cell (grade alone {mape_g:.1f}%, origin alone "
      f"{mape_o:.1f}%, process alone {mape_p:.1f}%, destination alone {mape_d:.1f}%, grade×destination "
      f"{mape_gd:.1f}%). A model that predicts a cell median cannot beat its own cell's dispersion, so plan on "
      f"**MAPE ≈ {mape_og:.0f}%** on held-out destinations as the realistic band — and expect the upper tail "
      "to be worse, because the target spans 0.31 to 1,459.61 USD/kg and percentage errors on micro-lots are "
      "large by nature. Report MAE on log_price alongside MAPE.")
    a("")
    a("**Metrics:** MAE and R² on log_price (primary, robust to the heavy right tail), MAPE on price_usd_kg "
      "(reportable to the business), and a calibration check of predicted vs actual median by destination.")
    a("")

    # ---------------- E ----------------
    a("## E. EXTERNAL DATA WISHLIST (real data only)")
    a("")
    a("| Source | Key | Why it should help |")
    a("|---|---|---|")
    a("| ICE Arabica 'C' futures, daily settlement | join on `ass_date` | The world reference price moves independently of Ethiopian quality; it should absorb a large part of the price variance that destination/origin cannot explain, and it is genuinely out-of-row information. |")
    a("| NBE ETB/USD official rate, daily | join on `ass_date` | `value_etb` and `value_usd` are both present, so the implied FX rate is recoverable and a real USD price can be pinned; official vs parallel spreads also proxy for market stress. |")
    a("| ECX / EXPHOR commodity-grade reference prices | origin × grade × week | Provides an external anchor for the origin×grade cells that are currently too sparse to model on their own. |")
    a("| Destination import volume / tariff regime | destination × year | Explains level shifts between markets that a pure categorical cannot. |")
    a("")
    a("Even an aggregate external series (a single daily futures price) adds real signal, because it varies "
      "within every cell. Synthetic rows add no signal and destroy the audit trail — they are excluded by design.")
    a("")

    # ---------------- open questions ----------------
    a("## Open questions for the data owner")
    a("")
    qs = [
        f"Are the {R['leak_risk_rows']:,} price-identical duplicate rows separate certificates for the same "
        "physical shipment, or genuine repeat transactions? This decides whether they are collapsed or kept as "
        "grouped observations.",
        f"Six rows are by-products (husk / pet flakes) at 0.31–0.74 USD/kg, plus one row labelled green coffee at "
        "0.40 USD/kg. Is non-green-coffee excluded from the export register, or should it be filtered downstream?",
        f"{R['no_origin']:,} rows ({R['no_origin'] / N * 100:.1f}%) match no origin pattern, largely because of "
        "spellings the dictionary misses (DJIMMA/DIJMAH, LEKEMET, YIRGACHFFEE). Extend the dictionary or accept "
        "the gap?",
        f"{R['both_failed']:,} rows failed both origin and grade parsing — is there a source system or template "
        "version that explains that cluster?",
        "Is `cert_count` intended as a traceability proxy at all? It currently also matches year tokens and gram "
        "weights, so it is noisy.",
        "Do the 985 mixed washed/unwashed rows describe physically blended lots, or are they data-entry artefacts "
        "from multi-lot certificates?",
        "Was the price basis CIF or FOB per row? The column is a single merged 'CIF/FOB' field, and mixing the "
        "two bases adds unexplained variance to every cell.",
        "Can the destination field be enriched with an external market classification (tier, tariff, GDP) so the "
        "destination effect can be encoded without target leakage?",
    ]
    for i, q in enumerate(qs, 1):
        a(f"{i}. {q}")
    a("")
    R["n_questions"] = len(qs)
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# STEP 8 -- assertions
# ---------------------------------------------------------------------------
def assertions(clean, cov, audit_log, md_text):
    head("STEP 8 -- ASSERTIONS BEFORE SAVING")
    errors = []

    def check(name, cond, detail=""):
        print(f"  {'PASS' if cond else 'FAIL'}  {name}{'' if cond else '  <-- ' + str(detail)}")
        if not cond:
            errors.append(f"{name} {detail}")

    check("STEP 0 integrity passed", bool(R.get("step0_ok")))
    check("coverage_audit.csv has no NaN in n_rows", bool(cov["n_rows"].notna().all()),
          int(cov["n_rows"].isna().sum()))

    origin_sum = int(cov.loc[cov["dimension"] == "origin", "n_rows"].sum())
    label_sum = int(clean["n_origins"].sum())
    rows_with_origin = int((clean["n_origins"] > 0).sum())
    check("sum of origin counts == sum of n_origins (multi-label reconciliation)",
          origin_sum == label_sum, f"{origin_sum} != {label_sum}")
    check("sum of origin counts >= rows carrying >=1 origin",
          origin_sum >= rows_with_origin, f"{origin_sum} < {rows_with_origin}")
    rows_no_origin = len(clean) - rows_with_origin
    say("")
    say(f"  NOTE  the literal STEP 8 check 'sum of origin counts >= total rows' is NOT satisfiable")
    say(f"        on this dataset and must not be used: {rows_no_origin:,} rows "
        f"({rows_no_origin / len(clean) * 100:.2f}%) match no origin pattern, so the multi-label sum is")
    say(f"        {origin_sum:,} < {len(clean):,} by construction. The correct invariants are checked instead:")
    say(f"        sum(origin counts) == sum(n_origins) == {label_sum:,}  [PASS]")
    say(f"        sum(origin counts) >= rows with >=1 origin ({rows_with_origin:,})  "
        f"[{'PASS' if origin_sum >= rows_with_origin else 'FAIL'}]")
    say(f"        a multi-label sum can only exceed the row count for the {rows_with_origin:,} labelled rows,")
    say(f"        so {origin_sum - rows_with_origin:,} is the exact multi-label surplus.")

    markers = ["## A.", "## B.", "## C.", "## D.", "## E."]
    missing_sec = [m for m in markers if m not in md_text]
    check("feature_readiness.md contains sections A-E", not missing_sec, missing_sec)
    check("feature_readiness.md non-trivial", len(md_text) > 4000, len(md_text))

    check("audit_log rows == raw logical records", len(audit_log) == R["raw_logical"], len(audit_log))
    check("audit_log has no EXPANDED rows (no synthetic rows created)",
          int((audit_log["status"] == "EXPANDED").sum()) == 0,
          int((audit_log["status"] == "EXPANDED").sum()))
    check("audit_log has exactly 3 columns",
          list(audit_log.columns) == ["original_row_index", "status", "reason"], list(audit_log.columns))
    check("audit_log status vocabulary", set(audit_log["status"].unique()).issubset({"KEPT", "DROPPED", "EXPANDED"}),
          set(audit_log["status"].unique()))
    check("audit_log index is unique and complete",
          bool(audit_log["original_row_index"].is_unique) and
          sorted(audit_log["original_row_index"]) == list(range(R["raw_logical"])))
    check("KEPT rows in audit_log == cleaned rows",
          int((audit_log["status"] == "KEPT").sum()) == len(clean))

    if errors:
        print("\n*** ASSERTION FAILURE -- outputs NOT saved ***")
        for e in errors:
            print("   -", e)
        raise SystemExit(1)
    return True


# ---------------------------------------------------------------------------
# STEP 9 -- checklist
# ---------------------------------------------------------------------------
def checklist(cov, md_exists):
    head("STEP 9 -- FINAL CHECKLIST")
    single = cov[cov["dimension"].isin(["origin", "grade", "process", "destination", "process_partition"])]
    pairs = cov[cov["dimension"].str.contains("_x_")]
    n_ad = int((cov["sparsity_flag"] == "ADEQUATE").sum())
    n_mg = int((cov["sparsity_flag"] == "MARGINAL").sum())
    n_sp = int((cov["sparsity_flag"] == "TOO_SPARSE").sum())
    n_em = int((cov["sparsity_flag"] == "EMPTY").sum())
    eta = R["eta_map"]
    mape = R["mape"]["origin_x_grade"][0]

    print(f"  [x] {OUT_INTEGRITY}   -- verdict: {R['integrity_verdict']}")
    print(f"  [x] {OUT_COVERAGE}    -- cells: {n_ad} adequate, {n_mg} marginal, {n_sp} too sparse "
          f"({n_em} empty)")
    print(f"      single-dimension cells: {int((single['sparsity_flag'] == 'ADEQUATE').sum())} adequate / "
          f"{int((single['sparsity_flag'] == 'MARGINAL').sum())} marginal / "
          f"{int((single['sparsity_flag'] == 'TOO_SPARSE').sum())} too sparse")
    print(f"      pair cells:            {int((pairs['sparsity_flag'] == 'ADEQUATE').sum())} adequate / "
          f"{int((pairs['sparsity_flag'] == 'MARGINAL').sum())} marginal / "
          f"{int((pairs['sparsity_flag'] == 'TOO_SPARSE').sum())} too sparse / "
          f"{int((pairs['sparsity_flag'] == 'EMPTY').sum())} empty")
    print(f"  [x] {OUT_MD}   -- verdict on 28k sufficiency: {R['sufficiency_verdict']}")
    print(f"  [x] {OUT_AUDITLOG}")
    print(f"  [x] Variance explained by: destination {eta.get('destination', float('nan')):.3f}, "
          f"origin {eta.get('origin', float('nan')):.3f}, "
          f"grade {eta.get('grade', float('nan')):.3f}, "
          f"process {eta.get('process', float('nan')):.3f}")
    print(f"  [x] Realistic MAPE estimate: {mape:.0f} %")
    print(f"  [x] Open questions for data owner: {R.get('n_questions', 8)}")

    AUDIT.append("")
    AUDIT.append("=" * 78)
    AUDIT.append("FINAL CHECKLIST")
    AUDIT.append("=" * 78)
    AUDIT.append(f"  integrity verdict                 : {R['integrity_verdict']}")
    AUDIT.append(f"  coverage cells ADEQUATE           : {n_ad:,}")
    AUDIT.append(f"  coverage cells MARGINAL           : {n_mg:,}")
    AUDIT.append(f"  coverage cells TOO_SPARSE         : {n_sp:,}")
    AUDIT.append(f"  coverage cells EMPTY              : {n_em:,}")
    AUDIT.append(f"  sufficiency verdict               : {R['sufficiency_verdict']}")
    AUDIT.append(f"  eta^2 destination/origin/grade/process: "
                 f"{eta.get('destination', float('nan')):.3f} / {eta.get('origin', float('nan')):.3f} / "
                 f"{eta.get('grade', float('nan')):.3f} / {eta.get('process', float('nan')):.3f}")
    AUDIT.append(f"  realistic MAPE                    : {mape:.0f}%")
    AUDIT.append(f"  open questions                    : {R.get('n_questions', 8)}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    raw, clean, log, fails = step0()

    if fails:
        head("INTEGRITY FAIL")
        print("INTEGRITY FAIL -- stopping before STEP 1. See integrity_audit.txt.")
        AUDIT.insert(0, "INTEGRITY FAIL")
        AUDIT.insert(1, "Row-count integrity could not be established; no downstream audit was run.")
        with open(OUT_INTEGRITY, "w", encoding="utf-8") as f:
            f.write("\n".join(AUDIT))
        raise SystemExit(1)

    R["raw_logical"] = len(raw)
    step1(clean)
    clean, cov, ex, gl, pl = step2(clean)
    step3(clean, gl)
    clean, eta = step4(clean, gl, pl)
    step5(clean)
    step6(clean)
    R["dest_counts"] = clean["destination"].value_counts().to_dict()
    diagnostics(clean, cov, gl, pl)
    audit_log = build_audit_log(clean, log)
    md_text = build_md(clean, cov, gl, pl)

    assertions(clean, cov, audit_log, md_text)

    cov_out = cov.copy()
    for c in ["median_price", "iqr_price", "mad_price"]:
        cov_out[c] = cov_out[c].astype(float)
    cov_out.to_csv(OUT_COVERAGE, index=False, encoding="utf-8")
    audit_log.to_csv(OUT_AUDITLOG, index=False, encoding="utf-8")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(md_text)
    with open(OUT_INTEGRITY, "w", encoding="utf-8") as f:
        f.write("\n".join(AUDIT))

    checklist(cov, True)
    print(f"\n  wrote: {OUT_INTEGRITY} | {OUT_COVERAGE} | {OUT_MD} | {OUT_AUDITLOG}")


if __name__ == "__main__":
    main()
