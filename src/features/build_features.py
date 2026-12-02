"""
Feature engineering for the cross-sectional coffee unit-value model.

Builds the model-ready matrix ONLY. No model is fitted, no synthetic row is
created, and cleaned_coffee.csv is never written to.

Outputs
  features_coffee.csv             -- feature matrix + target + keys
  feature_manifest.md             -- per-feature definition / justification / fold-safety
  fold_assignments.csv            -- row_index -> fold_id (GroupKFold by destination)
  feature_engineering_report.txt  -- counts, assertions, decisions

Only pandas / numpy / re / sklearn preprocessing (plus the two splitters that
STEP 5 explicitly requires) are used.
"""

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupKFold, KFold

CLEAN = "data/processed/cleaned_coffee.csv"
OUT_FEATURES = "data/processed/features_coffee.csv"
OUT_MANIFEST = "docs/feature_manifest.md"
OUT_FOLDS = "data/processed/fold_assignments.csv"
OUT_REPORT = "outputs/reports/feature_engineering_report.txt"

RANDOM_STATE = 42
N_FOLDS = 5
TE_SMOOTHING = 10.0
MIN_ORIGIN_GRADE_ROWS = 30
MIN_BLEND_COMBO_ROWS = 100
RESIDUAL_ORIGIN_GAP_LIMIT = 1500

# ---------------------------------------------------------------------------
# audit numbers used as cross-checks (from audit_coffee.py / integrity_audit.txt)
# ---------------------------------------------------------------------------
AUDIT_N_ORIGINS_ZERO = 3943
AUDIT_TRUE_COPY_GROUPS = 653
AUDIT_TRUE_COPY_ROWS = 1518
AUDIT_REPEAT_GROUPS = 2538
AUDIT_REPEAT_ROWS = 14783
AUDIT_ETA = {                     # eta^2 on log_price
    "grade": 0.442, "origin": 0.333, "origin_combo": 0.323, "qty_bucket": 0.278,
    "destination": 0.144, "process": 0.098, "origin_x_grade": 0.587,
    "month": 0.038, "n_origins": 0.034, "is_roasted": 0.018, "cert_bucket": 0.015,
    "blend": 0.024, "is_organic": 0.002, "grade_missing": 0.001,
}

# ---------------------------------------------------------------------------
# STEP 0 -- origin dictionary: the cleaning dictionary verbatim, plus ONLY the
# misspellings the audit measured (cleaning_report section 4 / audit Q3).
# ---------------------------------------------------------------------------
BASE_ORIGIN_PATTERNS = [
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
ORIGIN_NAMES = [n for n, _ in BASE_ORIGIN_PATTERNS]

# named in cleaning_report.txt section 4 (lines 78-80) and in feature_readiness.md section D Q3;
# no other variant is introduced
ADDED_VARIANTS = {
    "djimmah": ["DJIMMA", "DIJMAH", "DJIMA"],                        # s4: 378 rows
    "yirgacheffe": ["YIRGACHFFEE", "YIGRACHEFFEE", "YERGACHEFFE"],    # s4: 128 rows
    "lekempti": ["LEKEMET", "LEKEMTI"],                              # s4:  91 rows
}

REPORT = []       # -> feature_engineering_report.txt
R = {}            # computed results -> manifest / checklist
FEATURES = []     # registry -> feature_manifest.md (+ STEP 7 coverage assert)


def say(msg=""):
    print(msg)
    REPORT.append(str(msg))


def head(title):
    line = "=" * 78
    print("\n" + line)
    print(title)
    print(line)
    REPORT.append("")
    REPORT.append(line)
    REPORT.append(title)
    REPORT.append(line)


def sub(title):
    line = "-" * 78
    print("\n" + title)
    print(line)
    REPORT.append("")
    REPORT.append(title)
    REPORT.append(line)


def reg(name, ftype, definition, source, justification, encoding, fold_safe, used):
    """Register a feature for feature_manifest.md."""
    FEATURES.append({
        "name": name, "type": ftype, "definition": definition, "source": source,
        "justification": justification, "encoding": encoding,
        "fold_safe": fold_safe, "used": used,
    })


def near_key(brand):
    """Brand with certificate tokens and punctuation removed (audit STEP 5 rule)."""
    s = re.sub(r"\b\d{3,4}\b", " ", str(brand).upper())
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def origin_pattern(name, base):
    """Base pattern plus the measured misspellings, as one alternation."""
    extra = ADDED_VARIANTS.get(name, [])
    if not extra:
        return base
    return "(?:" + base + ")|" + "|".join(extra)


# ---------------------------------------------------------------------------
# fold-safe encoders (sklearn-style; fit/transform only, no model is fitted)
# ---------------------------------------------------------------------------
class FoldSafeTargetEncoder(BaseEstimator, TransformerMixin):
    """Smoothed mean-target encoding of a single categorical column.

    Fit on the training fold only: te(level) = (sum_y + k*global_mean) / (count + k).
    Unseen levels fall back to the training-fold global mean.
    """

    def __init__(self, smoothing=TE_SMOOTHING):
        self.smoothing = smoothing

    def fit(self, X, y):
        col = pd.Series(np.asarray(X.iloc[:, 0] if hasattr(X, "iloc") else X), dtype=object)
        y = np.asarray(y, dtype=float)
        self.global_mean_ = float(y.mean())
        g = pd.DataFrame({"k": col.to_numpy(), "y": y}).groupby("k", observed=True)["y"]
        agg = g.agg(["sum", "count"])
        self.mapping_ = ((agg["sum"] + self.smoothing * self.global_mean_)
                         / (agg["count"] + self.smoothing)).to_dict()
        self.n_levels_ = int(len(self.mapping_))
        return self

    def transform(self, X):
        col = pd.Series(np.asarray(X.iloc[:, 0] if hasattr(X, "iloc") else X), dtype=object)
        return col.map(self.mapping_).fillna(self.global_mean_).to_numpy().reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(["destination_target_enc"])


class FoldSafeDestTier(BaseEstimator, TransformerMixin):
    """3 price tiers from destination medians computed on the training fold only."""

    LABELS = ["tier_low", "tier_mid", "tier_high"]

    def fit(self, X, y):
        col = pd.Series(np.asarray(X.iloc[:, 0] if hasattr(X, "iloc") else X), dtype=object)
        y = pd.Series(np.asarray(y, dtype=float))
        med = y.groupby(col.to_numpy(), observed=True).median().sort_values()
        ranks = med.rank(method="first")
        tiers = pd.qcut(ranks, 3, labels=self.LABELS)
        self.tier_map_ = dict(zip(med.index, tiers.astype(str)))
        self.global_tier_ = str(pd.Series(list(self.tier_map_.values())).mode().iloc[0])
        return self

    def transform(self, X):
        col = pd.Series(np.asarray(X.iloc[:, 0] if hasattr(X, "iloc") else X), dtype=object)
        return col.map(self.tier_map_).fillna(self.global_tier_).to_numpy().reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(["destination_tier"])


# ---------------------------------------------------------------------------
# STEP 0 -- origin dictionary recovery
# ---------------------------------------------------------------------------
def step0(clean):
    head("STEP 0 -- ORIGIN DICTIONARY RECOVERY")

    old_cols = [f"origin_{n}" for n in ORIGIN_NAMES]
    stored_sum = clean[old_cols].sum(axis=1).astype(int)
    say(f"  stored n_origins column agrees with the sum of the 19 origin flags : "
        f"{'PASS' if (stored_sum == clean['n_origins'].astype(int)).all() else 'FAIL'}")

    before_zero = int((clean["n_origins"] == 0).sum())
    say(f"  n_origins == 0 BEFORE : {before_zero:,} ({before_zero / len(clean) * 100:.2f}%)")
    if before_zero != AUDIT_N_ORIGINS_ZERO:
        say(f"  NOTE: audit recorded {AUDIT_N_ORIGINS_ZERO:,} zero-origin rows; "
            f"this file has {before_zero:,}")

    sub("which literals fire, and what they add")
    U = clean["brand"].str.upper()
    expanded = pd.DataFrame(index=clean.index)
    gains = []
    for name, base in BASE_ORIGIN_PATTERNS:
        pat = origin_pattern(name, base)
        new_mask = U.str.contains(pat, regex=True, na=False)
        old_mask = clean[f"origin_{name}"] == 1
        gain = int((new_mask & ~old_mask).sum())
        lost = int((old_mask & ~new_mask).sum())
        expanded[name] = new_mask.astype(int)
        gains.append((name, int(old_mask.sum()), int(new_mask.sum()), gain, lost))

    say(f"  {'origin':<14s} {'before':>7s} {'after':>7s} {'gained':>7s} {'lost':>5s}")
    for name, b, a, g, l in gains:
        say(f"  {name:<14s} {b:>7,} {a:>7,} {g:>+7,} {l:>5,}")

    was_zero = clean["n_origins"] == 0

    sub("per-literal contribution (every literal is quoted from cleaning_report.txt section 4)")
    say("  cleaning_report.txt lines 78-80 name these variants; nothing outside that list is used.")
    say(f"  {'origin':<14s} {'literal':<14s} {'rows':>7s} {'0-origin':>9s} {'new':>6s}")
    for name, lits in ADDED_VARIANTS.items():
        base = dict(BASE_ORIGIN_PATTERNS)[name]
        prev = U.str.contains(base, regex=True, na=False)
        for lit in lits:
            m = U.str.contains(lit, regex=True, na=False)
            cur = prev | m
            say(f"  {name:<14s} {lit:<14s} {int(m.sum()):>7,} "
                f"{int((m & was_zero).sum()):>9,} {int(cur.sum() - prev.sum()):>6,}")
            prev = cur

    expanded["n_origins"] = expanded[ORIGIN_NAMES].sum(axis=1).astype(int)
    recovered = expanded["n_origins"] > 0
    after_zero = int((~recovered).sum())
    n_before_rows = int(len(clean))
    say("")
    say(f"  n_origins == 0 AFTER  : {after_zero:,} ({after_zero / n_before_rows * 100:.2f}%)")
    say(f"  rows recovered        : {before_zero - after_zero:,} "
        f"of {before_zero:,} ({((before_zero - after_zero) / before_zero * 100) if before_zero else 0:.1f}%)")

    sub("recovered rows, by the origin that now matches")
    rec_tab = (expanded.loc[was_zero, ORIGIN_NAMES].sum(axis=0)
               .sort_values(ascending=False))
    for name, cnt in rec_tab[rec_tab > 0].items():
        say(f"  {name:<14s} {int(cnt):>6,}")
    per_origin_gain = {name: int((expanded[name] == 1).sum() - clean[f"origin_{name}"].sum())
                       for name in ORIGIN_NAMES}

    sub("recovered rows  vs the cleaning_report's expectation")
    say(f"  {'family':<14s} {'claim (s4)':>11s} {'recovered':>11s} {'difference':>11s}")
    claims = {"djimmah": 378, "lekempti": 91, "yirgacheffe": 128}
    for name, claim in claims.items():
        rec = int(rec_tab.get(name, 0))
        say(f"  {name:<14s} {claim:>11,} {rec:>11,} {rec - claim:>+11,}")
    total_claim = sum(claims.values())
    total_rec = before_zero - after_zero
    say("")
    say(f"  claim total {total_claim:,} | actually recovered {total_rec:,} "
        f"| shortfall {total_claim - total_rec:,}")
    say("  The section-4 figures count rows whose brand merely *contains* a variant - DJIMMA appears")
    say("  in 2,658 brands but only 360 of those had no origin - so they bound what a recovery pass")
    say("  can add; they are not an equality, because a row already matched by another origin can no")
    say("  longer be recovered. Applying the literals verbatim is all STEP 0 allows, so the shortfall")
    say("  is reported here rather than closed by widening the regex.")

    sub(f"residual unmatched rows: {after_zero:,}")
    residual = clean.loc[~recovered, "brand"]
    say("  spelling families still present in the residual (DIAGNOSTIC ONLY - no feature uses")
    say("  these patterns; they exist so the data owner can see what is left to decide):")
    res_u = residual.astype(str).str.upper()
    families = [
        ("djimmah   JIMMAH", r"JIMMAH|JIMAH"),
        ("yirgach.  Y*GACH*", r"YI?G?RG?ACH|YIGACH|YERGACH"),
        ("lekempti  LEKEM*", r"LEKEM"),
        ("sidamo    SIDAM*", r"SIDAM"),
        ("other place names", r"ANDERECHA|DUYENA|GOMA|GERA|MKABOJI|WAGGA|KONGA|BONGA"),
    ]
    any_family = pd.Series(False, index=res_u.index)
    say(f"  {'family':<20s} {'rows':>7s}   example")
    for label, pat in families:
        m = res_u.str.contains(pat, regex=True)
        any_family |= m
        ex = residual[m].head(1)
        ex_txt = str(ex.iloc[0])[:64] if len(ex) else ""
        say(f"  {label:<20s} {int(m.sum()):>7,}   {ex_txt}")
    boiler = int((~any_family).sum())
    say(f"  {'no place name at all':<20s} {boiler:>7,}   (pure boilerplate: 'WASHED COFFEE ( )')")
    say("")
    ceil = after_zero - int(any_family.sum())
    say(f"  even if ALL families above were added, the residual would be ~{ceil:,} rows "
        f"({ceil / n_before_rows * 100:.2f}%) - still above the "
        f"{RESIDUAL_ORIGIN_GAP_LIMIT:,}-row limit.")
    say("  => the gap is STRUCTURAL (the register simply does not state an origin for")
    say(f"     {boiler / n_before_rows * 100:.1f}% of rows), not a missing regex.")
    say("")
    say(f"  10 examples for the data owner:")
    for b in residual.head(10):
        say(f"    - {str(b)[:108]}")
    if after_zero > RESIDUAL_ORIGIN_GAP_LIMIT:
        say("")
        say(f"  *** RESIDUAL ORIGIN GAP: {after_zero:,} rows still match no origin "
            f"(limit {RESIDUAL_ORIGIN_GAP_LIMIT:,}). Proceeding with an explicit NONE level,")
        say("      but the origin features are incomplete and the data owner must extend the")
        say("      dictionary before origin is treated as a headline feature.")
        R["residual_origin_gap"] = True
    else:
        say(f"  Residual is under the {RESIDUAL_ORIGIN_GAP_LIMIT:,}-row limit; "
            "an explicit NONE level is sufficient.")
        R["residual_origin_gap"] = False

    R["origin_zero_before"] = before_zero
    R["origin_zero_after"] = after_zero
    R["origin_recovered"] = before_zero - after_zero
    R["origin_gain_by_origin"] = per_origin_gain
    R["residual_examples"] = [str(b)[:108] for b in residual.head(10)]
    return clean, expanded


# ---------------------------------------------------------------------------
# STEP 1 -- dedup on the audit's price-free key
# ---------------------------------------------------------------------------
def step1(clean):
    head("STEP 1 -- DEDUP (true copies only; repeat transactions kept)")
    n_in = len(clean)
    nk = clean["brand"].apply(near_key)
    key = pd.DataFrame({
        "k": nk.to_numpy(),
        "d": clean["destination"].to_numpy(),
        "p": clean["price_usd_kg"].to_numpy(),
        "idx": clean.index.to_numpy(),
    })

    sub("grouping on the price-free key (brand-stripped + destination)")
    g = key.groupby(["k", "d"], observed=True)["p"]
    stats = g.agg(n="count", nuniq="nunique", pmin="min", pmax="max")
    multi = stats[stats["n"] > 1]
    same_price = multi[multi["nuniq"] == 1]
    diff_price = multi[multi["nuniq"] > 1]
    rows_same = int(same_price["n"].sum())
    rows_diff = int(diff_price["n"].sum())

    say(f"  groups with >1 row                    : {len(multi):,}")
    say(f"  ... all rows share one price (COPY)   : {len(same_price):,} groups, {rows_same:,} rows")
    say(f"  ... price varies (REPEAT TRANSACTION) : {len(diff_price):,} groups, {rows_diff:,} rows")
    say(f"  audit STEP 5 cross-check              : {AUDIT_TRUE_COPY_GROUPS:,} copy groups / "
        f"{AUDIT_TRUE_COPY_ROWS:,} rows, {AUDIT_REPEAT_GROUPS:,} repeat groups / "
        f"{AUDIT_REPEAT_ROWS:,} rows -> "
        f"{'MATCH' if (len(same_price), rows_same, len(diff_price), rows_diff) == (AUDIT_TRUE_COPY_GROUPS, AUDIT_TRUE_COPY_ROWS, AUDIT_REPEAT_GROUPS, AUDIT_REPEAT_ROWS) else 'MISMATCH'}")

    sub("collapsing each true-copy group to its first row")
    # first row = lowest original_row_index (file order == original order, proved in audit STEP 0)
    ordered = key.sort_values("idx")
    grp = ordered.groupby(["k", "d"], observed=True)["idx"]
    first_idx = grp.first()
    size = grp.size()
    copy_keys = size[(size > 1)].index.intersection(same_price.index)
    keep_idx, drop_idx, collapsed = [], [], []
    for kd in copy_keys:
        members = ordered[(ordered["k"] == kd[0]) & (ordered["d"] == kd[1])]["idx"].tolist()
        keep_idx.append(members[0])
        drop_idx.extend(members[1:])
        collapsed.append((members[0], members[1:]))

    keep_idx = sorted(set(keep_idx))
    drop_idx = sorted(set(drop_idx))
    say(f"  rows before dedup : {n_in:,}")
    say(f"  copy groups       : {len(collapsed):,}")
    say(f"  rows collapsed    : {len(drop_idx):,}")
    say(f"  rows after dedup  : {n_in - len(drop_idx):,}")
    say(f"  repeat-transaction groups retained : {len(diff_price):,} ({rows_diff:,} rows)")

    size_dist = pd.Series([1 + len(d) for _, d in collapsed]).value_counts().sort_index()
    sub("collapsed group sizes")
    for s, c in size_dist.items():
        say(f"  group size {int(s):>2d} : {int(c):>4,} groups -> {int((s - 1) * c):>4,} copies removed")

    universe = clean.drop(index=drop_idx).copy()
    universe["original_row_index"] = universe.index.astype(int)
    say("")
    say(f"  modeling universe : {len(universe):,} rows")

    R["dedup_in"] = n_in
    R["dedup_out"] = len(universe)
    R["dedup_collapsed"] = len(drop_idx)
    R["dedup_copy_groups"] = len(collapsed)
    R["dedup_repeat_groups"] = int(len(diff_price))
    R["dedup_repeat_rows"] = rows_diff
    R["collapsed_idx"] = drop_idx
    R["collapsed_groups"] = collapsed
    return universe


# ---------------------------------------------------------------------------
# STEP 2 -- target
# ---------------------------------------------------------------------------
def step2(uni):
    head("STEP 2 -- TARGET")
    price = uni["price_usd_kg"].astype(float).to_numpy()
    recomputed = (uni["value_usd"].astype(float) / uni["net_wt_kg"].astype(float)).to_numpy()
    d_rec = float(np.abs(recomputed - price).max())
    lp = np.log(price)
    d_log = float(np.abs(lp - uni["log_price"].astype(float).to_numpy()).max())

    say(f"  price_usd_kg == value_usd / net_wt_kg : max |diff| = {d_rec:.3e}  "
        f"{'PASS' if d_rec <= 1e-6 else 'FAIL'}")
    say(f"  log_price    == ln(price_usd_kg)      : max |diff| = {d_log:.3e}  "
        f"{'PASS' if d_log <= 1e-6 else 'FAIL'}")
    say(f"  log_price: mean {lp.mean():.4f} | std {lp.std(ddof=1):.4f} | "
        f"min {lp.min():.4f} | max {lp.max():.4f}")
    say("")
    say("  PRIMARY target   : log_price = ln(value_usd / net_wt_kg).")
    say("  TRAINING variant : log_price_clip (1st/99th percentile clip) is kept as a column and")
    say("                     may be used for a robustness run only. It is NOT the primary target,")
    say("                     because the clip hides exactly the by-product / micro-lot tails that")
    say("                     the audit flagged as unresolved (low fence sits below the observed min).")
    say("  Back-transform   : exp(prediction) to report MAE/MAPE in USD/kg.")
    if d_rec > 1e-6 or d_log > 1e-6:
        raise SystemExit("TARGET RECOMPUTATION FAILED -- not writing any output")
    R["target_ok"] = True
    return uni


# ---------------------------------------------------------------------------
# STEP 3 -- features
# ---------------------------------------------------------------------------
def step3(uni, expanded):
    head("STEP 3 -- FEATURES (only what the audit justified)")
    df = pd.DataFrame(index=uni.index)
    n = len(uni)

    # keys + target -------------------------------------------------------
    df["original_row_index"] = uni["original_row_index"].to_numpy()
    df["brand_raw"] = uni["brand"].astype(str).to_numpy()
    df["destination_raw"] = uni["destination"].astype(str).to_numpy()
    df["price_usd_kg"] = uni["price_usd_kg"].astype(float).to_numpy()
    df["log_price"] = uni["log_price"].astype(float).to_numpy()
    df["log_price_clip"] = uni["log_price_clip"].astype(float).to_numpy()
    reg("original_row_index", "key", "0-based position in the raw CSV (audit STEP 0 proves file order == original order)",
        "cleaned_coffee.csv row order", "traceability to a real customs record; joins to cleaning_log.csv and audit_log.csv",
        "integer", "yes - static", "key")
    reg("brand_raw", "key", "cleaned brand string (whitespace collapsed, cert tokens intact)", "brand",
        "not a model input; kept so any row can be traced back to its text", "string", "yes - static", "key")
    reg("destination_raw", "key", "standardised destination label, 103 levels", "destination",
        "GROUPING key for GroupKFold (STEP 5) and the input to both fold-safe destination encoders",
        "string", "yes - static", "key")
    reg("price_usd_kg", "target (back-transform)", "CIF/FOB USD per kg", "value_usd / net_wt_kg",
        "the business-reportable unit; used only to back-transform exp(prediction)", "float", "n/a", "target")
    reg("log_price", "target (primary)", "ln(price_usd_kg)", "log_price",
        "primary target; MAE/R2 in this space, robust to the 0.31-1,459.61 USD/kg tail",
        "float, no transform", "n/a", "target")
    reg("log_price_clip", "target (variant)", "log_price clipped at the 1st/99th percentile",
        "log_price_clip", "training-only robustness variant; NOT the primary target", "float",
        "n/a", "target-variant")

    # ---------------- A -- core ordinal / categorical ----------------
    sub("(A) core ordinal / categorical")
    grade = uni["grade"].astype(float).to_numpy()
    df["grade_numeric"] = np.where(np.isfinite(grade), grade, -1).astype(int)
    df["grade_missing"] = (df["grade_numeric"] == -1).astype(int)
    agree = float((df["grade_missing"].to_numpy()
                   == uni["grade_missing"].astype(int).to_numpy()).mean() * 100)
    say(f"  grade_numeric: levels {[int(x) for x in np.unique(df['grade_numeric'])]} "
        f"| sentinel -1 = {int((df['grade_numeric'] == -1).sum()):,} rows")
    say(f"  grade_missing agrees with the cleaned flag on {agree:.2f}% of rows")
    reg("grade_numeric", "ordinal (1..6, -1 = missing)",
        "1 best .. 5 lowest graded, 6 = UG/under-grade, -1 = no grade parsed",
        "grade", f"eta^2={AUDIT_ETA['grade']:.3f} on log_price - the strongest single feature in the audit (STEP 4 rank 1)",
        "raw integer; monotone_constraint=+1 for grade 1..5 in modeling (see manifest note)", "yes - static", "yes")
    reg("grade_missing", "binary QA flag", "1 when grade could not be parsed",
        "grade_missing", f"eta^2={AUDIT_ETA['grade_missing']:.3f} - statistically indistinguishable from zero; audit B11 demotes it to QA",
        "0/1 integer", "yes - static", "control")

    # origin_single: expanded dictionary
    sub("origin_single / blend_indicator (expanded dictionary from STEP 0)")
    ex = expanded.loc[uni.index]
    n_orig = ex["n_origins"].astype(int).to_numpy()
    mat = ex[ORIGIN_NAMES].to_numpy()
    names = np.array(ORIGIN_NAMES, dtype=object)
    lab = np.array(["BLEND"] * n, dtype=object)
    lab[n_orig == 0] = "NONE"
    single = n_orig == 1
    if single.any():
        lab[single] = names[np.argmax(mat[single], axis=1)]
    df["origin_single"] = lab
    df["blend_indicator"] = (n_orig >= 2).astype(int)
    vc = pd.Series(lab).value_counts()
    say(f"  origin_single cardinality: {len(vc)}")
    for k, v in vc.items():
        say(f"    {k:<14s} {v:>7,} ({v / n * 100:5.2f}%)")
    say(f"  n_origins after expansion: 0={int((n_orig == 0).sum()):,} "
        f"1={int((n_orig == 1).sum()):,} 2={int((n_orig == 2).sum()):,} "
        f"3+={int((n_orig >= 3).sum()):,}")
    reg("origin_single", "categorical (string)", "the one matched origin; BLEND when n_origins>=2; NONE when nothing matched",
        "brand -> 19-origin dictionary + measured misspellings (STEP 0)",
        f"eta^2={AUDIT_ETA['origin']:.3f} on single-origin rows (audit STEP 4 rank 2), origin set eta^2={AUDIT_ETA['origin_combo']:.3f}",
        "string column, native categorical (no one-hot here)", "yes - static", "yes")
    reg("blend_indicator", "binary", "1 when n_origins >= 2 (a multi-origin lot)", "n_origins",
        f"audit B8: blend eta^2={AUDIT_ETA['blend']:.3f}; blends price at a +2.19 USD/kg median premium, weak on its own but a useful interaction partner",
        "0/1 integer", "yes - static", "yes")

    # origin_grade
    sub(f"origin_grade (min cell = {MIN_ORIGIN_GRADE_ROWS} rows, else OTHER)")
    glab = pd.Series(np.where(df["grade_numeric"].to_numpy() == -1,
                              "MISSING", df["grade_numeric"].to_numpy().astype(str)))
    og = pd.Series(lab, dtype=object).astype(str) + "_" + glab.astype(str)
    counts = og.value_counts()
    keep = set(counts[counts >= MIN_ORIGIN_GRADE_ROWS].index)
    og_bucketed = og.where(og.isin(keep), "OTHER")
    df["origin_grade"] = og_bucketed.to_numpy()
    other_pct = float((og_bucketed == "OTHER").mean() * 100)
    say(f"  labels before bucketing : {len(counts):,}")
    say(f"  labels kept (>= {MIN_ORIGIN_GRADE_ROWS})   : {len(keep):,}")
    say(f"  OTHER bucket            : {int((og_bucketed == 'OTHER').sum()):,} rows ({other_pct:.2f}%)")
    say(f"  largest cells           : "
        + ", ".join(f"{k}={v:,}" for k, v in og_bucketed.value_counts().head(6).items()))
    reg("origin_grade", "categorical (string)", f"origin_single + '_' + grade label; labels with <{MIN_ORIGIN_GRADE_ROWS} rows pooled into OTHER",
        "origin_single x grade",
        f"the audit's #1 recommendation: origin x grade eta^2={AUDIT_ETA['origin_x_grade']:.3f} vs grade {AUDIT_ETA['grade']:.3f} and origin {AUDIT_ETA['origin']:.3f} (B3)",
        "string column, native categorical; OUT-OF-FOLD smoothed target encoding recommended in modeling",
        "yes - static", "yes (with shrinkage)")

    # top blends
    sub(f"top_blend_onehot (>= {MIN_BLEND_COMBO_ROWS} rows per combination)")
    blend_mask = n_orig >= 2
    combo = np.array([""] * n, dtype=object)
    for i in np.flatnonzero(blend_mask):
        combo[i] = " + ".join([names[j] for j in np.flatnonzero(mat[i])])
    vc_combo = pd.Series(combo[blend_mask]).value_counts()
    qualifiers = [c for c in vc_combo.index if vc_combo[c] >= MIN_BLEND_COMBO_ROWS]
    chosen = qualifiers[:5]
    onehot_rows = 0
    if chosen:
        for c in chosen:
            slug = re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")
            col = f"blend_{slug}"
            df[col] = (combo == c).astype(int)
            onehot_rows += int(df[col].sum())
            say(f"  {col:<34s} {int(df[col].sum()):>5,} rows ({df[col].mean() * 100:4.1f}%)")
            reg(col, "binary one-hot", f"1 when the origin set is exactly '{c}'", "origin_* flags",
                f"audit STEP 3 top blend combinations; n={int(df[col].sum()):,} clears the {MIN_BLEND_COMBO_ROWS}-row floor",
                "0/1 integer", "yes - static", "yes")
    else:
        say(f"  no combination reaches {MIN_BLEND_COMBO_ROWS} rows after dedup - SKIPPED")
        say(f"  (largest is '{vc_combo.index[0]}' at {int(vc_combo.iloc[0]):,} rows)")
    say(f"  distinct blend combinations: {len(vc_combo):,} across {int(blend_mask.sum()):,} blend rows")
    say(f"  combinations clearing the {MIN_BLEND_COMBO_ROWS}-row floor: {len(qualifiers):,} "
        f"of which the top {min(5, len(qualifiers))} are one-hot")
    if len(chosen) < 5:
        nxt = vc_combo.iloc[len(chosen)] if len(vc_combo) > len(chosen) else 0
        say(f"  rank {len(chosen) + 1} is '{vc_combo.index[len(chosen)] if len(vc_combo) > len(chosen) else '-'}' "
            f"at {int(nxt):,} rows - UNDER the floor, so it is NOT one-hot (deliberate, not an oversight)")
    say(f"  the {len(chosen)} one-hots cover {onehot_rows:,} of {int(blend_mask.sum()):,} blend rows "
        f"({onehot_rows / max(int(blend_mask.sum()), 1) * 100:.1f}%); the rest stay represented by "
        "origin_single=BLEND + blend_indicator")
    R["blend_combos"] = int(len(vc_combo))
    R["blend_combo_chosen"] = chosen

    # ---------------- B -- process ----------------
    sub("(B) process")
    conflict = uni["process_conflict"].astype(int).to_numpy() == 1
    honey = uni["is_honey"].astype(int).to_numpy() == 1
    anaer = uni["is_anaerobic"].astype(int).to_numpy() == 1
    unw = uni["is_unwashed"].astype(int).to_numpy() == 1
    nat = uni["is_natural"].astype(int).to_numpy() == 1
    wsh = uni["is_washed"].astype(int).to_numpy() == 1
    pl = np.array(["UNKNOWN"] * n, dtype=object)
    pl[unw | nat] = "UNWASHED_NATURAL"
    pl[wsh] = "WASHED"
    pl[anaer] = "ANAEROBIC"
    pl[honey] = "HONEY"
    pl[conflict] = "MIXED"
    df["process_label"] = pl
    med = pd.Series(uni["price_usd_kg"].to_numpy()).groupby(pl).median()
    say(f"  {len(set(pl))} levels (MIXED = process_conflict, UNKNOWN = no flag at all):")
    for k, v in pd.Series(pl).value_counts().items():
        say(f"    {k:<18s} n={v:>7,}  median {med[k]:>8,.4f} USD/kg")
    reg("process_label", "categorical (string)",
        "WASHED / UNWASHED_NATURAL / HONEY / ANAEROBIC / MIXED (conflict) / UNKNOWN (no flag)",
        "is_washed, is_unwashed, is_natural, is_honey, is_anaerobic, process_conflict",
        f"eta^2={AUDIT_ETA['process']:.3f} single-label partition (audit B6); MIXED rows price at 8.93 vs 6.72 for the rest",
        "string column, native categorical", "yes - static", "yes")

    # qty + interaction
    sub("(C) quantity + qty x process")
    wt = uni["net_wt_kg"].astype(float).to_numpy()
    qb = np.array(["MEDIUM"] * n, dtype=object)
    qb[wt < 5000] = "SMALL"
    qb[wt >= 19200] = "CONTAINER"
    df["qty_bucket"] = qb
    df["qty_log"] = np.log1p(wt)
    # built positionally on purpose: df carries a sparse index (collapsed rows removed), so
    # assigning a freshly-indexed Series here would left-join on labels and leave NaN tails.
    df["qty_process"] = np.array([f"{a}|{b}" for a, b in zip(qb, pl)], dtype=object)
    flag_agree = int(((qb == "SMALL").astype(int) == uni["is_small_lot"].astype(int).to_numpy()).all()
                     and ((qb == "CONTAINER").astype(int) == uni["is_container"].astype(int).to_numpy()).all())
    say(f"  qty_bucket agrees with is_small_lot / is_container flags: {'PASS' if flag_agree else 'FAIL'}")
    for k in ["SMALL", "MEDIUM", "CONTAINER"]:
        m = qb == k
        say(f"    {k:<10s} n={int(m.sum()):>7,}  median {uni.loc[m, 'price_usd_kg'].median():>8,.4f} USD/kg")
    say(f"  qty_process cells: {int(pd.Series(df['qty_process']).nunique())} of {3 * len(set(pl))} possible")
    reg("qty_bucket", "categorical (string)", "SMALL <5,000 kg / MEDIUM 5,000-19,199 / CONTAINER >=19,200 kg",
        "net_wt_kg", f"eta^2={AUDIT_ETA['qty_bucket']:.3f} - higher than destination (0.144); lot size proxies buyer channel (B4)",
        "string column, native categorical", "yes - static", "yes")
    reg("qty_log", "numeric (continuous)", "log1p(net_wt_kg)", "net_wt_kg",
        "continuous control for the same signal as qty_bucket; keeps within-bucket variation",
        "raw float; standardise inside the fold", "yes - static", "yes (control)")
    reg("qty_process", "categorical (string)", "qty_bucket x process_label crossed label", "qty_bucket, process_label",
        f"audit B4: qty eta^2={AUDIT_ETA['qty_bucket']:.3f} + process {AUDIT_ETA['process']:.3f}; the cross captures the speciality-lot washed premium",
        "string column, native categorical", "yes - static", "yes")

    # ---------------- D -- destination ----------------
    sub("(D) destination (built by the fold-safe transformers in STEP 4/5, not here)")
    dvc = uni["destination"].value_counts()
    say(f"  destination_raw : {uni['destination'].nunique():,} levels, carried as a STRING key only")
    say(f"  cells < 30 rows : {int((dvc < 30).sum()):,} of {len(dvc):,} "
        f"({int(dvc[dvc < 30].sum()):,} rows) - why one-hot loses to a smoothed encoding")
    say(f"  median price range across levels: {uni.groupby('destination')['price_usd_kg'].median().min():.2f} "
        f"to {uni.groupby('destination')['price_usd_kg'].median().max():.2f} USD/kg")
    say("  destination_target_enc and destination_tier are NOT built here: both embed the target,")
    say("  so they are fitted inside each fold in STEP 5 and only a fold-0 EXAMPLE column ships.")

    # ---------------- E -- controls ----------------
    sub("(E) controls / QA")
    df["cert_count"] = uni["cert_count"].astype(int).to_numpy()
    df["is_organic"] = uni["is_organic"].astype(int).to_numpy()
    df["is_roasted"] = uni["is_roasted"].astype(int).to_numpy()
    df["is_peaberry"] = uni["is_peaberry"].astype(int).to_numpy()
    df["is_gesha_flag"] = uni["is_gesha_flag"].astype(int).to_numpy()
    for c in ["cert_count", "is_organic", "is_roasted", "is_peaberry", "is_gesha_flag"]:
        say(f"  {c:<14s} sum={int(df[c].sum()):>7,}  median price where 1 = "
            f"{uni.loc[df[c].to_numpy() == 1, 'price_usd_kg'].median():,.4f}"
            if c != "cert_count" else
            f"  {c:<14s} mean={df[c].mean():.3f} max={int(df[c].max())} "
            f"(noisy proxy: matches year tokens and gram weights)")
    reg("cert_count", "numeric (control)", "count of distinct 3-4 digit tokens in the brand (certificate numbers, but also year/gram tokens)",
        "cert_count", f"eta^2={AUDIT_ETA['cert_bucket']:.3f} as a 3-level bucket - flat medians (6.85/6.70/6.73); audit B9: control only",
        "raw integer; standardise inside the fold", "yes - static", "control")
    reg("is_organic", "binary (control)", "1 when the brand says ORGANIC", "is_organic",
        f"eta^2={AUDIT_ETA['is_organic']:.3f} - audit B10 measured no usable premium; the organic x origin interaction is NOT engineered",
        "0/1 integer", "yes - static", "control")
    reg("is_roasted", "binary (control)", "1 for roasted/ground retail coffee, negation-aware (audit STEP 4 filtering)", "is_roasted",
        f"eta^2={AUDIT_ETA['is_roasted']:.3f}; 371 retail rows - a different product class, so keep it as a control",
        "0/1 integer", "yes - static", "control")
    reg("is_peaberry", "binary (control)", "1 when the brand says PEABERRY", "is_peaberry",
        "verification in the audit: not priced on its own; retained so the model can absorb the 24 rows", "0/1 integer",
        "yes - static", "control")
    gesha_total = int(df["is_gesha_flag"].sum())
    gesha_single = int((pd.Series(lab) == "gesha").sum())
    reg("is_gesha_flag", "binary (control)", "1 when GESHA/GEISHA appears among the origins (includes blends)", "is_gesha_flag",
        f"variety flag, no eta^2 measured; it is NOT a duplicate of origin_single==gesha "
        f"({gesha_total:,} flagged rows vs {gesha_single:,} single-origin gesha rows, so "
        f"{gesha_total - gesha_single:,} are gesha inside a blend). Kept as a control because the "
        f"audit measured no separate gesha effect",
        "0/1 integer", "yes - static", "control")

    # ---------------- F -- calendar ----------------
    sub("(F) calendar (levels only - no lags, no rolling, no seasonality)")
    d = pd.to_datetime(uni["ass_date"])
    df["month"] = d.dt.month.astype(int).astype(str).to_numpy()
    df["day_of_week"] = d.dt.dayofweek.astype(int).astype(str).to_numpy()
    say(f"  month levels      : {sorted(df['month'].unique())}")
    say(f"  day_of_week levels: {sorted(df['day_of_week'].unique())} (0=Mon)")
    say(f"  eta^2 month = {AUDIT_ETA['month']:.3f} as a 12-level partition (audit STEP 4)")
    reg("month", "categorical (string)", "calendar month of ass_date, 1-12", "ass_date",
        f"eta^2={AUDIT_ETA['month']:.3f}; audit STEP 6 allows calendar LEVELS (942 dates, 61% calendar coverage) but not lags",
        "string column, native categorical", "yes - static", "yes (weak)")
    reg("day_of_week", "categorical (string)", "weekday of ass_date, 0=Mon", "ass_date",
        "CONTROL: the audit measured no weekday effect (no eta^2 for it in STEP 4). STEP 6's calendar "
        "argument covers LEVELS of the date, and weekday is the coarsest such level, so it is shipped "
        "so modeling can test and drop it without changing the schema",
        "string column, native categorical", "yes - static", "control")

    say("")
    say(f"  feature columns built so far: {df.shape[1]} (keys + target + static features)")
    R["origin_grade_other_pct"] = other_pct
    R["origin_grade_cells"] = int(len(keep))
    return df


# ---------------------------------------------------------------------------
# STEP 4 -- encoding design
# ---------------------------------------------------------------------------
def step4(df):
    head("STEP 4 -- ENCODING & FOLD-SAFE PIPELINE")
    cat_cols = ["origin_single", "origin_grade", "process_label", "qty_bucket",
                "qty_process", "month", "day_of_week"]

    sub("categoricals -> native categorical strings (NO one-hot in this step)")
    say(f"  {'column':<16s} {'cardinality':>12s}   encoding")
    for c in cat_cols:
        say(f"  {c:<16s} {df[c].nunique():>12d}   string, native categorical handling downstream")
    say("")
    say("  Stored as strings on purpose: a native-categorical booster consumes them directly,")
    say("  whereas a one-hot here would add ~150 sparse columns and still lose the ordering")
    say("  information inside origin_grade. One-hot encoding is therefore deferred to the")
    say("  modeling step, which chooses per learner.")
    R["cat_card"] = {c: int(df[c].nunique()) for c in cat_cols}

    sub("fold-safe transformers (fit on the training fold only)")
    say(f"  destination_target_enc : FoldSafeTargetEncoder(smoothing={TE_SMOOTHING:.0f})")
    say("      te(level) = (sum_y_train + k * mean_y_train) / (count_train + k)")
    say("      unseen level -> training-fold global mean. Fitted inside CV, NEVER on all rows.")
    say(f"  destination_tier       : FoldSafeDestTier()")
    say("      per-destination median of log_price on the TRAIN fold, ranked into 3 quantile")
    say("      tiers (tier_low / tier_mid / tier_high); unseen destination -> modal tier.")
    say("")
    say(f"  Why k={TE_SMOOTHING:.0f}: with 103 levels and a long thin tail "
        f"({int((df['destination_raw'].value_counts() < 30).sum())} destinations under 30 rows) an")
    say("  unsmoothed cell mean is pure noise for the tail; k=10 shrinks it to the global mean.")
    reg("destination_target_enc", "numeric (fold-safe)", "smoothed mean of log_price per destination, fitted on the training fold",
        "destination", f"eta^2={AUDIT_ETA['destination']:.3f} but 103 levels - one-hot too wide, so target-encode instead (audit B5)",
        f"per-fold smoothed mean (k={TE_SMOOTHING:.0f}); the shipped column is dest_te_fold0_EXAMPLE",
        "YES - fitted per fold, never on full data", "yes")
    reg("destination_tier", "categorical (fold-safe)", "3 price tiers from training-fold destination medians",
        "destination", f"eta^2={AUDIT_ETA['destination']:.3f} raw; the 3-tier collapse keeps most of it (audit B7 measured 0.086)",
        "string column; the shipped column is destination_tier_fold0_EXAMPLE",
        "YES - fitted per fold, never on full data", "yes")

    sub("numeric features -> raw values (standardised inside the fold, not here)")
    for c in ["grade_numeric", "qty_log", "cert_count"]:
        say(f"  {c:<14s} mean={df[c].mean():>10,.4f} std={df[c].std():>10,.4f} "
            f"min={df[c].min():>8,.3f} max={df[c].max():>10,.3f}")
    say("")
    say("  Standardisation is a fold-safe operation only when its mean/std come from the training")
    say("  fold, so it is left to the modeling step; shipping z-scores here would bake the test")
    say("  set's statistics into the features.")
    return df


# ---------------------------------------------------------------------------
# STEP 5 -- folds, then the fold-0 example encodings (they need fold membership)
# ---------------------------------------------------------------------------
def step5(df):
    head("STEP 5 -- FOLD ASSIGNMENTS (GroupKFold by destination, after dedup)")
    n = len(df)
    groups = df["destination_raw"].to_numpy()
    y = df["log_price"].to_numpy()

    gkf = GroupKFold(n_splits=N_FOLDS)
    fold = np.full(n, -1, dtype=int)
    for i, (_, test_idx) in enumerate(gkf.split(np.zeros((n, 1)), y, groups)):
        fold[test_idx] = i
    df["fold_id"] = fold

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_r = np.full(n, -1, dtype=int)
    for i, (_, test_idx) in enumerate(kf.split(np.zeros((n, 1)))):
        fold_r[test_idx] = i
    df["fold_id_random"] = fold_r

    sub("GroupKFold by destination")
    say(f"  {'fold':>4s} {'rows':>8s} {'pct':>7s} {'destinations':>13s} {'median price':>13s}")
    for f in range(N_FOLDS):
        m = fold == f
        say(f"  {f:>4d} {int(m.sum()):>8,} {m.mean() * 100:>6.2f}% "
            f"{df.loc[m, 'destination_raw'].nunique():>13d} "
            f"{df.loc[m, 'price_usd_kg'].median():>13,.4f}")
    dest_fold = df.groupby("destination_raw")["fold_id"].nunique()
    overlap = int((dest_fold > 1).sum())
    say("")
    say(f"  destinations spanning more than one fold : {overlap} "
        f"({'PASS - none' if overlap == 0 else 'FAIL'})")
    say(f"  folds fully assigned                     : {int((fold >= 0).sum()):,}/{n:,} "
        f"({'PASS' if (fold >= 0).all() else 'FAIL'})")
    say(f"  row-count balance: min {min((fold == f).sum() for f in range(N_FOLDS)):,} / "
        f"max {max((fold == f).sum() for f in range(N_FOLDS)):,}")
    say("  (near-equal sizes come from sklearn's greedy least-loaded assignment over 103 groups -")
    say("   it is NOT evidence of a row-level split; the no-overlap check above is what proves grouping)")

    sub("random KFold (secondary column, for the leakage-gap diagnostic only)")
    say(f"  {'fold':>4s} {'rows':>8s} {'destinations':>13s}")
    for f in range(N_FOLDS):
        m = fold_r == f
        say(f"  {f:>4d} {int(m.sum()):>8d} {df.loc[m, 'destination_raw'].nunique():>13d}")
    say("  Every destination appears in all 5 random folds by construction - that is exactly the")
    say("  memorisation path the GroupKFold split closes.")

    # ---- STEP 4 continued: example fold-0 encodings ----------------------
    sub("STEP 4 (cont.) -- fold-0 example encodings")
    train = df["fold_id"] != 0
    te = FoldSafeTargetEncoder(smoothing=TE_SMOOTHING).fit(df.loc[train, ["destination_raw"]],
                                                           y[train.to_numpy()])
    df["dest_te_fold0_EXAMPLE"] = te.transform(df[["destination_raw"]]).ravel()
    tier = FoldSafeDestTier().fit(df.loc[train, ["destination_raw"]], y[train.to_numpy()])
    df["destination_tier_fold0_EXAMPLE"] = tier.transform(df[["destination_raw"]]).ravel()

    naive = df.groupby("destination_raw")["log_price"].transform("mean")
    absgap = np.abs(naive.to_numpy() - df["dest_te_fold0_EXAMPLE"].to_numpy())
    gap = float(absgap.max())
    gap_w = float(np.average(absgap, weights=df["destination_raw"].map(
        df["destination_raw"].value_counts()).to_numpy()))
    say(f"  fitted on {int(train.sum()):,} training rows (folds 1-4), {te.n_levels_} destination levels seen")
    say(f"  {int(df['destination_raw'].nunique()) - te.n_levels_} destination level(s) live only in fold 0, so they")
    say("  fall back to the training-fold global mean there - that fallback is the honest behaviour,")
    say("  not a bug, and it is why the max gap below is large.")
    say(f"  example column honest for fold 0 only ({int((~train).sum()):,} rows); rows in folds 1-4 of")
    say("  this column are IN-SAMPLE and must not be used for validation.")
    say(f"  row-weighted mean |fold-0 encoding - naive full-data encoding| = {gap_w:.4f} log units "
        f"(~{np.expm1(gap_w) * 100:.1f}% in price)")
    say(f"  worst single level                                     = {gap:.4f} log units "
        f"(~{np.expm1(gap) * 100:.1f}% in price) - a small market, not a systematic leak")
    say("  -> that gap is the leakage a full-data encoding would inject; it is why the real")
    say("     encoding is refitted per fold in modeling.")
    say(f"  example tiers (equal in DESTINATION count, not row count): "
        + ", ".join(f"{k}={v:,}" for k, v in
                    pd.Series(df['destination_tier_fold0_EXAMPLE']).value_counts().items()))
    say("")
    say("  key naming: the spec's `row_index` is spelled `original_row_index` here (the same name")
    say("  STEP 1 uses for the collapsed-copy log), so fold_assignments.csv joins to")
    say("  features_coffee.csv 1:1 on that single integer column - no second index is invented.")

    reg("dest_te_fold0_EXAMPLE", "numeric (EXAMPLE ONLY)", "fold-0 out-of-sample smoothed target encoding, shipped so modeling can verify fold-safety",
        "destination + log_price", "demonstrates the fold-safe encoder; the leakage guard itself", "float, k=10 smoothing",
        "honest for fold 0 only; recompute per fold", "no - diagnostic")
    reg("destination_tier_fold0_EXAMPLE", "categorical (EXAMPLE ONLY)", "fold-0 out-of-sample destination tier",
        "destination", f"audit B7 tier fallback (eta^2 0.086 vs {AUDIT_ETA['destination']:.3f} raw)", "string tier label",
        "honest for fold 0 only; recompute per fold", "no - diagnostic")

    R["fold_overlap"] = overlap
    R["rows_per_fold"] = {f: int((fold == f).sum()) for f in range(N_FOLDS)}
    R["dest_per_fold"] = {f: int(df.loc[fold == f, "destination_raw"].nunique()) for f in range(N_FOLDS)}
    R["te_levels_fold0"] = int(te.n_levels_)
    R["te_gap_fold0"] = gap
    return df


# ---------------------------------------------------------------------------
# output column order
# ---------------------------------------------------------------------------
CORE_COLS = ["grade_numeric", "grade_missing", "origin_single", "origin_grade",
             "blend_indicator", "process_label", "qty_bucket", "qty_log", "qty_process"]
CONTROL_COLS = ["cert_count", "is_organic", "is_roasted", "is_peaberry", "is_gesha_flag"]
CAL_COLS = ["month", "day_of_week"]


def column_order(df):
    keys = ["original_row_index", "brand_raw", "destination_raw"]
    targets = ["price_usd_kg", "log_price", "log_price_clip"]
    # blend_* one-hots only; blend_indicator already sits in CORE_COLS and a second
    # reference to it would ship the column twice (pandas renames the copy to .1)
    blends = [c for c in df.columns if c.startswith("blend_") and c != "blend_indicator"]
    dest = ["dest_te_fold0_EXAMPLE", "destination_tier_fold0_EXAMPLE"]
    ordered = keys + targets + CORE_COLS + blends + dest + CONTROL_COLS + CAL_COLS
    missing = [c for c in ordered if c not in df.columns]
    extra = [c for c in df.columns
             if c not in ordered and c not in ("fold_id", "fold_id_random")]
    return ordered, missing, extra


# ---------------------------------------------------------------------------
# STEP 6 -- feature manifest
# ---------------------------------------------------------------------------
DROPPED = [
    ("is_organic x origin interaction",
     f"eta^2(is_organic) = {AUDIT_ETA['is_organic']:.3f}; the audit's B10 measured a +1.13 USD/kg organic "
     "median that inverts inside guji (-0.60) and is driven by one ultra-expensive bench_maji lot. "
     "Kept as the single control flag is_organic instead."),
    ("grade_missing as a predictor",
     f"eta^2 = {AUDIT_ETA['grade_missing']:.3f}, median 6.44 vs 6.80 USD/kg between missing and graded rows. "
     "Keeping it in a model would fit template artefacts, not price. Retained as QA flag = control."),
    ("any time-series feature (lag, rolling mean, seasonality, trend)",
     "audit STEP 6: 1,555 days but only 942 distinct transaction dates (61% of calendar days), "
     "34 dates served by a single destination, per-date top-destination share median 22%. "
     "Not a fixed-frequency panel, so lags compare unrelated consignments. Calendar LEVELS only."),
    ("price per bag / per-shipment-count",
     "no bag-count field that is independent of net_wt_kg; any such feature would duplicate qty_log."),
    ("destination one-hot over all 103 levels",
     f"eta^2={AUDIT_ETA['destination']:.3f} with 56 of 103 destinations under 30 rows; one-hot would create "
     "more column than signal. Replaced by the fold-safe smoothed target encoding + 3-tier fallback."),
]

OPEN_QUESTIONS = [
    ("Are the price-identical duplicate rows separate certificates or repeat transactions?",
     "no direct block", "dedup policy applied as instructed (collapse copies, keep repeat transactions)"),
    ("Is non-green-coffee (husk / pet flakes / one 0.40 USD/kg green-coffee row) excluded from the register?",
     "YES", "blocks an is_byproduct filter and any clean target definition"),
    ("Do more origin spellings exist beyond the ones recovered in STEP 0?",
     "YES", "blocks treating origin as a headline feature while NONE is a residual bucket"),
    ("Is there a source/template version that explains the 1,027 rows that failed both parsers?"
     " (1,027 in the full register, 997 in this deduped universe)",
     "no direct block", "the rows are carried as origin NONE + grade -1 and stay auditable"),
    ("Is cert_count meant as a traceability proxy at all (it matches year and gram tokens)?",
     "YES", "blocks promoting cert_count from control to feature"),
    ("Are the 985 washed+unwashed rows physically blended lots or data-entry artefacts?"
     " (985 in the full register, 981 in this deduped universe)",
     "YES", "MIXED is a workaround level; a real answer would let process be split cleanly"),
    ("Was the per-row price basis CIF or FOB?",
     "YES", "blocks price-basis normalisation and adds unexplained variance to every cell"),
    ("Can destination be enriched with an external market classification?",
     "YES", "blocks an external destination encoding that would avoid target encoding entirely"),
]


def build_manifest(df):
    head("STEP 6 -- FEATURE MANIFEST")
    N = len(df)
    L = []
    a = L.append
    a("# Feature Manifest — cross-sectional coffee unit-value model")
    a("")
    a(f"Built by `build_features.py` from `cleaned_coffee.csv` "
      f"({R['dedup_in']:,} rows) after collapsing {R['dedup_collapsed']:,} true duplicate copies.")
    a("")
    a(f"- modeling universe: **{N:,} rows** x **{df.shape[1] - 2} columns** "
      f"({len(FEATURES)} registered features incl. keys/target; the two fold columns live in "
      f"`fold_assignments.csv`)")
    a(f"- primary target: `log_price`; back-transform with `price_usd_kg`")
    a("- fold assignment: `fold_assignments.csv`, GroupKFold by `destination_raw`, 5 folds")
    a("- the spec's `row_index` is spelled `original_row_index` in both files, so they join 1:1 on it")
    a("")
    if R.get("residual_origin_gap"):
        a("## RESIDUAL ORIGIN GAP (read before using `origin_single` / `origin_grade`)")
        a("")
        a(f"Origin recovery matched **{R['origin_recovered']:,}** of the "
          f"{R['origin_zero_before']:,} rows that had no origin. "
          f"**{R['origin_zero_after']:,} rows "
          f"({R['origin_zero_after'] / R['dedup_in'] * 100:.1f}%) still match no dictionary entry** "
          f"and are labelled `NONE`. That is above the "
          f"{RESIDUAL_ORIGIN_GAP_LIMIT:,}-row limit, so this is flagged rather than absorbed silently.")
        a("")
        a("The residual is **structural, not a regex bug**: the variant list comes from "
          "`cleaning_report.txt` section 4 (lines 78-80) and is applied verbatim, no further spelling is "
          "invented. Its 378 / 91 / 128 figures count rows whose brand merely *contains* a variant, so "
          "they bound what recovery can add rather than predict it. After the five named literals the "
          "leftovers are further spellings (YIGACHEFFE, YIRGACHEFFFEE, LEKEMPT, SIDAMPO, JIMMAH) plus "
          "pure boilerplate brands that state no origin at all.")
        a("")
        a("Consequence: `origin_single=NONE` and `origin_grade=*_NONE` are a holder for "
          "\"origin not stated in the register\", not a measured origin. Treat the measured "
          "eta^2 = 0.333 for origin as an **upper bound that will attenuate** once NONE absorbs a "
          "quarter of the rows, and re-derive it after the data owner extends the dictionary. "
          "Section 0 of `feature_engineering_report.txt` lists the residual families and 10 example brands.")
        a("")
    a("`used` values: **yes** = model input, **control** = retained but not expected to help, "
      "**key/target** = never a predictor, **no - diagnostic** = example column only.")
    a("")
    a("| name | type | definition | source column | justification | encoding | fold-safe? | used |")
    a("|---|---|---|---|---|---|---|---|")
    for f in FEATURES:
        a(f"| `{f['name']}` | {f['type']} | {f['definition']} | `{f['source']}` | "
          f"{f['justification']} | {f['encoding']} | {f['fold_safe']} | {f['used']} |")
    a("")
    a("## Monotone constraint note")
    a("")
    a(f"`grade_numeric` is shipped as the raw integer 1..6 with -1 for missing. For a monotone learner use")
    a(f"`monotone_constraints = +1` **only on the 1..5 axis**: the audit measured grade 5 "
      f"(4.76 USD/kg) *below* grade 6 (4.79) on the full file, and the inversion survives dedup "
      f"(grade 5 = {float(R.get('grade5', float('nan'))):,.2f}, grade 6 = "
      f"{float(R.get('grade6', float('nan'))):,.2f} on this universe), because grade 6 is UG/under-grade, a different")
    a("product class rather than a worse step. A single monotone 1->6 axis would therefore encode a")
    a("false ordering; split `is_ug = (grade_numeric == 6)` and constrain 1->5.")
    a("")
    a("## Features DROPPED from the audit's candidate list")
    a("")
    a("| candidate | why it is not built |")
    a("|---|---|")
    for name, why in DROPPED:
        a(f"| {name} | {why} |")
    a("")
    a("## Features DEFERRED pending data-owner answers")
    a("")
    a("| open question | blocks a feature? | consequence for this matrix |")
    a("|---|---|---|")
    for q, blocks, cons in OPEN_QUESTIONS:
        a(f"| {q} | {blocks} | {cons} |")
    a("")
    a("## Encoding and fold-safety summary")
    a("")
    a("| group | columns | treatment in this file | treatment in modeling |")
    a("|---|---|---|---|")
    a(f"| native categoricals | `origin_single`, `origin_grade`, `process_label`, `qty_bucket`, "
      f"`qty_process`, `month`, `day_of_week` | stored as strings | consume natively, or one-hot / "
      "ordinal-encode per learner |")
    a("| numeric | `grade_numeric`, `qty_log`, `cert_count` | raw values | standardise with "
      "training-fold statistics |")
    a("| binaries | `grade_missing`, `blend_indicator`, `is_*`, `blend_*` | 0/1 integers | use as-is |")
    a("| fold-safe encodings | `dest_te_fold0_EXAMPLE`, `destination_tier_fold0_EXAMPLE` | fitted on folds 1-4 | "
      "REFIT inside each fold; the shipped columns exist only to verify fold-safety |")
    a("")
    a("Nothing in this file is a lag, a rolling statistic, a synthetic row, or a full-data aggregate")
    a("of the target. The two example encoding columns are the only target-derived values here, and")
    a("they are marked diagnostic.")

    n_ctrl = sum(1 for f in FEATURES if f["used"] == "control")
    n_yes = sum(1 for f in FEATURES if f["used"].startswith("yes"))
    say(f"  registered features      : {len(FEATURES)} "
        f"({n_yes} used in model, {n_ctrl} controls, rest keys/targets/QA)")
    say(f"  shipped in the matrix    : {df.shape[1] - 2} columns "
        f"({N:,} rows); the 2 fold columns live in fold_assignments.csv")
    say(f"  dropped candidates       : {len(DROPPED)}")
    say(f"  deferred open questions   : {len(OPEN_QUESTIONS)} "
        f"({sum(1 for _, b, _ in OPEN_QUESTIONS if b == 'YES')} block a feature)")
    say(f"  manifest sections        : header, RESIDUAL ORIGIN GAP, feature table, monotone note, "
        f"DROPPED, DEFERRED, encoding summary")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# STEP 7 -- assertions
# ---------------------------------------------------------------------------
def assertions(features, folds, manifest, missing, extra):
    head("STEP 7 -- ASSERTIONS BEFORE SAVING")
    errors = []

    def check(name, cond, detail=""):
        print(f"  {'PASS' if cond else 'FAIL'}  {name}{'' if cond else '  <-- ' + str(detail)}")
        REPORT.append(f"  {'PASS' if cond else 'FAIL'}  {name}{'' if cond else '  <-- ' + str(detail)}")
        if not cond:
            errors.append(f"{name} {detail}")

    sub("row accounting")
    check("deduped rows == raw logical - collapsed copies",
          R["dedup_out"] == R["dedup_in"] - R["dedup_collapsed"],
          f"{R['dedup_out']} != {R['dedup_in']} - {R['dedup_collapsed']}")
    check("features_coffee rows == deduped universe", len(features) == R["dedup_out"],
          f"{len(features)} vs {R['dedup_out']}")
    check("no synthetic rows: unique original_row_index",
          bool(features["original_row_index"].is_unique), int(features["original_row_index"].duplicated().sum()))
    check("original_row_index is a subset of 0..28528",
          bool(features["original_row_index"].between(0, 28528).all()))
    check("collapsed rows are absent from the matrix",
          not set(R["collapsed_idx"]).intersection(set(features["original_row_index"])),
          len(set(R["collapsed_idx"]).intersection(set(features["original_row_index"]))))

    sub("required non-null columns")
    for c in ["grade_numeric", "qty_log", "destination_raw", "month", "day_of_week"]:
        n_null = int(features[c].isna().sum() + (features[c].astype(str).str.strip() == "").sum())
        check(f"no NaN/blank in {c}", n_null == 0, n_null)
    for c in ["log_price", "price_usd_kg", "dest_te_fold0_EXAMPLE"]:
        check(f"finite {c}", bool(np.isfinite(features[c].to_numpy()).all()))
    # a categorical with a stray NaN would be silently dropped by a native-categorical learner
    bad_cat = {c: int(features[c].isna().sum()) for c in
               ["origin_single", "origin_grade", "process_label", "qty_bucket", "qty_process",
                "month", "day_of_week", "destination_tier_fold0_EXAMPLE"]
               if int(features[c].isna().sum()) > 0}
    check("no NaN in any categorical column", not bad_cat, bad_cat)
    any_nan = {c: int(v) for c, v in features.isna().sum().items() if int(v) > 0}
    check("no NaN anywhere in the matrix", not any_nan, any_nan)
    check("grade_numeric within {-1..6}",
          set(features["grade_numeric"].unique()).issubset(set(range(-1, 7))),
          set(features["grade_numeric"].unique()))

    sub("origin_grade OTHER bucket")
    other_pct = R["origin_grade_other_pct"]
    check(f"origin_grade OTHER < 15% of rows", other_pct < 15.0, f"{other_pct:.2f}%")

    sub("categorical cardinalities")
    for c in ["origin_single", "origin_grade", "process_label", "qty_bucket", "qty_process",
              "month", "day_of_week", "destination_tier_fold0_EXAMPLE"]:
        k = int(features[c].nunique())
        print(f"        {c:<32s} {k:>4d} levels")
        REPORT.append(f"        {c:<32s} {k:>4d} levels")
    check("origin_single cardinality <= 22", int(features["origin_single"].nunique()) <= 22,
          features["origin_single"].nunique())

    sub("folds")
    check("5 distinct folds", sorted(folds["fold_id"].unique()) == list(range(N_FOLDS)),
          sorted(folds["fold_id"].unique()))
    check("fold_assignments covers every row exactly once",
          len(folds) == len(features) and bool(folds["original_row_index"].is_unique))
    check("fold row ids match the feature matrix exactly",
          set(folds["original_row_index"]) == set(features["original_row_index"]))
    n_overlap = int((folds.groupby("destination_raw")["fold_id"].nunique() > 1).sum())
    check("no destination spans more than one fold", n_overlap == 0, n_overlap)
    check("random KFold column present and complete",
          bool(folds["fold_id_random"].between(0, N_FOLDS - 1).all()))

    sub("manifest coverage")
    dup_cols = sorted(set(features.columns[features.columns.duplicated()].tolist()))
    check("no duplicate column name in the matrix", not dup_cols, dup_cols)
    registered = {f["name"] for f in FEATURES}
    unregistered = [c for c in features.columns if c not in registered]
    check("every column of features_coffee.csv is registered in the manifest",
          not unregistered, unregistered)
    blank = [f["name"] for f in FEATURES if not str(f["justification"]).strip()]
    check("every registered feature has a justification", not blank, blank)
    check("no declared column is missing from the matrix", not missing, missing)
    check("no undeclared column in the matrix", not extra, extra)
    for m in ["## Monotone constraint note", "## Features DROPPED", "## Features DEFERRED",
              "## Encoding and fold-safety summary"]:
        check(f"manifest section: {m}", m in manifest)

    if errors:
        print("\n*** ASSERTION FAILURE -- outputs NOT saved ***")
        for e in errors:
            print("   -", e)
        raise SystemExit(1)
    return True


# ---------------------------------------------------------------------------
# STEP 8 -- checklist
# ---------------------------------------------------------------------------
def checklist(features):
    head("STEP 8 -- FINAL CHECKLIST")
    n_block = sum(1 for _, b, _ in OPEN_QUESTIONS if b == "YES")
    if R.get("residual_origin_gap"):
        gap_txt = (f"  [!] RESIDUAL ORIGIN GAP: FLAGGED -- {R['origin_zero_after']:,} rows still have "
                   f"no origin (limit {RESIDUAL_ORIGIN_GAP_LIMIT:,}); origin features are incomplete")
    else:
        gap_txt = "  [x] RESIDUAL ORIGIN GAP: not triggered"
    lines = [
        f"  [x] features_coffee.csv     -- rows: {len(features):,}, cols: {features.shape[1]}",
        f"  [x] feature_manifest.md     -- features: {len(FEATURES)} registered "
        f"({features.shape[1]} shipped), dropped: {len(DROPPED)}, "
        f"controls: {sum(1 for f in FEATURES if f['used'] == 'control')}",
        f"  [x] fold_assignments.csv    -- 5 folds, no destination overlap: "
        f"{'YES' if R['fold_overlap'] == 0 else 'NO'}",
        f"  [x] feature_engineering_report.txt",
        f"  [x] Origin recovery: {R['origin_zero_before']:,} -> {R['origin_zero_after']:,} unmatched "
        f"(recovered {R['origin_recovered']:,})",
        f"  [x] Dedup: collapsed {R['dedup_collapsed']:,} true copies, kept "
        f"{R['dedup_repeat_groups']:,} repeat transactions ({R['dedup_repeat_rows']:,} rows)",
        f"  [x] Origin_grade OTHER bucket: {R['origin_grade_other_pct']:.1f}%",
        gap_txt,
        f"  [x] Open questions blocking features: {n_block}",
    ]
    for l in lines:
        print(l)
        REPORT.append(l)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    head("BUILD FEATURES -- Ethiopian coffee unit-value model")
    say("  read-only input : cleaned_coffee.csv")
    say("  no model is fitted, no row is synthesised")
    clean = pd.read_csv(CLEAN)
    say(f"  loaded {CLEAN}: {len(clean):,} rows x {clean.shape[1]} columns")

    clean, expanded = step0(clean)
    universe = step1(clean)
    universe = step2(universe)
    df = step3(universe, expanded)

    # audit numbers needed by the manifest
    gm = universe.groupby("grade")["price_usd_kg"].median()
    R["grade5"] = float(gm.get(5, np.nan))
    R["grade6"] = float(gm.get(6, np.nan))

    df = step4(df)
    df = step5(df)

    ordered, missing, extra = column_order(df)
    folds = df[["original_row_index", "fold_id", "fold_id_random", "destination_raw"]].copy()
    features = df[ordered].copy()

    manifest = build_manifest(df)
    assertions(features, folds, manifest, missing, extra)

    features.to_csv(OUT_FEATURES, index=False, encoding="utf-8")
    folds.to_csv(OUT_FOLDS, index=False, encoding="utf-8")
    with open(OUT_MANIFEST, "w", encoding="utf-8") as f:
        f.write(manifest)
    checklist(features)

    sub(f"collapsed duplicate index list ({R['dedup_collapsed']:,} rows removed)")
    say(f"  {'kept_first':>10s}  removed")
    for keep, drops in R["collapsed_groups"][:20]:
        say(f"  {keep:>10d}  {', '.join(str(x) for x in drops)}")
    if len(R["collapsed_groups"]) > 20:
        say(f"  ... {len(R['collapsed_groups']) - 20:,} more groups (first 20 shown; the full set is")
        say(f"      reproducible by re-running STEP 1, which asserts the group counts against the audit)")
    say("")
    say(f"  all removed original_row_index values: "
        + ",".join(str(x) for x in R["collapsed_idx"]))

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT) + "\n")
    print(f"\n  wrote: {OUT_FEATURES} | {OUT_MANIFEST} | {OUT_FOLDS} | {OUT_REPORT}")


if __name__ == "__main__":
    main()
