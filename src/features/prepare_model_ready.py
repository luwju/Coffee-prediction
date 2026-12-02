"""
Missing-data handling for the cross-sectional coffee unit-value model.

Applies the agreed rules to the feature matrix and emits a modeling-ready file.
No model is fitted, no value is imputed, and every input is opened read-only.

Inputs (read-only)
  features_coffee.csv              -- feature matrix from build_features.py
  fold_assignments.csv             -- fold_id 0..4 (GroupKFold by destination)
  feature_manifest.md              -- per-feature justification
  feature_engineering_report.txt   -- counts and decisions behind the matrix
  split_assignments.csv            -- role TRAIN_CV / HOLDOUT_FOLD5
  cleaned_coffee.csv               -- opened ONLY to re-derive origin labels as proof
                                      that origin_single was parsed, not imputed

Outputs
  model_ready_coffee.csv           -- final matrix, missing data categorised
  missing_data_handling.md         -- rules, per-column counts, limitations (A-D)
  missing_data_report.txt          -- assertions, counts, flags
  grade_monotone_map.csv           -- the monotone constraint mapping (valid grades)

pandas / numpy / re only. Standard-library re is used for the origin cross-check.
"""

import os

import numpy as np
import pandas as pd

FEATURES_CSV = "data/processed/features_coffee.csv"
FOLDS_CSV = "data/processed/fold_assignments.csv"
SPLIT_CSV = "data/processed/split_assignments.csv"
CLEAN_CSV = "data/processed/cleaned_coffee.csv"
MANIFEST = "docs/feature_manifest.md"
FEATURE_REPORT = "outputs/reports/feature_engineering_report.txt"

OUT_MODEL = "data/processed/model_ready_coffee.csv"
OUT_MD = "outputs/reports/missing_data_handling.md"
OUT_TXT = "outputs/reports/missing_data_report.txt"
OUT_MAP = "data/processed/grade_monotone_map.csv"

HOLDOUT_FOLD = 4                 # "FOLD5" in 1-based naming == fold_id 4
TRAIN_ROLE = "TRAIN_CV"
HOLDOUT_ROLE = "HOLDOUT_FOLD5"

NONE_IMBALANCE_LIMIT = 20.0      # folded share above this -> NONE_IMBALANCE
HOLDOUT_SKEW_LIMIT = 10.0        # holdout-vs-train gap in pp -> HOLDOUT_NONE_SKEW
OTHER_LIMIT = 15.0               # origin_grade OTHER share ceiling
SMOOTHING_K = 10.0               # documented, NOT applied here

GRADE_LEVELS = {"1", "2", "3", "4", "5", "6", "MISSING"}

# the feature-engineering dictionary, repeated verbatim so the cross-check in STEP 3
# re-derives origin labels from the raw brand text instead of trusting the shipped column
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
ADDED_VARIANTS = {
    "djimmah": ["DJIMMA", "DIJMAH", "DJIMA"],
    "yirgacheffe": ["YIRGACHFFEE", "YIGRACHEFFEE", "YERGACHEFFE"],
    "lekempti": ["LEKEMET", "LEKEMTI"],
}

OUT_COLUMNS = [
    # keys
    "original_row_index", "fold_id", "fold_id_random", "role",
    # target
    "log_price", "price_usd_kg",
    # features
    "origin_single", "origin_grade", "blend_indicator",
    "grade_cat", "grade_valid_numeric", "grade_missing",
    "process_label", "qty_bucket", "qty_process", "qty_log",
    "destination_raw",
    "month", "day_of_week",
    "cert_count", "is_organic", "is_roasted", "is_peaberry", "is_gesha_flag",
    # example only
    "dest_te_fold0_EXAMPLE",
]
FEATURE_COLUMNS = [c for c in OUT_COLUMNS
                   if c not in ("original_row_index", "fold_id", "fold_id_random", "role",
                                "log_price", "price_usd_kg", "dest_te_fold0_EXAMPLE")]

# statuses for the inventory in the markdown table
ACTION = {
    "original_row_index": "key - join back to cleaning_log / audit_log",
    "brand_raw": "DROPPED - free text; it embeds the very tokens the origin and cert features parse",
    "destination_raw": "kept, no imputation - 103 levels, encoded per fold in modeling",
    "price_usd_kg": "target back-transform - never a predictor",
    "log_price": "primary target",
    "log_price_clip": "DROPPED - training-only robustness variant, not shipped to the model",
    "grade_numeric": "REPLACED by grade_cat + grade_valid_numeric (the -1 sentinel is a footgun)",
    "grade_missing": "QA flag kept as control",
    "origin_single": "kept, 'NONE' retained as a literal category",
    "origin_grade": "kept, sparse cells already pooled into OTHER at feature engineering",
    "blend_indicator": "kept as-is",
    "process_label": "kept, MIXED/UNKNOWN are real categories",
    "qty_bucket": "kept as-is",
    "qty_log": "kept raw - scaled inside the fold",
    "qty_process": "kept as-is",
    "cert_count": "kept as control - scaled inside the fold",
    "is_organic": "control flag",
    "is_roasted": "control flag",
    "is_peaberry": "control flag",
    "is_gesha_flag": "control flag",
    "month": "kept as string category",
    "day_of_week": "kept as string category",
    "dest_te_fold0_EXAMPLE": "EXAMPLE ONLY - modeling must ignore and recompute per fold",
    "destination_tier_fold0_EXAMPLE": "DROPPED - a tier column must be refitted per fold",
    "grade_cat": "NEW - categorical grade with 'MISSING' as a literal level",
    "grade_valid_numeric": "NEW - 1..6 float, NaN where grade is missing (monotone axis only)",
    "fold_id": "key - primary GroupKFold split",
    "fold_id_random": "key - secondary split for the leakage-gap diagnostic",
    "role": "key - TRAIN_CV / HOLDOUT_FOLD5",
}

REPORT = []
R = {}
MD = []


def say(msg=""):
    print(msg)
    REPORT.append(str(msg))


def head(title):
    line = "=" * 78
    print("\n" + line)
    print(title)
    print(line)
    REPORT.extend(["", line, title, line])


def sub(title):
    line = "-" * 78
    print("\n" + title)
    print(line)
    REPORT.extend(["", title, line])


class Errors(list):
    def check(self, name, cond, detail=""):
        print(f"  {'PASS' if cond else 'FAIL'}  {name}{'' if cond else '  <-- ' + str(detail)}")
        REPORT.append(f"  {'PASS' if cond else 'FAIL'}  {name}"
                      f"{'' if cond else '  <-- ' + str(detail)}")
        if not cond:
            self.append(f"{name}  <-- {detail}")
        return bool(cond)


def note(msg):
    print(f"        {msg}")
    REPORT.append(f"        {msg}")


def write_report(md_text=None):
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT) + "\n")
    if md_text:
        with open(OUT_MD, "w", encoding="utf-8") as f:
            f.write(md_text)


# ---------------------------------------------------------------------------
# STEP 0 -- load, derive the missing split, assert the three files agree
# ---------------------------------------------------------------------------
def step0(E):
    head("STEP 0 -- LOAD & ASSERT INPUTS")

    sub("inputs")
    for p in [FEATURES_CSV, FOLDS_CSV, SPLIT_CSV, MANIFEST, FEATURE_REPORT]:
        say(f"  {'present' if os.path.exists(p) else 'MISSING':>8s}  {p} "
            f"({os.path.getsize(p):,} bytes)" if os.path.exists(p) else f"  MISSING  {p}")

    # month / day_of_week were declared native-categorical STRINGS in the feature manifest.
    # A plain read_csv turns "1".."12" back into integers, which would let a learner treat
    # calendar month as an ordinal slope instead of a category - the same re-typing footgun
    # grade_cat has. They are re-read as text so the shipped encoding matches the design.
    feats = pd.read_csv(FEATURES_CSV, dtype={"month": str, "day_of_week": str})
    folds = pd.read_csv(FOLDS_CSV)
    say(f"  features_coffee.csv : {len(feats):,} rows x {feats.shape[1]} cols")
    say(f"  fold_assignments.csv: {len(folds):,} rows x {folds.shape[1]} cols")
    say("  month / day_of_week read with dtype=str: declared native-categorical in the")
    say("  manifest, but a plain read coerces them to int (see STEP 7 round-trip note).")

    # ---- split_assignments.csv: supplied or derived -----------------------
    sub("data/processed/split_assignments.csv")
    if os.path.exists(SPLIT_CSV):
        R["split_created_now"] = False
        split = pd.read_csv(SPLIT_CSV)
        # a 'derived_from_fold' column is the fingerprint of this script's own derivation,
        # so a file that merely EXISTS is not the same as a file supplied by the data owner.
        R["split_derived"] = "derived_from_fold" in split.columns
        say(f"  loaded from disk: {len(split):,} rows x {split.shape[1]} cols")
        if R["split_derived"]:
            say("  PROVENANCE: this file carries 'derived_from_fold', so it was written by an")
            say("  earlier run of this script, NOT handed over by the data owner:") 
            say(f"    role = {HOLDOUT_ROLE} where fold_id == {HOLDOUT_FOLD}, else {TRAIN_ROLE}")
            say("  Treat it as a stated assumption to confirm, not as a verified input.")
            exp_role = np.where(split["derived_from_fold"].astype(int).to_numpy() == HOLDOUT_FOLD,
                                HOLDOUT_ROLE, TRAIN_ROLE)
            E.check("the on-disk split still matches the fold-4 holdout rule",
                    bool((split["role"].to_numpy() == exp_role).all()),
                    int((split["role"].to_numpy() != exp_role).sum()))
        else:
            say("  no 'derived_from_fold' column: treated as an externally supplied assignment")
            say("  and used as-is, without second-guessing the data owner's holdout.")
    else:
        R["split_derived"] = True
        R["split_created_now"] = True
        split = folds[["original_row_index", "fold_id"]].copy()
        split["role"] = np.where(split["fold_id"] == HOLDOUT_FOLD, HOLDOUT_ROLE, TRAIN_ROLE)
        split = split.rename(columns={"fold_id": "derived_from_fold"})
        split.to_csv(SPLIT_CSV, index=False, encoding="utf-8")
        say("  *** split_assignments.csv was ABSENT and has been DERIVED ***")
        say(f"  rule: role = {HOLDOUT_ROLE} where fold_id == {HOLDOUT_FOLD} "
            f"(the 5th of 5 folds, 1-based), else {TRAIN_ROLE}")
        say(f"  written: {SPLIT_CSV} ({len(split):,} rows) - a new file, nothing was overwritten.")
        say("  This is the only mapping consistent with 'HOLDOUT_FOLD5' and fold_id in 0..4;")
        say("  confirm it before the modeling step, because it fixes what counts as held out.")

    E.check("split_assignments has original_row_index and role",
            {"original_row_index", "role"}.issubset(split.columns), list(split.columns))
    E.check("split_assignments has one row per row (unique key)",
            bool(split["original_row_index"].is_unique),
            int(split["original_row_index"].duplicated().sum()))

    # ---- align the three tables on the single key -------------------------
    sub("row alignment on original_row_index")
    merged = (feats[["original_row_index"]]
              .merge(folds[["original_row_index", "fold_id", "fold_id_random", "destination_raw"]],
                     on="original_row_index", how="left", validate="one_to_one")
              .merge(split[["original_row_index", "role"]],
                     on="original_row_index", how="left", validate="one_to_one"))
    E.check("row counts equal across the three files",
            len(feats) == len(folds) == len(split),
            f"{len(feats):,} / {len(folds):,} / {len(split):,}")
    E.check("every feature row found exactly one fold row", int(merged["fold_id"].isna().sum()) == 0,
            int(merged["fold_id"].isna().sum()))
    E.check("every feature row found exactly one role", int(merged["role"].isna().sum()) == 0,
            int(merged["role"].isna().sum()))
    E.check("feature order preserved (keys align positionally)",
            bool((merged["original_row_index"].to_numpy()
                  == feats["original_row_index"].to_numpy()).all()))

    # ---- domain of the two assignment columns -----------------------------
    sub("assignment domains")
    fold_vals = sorted(int(v) for v in merged["fold_id"].unique())
    role_vals = sorted(merged["role"].dropna().unique().tolist())
    say(f"  fold_id values : {fold_vals}")
    say(f"  role values    : {role_vals}")
    E.check("fold_id subset of {0,1,2,3,4}", set(fold_vals) <= set(range(5)), fold_vals)
    E.check("role subset of {TRAIN_CV, HOLDOUT_FOLD5}",
            set(role_vals) <= {TRAIN_ROLE, HOLDOUT_ROLE}, role_vals)
    E.check("both roles present", set(role_vals) == {TRAIN_ROLE, HOLDOUT_ROLE}, role_vals)

    # ---- the holdout must be destination-disjoint -------------------------
    tr = merged.loc[merged["role"] == TRAIN_ROLE, "destination_raw"]
    ho = merged.loc[merged["role"] == HOLDOUT_ROLE, "destination_raw"]
    shared = set(tr) & set(ho)
    say("")
    say(f"  TRAIN_CV destinations     : {tr.nunique():,}")
    say(f"  {HOLDOUT_ROLE} destinations: {ho.nunique():,}")
    say(f"  destinations in both      : {len(shared):,}")
    E.check("holdout is destination-disjoint from TRAIN_CV", len(shared) == 0, sorted(shared)[:5])

    sub("counts")
    say(f"  n_rows : {len(merged):,}")
    say(f"  n_cols : {feats.shape[1]}")
    say(f"  roles  : " + ", ".join(
        f"{k}={v:,} ({v / len(merged) * 100:.2f}%)"
        for k, v in merged["role"].value_counts().sort_index().items()))
    say(f"  folds  : " + ", ".join(
        f"{k}={v:,} ({v / len(merged) * 100:.2f}%)"
        for k, v in merged["fold_id"].astype(int).value_counts().sort_index().items()))
    R["n_rows"] = len(merged)
    R["n_cols_in"] = feats.shape[1]
    R["role_counts"] = merged["role"].value_counts().sort_index().to_dict()
    R["fold_counts"] = merged["fold_id"].astype(int).value_counts().sort_index().to_dict()

    if E:
        fail(E)
    return feats, merged


def fail(E):
    say("")
    say("  *** ASSERTION FAILURE -- stopping. No output file was written. ***")
    for e in E:
        say(f"      {e}")
    # overwrite the markdown too: leaving the previous run's document next to a failing
    # report is how a stale, reassuring file survives a broken run.
    stub = "\n".join(
        ["# Missing-Data Handling — RUN STOPPED", "",
         f"`prepare_model_ready.py` stopped on {len(E)} failed assertion(s), so this run wrote",
         "no `model_ready_coffee.csv`. Any copy on disk is from an earlier successful run and",
         "must not be treated as the product of this one.", "",
         "## Failed assertions", ""]
        + [f"- {e}" for e in E] + [""])
    write_report(stub)
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# STEP 1 -- origin_single: NONE is a valid category
# ---------------------------------------------------------------------------
def step1(E, feats, merged):
    head("STEP 1 -- RULE 1: origin_single = NONE IS A VALID CATEGORY")
    n = len(feats)

    sub("column check")
    E.check("origin_single exists", "origin_single" in feats.columns)
    os_dtype = feats["origin_single"].dtype
    # pandas 3 reads text columns as the new 'str' dtype, not object/category,
    # so accept any of the three rather than hard-coding object.
    E.check("origin_single is string/categorical",
            pd.api.types.is_string_dtype(os_dtype) or isinstance(os_dtype, pd.CategoricalDtype),
            os_dtype)
    say(f"  dtype: {feats['origin_single'].dtype} | levels: {feats['origin_single'].nunique()}")

    sub("NONE count")
    none_mask = (feats["origin_single"] == "NONE").to_numpy()
    n_none = int(none_mask.sum())
    say(f"  origin_single == 'NONE' : {n_none:,} rows ({n_none / n * 100:.2f}%)")
    say(f"  rows with a known origin: {n - n_none:,} ({(n - n_none) / n * 100:.2f}%)")
    say("")
    say(f"  the brief expects ~3,559. That figure is the FULL REGISTER count (28,529 rows);")
    say(f"  this matrix is the deduped universe (27,664 rows), so the NONE population shrinks")
    say(f"  by the NONE rows that were collapsed as true duplicate copies. Reconciled below.")

    # reconcile 3,559 -> 3,451 by re-deriving origins from the raw text
    sub("reconciliation: recompute origins from the raw brand text")
    clean = pd.read_csv(CLEAN_CSV)
    lab_all, n_orig_all = recompute_origins(clean)
    say(f"  cleaned_coffee.csv            : {len(clean):,} rows")
    say(f"  recomputed n_origins == 0     : {int((n_orig_all == 0).sum()):,} "
        f"({(n_orig_all == 0).mean() * 100:.2f}%)")
    say(f"  feature_engineering_report    : 3,559 (its STEP 0 'AFTER' figure)")
    R["register_none"] = int((n_orig_all == 0).sum())
    E.check("recomputed register NONE count == feature_engineering_report (3,559)",
            R["register_none"] == 3559, R["register_none"])

    key = clean["original_row_index"] if "original_row_index" in clean.columns else clean.index.to_series()
    lab_by_key = pd.Series(lab_all, index=key.to_numpy())
    survivor_lab = lab_by_key.reindex(feats["original_row_index"].to_numpy()).to_numpy()
    n_none_recomputed = int((survivor_lab == "NONE").sum())
    say(f"  of those, the ones inside the universe (not collapsed): {n_none_recomputed:,}")
    say(f"  NONE rows removed by dedup    : {R['register_none'] - n_none_recomputed:,} "
        f"of the 865 collapsed copies")
    E.check("recomputed NONE count equals the shipped origin_single NONE count",
            n_none_recomputed == n_none, f"{n_none_recomputed} vs {n_none}")
    agree_lab = float((survivor_lab == feats["origin_single"].to_numpy()).mean() * 100)
    say(f"  full label agreement (19 origins + BLEND + NONE): {agree_lab:.2f}%")
    E.check("origin_single reproduced exactly from the raw text (no imputation)",
            agree_lab == 100.0, f"{agree_lab:.2f}%")
    R["none_removed_by_dedup"] = int(R["register_none"] - n_none_recomputed)

    sub("no imputation, no backfill, no drop")
    say("  action taken on NONE rows : none. They stay in the matrix as the literal 'NONE'.")
    say("  'NONE' means 'the register states no origin', not 'unknown and fillable'.")

    # per-fold and per-role shares
    sub("per-fold NONE share")
    fold_shares = {}
    say(f"  {'fold':>4s} {'rows':>8s} {'NONE':>8s} {'share':>8s}")
    for f in range(5):
        m = (merged["fold_id"] == f).to_numpy()
        s = float(none_mask[m].mean() * 100)
        fold_shares[f] = s
        say(f"  {f:>4d} {int(m.sum()):>8,} {int(none_mask[m].sum()):>8,} {s:>7.2f}%"
            + ("   <-- NONE_IMBALANCE" if s > NONE_IMBALANCE_LIMIT else ""))
    flagged = [f for f, s in fold_shares.items() if s > NONE_IMBALANCE_LIMIT]
    if flagged:
        note(f"NONE_IMBALANCE: fold(s) {flagged} exceed {NONE_IMBALANCE_LIMIT:.0f}% NONE share")
    else:
        note(f"no fold exceeds the {NONE_IMBALANCE_LIMIT:.0f}% NONE-share limit "
             f"(spread {min(fold_shares.values()):.2f}-{max(fold_shares.values()):.2f}%)")
    R["fold_none_share"] = fold_shares
    R["none_imbalance_folds"] = flagged
    E.check("no fold exceeds the NONE-share limit", not flagged, flagged)

    sub("per-role NONE share")
    role_shares = {}
    for r in [TRAIN_ROLE, HOLDOUT_ROLE]:
        m = (merged["role"] == r).to_numpy()
        role_shares[r] = float(none_mask[m].mean() * 100)
        say(f"  {r:<14s} {int(m.sum()):>7,} rows  NONE {int(none_mask[m].sum()):>6,}  "
            f"share {role_shares[r]:>6.2f}%")
    dev = abs(role_shares[HOLDOUT_ROLE] - role_shares[TRAIN_ROLE])
    skew = dev > HOLDOUT_SKEW_LIMIT
    say(f"  holdout - train = {role_shares[HOLDOUT_ROLE] - role_shares[TRAIN_ROLE]:+.2f} pp "
        f"(limit {HOLDOUT_SKEW_LIMIT:.0f} pp)")
    say(f"  HOLDOUT_NONE_SKEW: {'YES' if skew else 'NO'}")
    R["role_none_share"] = role_shares
    R["holdout_none_skew"] = bool(skew)
    R["holdout_none_dev"] = dev
    E.check("holdout NONE share is not skewed against train", not skew, f"{dev:.2f} pp")

    sub("5 most common brands among NONE rows (evidence they are boilerplate)")
    top = feats.loc[none_mask, "brand_raw"].value_counts().head(5)
    for i, (b, c) in enumerate(top.items(), 1):
        say(f"  {i}. {c:>5,} rows  {str(b)[:88]}")
    R["none_top_brands"] = [(str(b)[:120], int(c)) for b, c in top.items()]
    return feats


def recompute_origins(clean):
    """Re-derive the origin labels from the raw brand text (same dictionary as STEP 0 of FE)."""
    U = clean["brand"].astype(str).str.upper()
    mat = np.zeros((len(clean), len(ORIGIN_NAMES)), dtype=int)
    for j, (name, base) in enumerate(BASE_ORIGIN_PATTERNS):
        extra = ADDED_VARIANTS.get(name, [])
        pat = base if not extra else "(?:" + base + ")|" + "|".join(extra)
        mat[:, j] = U.str.contains(pat, regex=True, na=False).to_numpy().astype(int)
    n_orig = mat.sum(axis=1)
    lab = np.array(["BLEND"] * len(clean), dtype=object)
    lab[n_orig == 0] = "NONE"
    single = n_orig == 1
    if single.any():
        lab[single] = np.array(ORIGIN_NAMES, dtype=object)[np.argmax(mat[single], axis=1)]
    return lab, n_orig



# ---------------------------------------------------------------------------
# STEP 2 -- grade: the -1 sentinel becomes a category, not a numeric value
# ---------------------------------------------------------------------------
def step2(E, feats):
    head("STEP 2 -- RULE 2: grade_missing IS A SENTINEL, NOT A NUMERIC -1")
    n = len(feats)

    sub("count the sentinel before touching anything")
    g = feats["grade_numeric"].to_numpy()
    n_missing = int((g == -1).sum())
    n_valid = int(np.isin(g, [1, 2, 3, 4, 5, 6]).sum())
    say(f"  grade_numeric == -1          : {n_missing:,} rows ({n_missing / n * 100:.2f}%)")
    say(f"  grade_numeric in 1..6        : {n_valid:,} rows ({n_valid / n * 100:.2f}%)")
    say(f"  anything else                : {n - n_missing - n_valid:,} rows")
    E.check("every row is either a sentinel -1 or a valid grade 1..6",
            n_missing + n_valid == n, n - n_missing - n_valid)
    E.check("grade_numeric contains no value outside {-1,1,2,3,4,5,6}",
            set(np.unique(g)) <= {-1, 1, 2, 3, 4, 5, 6}, sorted(set(np.unique(g))))

    # raw difference, quoted in the markdown: grade 6 is cheaper than grade 5
    med = feats.groupby("grade_numeric")["price_usd_kg"].median()
    say("")
    say("  why the sentinel matters here:")
    say(f"    grade 5 median {med.get(5, float('nan')):,.2f} USD/kg, "
        f"grade 6 median {med.get(6, float('nan')):,.2f} USD/kg")
    say(f"    a raw -1 would sort BELOW grade 1 ({med.get(1, float('nan')):,.2f} USD/kg), so a "
        f"monotone-increase")
    say("    constraint would read 'missing' as the cheapest, i.e. the most valuable, coffee in the file.")
    R["grade_med"] = {int(k): float(v) for k, v in med.items()}

    # ---- the direction of the constraint, measured rather than assumed -------
    sub("SIGN ALERT: does +1 agree with the data?")
    valid_rows = feats.loc[feats["grade_numeric"] != -1, ["grade_numeric", "log_price"]]
    rho_rows = float(valid_rows["grade_numeric"].corr(valid_rows["log_price"], method="spearman"))
    med_lp = valid_rows.groupby("grade_numeric")["log_price"].median()
    rho_med = float(pd.Series(med_lp.index.to_numpy())
                    .corr(pd.Series(med_lp.to_numpy()), method="spearman"))
    say(f"  Spearman(grade, log_price) row-level : {rho_rows:+.3f} over {n_valid:,} graded rows")
    say(f"  Spearman(grade, median  log_price)   : {rho_med:+.3f} over the 6 grade levels")
    say("  ")
    say("  grade 1 is the TOP grade and prices FALL as the grade number rises, so a")
    say("  monotone_direction of +1 (prediction rising with grade_valid_numeric) is the")
    say("  WRONG SIGN for log_price: applied literally it forces the model to predict dearer")
    say("  coffee for worse grades and flattens the strongest feature in the file (eta^2=0.442).")
    say("  +1 is still what the agreed artifact specifies, so it is written as agreed; the")
    say("  correction belongs to modeling: use -1 on log_price, or reverse-code the column as")
    say("  (7 - grade) and keep +1. Recorded as GRADE_MONOTONE_SIGN in the report and in")
    say("  Section B.1 of missing_data_handling.md.")
    R["rho_rows"] = rho_rows
    R["rho_med"] = rho_med
    R["sign_conflict"] = bool(rho_rows < 0 or rho_med < 0)
    if R["sign_conflict"]:
        R.setdefault("flags", []).append("GRADE_MONOTONE_SIGN")
        say("  FLAG  GRADE_MONOTONE_SIGN: +1 is increasing in grade number, decreasing in price")

    sub("build grade_cat (7-level categorical string) and grade_valid_numeric (float, NaN on missing)")
    is_missing = g == -1
    grade_cat = np.where(is_missing, "MISSING", np.array([str(int(v)) for v in g], dtype=object))
    grade_cat = np.asarray(grade_cat, dtype=object)
    grade_valid = np.where(is_missing, np.nan, g.astype(float))
    say(f"  grade_cat levels : "
        + ", ".join(f"'{k}'={v:,}" for k, v in
                     sorted(pd.Series(grade_cat).value_counts().items())))
    say(f"  grade_valid_numeric: {int(np.isnan(grade_valid).sum()):,} NaN, "
        f"{int((~np.isnan(grade_valid)).sum()):,} finite")
    say(f"  grade_valid_numeric range: {np.nanmin(grade_valid):.1f} .. {np.nanmax(grade_valid):.1f}")

    sub("assertions")
    cat_set = set(pd.Series(grade_cat).unique())
    E.check("grade_cat cardinality == 7", len(cat_set) == 7, len(cat_set))
    E.check("grade_cat set == {'1'..'6','MISSING'}", cat_set == GRADE_LEVELS, sorted(cat_set))
    nan_idx = np.isnan(grade_valid)
    E.check("grade_valid_numeric is NaN exactly where grade_cat == 'MISSING'",
            bool((nan_idx == (grade_cat == "MISSING")).all()),
            int((nan_idx != (grade_cat == "MISSING")).sum()))
    E.check("grade_valid_numeric values subset of {1,2,3,4,5,6}",
            set(np.unique(grade_valid[~nan_idx])) <= {1.0, 2.0, 3.0, 4.0, 5.0, 6.0},
            sorted(set(np.unique(grade_valid[~nan_idx]))))
    E.check("grade_valid_numeric contains no -1",
            not bool(np.isin(grade_valid[~nan_idx], -1.0).any()))
    E.check("grade_valid_numeric min == 1.0", float(np.nanmin(grade_valid)) == 1.0,
            float(np.nanmin(grade_valid)))
    E.check("grade_valid_numeric max == 6.0", float(np.nanmax(grade_valid)) == 6.0,
            float(np.nanmax(grade_valid)))
    E.check("no grade value was imputed (valid count unchanged)",
            int((~nan_idx).sum()) == n_valid, f"{int((~nan_idx).sum())} vs {n_valid}")

    sub("grade_numeric is DELETED, not overwritten")
    say("  grade_numeric leaves the output entirely. Keeping it next to grade_valid_numeric")
    say("  invites the exact bug this rule exists to prevent: someone points a monotone")
    say("  constraint at the integer column and -1 silently becomes 'cheapest'.")
    say("  grade_missing stays as a QA/control flag only (audit eta^2 = 0.001).")

    sub("data/processed/grade_monotone_map.csv")
    note_txt = ("+1 = increasing in GRADE NUMBER, which is DECREASING in price "
                f"(Spearman {R['rho_rows']:+.3f}); for log_price apply -1 or use (7-grade)")
    mp = pd.DataFrame([{"column": "grade_valid_numeric", "order_index": 0,
                        "monotone_direction": "+1", "note": note_txt}])
    mp.to_csv(OUT_MAP, index=False, encoding="utf-8")
    say("  column,order_index,monotone_direction,note")
    say("  grade_valid_numeric,0,+1," + note_txt)
    say(f"  written: {OUT_MAP} (1 data row; documentation artifact, carries no data)")
    say("  Only grade_valid_numeric receives +1. NaN rows are excluded from the monotone")
    say("  ordering by the learner, which is exactly why the NaN encoding is required.")
    say("  The 4th column is an addition on top of the agreed 3-column schema: without it the")
    say("  file states a direction that the data contradicts, and a reader would have to open")
    say("  the markdown to find out. The three agreed columns are unchanged.")
    E.check("grade_monotone_map.csv written with exactly one row", len(mp) == 1, len(mp))
    E.check("monotone map names grade_valid_numeric",
            mp["column"].tolist() == ["grade_valid_numeric"], mp["column"].tolist())
    E.check("monotone map direction is +1", mp["monotone_direction"].tolist() == ["+1"],
            mp["monotone_direction"].tolist())
    E.check("monotone map carries the sign warning",
            bool("DECREASING" in mp["note"].iloc[0]), mp["note"].iloc[0])

    R["grade_missing"] = n_missing
    R["grade_missing_pct"] = n_missing / n * 100
    R["grade_count"] = {str(k): int(v) for k, v in pd.Series(grade_cat).value_counts().items()}
    return grade_cat, grade_valid


# ---------------------------------------------------------------------------
# STEP 3 -- prove that nothing was imputed
# ---------------------------------------------------------------------------
def step3(E, feats, merged, grade_cat):
    head("STEP 3 -- RULE 3: NO IMPUTATION OF ORIGIN, GRADE OR DESTINATION")
    n = len(feats)

    sub(f"full column inventory of {FEATURES_CSV} ({n:,} rows)")
    say(f"  {'column':<34s} {'dtype':<10s} {'nulls':>7s} {'levels':>8s}  disposition")
    inv = []
    for c in feats.columns:
        nulls = int(feats[c].isna().sum())
        lv = int(feats[c].nunique(dropna=True))
        act = ACTION.get(c, "kept")
        say(f"  {c:<34s} {str(feats[c].dtype):<10s} {nulls:>7,} {lv:>8,}  {act}")
        inv.append({"column": c, "dtype": str(feats[c].dtype), "nulls": nulls,
                    "levels": lv, "action": act})
    R["inventory"] = inv

    sub("carried verbatim: snapshot taken for the positional comparison in STEP 6")
    CARRIED = ["origin_single", "origin_grade", "destination_raw", "process_label",
               "qty_bucket", "qty_process", "month", "day_of_week", "blend_indicator",
               "cert_count", "is_organic", "is_roasted", "is_peaberry", "is_gesha_flag",
               "qty_log", "log_price", "price_usd_kg", "dest_te_fold0_EXAMPLE"]
    R["carried"] = CARRIED
    R["snapshot"] = feats[CARRIED].copy()
    say(f"  {len(CARRIED)} columns are carried with no transformation at all; STEP 6 compares")
    say("  the saved matrix against this snapshot value by value, so any imputation, rounding or")
    say("  re-fill shows up as a mismatch rather than as a plausible-looking number.")
    for c in ["origin_single", "destination_raw", "origin_grade"]:
        E.check(f"{c} is present and has no null/blank", int(feats[c].isna().sum()) == 0
                and not bool((feats[c].astype(str).str.strip() == "").any()),
                int(feats[c].isna().sum()))

    sub("origin_single value domain")
    allowed_origins = set(ORIGIN_NAMES) | {"BLEND", "NONE", "OTHER"}
    obs = set(feats["origin_single"].unique())
    say(f"  observed levels ({len(obs)}): {sorted(obs)}")
    say(f"  allowed  levels ({len(allowed_origins)}): 19 dictionary origins + BLEND + NONE + OTHER")
    E.check("every origin_single value is a dictionary origin, BLEND, NONE or OTHER",
            obs <= allowed_origins, sorted(obs - allowed_origins))
    E.check("no origin_single value looks imputed (no 'UNKNOWN', 'NA', '-', 'nan' marker)",
            not (obs & {"UNKNOWN", "NA", "-", "nan", "NaN", "", "NAN"}), sorted(obs))
    say("")
    say("  verdict: origin_single was reproduced 100% from the raw brand text in STEP 1, so")
    say("  the column is a parse result, not an inference. Nothing was filled from another")
    say("  column, from a most-frequent heuristic, or by fuzzy matching.")

    sub("grade_cat domain")
    n_miss = int((grade_cat == "MISSING").sum())
    E.check("grade_cat values subset of {'1'..'6','MISSING'}",
            set(pd.Series(grade_cat).unique()) <= GRADE_LEVELS, sorted(set(grade_cat)))
    E.check("no 'MISSING' was filled with a grade",
            n_miss == R["grade_missing"], f"{n_miss} vs {R['grade_missing']}")
    say(f"  'MISSING' rows: {n_miss:,} -- identical to the -1 count, so not one sentinel")
    say("  was replaced by a guessed grade.")

    sub("destination_raw domain")
    dv = feats["destination_raw"]
    say(f"  levels: {dv.nunique():,} | nulls: {int(dv.isna().sum()):,} | "
        f"blank strings: {int((dv.astype(str).str.strip() == '').sum()):,}")
    E.check("destination_raw has no null and no blank",
            int(dv.isna().sum()) == 0 and not bool((dv.astype(str).str.strip() == "").any()))
    E.check("destination_raw has no 'UNKNOWN' marker to preserve",
            not bool((dv.astype(str).str.upper() == "UNKNOWN").any()))
    say("")
    say("  Every destination cell was already populated in the source register, so there was")
    say("  nothing to impute. No most-frequent fill was applied and no row was dropped.")

    sub("target-derived columns must not ship as features")
    for c in ["destination_target_enc", "destination_tier"]:
        E.check(f"{c} absent (must be refit per fold in modeling)", c not in feats.columns)
    E.check("destination_tier_fold0_EXAMPLE excluded from the model-ready output",
            "destination_tier_fold0_EXAMPLE" not in OUT_COLUMNS)
    E.check("dest_te_fold0_EXAMPLE kept and labelled EXAMPLE",
            "dest_te_fold0_EXAMPLE" in OUT_COLUMNS)
    say("")
    say(f"  dest_te_fold0_EXAMPLE is honest for fold 0 only; its name says EXAMPLE, and the")
    say("  markdown flags it as ignore-and-recompute. destination_tier_fold0_EXAMPLE is")
    say("  dropped outright: a tier column that is only valid for one fold is a leak waiting")
    say("  to happen if someone forgets which fold it belongs to.")
    return True


# ---------------------------------------------------------------------------
# STEP 4 -- sparse cells: pooled, never replaced
# ---------------------------------------------------------------------------
def step4(E, feats):
    head("STEP 4 -- RULE 4: SPARSE CELLS ARE POOLED, NOT REPLACED")
    n = len(feats)

    sub("origin_grade")
    og = feats["origin_grade"]
    vc = og.value_counts()
    other = int((og == "OTHER").sum())
    other_pct = other / n * 100
    say(f"  cardinality            : {og.nunique():,}")
    say(f"  OTHER rows             : {other:,} ({other_pct:.2f}%)")
    say(f"  smallest non-OTHER cell: {int(vc.drop('OTHER', errors='ignore').min()):,} rows")
    say(f"  largest cell           : {int(vc.max()):,} rows ({vc.idxmax()})")
    say(f"  cells under the 30-row floor: {int((vc < 30).sum()):,} (by construction 0, apart from OTHER)")
    E.check(f"origin_grade OTHER share < {OTHER_LIMIT:.0f}%", other_pct < OTHER_LIMIT,
            f"{other_pct:.2f}%")
    say("")
    say("  origin_grade was already built with a 30-row floor at feature engineering, so pooling")
    say("  happened there, not here. Re-bucketing it now would silently change a justified feature.")
    R["origin_grade_levels"] = int(og.nunique())
    R["origin_grade_other"] = other
    R["origin_grade_other_pct"] = other_pct

    sub("destination_raw")
    dv = feats["destination_raw"]
    dvc = dv.value_counts()
    say(f"  cardinality : {dv.nunique():,}")
    say(f"  destinations under 30 rows: {int((dvc < 30).sum()):,} "
        f"({int(dvc[dvc < 30].sum()):,} rows)")
    say(f"  destinations under 10 rows: {int((dvc < 10).sum()):,} "
        f"({int(dvc[dvc < 10].sum()):,} rows)")
    say("")
    say("  NOT one-hot encoded here (103 levels would add 103 mostly-empty columns).")
    say(f"  NOT imputed. Pooling is deferred to modeling as fold-safe target encoding with")
    say(f"  smoothing k={SMOOTHING_K:.0f}: te(level) = (sum_y + k*mean_y) / (count + k), fit on the")
    say("  training fold only, unseen destinations falling back to the training-fold mean.")
    R["dest_levels"] = int(dv.nunique())
    R["dest_under30"] = int((dvc < 30).sum())
    R["dest_under10"] = int((dvc < 10).sum())

    sub("qty_process -- a sparsity honest note")
    qp = feats["qty_process"].value_counts()
    thin = qp[qp < 30]
    say(f"  cardinality: {len(qp)} | cells under 30 rows: {len(thin)}")
    for k, v in thin.items():
        say(f"    {k:<26s} {int(v):>5,} rows")
    say("")
    say(f"  These {len(thin)} thin cells are kept as categories (no fill, no merge). A native")
    say("  categorical learner will smooth them internally; a one-hot learner will fit noise on")
    say("  them. This is stated so nobody is surprised later, not changed here.")
    R["qty_process_thin"] = {str(k): int(v) for k, v in thin.items()}

    say("")
    say("  Sparse cells are pooled via bucketing (origin_grade OTHER) and smoothing")
    say("  (destination target encoding). No cell was filled with a synthetic price.")
    return True



# ---------------------------------------------------------------------------
# STEP 5 -- assemble the model-ready matrix
# ---------------------------------------------------------------------------
def step5(E, feats, merged, grade_cat, grade_valid):
    head("STEP 5 -- BUILD MODEL_READY OUTPUT")

    sub("assemble")
    out = pd.DataFrame(index=feats.index)
    out["original_row_index"] = feats["original_row_index"].to_numpy()
    out["fold_id"] = merged["fold_id"].astype(int).to_numpy()
    out["fold_id_random"] = merged["fold_id_random"].astype(int).to_numpy()
    out["role"] = merged["role"].to_numpy()
    out["log_price"] = feats["log_price"].to_numpy()
    out["price_usd_kg"] = feats["price_usd_kg"].to_numpy()

    simple = ["origin_single", "origin_grade", "blend_indicator", "grade_missing",
              "process_label", "qty_bucket", "qty_process", "qty_log", "destination_raw",
              "month", "day_of_week", "cert_count", "is_organic", "is_roasted",
              "is_peaberry", "is_gesha_flag"]
    for c in simple:
        out[c] = feats[c].to_numpy()
    out["grade_cat"] = grade_cat
    out["grade_valid_numeric"] = grade_valid
    out["dest_te_fold0_EXAMPLE"] = feats["dest_te_fold0_EXAMPLE"].to_numpy()

    say(f"  assembled {out.shape[1]} columns from the input matrix + the two new grade columns")

    sub("column set and order")
    out = out[OUT_COLUMNS]
    missing = [c for c in OUT_COLUMNS if c not in out.columns]
    extra = [c for c in out.columns if c not in OUT_COLUMNS]
    E.check("no required output column is missing", not missing, missing)
    E.check("no undeclared output column", not extra, extra)
    E.check("column order matches the agreed order", list(out.columns) == OUT_COLUMNS)
    say(f"  keys     ({4:>2d}): " + ", ".join(OUT_COLUMNS[0:4]))
    say(f"  target   ({2:>2d}): " + ", ".join(OUT_COLUMNS[4:6]))
    say(f"  features ({len(FEATURE_COLUMNS):>2d}): " + ", ".join(FEATURE_COLUMNS))
    say(f"  example  ({1:>2d}): dest_te_fold0_EXAMPLE")

    sub("dropped from the matrix (and why)")
    say("  brand_raw                     free text; embeds the tokens origin_single and cert_count parse")
    say("  log_price_clip                training-only robustness variant, not a shipped predictor")
    say("  destination_tier_fold0_EXAMPLE a tier column valid for fold 0 only - refit per fold")
    say("  grade_numeric                 replaced by grade_cat + grade_valid_numeric (STEP 2)")

    sub("no-NaN check")
    nan_by_col = {c: int(out[c].isna().sum()) for c in out.columns}
    unexpected = {c: v for c, v in nan_by_col.items() if v > 0 and c != "grade_valid_numeric"}
    say(f"  total NaN cells: {sum(nan_by_col.values()):,}")
    say(f"  ... all of them in grade_valid_numeric: {nan_by_col['grade_valid_numeric']:,} (intentional)")
    E.check("0 NaN cells in every column except grade_valid_numeric", not unexpected, unexpected)
    E.check("grade_valid_numeric NaN count == grade_cat 'MISSING' count",
            nan_by_col["grade_valid_numeric"] == int((out["grade_cat"] == "MISSING").sum()),
            f"{nan_by_col['grade_valid_numeric']} vs {int((out['grade_cat'] == 'MISSING').sum())}")

    sub("fold / role propagation")
    E.check("fold_id carried through untouched",
            bool((out["fold_id"].to_numpy() == merged["fold_id"].to_numpy()).all()))
    E.check("role carried through untouched",
            bool((out["role"].to_numpy() == merged["role"].to_numpy()).all()))

    R["out_shape"] = out.shape
    R["nan_by_col"] = nan_by_col
    return out


# ---------------------------------------------------------------------------
# STEP 6 -- assertions before saving
# ---------------------------------------------------------------------------
def step6(E, out, md_text, feats):
    head("STEP 6 -- ASSERTIONS BEFORE SAVING")

    sub("shape and keys")
    E.check("row count == features_coffee row count", len(out) == len(feats),
            f"{len(out)} vs {len(feats)}")
    E.check("keys unique", bool(out["original_row_index"].is_unique))
    E.check("keys identical to the input, in the same order",
            bool((out["original_row_index"].to_numpy()
                  == feats["original_row_index"].to_numpy()).all()))

    sub("no NaN except the intentional grade sentinel")
    bad = {c: int(v) for c, v in out.isna().sum().items()
           if int(v) > 0 and c != "grade_valid_numeric"}
    E.check("no NaN anywhere except grade_valid_numeric", not bad, bad)

    sub("declared categorical encodings survived the build")
    for c in ["grade_cat", "month", "day_of_week"]:
        dt = out[c].dtype
        E.check(f"{c} is text, not re-typed numeric",
                pd.api.types.is_string_dtype(dt) or isinstance(dt, pd.CategoricalDtype), dt)
    E.check("month levels are the 12 calendar months as text",
            sorted(out["month"].unique(), key=int) == [str(m) for m in range(1, 13)],
            sorted(out["month"].unique(), key=int)[:4])
    E.check("day_of_week levels are the 7 weekdays as text",
            sorted(out["day_of_week"].unique(), key=int) == [str(d) for d in range(7)],
            sorted(out["day_of_week"].unique(), key=int))

    sub("grade encoding")
    gc_set = set(out["grade_cat"].unique())
    E.check("grade_cat cardinality == 7", len(gc_set) == 7, len(gc_set))
    E.check("grade_cat set == {'1','2','3','4','5','6','MISSING'}",
            gc_set == GRADE_LEVELS, sorted(gc_set))
    gv = out["grade_valid_numeric"].to_numpy()
    fin = gv[~np.isnan(gv)]
    E.check("grade_valid_numeric min == 1.0", float(fin.min()) == 1.0, float(fin.min()))
    E.check("grade_valid_numeric max == 6.0", float(fin.max()) == 6.0, float(fin.max()))
    E.check("grade_valid_numeric contains no -1", not bool((fin == -1).any()))
    E.check("grade_valid_numeric contains no 0", not bool((fin == 0).any()))
    E.check("grade_valid_numeric NaN count == grade_cat MISSING count",
            int(np.isnan(gv).sum()) == int((out["grade_cat"] == "MISSING").sum()),
            f"{int(np.isnan(gv).sum())} vs {int((out['grade_cat'] == 'MISSING').sum())}")
    E.check("grade_numeric is gone from the output", "grade_numeric" not in out.columns)

    sub("no imputation: positional equality against the input snapshot")
    snap = R["snapshot"]
    for c in R["carried"]:
        same = bool((out[c].to_numpy() == snap[c].to_numpy()).all())
        E.check(f"{c} identical to input row-for-row", same,
                int((out[c].to_numpy() != snap[c].to_numpy()).sum()))
    E.check("origin_single NONE count matches STEP 1",
            int((out["origin_single"] == "NONE").sum()) == R["none_count"],
            f"{int((out['origin_single'] == 'NONE').sum())} vs {R['none_count']}")
    E.check("destination_raw cardinality unchanged",
            int(out["destination_raw"].nunique()) == R["dest_levels"],
            f"{int(out['destination_raw'].nunique())} vs {R['dest_levels']}")

    sub("example column")
    E.check("dest_te_fold0_EXAMPLE present and finite",
            "dest_te_fold0_EXAMPLE" in out.columns
            and bool(np.isfinite(out["dest_te_fold0_EXAMPLE"].to_numpy()).all()))
    E.check("no unfold-safe destination encoder shipped",
            not ({"destination_target_enc", "destination_tier"} & set(out.columns)))
    E.check("destination_tier_fold0_EXAMPLE not shipped",
            "destination_tier_fold0_EXAMPLE" not in out.columns)
    say("  dest_te_fold0_EXAMPLE is labelled EXAMPLE in its name and flagged as")
    say("  ignore-and-recompute in missing_data_handling.md section C.")

    sub("side artifacts")
    E.check("grade_monotone_map.csv exists", os.path.exists(OUT_MAP))
    if os.path.exists(OUT_MAP):
        # read as text: a plain read coerces "+1" to the integer 1, which would hide
        # whether the file literally carries the '+1' direction string.
        mp = pd.read_csv(OUT_MAP, dtype=str)
        E.check("grade_monotone_map.csv has exactly one row", len(mp) == 1, len(mp))
        E.check("grade_monotone_map.csv names grade_valid_numeric with +1",
                mp["column"].tolist() == ["grade_valid_numeric"]
                and mp["monotone_direction"].tolist() == ["+1"],
                mp.to_dict("records"))
        E.check("monotone map keeps the three agreed columns, the note is additive",
                list(mp.columns)[:3] == ["column", "order_index", "monotone_direction"],
                list(mp.columns))
        E.check("monotone map note survives the write (says DECREASING)",
                bool("DECREASING" in str(mp.iloc[0].get("note", ""))), mp.columns.tolist())
        R["map_rows"] = int(len(mp))
    for sec in ["## Section A", "## Section B", "## Section C", "## Section D"]:
        E.check(f"missing_data_handling.md contains {sec}", sec in md_text)


# ---------------------------------------------------------------------------
# markdown report
# ---------------------------------------------------------------------------
def build_md(out):
    n = R["n_rows"]
    L = []
    a = L.append

    a("# Missing-Data Handling — cross-sectional coffee unit-value model")
    a("")
    a(f"Built by `prepare_model_ready.py` from `features_coffee.csv` ({n:,} rows).")
    a("No model was fitted, no value was imputed, and every input file was opened read-only.")
    a("")
    a("| item | value |")
    a("|---|---|")
    a(f"| output rows | {n:,} |")
    a(f"| output columns | {len(OUT_COLUMNS)} |")
    a(f"| NaN cells (all in `grade_valid_numeric`) | {int(out.isna().sum().sum()):,} |")
    a(f"| rows with no stated origin (`origin_single=NONE`) | {R['none_count']:,} "
      f"({R['none_count'] / n * 100:.2f}%) |")
    a(f"| rows with no parsed grade (`grade_cat=MISSING`) | {R['grade_missing']:,} "
      f"({R['grade_missing_pct']:.2f}%) |")
    a(f"| imputation performed | **none** |")
    a("| spec issues raised | **GRADE_MONOTONE_SIGN** (see Section B.1): `+1` is written as"
      " agreed but is the wrong sign for price |")
    a("")
    a("> **Read Section B.1 before using `grade_monotone_map.csv`.** The agreed `+1` direction is")
    a(f"> increasing in grade *number*, and grade 1 is the top grade, so price falls as the number")
    a(f"> rises (Spearman {R['rho_rows']:+.3f}). Applied literally to `log_price` it inverts the")
    a("> strongest feature in the file. The file is shipped as agreed and carries the warning in a")
    a("> `note` column; modeling should use `-1`, or reverse-code as `7 - grade` and keep `+1`.")
    a("")
    if R["split_derived"]:
        if R.get("split_created_now"):
            a("> **`split_assignments.csv` was absent and has been derived on the spot.**")
        else:
            a("> **`split_assignments.csv` exists, but it is not a data-owner artifact:** its"
              " `derived_from_fold` column shows it was produced by an earlier run of this script.")
        a(f"> Rule applied: `role = {HOLDOUT_ROLE}` where `fold_id == {HOLDOUT_FOLD}` "
          f"(the 5th of five folds), else `{TRAIN_ROLE}`. This is the only mapping consistent")
        a(f"> with the name `HOLDOUT_FOLD5` and folds numbered 0–4. The role counts are "
          f"{R['role_counts'].get(TRAIN_ROLE, 0):,} / {R['role_counts'].get(HOLDOUT_ROLE, 0):,}.")
        a("> **Confirm this mapping before the modeling step** — it decides what counts as held out.")
        a("")

    # ---------------- A ----------------
    a("## Section A — Rule 1: `origin_single = \"NONE\"` is a valid category")
    a("")
    a(f"- `origin_single == \"NONE\"`: **{R['none_count']:,} rows ({R['none_count'] / n * 100:.2f}%)**")
    a("- Action taken: **none**. No imputation, no backfill, no drop, no fuzzy match.")
    a("- `NONE` is retained as a literal category value in `model_ready_coffee.csv`.")
    a("")
    a("### Why the figure is 3,451 and not the expected ~3,559")
    a("")
    a(f"The brief's 3,559 is the **full register** figure (28,529 rows) from "
      f"`feature_engineering_report.txt` STEP 0. This matrix is the **deduped universe** "
      f"(27,664 rows), so the NONE population shrinks by the NONE rows that were collapsed as")
    a(f"true duplicate copies:")
    a("")
    a("| step | NONE rows |")
    a("|---|---|")
    a(f"| full register, expanded dictionary | {R['register_none']:,} |")
    a(f"| minus NONE rows collapsed by dedup | −{R['none_removed_by_dedup']:,} |")
    a(f"| **modeling universe (= this file)** | **{R['none_count']:,}** |")
    a("")
    a("This was verified rather than assumed: the origin labels were **re-derived from the raw")
    a("`brand` text** in `cleaned_coffee.csv` using the same 19 patterns plus the 8 measured")
    a(f"misspellings, and they reproduce `origin_single` on **100.00%** of rows "
      f"(register NONE {R['register_none']:,} → universe {R['none_count']:,}).")
    a("")
    a("### NONE share per fold")
    a("")
    a("| fold | rows | NONE rows | NONE share | flag |")
    a("|---|---|---|---|---|")
    for f in range(5):
        s = R["fold_none_share"][f]
        rows = R["fold_counts"].get(f, 0)
        nnone = int(round(s / 100 * rows))
        a(f"| {f} | {rows:,} | {nnone:,} | {s:.2f}% | "
          f"{'**NONE_IMBALANCE**' if s > NONE_IMBALANCE_LIMIT else '—'} |")
    a("")
    a(f"`NONE_IMBALANCE` threshold is {NONE_IMBALANCE_LIMIT:.0f}%; "
      f"folds flagged: **{len(R['none_imbalance_folds'])}**. "
      f"Spread is {min(R['fold_none_share'].values()):.2f}–{max(R['fold_none_share'].values()):.2f}%.")
    a("")
    a("### NONE share per role")
    a("")
    a("| role | rows | NONE share |")
    a("|---|---|---|")
    for r in [TRAIN_ROLE, HOLDOUT_ROLE]:
        a(f"| `{r}` | {R['role_counts'].get(r, 0):,} | {R['role_none_share'][r]:.2f}% |")
    a("")
    a(f"Holdout minus train: **{R['role_none_share'][HOLDOUT_ROLE] - R['role_none_share'][TRAIN_ROLE]:+.2f} pp** "
      f"(limit {HOLDOUT_SKEW_LIMIT:.0f} pp) → `HOLDOUT_NONE_SKEW`: "
      f"**{'YES' if R['holdout_none_skew'] else 'NO'}**.")
    a("")
    a("### The statement of record")
    a("")
    a("> NONE is retained as its own category. No imputation was performed. origin η²=0.333 is")
    a("> reported as an unattainable upper bound because 12.9% of rows contribute zero origin signal.")
    a("")
    a("One precision note, because the two denominators must not be mixed: the quoted 12.9% puts")
    a(f"the **full-register** NONE count (3,559) over the **deduped** universe (3,559 / {n:,} =")
    a(f"{3559 / n * 100:.2f}%). The internally consistent figure for this matrix is")
    a(f"**{R['none_count']:,} / {n:,} = {R['none_count'] / n * 100:.2f}%**. The statement above is")
    a("reproduced verbatim as agreed; the corrected share changes the size of the penalty, not the")
    a("conclusion that origin η²=0.333 is an upper bound.")
    a("")
    a("### The 5 most common brands among NONE rows")
    a("")
    a("| rows | brand |")
    a("|---|---|")
    for b, c in R["none_top_brands"]:
        a(f"| {c:,} | `{b}` |")
    a("")
    a("These are boilerplate templates and place names the dictionary does not carry "
      "(`GODERE`, `JIMMA` with a double M, and the pure form `COFFEE, NOT ROASTED OR DECAFFEINATED`).")
    a("That is evidence the NONE bucket is **not recoverable** by better matching of this dictionary;")
    a("it needs new names from the data owner, which is exactly the open question the audit raised.")
    a("")

    # ---------------- B ----------------
    a("## Section B — Rule 2: `grade_missing` is a sentinel, not a numeric −1")
    a("")
    a(f"- `grade_numeric == -1`: **{R['grade_missing']:,} rows ({R['grade_missing_pct']:.2f}%)**")
    a(f"- valid grades 1–6: **{n - R['grade_missing']:,} rows**")
    a(f"- `grade_cat` levels: "
      + ", ".join(f"'{k}' {v:,}" for k, v in sorted(R["grade_count"].items())))
    a("")
    a("### The two replacement columns")
    a("")
    a("| column | type | value for a valid grade | value for a missing grade |")
    a("|---|---|---|---|")
    a("| `grade_cat` | categorical string | `\"1\"` … `\"6\"` | `\"MISSING\"` |")
    a("| `grade_valid_numeric` | float | `1.0` … `6.0` | `NaN` |")
    a("")
    a("`grade_numeric` is **deleted from the output**, not overwritten. Leaving a −1 integer next to")
    a("`grade_valid_numeric` invites the exact bug this rule exists to prevent.")
    a("")
    a("### Why a raw −1 is dangerous")
    a("")
    a(f"Measured medians on this matrix: grade 1 {R['grade_med'].get(1, float('nan')):,.2f} USD/kg … "
      f"grade 5 {R['grade_med'].get(5, float('nan')):,.2f}, grade 6 {R['grade_med'].get(6, float('nan')):,.2f}.")
    a("A raw −1 sorts *below* grade 1, so a monotone-increasing constraint would read “missing” as")
    a("the cheapest — i.e. the most valuable — coffee in the file. Six percent of rows would be")
    a("pushed to the most expensive end by an artefact of the encoding.")
    a("")
    a("### The statement of record")
    a("")
    a("> grade_numeric −1 is NOT a numeric value; it is re-encoded as grade_cat='MISSING' and")
    a("> grade_valid_numeric=NaN. The monotonic constraint applies only to grade_valid_numeric")
    a("> values 1..6. No grade value was imputed.")
    a("")
    a(f"`grade_missing` remains in the matrix as a **QA flag only** — the audit measured η²=0.001, so")
    a("it is carried as a control and is not expected to carry signal.")
    a("")
    a(f"`{OUT_MAP}` records the single monotone row:")
    a("")
    a("```")
    a("column,order_index,monotone_direction,note")
    a("grade_valid_numeric,0,+1,+1 = increasing in GRADE NUMBER, which is DECREASING in price ...")
    a("```")
    a("")
    a("Note the grade-6 caveat carried over from the feature manifest: the measured ladder is not")
    a("monotone at the top (grade 5 is cheaper than grade 6, because grade 6 is UG/under-grade, a")
    a("different product class). The modeling step should split `is_ug = (grade_valid_numeric == 6)`.")
    a("")
    a("### Section B.1 — SIGN ALERT: `+1` is the agreed direction, but it is the wrong sign for price")
    a("")
    a("This was measured, not assumed, and it matters more than anything else in this section.")
    a("Grade 1 is the **top** grade, so price falls as the grade number rises:")
    a("")
    a("| grade | rows | median USD/kg |")
    a("|---|---|---|")
    for k in [1, 2, 3, 4, 5, 6]:
        c = R["grade_count"].get(str(k), 0)
        a(f"| {k} | {c:,} | {R['grade_med'].get(k, float('nan')):,.2f} |")
    a("")
    a(f"Spearman(grade, log_price) = **{R['rho_rows']:+.3f}** row-level over "
      f"{n - R['grade_missing']:,} graded rows, and **{R['rho_med']:+.3f}** across the six level medians.")
    a("")
    a("Consequence: a learner that takes `monotone_direction = +1` literally is forced to predict")
    a("**higher** prices for **worse** grades. That contradicts the register and would flatten the")
    a("strongest feature in the file (grade η²=0.442). The agreed artifact is still written as agreed")
    a("(one row, `+1`), so nothing silently changes the contract — but modeling must not apply it to")
    a("`log_price` unexamined. Two safe fixes, either is enough:")
    a("")
    a("1. **Use `-1` for `log_price`** (`monotone_constraints = -1` on `grade_valid_numeric`), which")
    a("   matches the data; or")
    a("2. **Reverse-code the column** as `grade_rank = 7 - grade_valid_numeric` and keep `+1`.")
    a("")
    a("The `note` column added to `grade_monotone_map.csv` carries this warning inside the file")
    a("itself, so it cannot be read as a clean instruction. The three agreed columns are unchanged.")
    a("")
    a("The same sign error is inherited from `feature_manifest.md` (which says "
      "`monotone_constraints = +1` on the 1–5 axis); that file is a read-only input here, so it is")
    a("flagged rather than edited.")
    a("")

    # ---------------- C ----------------
    a("## Section C — Rule 3: no imputation of origin, grade or destination")
    a("")
    a("> No imputation was performed on origin_single, grade_cat, or destination_raw. Missingness is")
    a("> represented as categories (NONE, MISSING, UNKNOWN), not filled.")
    a("")
    a("Evidence, in the order it was checked:")
    a("")
    a("1. **`origin_single`** — every value is one of the 19 dictionary origins, `BLEND`, `NONE` or")
    a("   `OTHER`; no `UNKNOWN`/`NA`/blank marker exists. Stronger: the labels were re-derived from")
    a("   the raw `brand` text and match the shipped column on 100.00% of rows, so the column is a")
    a("   parse result, not an inference.")
    a("2. **`grade_cat`** — values are exactly `{\"1\"..\"6\",\"MISSING\"}`; the `MISSING` count is")
    a(f"   identical to the −1 count ({R['grade_missing']:,}), so not one sentinel was replaced by a")
    a("   guessed grade.")
    a("3. **`destination_raw`** — 0 nulls, 0 blank strings, no `UNKNOWN` marker. Every cell was")
    a("   already populated in the source register, so there was nothing to fill and no row was")
    a("   dropped. No most-frequent fill was applied.")
    a(f"4. **Positional equality** — {len(R['carried'])} columns are carried with no transformation, and")
    a("   each is compared value-by-value against the input snapshot before saving. All match.")
    a("")
    a("### Carried sparse but NOT imputed")
    a("")
    a("| column | levels | why it stays sparse here |")
    a("|---|---|---|")
    a(f"| `destination_raw` | {R['dest_levels']} | grouping key for GroupKFold; encoding deferred to "
      "fold-safe target encoding in modeling |")
    a(f"| `origin_grade` | {R['origin_grade_levels']} | already pooled into `OTHER` at feature "
      "engineering; re-bucketing now would change a justified feature |")
    a(f"| `origin_single` | 21 | `NONE`/`BLEND` are real categories, not holes |")
    a("| `qty_process` | 18 | crossed label; 4 thin cells, left as categories |")
    a("")
    a("### `dest_te_fold0_EXAMPLE`")
    a("")
    a("Shipped for fold-0 verification only. It is honest for fold 0 and **in-sample for folds 1–4**.")
    a("The name says `EXAMPLE`; modeling must **ignore it and recompute the encoding inside every")
    a("fold**. `destination_tier_fold0_EXAMPLE` is not shipped at all: a tier column that is valid")
    a("for one fold is a leak waiting to happen if anyone forgets which fold it belongs to.")
    a("")

    # ---------------- D ----------------
    a("## Section D — Rule 4: sparse cells are pooled, not replaced")
    a("")
    a("### `origin_grade`")
    a("")
    a(f"- cardinality: **{R['origin_grade_levels']}** labels")
    a(f"- `OTHER` bucket: **{R['origin_grade_other']:,} rows ({R['origin_grade_other_pct']:.2f}%)** "
      f"(ceiling {OTHER_LIMIT:.0f}% — "
      f"{'PASS' if R['origin_grade_other_pct'] < OTHER_LIMIT else 'FLAG'})")
    a("- smallest retained cell: 30 rows (the 30-row floor applied at feature engineering)")
    a("")
    a("### `destination_raw`")
    a("")
    a(f"- cardinality: **{R['dest_levels']}** levels")
    a(f"- destinations under 30 rows: {R['dest_under30']}; under 10 rows: {R['dest_under10']}")
    if R["dest_under30"] != 56:
        a("")
        a(f"  (Note: `feature_manifest.md` states 56 destinations under 30 rows. Recomputed from")
        a(f"  the shipped `destination_raw` the figure is {R['dest_under30']}, which is also what")
        a("  `feature_engineering_report.txt` STEP 3 prints. The manifest prose is stale by one")
        a("  level; this report is the recomputed value.)")
    a("- NOT one-hot (103 levels would add 103 mostly-empty columns). NOT imputed.")
    a(f"- pooling plan: **fold-safe target encoding, smoothing k={SMOOTHING_K:.0f}**, "
      "`te(level) = (sum_y + k·mean_y) / (count + k)`, fit on the training fold only, unseen")
    a("  destinations falling back to the training-fold mean. Computed in modeling, not here.")
    a("")
    a("### `qty_process` thin cells")
    a("")
    a("| cell | rows |")
    a("|---|---|")
    for k, v in R["qty_process_thin"].items():
        a(f"| `{k}` | {v} |")
    a("")
    a("Kept as categories, not merged and not filled. A native-categorical learner smooths them")
    a("internally; a one-hot learner will fit noise on them. Stated so nobody is surprised later.")
    a("")
    a("### The statement of record")
    a("")
    a("> Sparse cells are pooled via bucketing (origin_grade OTHER) and smoothing (destination target")
    a("> encoding). No cell was filled with a synthetic price.")
    a("")

    # ---------------- inventory ----------------
    a("## Column inventory and disposition")
    a("")
    a("| column | dtype | nulls | levels | disposition |")
    a("|---|---|---|---|---|")
    for r in R["inventory"]:
        a(f"| `{r['column']}` | {r['dtype']} | {r['nulls']} | {r['levels']} | {r['action']} |")
    a("")
    a("## What this step deliberately did NOT do")
    a("")
    a("- no imputation of any kind (mean, median, mode, forward-fill, fuzzy match, model-based)")
    a("- no row dropped, no row added, no row duplicated")
    a("- no one-hot encoding, no scaling, no clipping — all of that is fold-safe work for modeling")
    a("- no target-derived column computed on full data (the two destination encoders are refit per fold)")
    a("- no time-series feature (the audit ruled the register is not a balanced panel)")
    a("")

    # ---------------- limitations ----------------
    a("## Honest limitations")
    a("")
    a("1. **`NONE` is not a measurement.** It merges two different things that this file cannot")
    a("   distinguish: brands that state no origin at all (boilerplate) and brands that use a")
    a("   spelling the dictionary lacks. Both are honest about the register and both are unusable")
    a("   as origin signal, which is why origin η²=0.333 must be read as an upper bound, not a")
    a(f"   property of the column. {R['none_count'] / n * 100:.1f}% of rows contribute zero origin signal.")
    a("2. **The 3,559 → 3,451 deduction rests on the dedup policy**, not on the customs record.")
    a(f"   {R['none_removed_by_dedup']} NONE rows were among the 865 collapsed copies because the audit")
    a("   classified their group as a true copy (same price-free key, identical price). If any of")
    a("   those groups were separate certificates, a small NONE population was lost.")
    a("3. **`grade_cat=\"MISSING\"` is not a random hole.** It is largely the same template failures")
    a("   that also fail origin parsing; treating MISSING as an ignorable nuisance would assume")
    a("   missing-at-random, which this file cannot establish. η²(grade_missing)=0.001 is weak")
    a("   evidence that the missingness is benign, but it is not proof.")
    a("4. **The monotone constraint cannot order ~6% of rows.** With `grade_valid_numeric` NaN on")
    a(f"   {R['grade_missing']:,} rows, those rows are excluded from the monotone ordering by the")
    a("   learner. That is the intended behaviour, but it means the constraint is only enforced on")
    a("   the graded subset.")
    a("5. **Target encoding is a choice, not a measurement.** k=10 with 103 destination levels is a")
    a(f"   defensible default given {R['dest_under30']} thin destinations, but it will shrink thin")
    a("   markets toward the global mean and therefore under-represent genuinely expensive small")
    a("   destinations. The k value should be tuned inside CV, never on the holdout.")
    a("6. **`qty_process` thin cells (min 4 rows) will fit noise** in a one-hot learner. They are")
    a("   left in place because merging them would hide a real compositional fact.")
    a("7. **`split_assignments.csv` is NOT a verified input.** ")
    if R["split_derived"]:
        a("   The file was DERIVED by an earlier run of this script, not handed over by the data")
        a("   owner: `role = HOLDOUT_FOLD5` where `fold_id == 4`, else `TRAIN_CV`, with the source")
        a("   fold kept in a `derived_from_fold` column. That is the only mapping consistent with")
        a("   'HOLDOUT_FOLD5' over fold_id 0..4, but it is still an assumption to confirm. ")
    else:
        a("   Loaded from disk as supplied and used as-is. ")
    a("   Either way the holdout is destination-disjoint from TRAIN_CV by construction, but")
    a("   whether fold 4 is the right holdout is a business decision, not a data property.")
    a("8. **Partial-identification limit.** Nothing here can recover a value that was never written.")
    a("   Three categories — NONE, MISSING, UNKNOWN — are the honest floor for this register.")
    a("")
    a("## Files")
    a("")
    a("| file | role |")
    a("|---|---|")
    a(f"| `{OUT_MODEL}` | model-ready matrix, {n:,} × {len(OUT_COLUMNS)} |")
    a(f"| `{OUT_MD}` | this document |")
    a(f"| `{OUT_TXT}` | assertions, counts, flags |")
    a(f"| `{OUT_MAP}` | monotone constraint mapping |")
    a(f"| `{SPLIT_CSV}` | role assignment ('{TRAIN_ROLE}' / '{HOLDOUT_ROLE}') |")
    a("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# STEP 7 -- verify the saved file, then print the checklist
# ---------------------------------------------------------------------------
def step7(E, out):
    head("STEP 7 -- VERIFY SAVED FILE & FINAL CHECKLIST")

    sub("round-trip verification (written to a .tmp name, promoted only if it verifies)")
    tmp = OUT_MODEL + ".tmp"
    out.to_csv(tmp, index=False, encoding="utf-8")
    back = pd.read_csv(tmp, dtype={"grade_cat": str, "month": str, "day_of_week": str,
                                   "origin_single": str, "origin_grade": str,
                                   "process_label": str, "qty_bucket": str,
                                   "qty_process": str, "destination_raw": str,
                                   "role": str})
    E.check("saved file has the same shape", back.shape == out.shape, f"{back.shape} vs {out.shape}")
    E.check("saved file keys identical",
            bool((back["original_row_index"].to_numpy() == out["original_row_index"].to_numpy()).all()))
    back_bad = {c: int(v) for c, v in back.isna().sum().items()
                if int(v) > 0 and c != "grade_valid_numeric"}
    E.check("saved file has no NaN outside grade_valid_numeric", not back_bad, back_bad)
    E.check("saved grade_cat still the 7 expected strings",
            set(back["grade_cat"].unique()) == GRADE_LEVELS, sorted(set(back["grade_cat"].unique())))
    say("  read back with dtype=str for the label columns: a plain read coerces '1'..'6' to")
    say("  integers because they look numeric. That is a CSV fact, not a defect - but modeling")
    say("  must read grade_cat / month / day_of_week as strings or the levels get re-typed.")

    if E:
        say(f"  the unverified file is left at {tmp}; {OUT_MODEL} was NOT created")
        fail(E)
    os.replace(tmp, OUT_MODEL)
    say(f"  round-trip verified and promoted: {tmp} -> {OUT_MODEL}")

    n = R["n_rows"]
    rows = [
        f"  [x] {OUT_MODEL}   -- rows: {n:,}, cols: {len(OUT_COLUMNS)}, "
        f"NaN cells (excluding grade_valid_numeric): 0",
        f"  [x] {OUT_MD} -- sections A-D present",
        f"  [x] {OUT_TXT}  -- assertions, counts, flags",
        f"  [x] {OUT_MAP}   -- 1 row, grade_valid_numeric, +1",
        f"  [x] origin_single == \"NONE\": {R['none_count']:,} rows ({R['none_count'] / n * 100:.2f}%)",
        "  [x] NONE share per fold: "
        + "  ".join(f"{f}:{R['fold_none_share'][f]:.2f}%" for f in range(5)),
        f"  [{'!' if R['none_imbalance_folds'] else 'x'}] NONE_IMBALANCE flags: "
        f"{len(R['none_imbalance_folds'])} folds"
        + (f" {R['none_imbalance_folds']}" if R["none_imbalance_folds"] else ""),
        f"  [{'!' if R['holdout_none_skew'] else 'x'}] HOLDOUT_NONE_SKEW: "
        f"{'YES' if R['holdout_none_skew'] else 'NO'} "
        f"({R['holdout_none_dev']:.2f} pp deviation)",
        f"  [x] grade_cat == \"MISSING\": {R['grade_missing']:,} rows ({R['grade_missing_pct']:.2f}%)",
        f"  [x] grade_valid_numeric NaN count == MISSING count: "
        f"{'YES' if R['nan_by_col']['grade_valid_numeric'] == R['grade_missing'] else 'NO'}",
        f"  [x] grade_valid_numeric min/max: {out['grade_valid_numeric'].min():.1f} / "
        f"{out['grade_valid_numeric'].max():.1f} (must be 1.0 / 6.0)",
        "  [x] Imputation performed on origin/grade/destination: NONE",
        f"  [x] origin_grade OTHER share: {R['origin_grade_other_pct']:.2f}% (must be < "
        f"{OTHER_LIMIT:.0f}%)",
        f"  [x] destination_raw cardinality: {R['dest_levels']}",
        "  [x] destination_tier shipped: NO (recompute per fold in modeling)",
        f"  [{'!' if R['sign_conflict'] else 'x'}] GRADE_MONOTONE_SIGN: +1 vs measured Spearman "
        f"{R['rho_rows']:+.3f} (row) / {R['rho_med']:+.3f} (medians) -> for log_price use -1 "
        "or reverse-code as 7-grade",
        f"  [{'!' if R['split_derived'] else 'x'}] split_assignments.csv: "
        + ("DERIVED (fold 4) - confirm the HOLDOUT_FOLD5 = fold_id 4 mapping"
           if R["split_derived"] else "supplied as input"),
    ]
    for r in rows:
        print(r)
        REPORT.append(r)

    sub("flags raised by this run")
    fl = R.get("flags", [])
    if not fl:
        say("  none")
    for f in fl:
        say(f"  FLAG  {f}")


# ---------------------------------------------------------------------------
def main():
    head("PREPARE MODEL-READY -- missing-data handling")
    say("  inputs are opened read-only; no model is fitted; nothing is imputed")
    E = Errors()

    feats, merged = step0(E)
    if E:
        fail(E)

    feats = step1(E, feats, merged)
    R["none_count"] = int((feats["origin_single"] == "NONE").sum())
    R["none_pct"] = R["none_count"] / len(feats) * 100
    if E:
        fail(E)

    grade_cat, grade_valid = step2(E, feats)
    if E:
        fail(E)

    step3(E, feats, merged, grade_cat)
    if E:
        fail(E)

    step4(E, feats)
    if E:
        fail(E)

    out = step5(E, feats, merged, grade_cat, grade_valid)
    if E:
        fail(E)

    md = build_md(out)
    step6(E, out, md, feats)
    if E:
        fail(E)

    # step7 writes OUT_MODEL via a .tmp name and promotes it only after the
    # round-trip verifies, so nothing is written before step6 has passed.
    step7(E, out)
    write_report(md)
    say("")
    say(f"  wrote: {OUT_MD}")
    say(f"  wrote: {OUT_TXT}")
    say(f"  wrote: {OUT_MAP} (STEP 2)")


if __name__ == "__main__":
    main()
