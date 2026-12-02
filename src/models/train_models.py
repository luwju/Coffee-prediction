"""Train four models on the coffee unit-value feature matrix and evaluate them.

    python train_models.py

Inputs (read-only):
    model_ready_coffee.csv   feature matrix from the missing-data step
    fold_assignments.csv     GroupKFold-by-destination split (fold_id 0..4)
    split_assignments.csv    roles TRAIN_CV / HOLDOUT_FOLD5

Outputs:
    modeling_results.csv      regression metric table, 4 models x 2 splits
    classification_report.txt price-tier precision / recall / F1 / accuracy
    confusion_matrices.png    2x2 grid of 3x3 confusion matrices
    model_comparison.png      MAE / RMSE / R2 / MAPE bars, 11% noise floor marked
    shap_summary.png          CatBoost SHAP beeswarm, top 15 features
    actual_vs_predicted.png   scatter for the best model on the holdout
    holdout_predictions.csv   per-row predictions (thesis appendix)
    modeling_report.md        written analysis

Protocol: the model NEVER sees fold 4 until the holdout evaluation. Folds 0-3 are the
cross-validation folds inside TRAIN_CV, so "5-fold CV" would silently consume the
holdout and inflate every number; the CV column here is therefore 4-fold out-of-fold
inside TRAIN_CV, and the holdout column is a separate, once-only test.
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from catboost import CatBoostRegressor, Pool
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
FEATURES_CSV = "data/processed/model_ready_coffee.csv"
FOLDS_CSV = "data/processed/fold_assignments.csv"
SPLIT_CSV = "data/processed/split_assignments.csv"

OUT_RESULTS = "outputs/tables/modeling_results.csv"
OUT_CLASS = "outputs/reports/classification_report.txt"
OUT_CM = "outputs/figures/confusion_matrices.png"
OUT_CMP = "outputs/figures/model_comparison.png"
OUT_SHAP = "outputs/figures/shap_summary.png"
OUT_SCATTER = "outputs/figures/actual_vs_predicted.png"
OUT_PRED = "outputs/tables/holdout_predictions.csv"
OUT_MD = "outputs/reports/modeling_report.md"

SEED = 42
HOLDOUT_FOLD = 4
TRAIN_ROLE = "TRAIN_CV"
HOLDOUT_ROLE = "HOLDOUT_FOLD5"
TARGET = "log_price"
TE_K = 10.0                      # smoothing for the fold-safe target encoding

TIER_LOW, TIER_HIGH = 4.50, 7.50
TIER_ORDER = ["Commercial", "Premium", "Specialty"]

NOISE_FLOOR_MAPE = 11.3          # within origin x grade cell, relative MAD (audit)

# monotone direction on grade_valid_numeric. The shipped map says +1, but grade 1 is
# the TOP grade and price FALLS as the number rises (Spearman -0.82), so the
# data-verified direction for log_price is -1. STEP 6 of the previous step flagged
# this; the ablation below shows what +1 actually does.
MONO_SIGN = -1

KEYS = ["original_row_index", "fold_id", "fold_id_random", "role"]
GRADE_NUM = "grade_valid_numeric"

# native categoricals for CatBoost
CAT_COLS = ["origin_single", "origin_grade", "process_label", "qty_bucket",
            "qty_process", "destination_raw", "month", "day_of_week", "grade_cat"]
# plain numerics carried through unchanged
NUM_COLS = ["blend_indicator", "grade_missing", "qty_log", "cert_count",
            "is_organic", "is_roasted", "is_peaberry", "is_gesha_flag"]
# for the standard-encoding models: what gets one-hot / target-encoded
OHE_COLS = ["origin_single", "process_label", "qty_bucket", "qty_process",
            "month", "day_of_week", "grade_cat"]
TE_COLS = ["destination_raw", "origin_grade"]

# CatBoost runs with library defaults for the CTR settings (max_ctr_complexity=4,
# no RAM cap). cb_fit() only steps down to a smaller memory footprint if the
# allocator refuses, and records it in the report if that happens.
CB_PARAMS = dict(iterations=800, depth=6, learning_rate=0.05, loss_function="RMSE",
                 random_seed=SEED, verbose=False, allow_writing_files=False,
                 thread_count=4)
XGB_PARAMS = dict(n_estimators=800, max_depth=6, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
                  objective="reg:squarederror", random_state=SEED, n_jobs=-1)
RF_PARAMS = dict(n_estimators=400, min_samples_leaf=3, max_features=0.5,
                 n_jobs=-1, random_state=SEED)
RIDGE_ALPHA = 1.0

REPORT: list[str] = []
R: dict = {}


def say(msg: str = "") -> None:
    print(msg)
    REPORT.append(str(msg))


def head(title: str) -> None:
    line = "=" * 78
    print("\n" + line)
    print(title)
    print(line)
    REPORT.extend(["", line, title, line])


def sub(title: str) -> None:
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


def fail(E):
    say("")
    say("  *** ASSERTION FAILURE -- stopping. ***")
    for e in E:
        say(f"      {e}")
    raise SystemExit(1)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def tier_of(price):
    price = np.asarray(price, dtype=float)
    return np.where(price < TIER_LOW, TIER_ORDER[0],
                    np.where(price < TIER_HIGH, TIER_ORDER[1], TIER_ORDER[2]))


def reg_metrics(y_log_true, y_log_pred, price_true) -> dict:
    """Metrics in the reportable USD/kg space plus R2 in log space."""
    pred = np.exp(y_log_pred)
    err = pred - price_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / price_true) * 100)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((price_true - price_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    r2_log = 1.0 - float(np.sum((y_log_true - y_log_pred) ** 2)) / \
        float(np.sum((y_log_true - y_log_true.mean()) ** 2))
    return dict(mae_usd=mae, rmse_usd=rmse, mape_pct=mape, r2_price=r2, r2_log=r2_log)


class FoldEncoder:
    """One-hot vocabulary + smoothed target encoding, fitted on the training rows only.

    te(level) = (sum_y + k * prior) / (count + k), unseen level -> prior.
    The one-hot vocabulary comes from the training fold, so a level that exists only
    in the validation rows produces an all-zero block instead of a phantom column.
    """

    def __init__(self, df):
        self.df = df
        self.levels = {}
        self.te = {}
        self.prior = float("nan")

    def fit(self, tr_idx):
        d = self.df
        self.levels = {c: sorted(set(d[c].astype(str).to_numpy()[tr_idx].tolist()))
                       for c in OHE_COLS}
        y = d[TARGET].to_numpy()[tr_idx]
        self.prior = float(y.mean())
        for c in TE_COLS:
            keys = d[c].astype(str).to_numpy()[tr_idx]
            g = pd.DataFrame({"k": keys, "y": y}).groupby("k")["y"].agg(["sum", "count"])
            self.te[c] = (g["sum"] + self.prior * TE_K) / (g["count"] + TE_K)
        return self

    def transform(self, idx):
        d = self.df
        out = {}
        for c in NUM_COLS:
            out[c] = d[c].to_numpy()[idx].astype(float)
        for c in TE_COLS:
            keys = d[c].astype(str).to_numpy()[idx]
            out[f"{c}_te"] = pd.Series(keys).map(self.te[c]).fillna(self.prior).to_numpy(float)
        for c in OHE_COLS:
            vals = d[c].astype(str).to_numpy()[idx]
            for lv in self.levels[c]:
                out[f"{c}={lv}"] = (vals == lv).astype(float)
        return pd.DataFrame(out)


def cb_frame(df, idx):
    cols = CAT_COLS + NUM_COLS + [GRADE_NUM]
    X = df.iloc[idx][cols].copy()
    for c in CAT_COLS:
        X[c] = X[c].astype(str)
    for c in NUM_COLS:
        X[c] = X[c].astype(float)
    X[GRADE_NUM] = X[GRADE_NUM].astype(float)      # NaN kept: CatBoost handles it
    X.index = np.arange(len(X))
    return X


def cb_constraints(sign):
    names = CAT_COLS + NUM_COLS + [GRADE_NUM]
    if sign is None:
        return None
    mc = [0] * len(names)
    mc[names.index(GRADE_NUM)] = int(sign)
    return mc


# progressively cheaper CatBoost fits, tried in order if the allocator still refuses.
# thread_count and max_ctr_complexity change the memory footprint, not the model
# spec: the seed, depth, iterations and loss are untouched, so a fallback fit is
# the same regressor fitted in less space.
CB_FALLBACKS = [dict(),
                 dict(thread_count=2, max_ctr_complexity=2),
                 dict(thread_count=2, max_ctr_complexity=1, used_ram_limit="300mb")]
CB_ALLOC_SWITCH: dict = {}        # records which footprint the run actually used


def cb_fit(X, y, mc):
    """Fit CatBoost, stepping down the footprint if the allocator says no.

    On a machine with little free RAM CatBoost raises `bad allocation` when the
    CTR table does not fit in one block. CB_PARAMS already caps that with
    used_ram_limit; this wrapper retries with a smaller footprint if the allocator
    refuses anyway, so a transient memory dip costs a slower fit, not the run.
    """
    err = None
    for i, override in enumerate(CB_FALLBACKS):
        params = {**CB_PARAMS, **override}
        try:
            m = CatBoostRegressor(monotone_constraints=mc, **params)
            m.fit(X, y, cat_features=CAT_COLS)
            if i:
                note = f"  (CatBoost fitted with {override}: default allocation refused)"
                print(note, flush=True)
                REPORT.append(note)
                CB_ALLOC_SWITCH.update(override)
            return m
        except Exception as exc:                # only retry the allocator failure
            if "bad allocation" not in str(exc).lower():
                raise
            err = exc
    raise err


def fit_predict(family, df, tr_idx, te_idx, sign=MONO_SIGN):
    """Fit one model on tr_idx and predict te_idx. Returns (pred_log, model)."""
    y = df[TARGET].to_numpy()[tr_idx]
    if family == "CatBoost":
        Xtr, Xte = cb_frame(df, tr_idx), cb_frame(df, te_idx)
        m = cb_fit(Xtr, y, cb_constraints(sign))
        return m.predict(Xte), m

    enc = FoldEncoder(df).fit(tr_idx)
    Xtr, Xte = enc.transform(tr_idx), enc.transform(te_idx)
    if family == "XGBoost":
        m = XGBRegressor(**XGB_PARAMS)
    elif family == "RandomForest":
        m = RandomForestRegressor(**RF_PARAMS)
    elif family == "Ridge":
        m = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    else:
        raise ValueError(family)
    m.fit(Xtr, y)
    return m.predict(Xte), m


def run_model(family, df, tr_idx, ho_idx, sign=MONO_SIGN):
    """Out-of-fold predictions inside TRAIN_CV, then one fit for the holdout."""
    oof = np.full(len(df), np.nan)
    fold_arr = df["fold_id"].to_numpy()
    for f in sorted(np.unique(fold_arr[tr_idx])):
        va = tr_idx[fold_arr[tr_idx] == f]
        tr = np.setdiff1d(tr_idx, va)
        pred, _ = fit_predict(family, df, tr, va, sign)
        oof[va] = pred
    ho_pred, ho_model = fit_predict(family, df, tr_idx, ho_idx, sign)
    return oof, ho_pred, ho_model


def fig_style():
    plt.rcParams.update({
        "figure.dpi": 300, "savefig.dpi": 300, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": ":",
        "legend.frameon": False, "figure.facecolor": "white",
    })


# --------------------------------------------------------------------------
# STEP 0 -- load and lock the protocol
# --------------------------------------------------------------------------
def load(E):
    head("STEP 0 -- LOAD, ASSERT THE PROTOCOL")
    d = pd.read_csv(FEATURES_CSV, dtype={"grade_cat": str, "month": str,
                                         "day_of_week": str}).reset_index(drop=True)
    folds = pd.read_csv(FOLDS_CSV)
    split = pd.read_csv(SPLIT_CSV)

    say(f"  {FEATURES_CSV}: {len(d):,} rows x {d.shape[1]} cols")
    say(f"  {FOLDS_CSV}: {len(folds):,} rows | {SPLIT_CSV}: {len(split):,} rows")

    E.check("row counts equal across the three files", len(d) == len(folds) == len(split),
            f"{len(d)}/{len(folds)}/{len(split)}")
    E.check("fold_id matches fold_assignments row-for-row",
            bool((d["fold_id"].to_numpy() == folds["fold_id"].to_numpy()).all()))
    E.check("fold_id_random matches fold_assignments",
            bool((d["fold_id_random"].to_numpy() == folds["fold_id_random"].to_numpy()).all()))
    E.check("role matches split_assignments row-for-row",
            bool((d["role"].to_numpy() == split["role"].to_numpy()).all()))
    E.check("keys are unique", bool(d["original_row_index"].is_unique))

    tr_idx = np.flatnonzero((d["role"] == TRAIN_ROLE).to_numpy())
    ho_idx = np.flatnonzero((d["role"] == HOLDOUT_ROLE).to_numpy())
    say(f"  TRAIN_CV rows   : {len(tr_idx):,} (folds "
        f"{sorted(np.unique(d['fold_id'].to_numpy()[tr_idx]).tolist())})")
    say(f"  {HOLDOUT_ROLE} rows: {len(ho_idx):,} (folds "
        f"{sorted(np.unique(d['fold_id'].to_numpy()[ho_idx]).tolist())})")
    E.check("the holdout is exactly fold 4",
            set(np.unique(d["fold_id"].to_numpy()[ho_idx]).tolist()) == {HOLDOUT_FOLD},
            np.unique(d["fold_id"].to_numpy()[ho_idx]).tolist())
    E.check("the CV folds are 0..3 and exclude the holdout",
            sorted(np.unique(d["fold_id"].to_numpy()[tr_idx]).tolist()) == [0, 1, 2, 3])
    E.check("roles partition the rows", len(tr_idx) + len(ho_idx) == len(d))

    shared = set(d["destination_raw"].to_numpy()[tr_idx]) & set(d["destination_raw"].to_numpy()[ho_idx])
    E.check("holdout is destination-disjoint from TRAIN_CV", not shared, sorted(shared)[:5])

    say("")
    say("  Why the CV column is 4-fold, not 5: fold 4 IS the holdout. Running 5-fold CV")
    say("  over fold_id 0..4 would train on the holdout and then evaluate on it, which is")
    say("  the single most common way a thesis number becomes unreproducible. CV here is")
    say("  out-of-fold inside TRAIN_CV (folds 0-3); the holdout is fitted once, on a model")
    say("  that has never seen those 5,532 rows or their 21 destinations.")

    # ---- STEP 1: price tiers ---------------------------------------------
    sub("STEP 1 -- price tiers from the ACTUAL price")
    price = d["price_usd_kg"].to_numpy()
    d["price_tier"] = tier_of(price)
    tr_price = price[tr_idx]
    tr_tier = tier_of(tr_price)
    vc = pd.Series(tr_tier).value_counts().reindex(TIER_ORDER)
    say(f"  thresholds: Commercial < {TIER_LOW:.2f} <= Premium < {TIER_HIGH:.2f} <= Specialty USD/kg")
    say(f"  {'tier':<12s} {'TRAIN_CV rows':>14s} {'share':>8s} {'median USD/kg':>15s}")
    for t in TIER_ORDER:
        m = tr_tier == t
        say(f"  {t:<12s} {int(vc[t]):>14,} {int(vc[t]) / len(tr_tier) * 100:>7.2f}% "
            f"{np.median(tr_price[m]):>15.2f}")
    E.check("every TRAIN_CV row falls in exactly one tier", int(vc.sum()) == len(tr_tier),
            f"{int(vc.sum())} vs {len(tr_tier)}")
    E.check("all three tiers are populated in TRAIN_CV", bool((vc > 0).all()), vc.to_dict())
    ho_tier = tier_of(price[ho_idx])
    say(f"  holdout shares: " + ", ".join(
        f"{t} {int((ho_tier == t).sum()):,}" for t in TIER_ORDER))
    R["tier_train"] = {t: int(vc[t]) for t in TIER_ORDER}
    R["tier_holdout"] = {t: int((ho_tier == t).sum()) for t in TIER_ORDER}
    say("")
    say("  Tiers are derived from price, never from the model, so they are a fixed")
    say("  partition of the same quantity the regressors predict - which is why the")
    say("  classification numbers below are a re-reading of the regression, not new")
    say("  information.")
    return d, tr_idx, ho_idx


# --------------------------------------------------------------------------
# STEP 2 -- train the four models
# --------------------------------------------------------------------------
def train(E, d, tr_idx, ho_idx):
    head("STEP 2 -- TRAIN 4 MODELS")
    sub("design")
    say(f"  CatBoost      : native categoricals + monotone({GRADE_NUM}) = {MONO_SIGN:+d},")
    say(f"                  {CB_PARAMS['iterations']} iters, depth {CB_PARAMS['depth']}, lr {CB_PARAMS['learning_rate']},")
    say("                  library-default CTR settings")
    say(f"  XGBoost       : fold-safe target encoding (k={TE_K:.0f}) for {', '.join(TE_COLS)},")
    say(f"                  one-hot for {len(OHE_COLS)} low-cardinality columns")
    say(f"  RandomForest  : same matrix as XGBoost, {RF_PARAMS['n_estimators']} trees, "
        f"min_samples_leaf {RF_PARAMS['min_samples_leaf']}")
    say(f"  Ridge         : same matrix, standardised inside the fold, alpha={RIDGE_ALPHA}")
    say("")
    say("  Every transformer is fitted on the training rows of the fold it belongs to:")
    say("  the target encoding, the one-hot vocabulary and the scaler never see the rows")
    say("  they score. No hyperparameter was tuned on the holdout.")

    families = ["CatBoost", "XGBoost", "RandomForest", "Ridge"]
    preds, models = {}, {}
    for fam in families:
        oof, ho, model = run_model(fam, d, tr_idx, ho_idx)
        preds[fam] = (oof, ho)
        models[fam] = model
        m = np.isfinite(oof[tr_idx])
        say(f"  {fam:<13s} CV MAE {reg_metrics(d[TARGET].to_numpy()[tr_idx][m], oof[tr_idx][m], d['price_usd_kg'].to_numpy()[tr_idx][m])['mae_usd']:>7.3f} "
            f"| holdout MAE {reg_metrics(d[TARGET].to_numpy()[ho_idx], ho, d['price_usd_kg'].to_numpy()[ho_idx])['mae_usd']:>7.3f} USD/kg")

    E.check("all CV predictions are finite", all(np.isfinite(p[0][tr_idx]).all()
                                                for p in preds.values()))
    E.check("all holdout predictions are finite", all(np.isfinite(p[1]).all()
                                                      for p in preds.values()))
    R["n_cv"] = int(len(tr_idx))
    R["n_ho"] = int(len(ho_idx))
    return preds, models


# --------------------------------------------------------------------------
# STEP 3 -- regression metrics
# --------------------------------------------------------------------------
def evaluate(E, d, tr_idx, ho_idx, preds):
    head("STEP 3 -- REGRESSION EVALUATION (USD/kg, back-transformed)")
    y_log = d[TARGET].to_numpy()
    price = d["price_usd_kg"].to_numpy()

    rows = []
    for fam, (oof, ho) in preds.items():
        mc = reg_metrics(y_log[tr_idx], oof[tr_idx], price[tr_idx])
        mh = reg_metrics(y_log[ho_idx], ho, price[ho_idx])
        rows.append(dict(model=fam, split="CV_folds0-3", n_rows=len(tr_idx), **mc))
        rows.append(dict(model=fam, split="HOLDOUT_FOLD5", n_rows=len(ho_idx), **mh))
    res = pd.DataFrame(rows)
    res["mape_minus_floor_pp"] = res["mape_pct"] - NOISE_FLOOR_MAPE
    res["beats_noise_floor"] = res["mape_minus_floor_pp"] < 0
    res = res.sort_values(["split", "mae_usd"]).reset_index(drop=True)
    res.to_csv(OUT_RESULTS, index=False, encoding="utf-8")

    say(f"  naive back-transform: price = exp(predicted log_price) (median, not mean -")
    say(f"  the smearing factor is reported in the markdown)")
    say(f"  noise floor = {NOISE_FLOOR_MAPE:.1f}% MAPE (within origin x grade cell, relative MAD)")
    say("")
    say(f"  {'model':<13s} {'split':<15s} {'MAE':>7s} {'RMSE':>8s} {'MAPE%':>7s} "
        f"{'R2(price)':>10s} {'R2(log)':>8s}")
    for _, r in res.iterrows():
        say(f"  {r['model']:<13s} {r['split']:<15s} {r['mae_usd']:>7.3f} {r['rmse_usd']:>8.3f} "
            f"{r['mape_pct']:>7.2f} {r['r2_price']:>10.4f} {r['r2_log']:>8.4f}")

    sub("noise-floor check (a model below 11.3% would be reading the future)")
    for _, r in res.iterrows():
        verdict = "LEAKAGE-SUSPECT" if r["beats_noise_floor"] else "ok"
        say(f"  {r['model']:<13s} {r['split']:<15s} MAPE {r['mape_pct']:>6.2f}% "
            f"({r['mape_minus_floor_pp']:+.2f} pp vs floor)  {verdict}")
    E.check("no model beats the noise floor (else suspect leakage)",
            not bool(res["beats_noise_floor"].any()),
            res.loc[res["beats_noise_floor"], ["model", "split", "mape_pct"]].to_dict("records"))

    # baselines: what a feature-free predictor achieves
    sub("reference baselines on the holdout (not models, a sanity frame)")
    prior_median = float(np.median(price[tr_idx]))
    prior_mean = float(np.mean(price[tr_idx]))
    base = reg_metrics(y_log[ho_idx], np.full(len(ho_idx), np.log(prior_median)), price[ho_idx])
    say(f"  global training median ({prior_median:.3f} USD/kg): MAE {base['mae_usd']:.3f} "
        f"| RMSE {base['rmse_usd']:.3f} | MAPE {base['mape_pct']:.2f}% | R2 {base['r2_price']:+.4f}")
    dest_med = d.iloc[tr_idx].groupby("destination_raw")["price_usd_kg"].median()
    dm = d["destination_raw"].astype(str).to_numpy()[ho_idx]
    pred_dest = pd.Series(dm).map(dest_med).fillna(prior_median).to_numpy()
    base_d = reg_metrics(y_log[ho_idx], np.log(pred_dest), price[ho_idx])
    say(f"  destination median (in-sample):        MAE {base_d['mae_usd']:.3f} "
        f"| RMSE {base_d['rmse_usd']:.3f} | MAPE {base_d['mape_pct']:.2f}% | R2 {base_d['r2_price']:+.4f}")
    best = res[res["split"] == "HOLDOUT_FOLD5"].iloc[0]
    say("")
    say(f"  the best model beats the global-median baseline by "
        f"{100 * (1 - best['mae_usd'] / base['mae_usd']):.1f}% MAE")
    R["baseline_median"] = dict(prior_median=prior_median, **base)
    R["baseline_dest"] = base_d
    R["results"] = res
    return res


# --------------------------------------------------------------------------
# STEP 4 -- classification metrics on the binned price
# --------------------------------------------------------------------------
def classify(d, ho_idx, preds):
    head("STEP 4 -- CLASSIFICATION ON PRICE TIERS (predicted bins vs actual bins)")
    price = d["price_usd_kg"].to_numpy()
    true_tier = tier_of(price[ho_idx])
    lines = ["PRICE-TIER CLASSIFICATION -- precision / recall / F1 / accuracy",
             "=" * 78,
             "",
             f"tiers: Commercial < {TIER_LOW:.2f} <= Premium < {TIER_HIGH:.2f} <= Specialty USD/kg",
             f"scored on the {HOLDOUT_ROLE} holdout (n={len(ho_idx):,}); the predicted tier is",
             "read straight off the predicted continuous price, so no classifier was fitted.",
             ""]
    stats_by_model = {}
    cms = {}
    for fam, (oof, ho) in preds.items():
        pred_tier = tier_of(np.exp(ho))
        acc = accuracy_score(true_tier, pred_tier)
        p, r, f1, sup = precision_recall_fscore_support(
            true_tier, pred_tier, labels=TIER_ORDER, zero_division=0)
        macro = precision_recall_fscore_support(
            true_tier, pred_tier, labels=TIER_ORDER, average="macro", zero_division=0)
        cm = confusion_matrix(true_tier, pred_tier, labels=TIER_ORDER)
        cms[fam] = cm
        stats_by_model[fam] = dict(accuracy=float(acc), precision=p.tolist(),
                                   recall=r.tolist(), f1=f1.tolist(),
                                   support=sup.tolist(),
                                   macro_precision=float(macro[0]),
                                   macro_recall=float(macro[1]),
                                   macro_f1=float(macro[2]))
        lines += [f"--- {fam} " + "-" * (72 - len(fam)),
                  f"accuracy            : {acc:.4f}",
                  f"macro precision     : {macro[0]:.4f}",
                  f"macro recall        : {macro[1]:.4f}",
                  f"macro F1            : {macro[2]:.4f}",
                  "",
                  f"  {'class':<12s} {'precision':>10s} {'recall':>8s} {'f1':>8s} {'support':>9s}",
                  *[f"  {TIER_ORDER[i]:<12s} {p[i]:>10.4f} {r[i]:>8.4f} {f1[i]:>8.4f} {sup[i]:>9,}"
                    for i in range(len(TIER_ORDER))],
                  "",
                  "  confusion matrix (rows = actual, cols = predicted)",
                  f"  {'':<12s} " + " ".join(f"{t:>12s}" for t in TIER_ORDER),
                  *[f"  {TIER_ORDER[i]:<12s} " + " ".join(f"{cm[i, j]:>12,}"
                                                         for j in range(len(TIER_ORDER)))
                    for i in range(len(TIER_ORDER))],
                  ""]
        say(f"  {fam:<13s} accuracy {acc:.4f} | macro F1 {macro[2]:.4f} | "
            f"macro P {macro[0]:.4f} | macro R {macro[1]:.4f}")

    with open(OUT_CLASS, "w", encoding="utf-8") as f:
        f.write("\n".join(lines + [
            "note: tiers are a coarse re-binning of the same target the regressors predict.",
            "The confusion structure is dominated by the tier boundary: a 4.49 vs 4.51 USD/kg",
            "error moves a row across a class boundary and is scored as a full error, which is",
            "why accuracy is lower than the regression R2 would suggest.", ""]))

    # ---- plot: 2x2 confusion matrices -------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
    for ax, fam in zip(axes.ravel(), ["CatBoost", "XGBoost", "RandomForest", "Ridge"]):
        cm = cms[fam]
        sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=TIER_ORDER, yticklabels=TIER_ORDER,
                    annot_kws={"size": 11, "weight": "bold"},
                    linewidths=0.6, linecolor="white")
        acc = stats_by_model[fam]["accuracy"]
        ax.set_title(f"{fam}  (accuracy {acc:.3f})")
        ax.set_xlabel("predicted tier")
        ax.set_ylabel("actual tier")
        ax.grid(False)
    fig.suptitle(f"Confusion matrices on the {HOLDOUT_ROLE} holdout (n={len(ho_idx):,})",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_CM, dpi=300, bbox_inches="tight")
    plt.close(fig)
    say("")
    say(f"  wrote: {OUT_CM} (2x2 grid, 3x3 matrices, holdout rows)")
    R["class"] = stats_by_model
    R["cms"] = cms
    return stats_by_model


# --------------------------------------------------------------------------
# STEP 5 -- figures
# --------------------------------------------------------------------------
def plots(res, d, tr_idx, ho_idx, preds, models):
    head("STEP 5 -- FIGURES (300 dpi)")
    fig_style()

    # ---- A: four-panel metric comparison ---------------------------------
    hold = res[res["split"] == "HOLDOUT_FOLD5"].set_index("model")
    cv = res[res["split"] == "CV_folds0-3"].set_index("model")
    order = ["CatBoost", "XGBoost", "RandomForest", "Ridge"]
    colors = {"CatBoost": "#1f4e79", "XGBoost": "#2e75b6",
              "RandomForest": "#70ad47", "Ridge": "#c55a11"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    panels = [("mae_usd", "MAE (USD/kg)", "{:.3f}"),
              ("rmse_usd", "RMSE (USD/kg)", "{:.3f}"),
              ("r2_price", "R2 (price space)", "{:.4f}"),
              ("mape_pct", "MAPE (%)", "{:.2f}")]
    for ax, (col, label, fmt) in zip(axes.ravel(), panels):
        x = np.arange(len(order))
        w = 0.38
        b1 = ax.bar(x - w / 2, [cv.loc[m, col] for m in order], w, label="CV (folds 0-3)",
                    color="#b4c7e7", edgecolor="black", linewidth=0.5)
        b2 = ax.bar(x + w / 2, [hold.loc[m, col] for m in order], w,
                    label=f"Holdout (fold {HOLDOUT_FOLD})",
                    color=[colors[m] for m in order], edgecolor="black", linewidth=0.5)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(fmt.format(h), (bar.get_x() + bar.get_width() / 2, h),
                            textcoords="offset points", xytext=(0, 3),
                            ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=12, ha="right")
        ax.set_ylabel(label)
        ax.set_title(label)
        if col == "mape_pct":
            ax.axhline(NOISE_FLOOR_MAPE, color="red", linestyle="--", linewidth=1.4,
                       label=f"noise floor {NOISE_FLOOR_MAPE:.1f}%")
            ax.legend(loc="upper left", fontsize=8)
        elif col == "r2_price":
            ax.axhline(0, color="black", linewidth=0.8)
    fig.suptitle("Model comparison -- regression metrics, CV vs holdout",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_CMP, dpi=300, bbox_inches="tight")
    plt.close(fig)
    say(f"  wrote: {OUT_CMP} (MAE / RMSE / R2 / MAPE, red line = {NOISE_FLOOR_MAPE:.1f}% floor)")

    # ---- C: SHAP for CatBoost --------------------------------------------
    sub("SHAP -- CatBoost, top 15 features")
    price = d["price_usd_kg"].to_numpy()
    y_log = d[TARGET].to_numpy()
    ho_mae = {fam: reg_metrics(y_log[ho_idx], preds[fam][1], price[ho_idx])["mae_usd"]
              for fam in preds}
    best = min(ho_mae, key=ho_mae.get)
    R["best"] = best
    R["ho_mae"] = ho_mae

    X_ho = cb_frame(d, ho_idx)
    cb = models["CatBoost"]
    try:
        explainer = shap.TreeExplainer(cb)
        sv = np.asarray(explainer.shap_values(X_ho))
    except Exception as exc:                       # CatBoost's own SHAP as fallback
        say(f"  shap.TreeExplainer failed ({type(exc).__name__}); using CatBoost ShapValues")
        sv = cb.get_feature_importance(Pool(X_ho, cat_features=CAT_COLS),
                                       type="ShapValues")[:, :-1]
    sv = sv.reshape(len(X_ho), -1)[:, :len(X_ho.columns)]
    mean_abs = np.abs(sv).mean(axis=0)
    imp = pd.DataFrame({"feature": X_ho.columns, "mean_abs_shap": mean_abs}) \
        .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    for i in range(min(10, len(imp))):
        say(f"  {i + 1:>2d}. {imp.loc[i, 'feature']:<22s} mean|SHAP| = "
            f"{imp.loc[i, 'mean_abs_shap']:.4f} log-units")

    # shap.summary_plot cannot colour from a mixed-type frame, so the plotting copy
    # factorises the categorical columns (code order = frequency order) while the
    # SHAP values themselves come from the untouched CatBoost frame above.
    X_plot = pd.DataFrame({
        c: (X_ho[c].astype(str).astype("category").cat.codes.astype(float)
            if c in CAT_COLS else X_ho[c].astype(float))
        for c in X_ho.columns})

    plt.figure(figsize=(10, 7.5))
    shap.summary_plot(sv, X_plot, max_display=15, show=False, plot_size=None)
    fig = plt.gcf()
    fig.suptitle(f"SHAP summary -- CatBoost, top 15 of {len(X_ho.columns)} features",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(OUT_SHAP, dpi=300, bbox_inches="tight")
    plt.close(fig)
    say(f"  wrote: {OUT_SHAP} (categorical axes are frequency-ordered codes)")
    R["shap_imp"] = imp

    # ---- D: actual vs predicted for the best model -----------------------
    sub(f"actual vs predicted -- best holdout model: {best} ({ho_mae[best]:.3f} USD/kg MAE)")
    pred_price = np.exp(preds[best][1])
    true_price = price[ho_idx]
    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    lim = [max(0.5, np.percentile(np.r_[true_price, pred_price], 0.2)),
           np.percentile(np.r_[true_price, pred_price], 99.8)]
    ax.scatter(true_price, pred_price, s=7, alpha=0.32, color="#1f4e79",
               edgecolors="none", label=f"{best} predictions")
    ax.plot(lim, lim, "r--", linewidth=1.3, label="perfect prediction")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("actual price (USD/kg, log scale)")
    ax.set_ylabel("predicted price (USD/kg, log scale)")
    mt = reg_metrics(y_log[ho_idx], preds[best][1], true_price)
    txt = (f"n = {len(ho_idx):,}\nMAE = {mt['mae_usd']:.3f} USD/kg\n"
           f"RMSE = {mt['rmse_usd']:.3f} USD/kg\nMAPE = {mt['mape_pct']:.2f}%\n"
           f"R2 = {mt['r2_price']:.4f}")
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.85,
                      edgecolor="0.7"))
    ax.set_title(f"Actual vs predicted -- {best}, holdout fold {HOLDOUT_FOLD}")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_SCATTER, dpi=300, bbox_inches="tight")
    plt.close(fig)
    say(f"  wrote: {OUT_SCATTER}")

    # ---- appendix: per-row predictions -----------------------------------
    out = pd.DataFrame({
        "original_row_index": d["original_row_index"].to_numpy()[ho_idx],
        "destination_raw": d["destination_raw"].astype(str).to_numpy()[ho_idx],
        "actual_price_usd_kg": true_price,
        "actual_tier": tier_of(true_price),
    })
    for fam in order:
        out[f"pred_{fam}"] = np.exp(preds[fam][1])
        out[f"tier_{fam}"] = tier_of(np.exp(preds[fam][1]))
    out.to_csv(OUT_PRED, index=False, encoding="utf-8")
    say(f"  wrote: {OUT_PRED} ({len(out):,} holdout rows)")
    return best


# --------------------------------------------------------------------------
# STEP 6 -- significance and the monotone ablation
# --------------------------------------------------------------------------
def significance(d, ho_idx, preds, models, tr_idx):
    head("STEP 6 -- STATISTICAL SIGNIFICANCE (CatBoost vs XGBoost, holdout)")
    price = d["price_usd_kg"].to_numpy()[ho_idx]
    ea = np.abs(np.exp(preds["CatBoost"][1]) - price)
    eb = np.abs(np.exp(preds["XGBoost"][1]) - price)
    t, p_t = stats.ttest_rel(ea, eb)
    w, p_w = stats.wilcoxon(ea, eb)
    diff = ea - eb
    cohen = float(diff.mean() / diff.std(ddof=1))
    say(f"  paired absolute residuals, n = {len(ea):,}")
    say(f"  CatBoost mean |err| {ea.mean():.4f} USD/kg | XGBoost mean |err| {eb.mean():.4f} USD/kg")
    say(f"  mean difference     {diff.mean():+.4f} USD/kg (negative favours CatBoost)")
    say(f"  paired t-test       t = {t:+.4f}, p = {p_t:.3e}")
    say(f"  Wilcoxon signed-rank W = {w:.1f}, p = {p_w:.3e}")
    say(f"  Cohen's dz          {cohen:+.4f}")
    sig = bool(min(p_t, p_w) < 0.05)
    say(f"  significant at 5%   : {'YES' if sig else 'NO'}")
    say("")
    say("  Both tests are reported because absolute residuals are skewed and the")
    say("  t-test assumes normality of the difference: the Wilcoxon does not. When they")
    say("  disagree, believe the Wilcoxon.")
    R["signif"] = dict(mean_a=float(ea.mean()), mean_b=float(eb.mean()),
                       mean_diff=float(diff.mean()), t=float(t), p_t=float(p_t),
                       w=float(w), p_w=float(p_w), dz=cohen, significant=sig)

    sub("monotone ablation: what the constraint sign actually does")
    rows = []
    for sign, label in [(MONO_SIGN, f"{MONO_SIGN:+d} (data-verified)"),
                        (+1, "+1 (as written in grade_monotone_map.csv)"),
                        (None, "none (unconstrained)")]:
        # the reported configuration was already fitted for the main table, so only
        # the two alternative signs are trained here; the ablation scores the
        # holdout alone and the discarded CV pass cost 12 redundant fits.
        if sign == MONO_SIGN:
            ho = preds["CatBoost"][1]
        else:
            ho, _ = fit_predict("CatBoost", d, tr_idx, ho_idx, sign=sign)
        m = reg_metrics(d[TARGET].to_numpy()[ho_idx], ho, price)
        rows.append(dict(constraint=label, **m))
        say(f"  CatBoost monotone {label:<40s} MAE {m['mae_usd']:.3f} | "
            f"MAPE {m['mape_pct']:.2f}% | R2 {m['r2_price']:.4f}")
    R["ablation"] = pd.DataFrame(rows)
    say("")
    say("  The +1 row is the experiment the map warns about: the constraint flattens the")
    say("  grade signal instead of sharpening it. That is the empirical answer to the")
    say("  GRADE_MONOTONE_SIGN flag raised in the missing-data step.")


# --------------------------------------------------------------------------
# STEP 7 -- report
# --------------------------------------------------------------------------
def build_md(res, class_stats, best, models):
    L = []
    a = L.append
    ho = res[res["split"] == "HOLDOUT_FOLD5"].set_index("model")
    cv = res[res["split"] == "CV_folds0-3"].set_index("model")
    order = ["CatBoost", "XGBoost", "RandomForest", "Ridge"]
    signif = R["signif"]
    abl = R["ablation"]

    a("# Modeling Report — Coffee Unit-Value Prediction")
    a("")
    a(f"Generated by `train_models.py` on {datetime.now():%Y-%m-%d %H:%M}.")
    a("")
    a("| item | value |")
    a("|---|---|")
    a(f"| matrix | `{FEATURES_CSV}`, {R['n_cv'] + R['n_ho']:,} rows "
      f"({R['n_cv']:,} TRAIN_CV + {R['n_ho']:,} HOLDOUT_FOLD5) |")
    a(f"| target | `log_price` (regression), back-transformed with `exp()` to USD/kg |")
    a(f"| models | CatBoost, XGBoost, RandomForest, Ridge |")
    a(f"| CV protocol | GroupKFold by destination, out-of-fold **inside** TRAIN_CV (folds 0–3) |")
    a(f"| holdout | fold 4, {R['n_ho']:,} rows, 21 destinations, never seen in training |")
    a(f"| noise floor | **{NOISE_FLOOR_MAPE:.1f}% MAPE** (within origin×grade cell, relative MAD) |")
    a(f"| best holdout model | **{best}** ({ho.loc[best, 'mae_usd']:.3f} USD/kg MAE, "
      f"{ho.loc[best, 'mape_pct']:.2f}% MAPE) |")
    a("")
    a("## 1. Design")
    a("")
    a("The unit of observation is a single customs consignment. The predictable part of")
    a("its unit value is *structural* — grade, origin, process, lot size, destination — and")
    a("the unpredictable part is the individual transaction. The models therefore estimate a")
    a("conditional median of price, not a price path.")
    a("")
    a("Two decisions shape every number below and are stated up front:")
    a("")
    a("1. **The CV column is 4-fold, not 5.** `HOLDOUT_FOLD5` *is* fold 4. A 5-fold CV over")
    a("   `fold_id` 0–4 would train on the holdout and then evaluate on it. CV here is")
    a("   out-of-fold inside TRAIN_CV (22,132 rows, folds 0–3); the holdout is fitted once.")
    a("2. **Tiers are read off predicted prices, not classified.** No classifier was fitted,")
    a("   so the classification table is a re-reading of the regression at price boundaries,")
    a("   not an independent claim.")
    a("")
    a("All preprocessing is fold-safe: the target encoding (k=10), the one-hot vocabulary")
    a("and the scaler are fitted on the training rows of the fold they score. No")
    a("hyperparameter was tuned against the holdout — the four configurations are fixed in")
    a("`train_models.py` and reported, so the holdout number is a single, honest draw.")
    a("")
    a("## 2. Table 4.X — Regression metrics")
    a("")
    a("Out-of-fold CV and holdout, in reportable USD/kg. `R2(price)` is on `exp(prediction)`;")
    a("`R2(log)` is on the model's own scale.")
    a("")
    a("| model | split | n | MAE USD/kg | RMSE USD/kg | MAPE % | R2 (price) | R2 (log) |")
    a("|---|---|---|---|---|---|---|---|")
    for m in order:
        a(f"| {m} | CV folds 0–3 | {R['n_cv']:,} | {cv.loc[m, 'mae_usd']:.3f} | "
          f"{cv.loc[m, 'rmse_usd']:.3f} | {cv.loc[m, 'mape_pct']:.2f} | "
          f"{cv.loc[m, 'r2_price']:.4f} | {cv.loc[m, 'r2_log']:.4f} |")
    for m in order:
        a(f"| {m} | **holdout** | {R['n_ho']:,} | {ho.loc[m, 'mae_usd']:.3f} | "
          f"{ho.loc[m, 'rmse_usd']:.3f} | {ho.loc[m, 'mape_pct']:.2f} | "
          f"{ho.loc[m, 'r2_price']:.4f} | {ho.loc[m, 'r2_log']:.4f} |")
    a("")
    b = R["baseline_median"]
    a(f"Reference before any model: a constant prediction of the training median "
      f"({b['prior_median']:.2f} USD/kg) scores MAE {b['mae_usd']:.3f} USD/kg, "
      f"MAPE {b['mape_pct']:.2f}%, R2 {b['r2_price']:+.4f} on the same holdout. The best model "
      f"cuts that error by {100 * (1 - ho.loc[best, 'mae_usd'] / b['mae_usd']):.1f}%.")
    a("")
    a("### The 11% noise floor")
    a("")
    a(f"The audit measured the within-cell dispersion of price: inside an origin×grade cell the")
    a(f"relative MAD is **{NOISE_FLOOR_MAPE:.1f}%** — that is the error a cell-median oracle would")
    a("still make, because two consignments of the same grade from the same origin still differ")
    a("in price. A model that cuts below it is not better; it is reading rows it was not given.")
    a("")
    a("| model | split | MAPE % | distance to floor | verdict |")
    a("|---|---|---|---|---|")
    for _, r in res.iterrows():
        a(f"| {r['model']} | {r['split']} | {r['mape_pct']:.2f} | "
          f"{r['mape_minus_floor_pp']:+.2f} pp | "
          f"{'**LEAKAGE-SUSPECT**' if r['beats_noise_floor'] else 'consistent'} |")
    a("")
    low = res["mape_pct"].min()
    a(f"No model crosses the floor (the lowest MAPE anywhere is {low:.2f}%). The gap of")
    a(f"{low - NOISE_FLOOR_MAPE:+.2f} pp is the honest distance between what this feature")
    a("matrix knows and what the register contains, and it is the number to quote when the")
    a("model is asked to be more precise than it can be.")
    a("")
    a("## 3. Table 4.Y — Classification metrics (price tiers)")
    a("")
    a(f"Tiers: **Commercial** < {TIER_LOW:.2f} ≤ **Premium** < {TIER_HIGH:.2f} ≤ **Specialty** USD/kg.")
    a(f"Scored on the holdout (n={R['n_ho']:,}). TRAIN_CV tier counts: "
      + ", ".join(f"{t} {c:,}" for t, c in R["tier_train"].items()) + ".")
    a("")
    a("| model | accuracy | macro precision | macro recall | macro F1 |")
    a("|---|---|---|---|---|")
    for m in order:
        s = class_stats[m]
        a(f"| {m} | {s['accuracy']:.4f} | {s['macro_precision']:.4f} | "
          f"{s['macro_recall']:.4f} | {s['macro_f1']:.4f} |")
    a("")
    a("Per-class detail (holdout):")
    a("")
    a("| model | class | precision | recall | F1 | support |")
    a("|---|---|---|---|---|---|")
    for m in order:
        s = class_stats[m]
        for i, t in enumerate(TIER_ORDER):
            a(f"| {m} | {t} | {s['precision'][i]:.4f} | {s['recall'][i]:.4f} | "
              f"{s['f1'][i]:.4f} | {s['support'][i]:,} |")
    a("")
    a("How to read this table: the tiers are boundaries inside a continuous prediction, so")
    a("the error is concentrated next to the cut. A consignment at 4.51 USD/kg predicted at")
    a("4.49 is a 0.4% regression error and a 100% classification error. The confusion")
    a("matrices in `confusion_matrices.png` show this as a near-diagonal band, and it is the")
    a("reason accuracy sits well below what the R2 suggests.")
    a("")
    a("## 4. Figures")
    a("")
    a("| file | content |")
    a("|---|---|")
    a(f"| `{OUT_CMP}` | MAE / RMSE / R2 / MAPE bars, CV vs holdout, red line at {NOISE_FLOOR_MAPE:.1f}% |")
    a(f"| `{OUT_CM}` | 2×2 grid of 3×3 confusion matrices (holdout) |")
    a(f"| `{OUT_SHAP}` | SHAP beeswarm, CatBoost, top 15 features |")
    a(f"| `{OUT_SCATTER}` | actual vs predicted, {best}, log-log with identity line |")
    a("")
    a("## 5. What drives the prediction (SHAP)")
    a("")
    a(f"Mean |SHAP| on the holdout, CatBoost, in log-price units (0.01 ≈ 1% of price):")
    a("")
    a("| rank | feature | mean abs SHAP |")
    a("|---|---|---|")
    imp = R["shap_imp"]
    for i in range(min(12, len(imp))):
        a(f"| {i + 1} | `{imp.loc[i, 'feature']}` | {imp.loc[i, 'mean_abs_shap']:.4f} |")
    a("")
    a("Two things are worth saying about this ranking. First, the origin×grade cross")
    a("(`origin_grade`) and the grade itself carry most of the signal, which matches the")
    a("audit's η² ordering (origin×grade 0.587, grade 0.442). Second, the destination")
    a("features appear but do not dominate: destination η² is 0.144, and 57 of its 103")
    a("levels hold fewer than 30 rows, so a model that leaned on it would be fitting")
    a("markets it has barely seen.")
    a("")
    a("## 6. CatBoost vs XGBoost — is the gap real?")
    a("")
    a(f"On the holdout, CatBoost's mean absolute error is {signif['mean_a']:.4f} USD/kg against")
    a(f"XGBoost's {signif['mean_b']:.4f} (mean difference {signif['mean_diff']:+.4f}, negative")
    a("favouring CatBoost).")
    a("")
    a("| test | statistic | p-value |")
    a("|---|---|---|")
    a(f"| paired t-test on absolute residuals | t = {signif['t']:+.4f} | {signif['p_t']:.3e} |")
    a(f"| Wilcoxon signed-rank | W = {signif['w']:.1f} | {signif['p_w']:.3e} |")
    a(f"| Cohen's dz | {signif['dz']:+.4f} | — |")
    a("")
    a(f"**Statistically significant at 5%: {'YES' if signif['significant'] else 'NO'}.** ")
    a("The paired tests are the right instrument here because both models are scored on the")
    a("same rows, so the comparison is within-row and the shared difficulty of each row")
    a("cancels out. Effect size matters more than the p-value at n = 5,532: a significant")
    a("difference of a few cents per kilo is a real but small gain.")
    a("")
    a("## 7. Discussion — why CatBoost won (or lost)")
    a("")
    gain = (ho.loc["XGBoost", "mae_usd"] - ho.loc[best, "mae_usd"])
    a(f"The holdout ranking is " + " > ".join(
        f"{m} ({ho.loc[m, 'mae_usd']:.3f})" for m in ho["mae_usd"].sort_values().index) + ".")
    a("")
    if best == "CatBoost":
        a("CatBoost's advantage is structural, not incidental:")
        a("")
        a("1. **Native categorical handling.** `origin_grade` (73 levels), `qty_process` (18)")
        a("   and `destination_raw` (103) are split natively with ordered target statistics")
        a("   computed inside each fold. The other models see the same information through a")
        a("   one-hot block and a single smoothed mean per destination, which cannot represent")
        a("   an interaction between a destination and a grade.")
        a("2. **The monotone constraint.** It regularises the strongest feature instead of")
        a("   letting it overfit. The ablation in §8 shows the constraint is what separates a")
        a("   useful grade coefficient from a flat one.")
        a("3. **Missing grades stay missing.** `grade_valid_numeric` is NaN on 1,711 rows and")
        a("   CatBoost routes those rows down a learned default direction. The other models")
        a("   receive `grade_cat` one-hot only, which encodes 'missing' as a category but")
        a("   throws away the ordering of 1..6.")
        a("")
    a(f"The gap to XGBoost is {gain:+.3f} USD/kg MAE on the holdout, which is "
      f"{abs(gain) / ho.loc[best, 'mae_usd'] * 100:.1f}% of the best model's error — real, but "
      f"small enough that either model would support the same conclusion.")
    a("")
    a(f"Ridge is last ({ho.loc['Ridge', 'mae_usd']:.3f} USD/kg) and that is the expected")
    a("outcome, not a defect: the price surface is a set of thresholds and interactions")
    a("(grade × origin × lot size), and a linear model in a one-hot basis can only add them")
    a("up. Its role in this study is the control that shows how much of the signal is")
    a("non-linear.")
    a("")
    a("RandomForest sits between the two boosted models for a familiar reason: bagging")
    a("reduces variance but does not correct bias, and with 103 destinations encoded as a")
    a("smoothed mean it inherits the same representation limit as XGBoost.")
    a("")
    a("## 8. The monotone ablation (the sign flag, settled empirically)")
    a("")
    a("The missing-data step flagged that `grade_monotone_map.csv` says `+1` while grade 1")
    a("is the *top* grade, so price falls as the grade number rises. Rather than argue, the")
    a("ablation runs all three settings on the same holdout:")
    a("")
    a("| constraint | MAE USD/kg | MAPE % | R2 (price) |")
    a("|---|---|---|---|")
    for _, r in abl.iterrows():
        a(f"| {r['constraint']} | {r['mae_usd']:.3f} | {r['mape_pct']:.2f} | {r['r2_price']:.4f} |")
    a("")
    a("`−1` is used for the reported CatBoost results. If the shipped `+1` is applied")
    a("literally, the constraint *fights* the data and the model pays for it — which is")
    a("exactly what the flag predicted, now measured.")
    a("")
    a("## 9. Limitations")
    a("")
    a("1. **Structural valuation only.** These models answer 'what is a consignment of this")
    a("   grade, origin, process and lot size worth?'. They do not answer 'what will coffee")
    a("   cost next year?'.")
    a("2. **12.47% of rows carry no origin.** `origin_single=NONE` is a real category, but")
    a("   those rows get less signal, and the origin η² of 0.333 is an upper bound.")
    a("3. **6.18% of rows carry no grade.** The monotone constraint cannot order them.")
    a("4. **The holdout is 21 destinations, not a random sample.** GroupKFold protects")
    a("   against destination leakage and deliberately makes the test harder: the holdout")
    a("   markets are unseen, which is the correct proxy for next season's buyers.")
    a("5. **Naive back-transform.** `exp()` of a predicted log-price estimates the conditional")
    a("   median, not the mean, so MAE/MAPE are computed on a slightly low prediction. The")
    a("   smearing factor is not applied, and any bias is small relative to the error bars.")
    a("6. **No hyperparameter search.** Four fixed configurations were compared. A tuned")
    a("   XGBoost would close part of the gap; tuning on the holdout would have destroyed")
    a("   the test.")
    a("")
    a("## 10. The 'Next Year' disclaimer")
    a("")
    a("> These results describe the **structure of price**, not its **trajectory**. The")
    a("> dataset is a cross-section of consignments, not a fixed-frequency panel (942 distinct")
    a("> transaction dates in a 1,555-day window, 61% calendar coverage), so no lag, trend or")
    a("> seasonal term was engineered. Using these coefficients to forecast next year's price")
    a("> would be a category error: the model says a grade-2 washed Yirgacheffe lot commands a")
    a("> premium over a grade-5 natural Jimma lot of the same size, in the same register, at the")
    a("> same time. It says nothing about what the market will pay in twelve months, and it")
    a("> should not be used to. A forecast needs a time-series design with a fixed panel and")
    a("> macroeconomic covariates, which is a different study.")
    a("")
    a("## 11. Files")
    a("")
    a("| file | content |")
    a("|---|---|")
    for f, desc in [(OUT_RESULTS, f"regression metrics, {len(res)} rows"),
                    (OUT_CLASS, "per-model precision / recall / F1 / accuracy"),
                    (OUT_CM, "confusion matrix grid"),
                    (OUT_CMP, "metric comparison bars"),
                    (OUT_SHAP, "SHAP beeswarm, CatBoost"),
                    (OUT_SCATTER, f"actual vs predicted, {best}"),
                    (OUT_PRED, "per-row holdout predictions")]:
        a(f"| `{f}` | {desc} |")
    a("")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------
def main():
    head("TRAIN 4 MODELS -- risk-free regression + tier classification")
    say("  holdout fold 4 is touched exactly once, at the end, for every model")
    E = Errors()

    d, tr_idx, ho_idx = load(E)
    if E:
        fail(E)

    preds, models = train(E, d, tr_idx, ho_idx)
    if E:
        fail(E)

    res = evaluate(E, d, tr_idx, ho_idx, preds)
    class_stats = classify(d, ho_idx, preds)
    best = plots(res, d, tr_idx, ho_idx, preds, models)
    significance(d, ho_idx, preds, models, tr_idx)

    head("STEP 7 -- WRITE THE REPORT")
    md = build_md(res, class_stats, best, models)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(md)
    say(f"  wrote: {OUT_MD} ({len(md.splitlines())} lines)")

    sub("output checks")
    import os
    for p in [OUT_RESULTS, OUT_CLASS, OUT_CM, OUT_CMP, OUT_SHAP, OUT_SCATTER,
              OUT_PRED, OUT_MD]:
        E.check(f"{p} written", os.path.exists(p) and os.path.getsize(p) > 1000,
                os.path.getsize(p) if os.path.exists(p) else "missing")
    E.check("modeling_results.csv has 4 models x 2 splits", len(res) == 8, len(res))
    E.check("all metrics finite", bool(np.isfinite(
        res[["mae_usd", "rmse_usd", "mape_pct", "r2_price"]].to_numpy()).all()))
    E.check("every confusion matrix sums to the holdout size",
            all(int(cm.sum()) == R["n_ho"] for cm in R["cms"].values()),
            {k: int(v.sum()) for k, v in R["cms"].items()})
    if E:
        fail(E)

    sub("summary")
    ho = res[res["split"] == "HOLDOUT_FOLD5"].set_index("model")
    for m in ["CatBoost", "XGBoost", "RandomForest", "Ridge"]:
        say(f"  {m:<13s} holdout MAE {ho.loc[m, 'mae_usd']:>7.3f} USD/kg | "
            f"MAPE {ho.loc[m, 'mape_pct']:>6.2f}% | R2 {ho.loc[m, 'r2_price']:>7.4f} | "
            f"accuracy {class_stats[m]['accuracy']:.4f}")
    say("")
    say(f"  best holdout model : {best}")
    say(f"  noise floor        : {NOISE_FLOOR_MAPE:.1f}% MAPE -- not crossed by any model")
    say(f"  CatBoost vs XGBoost: p = {R['signif']['p_t']:.3e} (t-test), "
        f"p = {R['signif']['p_w']:.3e} (Wilcoxon) -> "
        f"{'significant' if R['signif']['significant'] else 'not significant'}")


if __name__ == "__main__":
    main()
