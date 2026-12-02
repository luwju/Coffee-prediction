"""FX branch, STEP #3 -- world price as a control in the structural model + readable baseline.

    python -I fx_step3_models.py

Inputs (read-only)
  model_ready_coffee.csv      the primary model's matrix (27,664 lots, roles TRAIN_CV/HOLDOUT)
  cleaned_coffee.csv          transaction dates (joined by original_row_index)
  data/external/pinksheet_2026/CMO-Historical-Data-Monthly.xlsx   world Arabica, US$/kg
  modeling_results.csv, holdout_predictions.csv   primary results (never written)
Outputs
  outputs/tables/sensitivity_world_price.csv, outputs/tables/baseline_grade_regression.csv,
  outputs/figures/sensitivity_world_price.png, outputs/figures/baseline_grade_premiums.png,
  outputs/reports/step3_fx_models_report.md

The extended models reuse train_models.py's own fitting code (same folds, encoders,
hyper-parameters, monotone constraint); the only change is one extra numeric feature.
"""
import hashlib
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(HERE)
sys.path.insert(0, os.path.join(HERE, "src", "models"))
sys.path.insert(0, os.path.join(HERE, "src", "features"))
sys.stdout.reconfigure(encoding="utf-8")
import train_models as tm  # noqa: E402  (main() is guarded; only functions are used)

PINK = os.path.join("data", "external", "pinksheet_2026", "CMO-Historical-Data-Monthly.xlsx")
PROTECTED = ["outputs/tables/modeling_results.csv", "outputs/tables/holdout_predictions.csv", "outputs/reports/classification_report.txt",
             "outputs/reports/modeling_report.md", "data/processed/model_ready_coffee.csv", "data/processed/cleaned_coffee.csv"]
T_DIR, F_DIR, R_DIR = (os.path.join("outputs", d) for d in ("tables", "figures", "reports"))
OUT_SENS = os.path.join(T_DIR, "sensitivity_world_price.csv")
OUT_BASE = os.path.join(T_DIR, "baseline_grade_regression.csv")
OUT_FIG1 = os.path.join(F_DIR, "sensitivity_world_price.png")
OUT_FIG2 = os.path.join(F_DIR, "baseline_grade_premiums.png")
OUT_MD = os.path.join(R_DIR, "step3_fx_models_report.md")
LAG = 9
WP = "world_price_lag9"
MIN_DEST_ROWS = 30
TEXT2, GRID, INK_P, INK_E = "#666666", "#e6e6e6", "#9e9e9e", "#257de0"

L, STOPS, FINDINGS = [], [], []


def say(s=""):
    print(s)
    L.append(str(s))


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def stop(msg):
    print(f"\nSTOP: {msg}")
    sys.exit(1)


before = {p: md5(p) for p in PROTECTED}

# ===========================================================================
# STEP 0 -- load and align
# ===========================================================================
raw = pd.read_excel(PINK, sheet_name="Monthly Prices", header=None)
names = [str(v).strip() for v in raw.iloc[4].tolist()]
units = [str(v).strip() for v in raw.iloc[5].tolist()]
ca = names.index("Coffee, Arabica")
if units[ca] != "($/kg)":
    stop(f"Arabica unit is {units[ca]}, expected ($/kg)")
body = raw.iloc[6:, [0, ca]].copy()
body.columns = ["code", "usd_kg"]
body = body[body["code"].astype(str).str.match(r"^\d{4}M\d{2}$")]
wmap = dict(zip(pd.PeriodIndex(body["code"].str.replace("M", "-"), freq="M"),
                pd.to_numeric(body["usd_kg"], errors="coerce")))

d = pd.read_csv(tm.FEATURES_CSV, dtype={"grade_cat": str, "month": str, "day_of_week": str},
                keep_default_na=False, na_values=[""])
clean = pd.read_csv("data/processed/cleaned_coffee.csv", usecols=["ass_date"])
if len(clean) != 28_529:
    stop(f"cleaned_coffee.csv has {len(clean):,} rows")
ym = pd.to_datetime(clean["ass_date"], format="%Y-%m-%d").dt.to_period("M")
d["ym"] = ym.to_numpy()[d["original_row_index"].to_numpy()]
d[WP] = (d["ym"] - LAG).map(wmap).astype(float)
n_nan = int(d[WP].isna().sum())
if (d[WP].dropna() <= 0).any():
    stop("world_price_lag9 has non-positive values")
if not (2 < d[WP].median() < 15):
    stop(f"world_price_lag9 median {d[WP].median():.2f} is not a US$/kg coffee price")

say("# Step #3 — World price in the structural model, and a readable baseline")
say("")
say("## 0. Data alignment")
say("")
say(f"- {len(d):,} lots (the primary model's matrix: {int((d.role == 'TRAIN_CV').sum()):,} "
    f"TRAIN_CV + {int((d.role == 'HOLDOUT_FOLD5').sum()):,} holdout), dates joined from "
    "`cleaned_coffee.csv` by `original_row_index`.")
say(f"- `{WP}` = world Arabica (Pink Sheet, US$/kg) of the month {LAG} months before the "
    f"declaration month. Lags reaching before 2022-07 are read from the Pink Sheet's full "
    f"history, not from `data/world_prices.csv` (which starts at 2022-07), so **{n_nan} lots "
    "have a missing lag**.")
say(f"- Range {d[WP].min():.2f}–{d[WP].max():.2f} US$/kg, median {d[WP].median():.2f} "
    "(units checked: US$/kg, all positive).")
say(f"- Caveat: the {LAG}-month lag was chosen in Step #2 by fit on all months, holdout "
    "included. That is a mild selection effect in favour of the extended model.")

# ===========================================================================
# STEP 1 -- sensitivity
# ===========================================================================
tr_idx = np.flatnonzero((d["role"] == tm.TRAIN_ROLE).to_numpy())
ho_idx = np.flatnonzero((d["role"] == tm.HOLDOUT_ROLE).to_numpy())
y_log = d[tm.TARGET].to_numpy()
price = d["price_usd_kg"].to_numpy()

prim = pd.read_csv("outputs/tables/modeling_results.csv").set_index(["model", "split"])
hp = pd.read_csv("outputs/tables/holdout_predictions.csv").set_index("original_row_index")

tm.NUM_COLS = tm.NUM_COLS + [WP]              # the single change: one extra numeric feature
ext_preds, sens_rows, models = {}, [], {}
for fam in ("CatBoost", "XGBoost"):
    print(f"  fitting extended {fam} (CV folds 0-3 + holdout)...", flush=True)
    oof, ho, model = tm.run_model(fam, d, tr_idx, ho_idx)
    models[fam] = model
    if not (np.isfinite(oof[tr_idx]).all() and np.isfinite(ho).all()):
        stop(f"extended {fam} produced non-finite predictions")
    ext_preds[fam] = (oof, ho)
    for split, idx_, pred in (("CV_folds0-3", tr_idx, oof[tr_idx]), ("HOLDOUT_FOLD5", ho_idx, ho)):
        m_ext = tm.reg_metrics(y_log[idx_], pred, price[idx_])
        p_row = prim.loc[(fam, split)]
        sens_rows.append(dict(model=fam, split=split, variant="primary (structural)",
                              **{k: float(p_row[k]) for k in m_ext}))
        sens_rows.append(dict(model=fam, split=split, variant=f"extended (+{WP})", **m_ext))
sens = pd.DataFrame(sens_rows)

say("")
say("## 1. Sensitivity: adding the world price to CatBoost and XGBoost")
say("")
say("Same GroupKFold-by-destination protocol, folds, encoders, hyper-parameters and "
    "monotone grade constraint as the primary run; the only change is one extra feature. "
    "Primary numbers are read from `modeling_results.csv`, which is not rewritten.")
say("")
say("| model | split | variant | MAE USD/kg | RMSE | MAPE | R² (price) | R² (log) |")
say("|---|---|---|---|---|---|---|---|")
for _, r in sens.iterrows():
    say(f"| {r['model']} | {r['split']} | {r['variant']} | {r['mae_usd']:.3f} | "
        f"{r['rmse_usd']:.3f} | {r['mape_pct']:.2f}% | {r['r2_price']:.4f} | {r['r2_log']:.4f} |")

say("")
say("Holdout differences (extended − primary) and paired tests on the absolute residuals "
    "of the same 5,532 lots:")
say("")
say("| model | ΔMAE USD/kg | ΔMAE % | ΔMAPE (pp) | paired t p | Wilcoxon p | extended better on |")
say("|---|---|---|---|---|---|---|")
delta = {}
ho_rows = d["original_row_index"].to_numpy()[ho_idx]
for fam in ("CatBoost", "XGBoost"):
    e_p = np.abs(hp.loc[ho_rows, f"pred_{fam}"].to_numpy() - price[ho_idx])
    e_e = np.abs(np.exp(ext_preds[fam][1]) - price[ho_idx])
    t_, p_t = stats.ttest_rel(e_e, e_p)
    w_, p_w = stats.wilcoxon(e_e, e_p)
    s = sens[(sens.model == fam) & (sens.split == "HOLDOUT_FOLD5")].set_index("variant")
    pm, em = s.iloc[0], s.iloc[1]
    delta[fam] = dict(d_mae=em["mae_usd"] - pm["mae_usd"],
                      d_mae_pct=(em["mae_usd"] / pm["mae_usd"] - 1) * 100,
                      d_mape=em["mape_pct"] - pm["mape_pct"], p_t=p_t, p_w=p_w,
                      share_better=float((e_e < e_p).mean() * 100),
                      check_mae=float(e_p.mean()))
    say(f"| {fam} | {delta[fam]['d_mae']:+.3f} | {delta[fam]['d_mae_pct']:+.1f}% | "
        f"{delta[fam]['d_mape']:+.2f} | {p_t:.2e} | {p_w:.2e} | "
        f"{delta[fam]['share_better']:.0f}% of lots |")
    if abs(delta[fam]["check_mae"] - pm["mae_usd"]) > 1e-6:
        stop(f"holdout_predictions.csv does not reproduce the primary {fam} MAE")
sens["significance_note"] = ""
for fam in delta:
    m_ = (sens.model == fam) & (sens.split == "HOLDOUT_FOLD5") & sens.variant.str.startswith("ext")
    sens.loc[m_, "significance_note"] = (f"paired t p={delta[fam]['p_t']:.2e}; "
                                        f"Wilcoxon p={delta[fam]['p_w']:.2e}")

# where does the world price rank in the extended CatBoost?
cb = models["CatBoost"]
Xho = tm.cb_frame(d, ho_idx)
from catboost import Pool  # noqa: E402
sv = cb.get_feature_importance(Pool(Xho, cat_features=tm.CAT_COLS), type="ShapValues")[:, :-1]
shap_ext = pd.Series(np.abs(sv).mean(axis=0), index=Xho.columns).sort_values(ascending=False)
say("")
say(f"Mean |SHAP| in the extended CatBoost (holdout): `{WP}` ranks "
    f"**{list(shap_ext.index).index(WP) + 1} of {len(shap_ext)}** "
    f"({shap_ext[WP]:.4f}); `month` falls to {shap_ext['month']:.4f} "
    "(0.0439 in the primary model). Top 6: " +
    ", ".join(f"`{k}` {v:.3f}" for k, v in shap_ext.head(6).items()) + ".")

# ===========================================================================
# STEP 2 -- readable baseline
# ===========================================================================
dest_n = d.loc[tr_idx, "destination_raw"].value_counts()
big_dest = set(dest_n[dest_n >= MIN_DEST_ROWS].index)
d["dest_pooled"] = np.where(d["destination_raw"].isin(big_dest), d["destination_raw"], "OTHER")
d["grade_lab"] = d["grade_cat"].map(lambda g: "missing" if g == "MISSING" else f"G{g}")
REF = {"grade_lab": "G2", "origin_single": d.loc[tr_idx, "origin_single"].value_counts().idxmax(),
       "process_label": "UNWASHED_NATURAL",
       "dest_pooled": d.loc[tr_idx, "dest_pooled"].value_counts().idxmax()}
GROUPS = {"grade": ["grade_lab"], "origin": ["origin_single"], "process": ["process_label"],
          "lot size": ["qty_log"], "destination": ["dest_pooled"]}
train_levels = {c: sorted(d.loc[tr_idx, c].astype(str).unique()) for c in REF}


def design(rows, drop_group=None):
    cols, nm = [np.ones(len(rows))], ["const"]
    for grp, vars_ in GROUPS.items():
        if grp == drop_group:
            continue
        for v in vars_:
            if v in REF:
                for lv in train_levels[v]:
                    if lv == str(REF[v]):
                        continue
                    cols.append((d.loc[rows, v].astype(str) == lv).to_numpy(float))
                    nm.append(f"{v}={lv}")
            else:
                cols.append(d.loc[rows, v].to_numpy(float))
                nm.append(v)
    return np.column_stack(cols), nm


def ols(X, y):
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    n, k = X.shape
    V = XtX_inv @ ((X * (e ** 2)[:, None]).T @ X) @ XtX_inv * n / (n - k)
    r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b, np.sqrt(np.clip(np.diag(V), 0, None)), r2, 1 - (1 - r2) * (n - 1) / (n - k), k


rows_tr = d.index[tr_idx]
Xb, nmb = design(rows_tr)
b, se, r2, r2_adj, k = ols(Xb, y_log[tr_idx])
base = pd.DataFrame({"term": nmb, "log_coef": b, "se_hc1": se})
base["premium_pct"] = (np.exp(base["log_coef"]) - 1) * 100
base["ci95_lo_pct"] = (np.exp(base["log_coef"] - 1.96 * base["se_hc1"]) - 1) * 100
base["ci95_hi_pct"] = (np.exp(base["log_coef"] + 1.96 * base["se_hc1"]) - 1) * 100
base["p_value"] = 2 * stats.norm.sf(np.abs(base["log_coef"] / base["se_hc1"]))
base["n_train_lots"] = [int((d.loc[rows_tr, t.split("=")[0]].astype(str) == t.split("=", 1)[1]).sum())
                        if "=" in t else len(rows_tr) for t in base["term"]]
# holdout score of the readable model (unseen destinations -> pooled OTHER)
Xh, _ = design(d.index[ho_idx])
m_base_ho = tm.reg_metrics(y_log[ho_idx], Xh @ b, price[ho_idx])
# group importance: drop each group, refit, loss of R2
grp_imp = {}
for g in GROUPS:
    Xg, _ = design(rows_tr, drop_group=g)
    grp_imp[g] = r2 - ols(Xg, y_log[tr_idx])[2]
grp_imp = pd.Series(grp_imp).sort_values(ascending=False)


def row(term):
    return base.set_index("term").loc[term]


say("")
say("## 2. Readable baseline: what each characteristic is worth")
say("")
say(f"OLS on the {len(rows_tr):,} training lots: log(price) ~ grade + origin + process + "
    f"log(lot size) + destination (destinations under {MIN_DEST_ROWS} training lots pooled "
    "as OTHER). HC1 robust standard errors. A premium of +X% means an otherwise identical "
    "lot sells for X% more than the reference.")
say("")
say(f"- R² = **{r2:.3f}**, adjusted R² = **{r2_adj:.3f}** ({k} parameters).")
say(f"- On the untouched holdout it scores MAE {m_base_ho['mae_usd']:.3f} USD/kg, MAPE "
    f"{m_base_ho['mape_pct']:.2f}%, R² (log) {m_base_ho['r2_log']:.3f} — compare CatBoost "
    f"{prim.loc[('CatBoost', 'HOLDOUT_FOLD5'), 'mae_usd']:.3f} / "
    f"{prim.loc[('CatBoost', 'HOLDOUT_FOLD5'), 'mape_pct']:.2f}% and Ridge "
    f"{prim.loc[('Ridge', 'HOLDOUT_FOLD5'), 'mae_usd']:.3f} / "
    f"{prim.loc[('Ridge', 'HOLDOUT_FOLD5'), 'mape_pct']:.2f}%.")
say("")
say("**Grade** (reference: Grade 2)")
say("")
say("| grade | premium | 95% CI | lots |")
say("|---|---|---|---|")
GR = ["G1", "G2", "G3", "G4", "G5", "G6", "missing"]
for g in GR:
    if g == "G2":
        say(f"| G2 | reference | — | {int((d.loc[rows_tr, 'grade_lab'] == 'G2').sum()):,} |")
        continue
    r = row(f"grade_lab={g}")
    say(f"| {g} | {r['premium_pct']:+.1f}% | [{r['ci95_lo_pct']:+.1f}%, {r['ci95_hi_pct']:+.1f}%] | "
        f"{int(r['n_train_lots']):,} |")
say("")
say(f"**Origin** (reference: {REF['origin_single']}); origins with ≥ 100 training lots:")
say("")
say("| origin | premium | 95% CI | lots |")
say("|---|---|---|---|")
org = base[base["term"].str.startswith("origin_single=") & (base["n_train_lots"] >= 100)] \
    .sort_values("premium_pct", ascending=False)
for _, r in org.iterrows():
    say(f"| {r['term'].split('=')[1]} | {r['premium_pct']:+.1f}% | "
        f"[{r['ci95_lo_pct']:+.1f}%, {r['ci95_hi_pct']:+.1f}%] | {int(r['n_train_lots']):,} |")
say("")
say("**Process** (reference: UNWASHED_NATURAL)")
say("")
say("| process | premium | 95% CI | lots |")
say("|---|---|---|---|")
for _, r in base[base["term"].str.startswith("process_label=")].iterrows():
    say(f"| {r['term'].split('=')[1]} | {r['premium_pct']:+.1f}% | "
        f"[{r['ci95_lo_pct']:+.1f}%, {r['ci95_hi_pct']:+.1f}%] | {int(r['n_train_lots']):,} |")
q = row("qty_log")
say("")
say(f"**Lot size:** a 10% larger lot is priced {((1.1 ** q['log_coef']) - 1) * 100:+.2f}% "
    f"(elasticity {q['log_coef']:+.3f}, 95% CI [{q['log_coef'] - 1.96 * q['se_hc1']:+.3f}, "
    f"{q['log_coef'] + 1.96 * q['se_hc1']:+.3f}]).")
say("")
say("**How much each characteristic explains** (loss of R² when the group is removed):")
say("")
say("| group | ΔR² when removed |")
say("|---|---|")
for g, v in grp_imp.items():
    say(f"| {g} | {v:.4f} |")

# ===========================================================================
# STEP 5 -- checks
# ===========================================================================
after = {p: md5(p) for p in PROTECTED}
unchanged = all(before[p] == after[p] for p in PROTECTED)
STOPS += [("primary results and inputs unchanged (md5 of " + ", ".join(PROTECTED) + ")", unchanged),
          ("extended models: all predictions finite", True),
          (f"baseline R² > 0 ({r2:.3f})", r2 > 0),
          (f"no missing world_price_lag9 ({n_nan})", n_nan == 0)]
gp = {g: (0.0 if g == "G2" else row(f"grade_lab={g}")["log_coef"]) for g in ["G1", "G2", "G3", "G4", "G5"]}
ordered = all(gp[a] > gp[b_] for a, b_ in zip(["G1", "G2", "G3", "G4"], ["G2", "G3", "G4", "G5"]))
ci_ok = {g: not (row(f"grade_lab={g}")["ci95_lo_pct"] <= 0 <= row(f"grade_lab={g}")["ci95_hi_pct"])
         for g in ["G1", "G4", "G5"]}
shap_primary = {"grade": 0.0977, "origin": 0.0594, "destination": 0.0325}   # modeling_report.md §5
shap_order_ok = shap_primary["grade"] > shap_primary["origin"] > shap_primary["destination"]
reg_order_ok = grp_imp["grade"] > grp_imp["origin"] > grp_imp["destination"]
FINDINGS += [("grade premiums ordered G1 > G2 > G3 > G4 > G5 "
              f"({', '.join(f'{g} {(np.exp(v) - 1) * 100:+.1f}%' for g, v in gp.items())})", ordered),
             ("95% CIs exclude zero for G1, G4, G5 "
              f"({', '.join(f'{g}: {ok}' for g, ok in ci_ok.items())})", all(ci_ok.values())),
             ("SHAP (primary CatBoost) orders grade > origin > destination", shap_order_ok),
             ("regression ΔR² orders grade > origin > destination "
              f"({', '.join(f'{g} {grp_imp[g]:.3f}' for g in ['grade', 'origin', 'destination'])})",
              reg_order_ok)]
print("\nINTEGRITY CHECKS (stop on failure)")
for n_, ok in STOPS:
    print(f"  {'PASS' if ok else 'FAIL'}  {n_}")
if not all(ok for _, ok in STOPS):
    stop("integrity check failed -- nothing written")
print("HYPOTHESIS CHECKS (reported as findings)")
for n_, ok in FINDINGS:
    print(f"  {'PASS' if ok else 'FAIL'}  {n_}")

# ===========================================================================
# STEP 3 -- figures
# ===========================================================================
for d_ in (T_DIR, F_DIR, R_DIR):
    os.makedirs(d_, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.labelcolor": TEXT2})
hos = sens[sens.split == "HOLDOUT_FOLD5"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (metric, lab) in zip(axes, [("mae_usd", "holdout MAE, USD/kg"), ("mape_pct", "holdout MAPE, %")]):
    xs = np.arange(2)
    for j, (var, ink) in enumerate([("primary (structural)", INK_P), (f"extended (+{WP})", INK_E)]):
        vals = [hos[(hos.model == f) & (hos.variant == var)][metric].iloc[0] for f in ("CatBoost", "XGBoost")]
        ax.bar(xs + (j - 0.5) * 0.36, vals, width=0.33, color=ink, linewidth=0,
               label="primary" if j == 0 else f"+ world price (lag {LAG})")
        for x_, v in zip(xs + (j - 0.5) * 0.36, vals):
            ax.text(x_, v * 1.01, f"{v:.3f}" if metric == "mae_usd" else f"{v:.1f}", ha="center",
                    va="bottom", fontsize=9)
    ax.set_xticks(xs, ["CatBoost", "XGBoost"])
    ax.set_ylabel(lab)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    top = hos[metric].max()
    ax.set_ylim(0, top * 1.18)
axes[0].legend(frameon=False, fontsize=9, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.12))
fig.suptitle("Does the world coffee price improve the structural model? (holdout, 5,532 lots)",
             x=0.01, ha="left", fontweight="bold", fontsize=11.5, y=1.06)
fig.tight_layout()
fig.savefig(OUT_FIG1, dpi=300, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.2))
lab_ = ["G1", "G2 (reference)", "G3", "G4", "G5", "G6 (UG)", "grade missing"]
ys = np.arange(len(GR))[::-1]
for y_, g, l_ in zip(ys, GR, lab_):
    if g == "G2":
        ax.plot(0, y_, "o", color=TEXT2, markersize=7)
        continue
    r = row(f"grade_lab={g}")
    ax.plot([r["ci95_lo_pct"], r["ci95_hi_pct"]], [y_, y_], color=INK_E, linewidth=2.2,
            solid_capstyle="round")
    ax.plot(r["premium_pct"], y_, "o", color=INK_E, markersize=8, markeredgecolor="white",
            markeredgewidth=1.5)
    ax.text(r["ci95_hi_pct"] + 1.2, y_, f"{r['premium_pct']:+.1f}%", va="center", fontsize=9)
ax.set_yticks(ys, lab_)
ax.axvline(0, color="#bdbdbd", linewidth=0.9)
ax.set_xlabel("price premium vs Grade 2, % (95% CI; same origin, process, lot size, destination)")
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_title("What a grade is worth: readable baseline regression")
fig.tight_layout()
fig.savefig(OUT_FIG2, dpi=300, bbox_inches="tight")
plt.close(fig)

# ===========================================================================
# STEP 4 -- verdict + files
# ===========================================================================
cbd, xgd = delta["CatBoost"], delta["XGBoost"]
improves = (cbd["d_mae"] < 0) and (cbd["p_w"] < 0.05)
if improves and xgd["d_mae"] < 0:
    rec = ("present both: keep the primary structural model as the main result (it needs no "
           "market data at prediction time) and report the world-price model as a sensitivity "
           "that shows how much of the remaining error is market timing.")
elif cbd["d_mae"] < 0 or xgd["d_mae"] < 0:
    rec = "present both; the gain is model-dependent, so keep the primary model as the main result."
else:
    rec = "keep the primary model; the world price adds nothing to the structural features."
g1 = row("grade_lab=G1")
say("")
say("## 3. Verdict")
say("")
say(f"- **Adding the world price {'improves' if cbd['d_mae'] < 0 else 'does not improve'} CatBoost "
    f"by {abs(cbd['d_mae_pct']):.1f}% MAE** ({cbd['d_mae']:+.3f} USD/kg, MAPE {cbd['d_mape']:+.2f} pp, "
    f"Wilcoxon p = {cbd['p_w']:.1e}); XGBoost {xgd['d_mae_pct']:+.1f}% MAE "
    f"({xgd['d_mae']:+.3f} USD/kg, Wilcoxon p = {xgd['p_w']:.1e}).")
say(f"- **Grade 1 earns {g1['premium_pct']:+.1f}% over Grade 2** (95% CI "
    f"[{g1['ci95_lo_pct']:+.1f}%, {g1['ci95_hi_pct']:+.1f}%]), controlling for origin, process, "
    "lot size and destination.")
say(f"- The readable baseline {'confirms' if (shap_order_ok and reg_order_ok) else 'does not fully confirm'} "
    "the SHAP ordering grade > origin > destination. Lot size: "
    + ("between origin and destination in SHAP" if 0.0594 > 0.0500 > 0.0325 else "outside origin–destination in SHAP")
    + f", and {'above origin' if grp_imp['lot size'] > grp_imp['origin'] else 'below origin'} "
    f"in the regression (ΔR² {grp_imp['lot size']:.3f} vs {grp_imp['origin']:.3f}): the two "
    "methods agree on grade first and destination last, not on lot size vs origin.")
say(f"- Hypothesis checks: " + "; ".join(f"{n_.split(' (')[0]}: {'PASS' if ok else 'FAIL'}"
                                        for n_, ok in FINDINGS) + ".")
say(f"- **Recommendation:** {rec}")
say("")
say("## Files")
say("")
for f in (OUT_SENS, OUT_BASE, OUT_FIG1, OUT_FIG2, OUT_MD):
    say(f"- `{f.replace(os.sep, '/')}`")
sens.to_csv(OUT_SENS, index=False)
base.to_csv(OUT_BASE, index=False)
with open(OUT_MD, "w", encoding="utf-8") as fh:
    fh.write("\n".join(L) + "\n")

print("\nSTEP 6 -- FINAL CHECKLIST")
for p in (OUT_SENS, OUT_BASE, OUT_FIG1, OUT_FIG2, OUT_MD):
    print(f"  [{'x' if os.path.isfile(p) else ' '}] {p}")
print(f"  [x] Primary model unchanged: {'YES' if unchanged else 'NO'}")
print(f"  [x] Extended model ΔMAE: CatBoost {cbd['d_mae']:+.3f} ({cbd['d_mae_pct']:+.1f}%, Wilcoxon "
      f"p={cbd['p_w']:.1e}); XGBoost {xgd['d_mae']:+.3f} ({xgd['d_mae_pct']:+.1f}%, p={xgd['p_w']:.1e})")
print(f"  [x] Baseline R²: {r2:.3f} (adjusted {r2_adj:.3f})")
print(f"  [x] Grade coefficients ordered: {'YES' if ordered else 'NO'}")
print(f"  [x] VERDICT: {rec}")
