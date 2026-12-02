"""Thesis-ready classification tables from the finished run (read-only).

    python make_classification_tables.py

Reads  : classification_report.txt (source of the numbers), modeling_report.md §3
         (cross-check), holdout_predictions.csv (boundary analysis), modeling_results.csv
Writes : thesis_classification_tables.md, classification_summary.csv
Nothing produced by train_models.py is modified.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODELS = ["CatBoost", "XGBoost", "RandomForest", "Ridge"]
TIERS = ["Commercial", "Premium", "Specialty"]
LOW, HIGH = 4.50, 7.50
NEAR = 0.50            # "near a boundary" = actual price within this many USD/kg of a cut
OUT_MD, OUT_CSV = "outputs/reports/thesis_classification_tables.md", "outputs/tables/classification_summary.csv"

# ---------------------------------------------------------------------------
# parse classification_report.txt
# ---------------------------------------------------------------------------
txt = open("outputs/reports/classification_report.txt", encoding="utf-8").read()
num = r"([0-9][0-9,]*\.?[0-9]*)"
stats = {}
blocks = re.split(r"^--- (\w+) -+\s*$", txt, flags=re.M)
for name, body in zip(blocks[1::2], blocks[2::2]):
    d = {}
    for key, lab in [("accuracy", "accuracy"), ("macro_p", "macro precision"),
                     ("macro_r", "macro recall"), ("macro_f1", "macro F1")]:
        d[key] = float(re.search(rf"^{lab}\s*:\s*{num}", body, flags=re.M).group(1))
    d["per"] = {}
    for t in TIERS:
        m = re.search(rf"^\s+{t}\s+{num}\s+{num}\s+{num}\s+{num}\s*$", body, flags=re.M)
        d["per"][t] = (float(m.group(1)), float(m.group(2)), float(m.group(3)),
                       int(m.group(4).replace(",", "")))
    cm_part = body.split("confusion matrix", 1)[1]
    d["cm"] = np.array([[int(x.replace(",", "")) for x in
                         re.search(rf"^\s+{t}\s+{num}\s+{num}\s+{num}\s*$", cm_part,
                                   flags=re.M).groups()] for t in TIERS])
    stats[name] = d
missing = [m for m in MODELS if m not in stats]
if missing:
    sys.exit(f"classification_report.txt is missing models: {missing}")

# ---------------------------------------------------------------------------
# cross-checks: §3 of the report, and recompute from the prediction file
# ---------------------------------------------------------------------------
md = open("outputs/reports/modeling_report.md", encoding="utf-8").read()
sec3 = md.split("## 3.", 1)[1].split("\n## 4.", 1)[0]
checks = []
for m in MODELS:
    row = re.search(rf"^\| {m} \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \|$",
                    sec3, flags=re.M)
    s = stats[m]
    ok = row is not None and all(abs(float(row.group(i + 1)) - v) < 5e-5 for i, v in
                                 enumerate([s["accuracy"], s["macro_p"], s["macro_r"],
                                            s["macro_f1"]]))
    checks.append((f"{m}: Table 4.Y in modeling_report.md §3 matches classification_report.txt", ok))

hp = pd.read_csv("outputs/tables/holdout_predictions.csv")
n = len(hp)
for m in MODELS:
    acc = (hp["actual_tier"] == hp[f"tier_{m}"]).mean()
    checks.append((f"{m}: accuracy recomputed from holdout_predictions.csv "
                   f"({acc:.4f}) matches", abs(acc - stats[m]["accuracy"]) < 5e-5))
    checks.append((f"{m}: confusion matrix sums to the holdout size ({n:,})",
                   int(stats[m]["cm"].sum()) == n))
    # the tier rule in the prediction file must be the stated one
    p = hp[f"pred_{m}"].to_numpy()
    rule = np.where(p < LOW, TIERS[0], np.where(p < HIGH, TIERS[1], TIERS[2]))
    checks.append((f"{m}: predicted tiers follow <4.50 / 4.50-7.50 / >=7.50",
                   bool((rule == hp[f"tier_{m}"].to_numpy()).all())))
all_ok = all(ok for _, ok in checks)

best_cls = max(MODELS, key=lambda m: (stats[m]["accuracy"], stats[m]["macro_f1"]))
res = pd.read_csv("outputs/tables/modeling_results.csv")
ho = res[res.split == "HOLDOUT_FOLD5"].set_index("model")
best_reg = ho["mae_usd"].idxmin()

# how many misclassified lots sit next to a tier boundary?
y = hp["actual_price_usd_kg"].to_numpy()
near = (np.abs(y - LOW) <= NEAR) | (np.abs(y - HIGH) <= NEAR)
bnd = {}
for m in MODELS:
    wrong = (hp["actual_tier"] != hp[f"tier_{m}"]).to_numpy()
    cm = stats[m]["cm"]
    adjacent = cm[0, 1] + cm[1, 0] + cm[1, 2] + cm[2, 1]
    bnd[m] = dict(wrong=int(wrong.sum()), near_share=float(near[wrong].mean()),
                  adjacent_share=float(adjacent / wrong.sum()),
                  skip=int(cm[0, 2] + cm[2, 0]))
near_rows_share = float(near.mean())

# ---------------------------------------------------------------------------
# write the markdown
# ---------------------------------------------------------------------------
def f4(x):
    return f"{x:.4f}"


L = []
a = L.append
a("# Classification results (price tiers)")
a("")
a("*Generated by `make_classification_tables.py` from `classification_report.txt`; "
  f"holdout fold 4, n = {n:,} lots.*")
a("")
a("## Price-tier definitions")
a("")
a("| Tier | Unit value (USD/kg) | Rule applied |")
a("|---|---|---|")
a(f"| Commercial | below 4.50 | price < 4.50 |")
a(f"| Premium | 4.50 to below 7.50 | 4.50 ≤ price < 7.50 |")
a(f"| Specialty | 7.50 and above | price ≥ 7.50 |")
a("")
a("The same thresholds are applied to the actual price (true tier) and to the predicted "
  "price (predicted tier). A lot priced at exactly 4.50 is Premium; exactly 7.50 is Specialty.")
a("")
a("## Table 4.Y — Classification metrics on the holdout set")
a("")
a("| Model | Accuracy | Macro precision | Macro recall | Macro F1 |")
a("|---|---|---|---|---|")
for m in MODELS:
    s = stats[m]
    b = "**" if m == best_cls else ""
    a(f"| {b}{m}{b} | {b}{f4(s['accuracy'])}{b} | {b}{f4(s['macro_p'])}{b} | "
      f"{b}{f4(s['macro_r'])}{b} | {b}{f4(s['macro_f1'])}{b} |")
a("")
a(f"*Note.* Bold marks the highest accuracy and macro F1 ({best_cls}). Macro scores are the "
  "unweighted mean over the three tiers.")
a("")
a("## Table 4.Y(b) — Per-class precision, recall and F1")
a("")
a("| Model | Tier | Precision | Recall | F1 | Support |")
a("|---|---|---|---|---|---|")
for m in MODELS:
    for t in TIERS:
        p_, r_, f_, s_ = stats[m]["per"][t]
        a(f"| {m} | {t} | {f4(p_)} | {f4(r_)} | {f4(f_)} | {s_:,} |")
a("")
a("*Note.* Support is the number of holdout lots whose actual price falls in the tier.")
a("")
a(f"## Table 4.Z — Confusion matrix, {best_cls} (best classification model)")
a("")
cm = stats[best_cls]["cm"]
a("| Actual \\ Predicted | Commercial | Premium | Specialty | Total |")
a("|---|---|---|---|---|")
for i, t in enumerate(TIERS):
    a(f"| **{t}** | " + " | ".join(f"{'**' if i == j else ''}{cm[i, j]:,}{'**' if i == j else ''}"
                                   for j in range(3)) + f" | {cm[i].sum():,} |")
a(f"| **Total** | " + " | ".join(f"{cm[:, j].sum():,}" for j in range(3)) + f" | {cm.sum():,} |")
a("")
a(f"*Note.* Rows are the actual tier, columns the tier of the predicted price. Bold cells on "
  f"the diagonal are correct classifications ({np.trace(cm):,} of {cm.sum():,} = "
  f"{np.trace(cm) / cm.sum():.1%}).")
a("")
if best_cls != best_reg:
    a(f"> {best_cls} has the highest tier accuracy, but {best_reg} has the lowest regression "
      f"error (MAE {ho.loc[best_reg, 'mae_usd']:.3f} vs {ho.loc[best_cls, 'mae_usd']:.3f} USD/kg). "
      "The two rankings answer different questions; report both.")
    a("")
a("### Confusion matrices, all models (appendix)")
a("")
for m in MODELS:
    c = stats[m]["cm"]
    a(f"**{m}** (accuracy {stats[m]['accuracy']:.4f})")
    a("")
    a("| Actual \\ Predicted | Commercial | Premium | Specialty |")
    a("|---|---|---|---|")
    for i, t in enumerate(TIERS):
        a(f"| {t} | " + " | ".join(f"{c[i, j]:,}" for j in range(3)) + " |")
    a("")
a("## Interpretation (thesis text)")
a("")
bb = bnd[best_cls]
cmb = stats[best_cls]["cm"]
a("Because the target is continuous (price), the classification metrics are derived by "
  "binning the predicted continuous price into the three tiers; no separate classifier was "
  "trained. The tier metrics are therefore a coarser reading of the same predictions, not "
  "independent evidence. A lot priced at 4.51 USD/kg and predicted at 4.49 USD/kg has a "
  "regression error of under 0.5%, yet it counts as a full classification error.")
a("")
near_txt = ("so lots close to a boundary are over-represented among the errors, but"
            if bb["near_share"] > near_rows_share else "so boundary proximity does not explain"
            " the errors, and")
a(f"The errors are almost all between neighbouring tiers: for {best_cls}, "
  f"{bb['adjacent_share']:.0%} of the {bb['wrong']:,} misclassified lots land in an adjacent "
  f"tier, and only {bb['skip']} jump from Commercial to Specialty or back. "
  f"{bb['near_share']:.0%} of the misclassified lots have an actual price within "
  f"{NEAR:.2f} USD/kg of a tier boundary, against {near_rows_share:.0%} of all holdout lots; "
  f"{near_txt} most misclassifications ({1 - bb['near_share']:.0%}) are genuine valuation "
  f"errors of more than {NEAR:.2f} USD/kg rather than near-misses at a threshold.")
a("")
a(f"The weakest tier is Commercial: {best_cls} recovers {stats[best_cls]['per']['Commercial'][1]:.0%} "
  f"of Commercial lots (recall), and {cmb[0, 1]:,} of the {cmb[0].sum():,} Commercial lots are "
  "predicted as Premium. The models tend to over-value the cheapest consignments, which "
  "matches the large Commercial-tier percentage error in the regression analysis. "
  f"Specialty precision is high ({stats[best_cls]['per']['Specialty'][0]:.2f}): when "
  f"{best_cls} predicts Specialty, it is almost always right.")
a("")

with open(OUT_MD, "w", encoding="utf-8") as fh:
    fh.write("\n".join(L) + "\n")

# ---------------------------------------------------------------------------
# write the csv (one row per model x tier, plus a macro row per model)
# ---------------------------------------------------------------------------
rows = []
for m in MODELS:
    s = stats[m]
    for t in TIERS:
        p_, r_, f_, s_ = s["per"][t]
        rows.append(dict(model=m, tier=t, precision=p_, recall=r_, f1=f_,
                         support=s_, accuracy=s["accuracy"]))
    rows.append(dict(model=m, tier="macro_avg", precision=s["macro_p"], recall=s["macro_r"],
                     f1=s["macro_f1"], support=int(sum(s["per"][t][3] for t in TIERS)),
                     accuracy=s["accuracy"]))
pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8")

# ---------------------------------------------------------------------------
print("checks")
for name, ok in checks:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
print("")
print(f"best classification model : {best_cls} (accuracy {stats[best_cls]['accuracy']:.4f}, "
      f"macro F1 {stats[best_cls]['macro_f1']:.4f})")
print(f"best regression model     : {best_reg} (holdout MAE {ho.loc[best_reg, 'mae_usd']:.3f} USD/kg)")
for f in (OUT_MD, OUT_CSV):
    print(f"  wrote {f:<36s} {sum(1 for _ in open(f, encoding='utf-8')):>4d} lines "
          f"{os.path.getsize(f):>7,} bytes")
print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED -- do not use the tables")
sys.exit(0 if all_ok else 1)
