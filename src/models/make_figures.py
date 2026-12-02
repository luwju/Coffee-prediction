"""Extra thesis figures from the finished training run (read-only).

    python make_figures.py              # reads outputs in this folder
    python make_figures.py --dir PATH   # reads outputs in PATH

Reads  : modeling_results.csv, holdout_predictions.csv, modeling_report.md (§8 table)
Writes : figures/fig1_holdout_mae_ci.png       holdout MAE with 95% bootstrap intervals
         figures/fig2_cv_vs_holdout.png        how each model's error moves from CV to holdout
         figures/fig3_error_by_tier.png        MAPE inside each actual price tier, vs noise floor
         figures/fig4_error_cdf.png            share of lots predicted within X% error
         figures/fig5_tier_accuracy.png        tier accuracy and macro F1 per model
         figures/fig6_monotone_ablation.png    CatBoost MAE under -1 / +1 / no constraint
         figures/fig7_overview.png             the four key panels on one page (for slides)
Nothing produced by train_models.py is modified.
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

MODELS = ["CatBoost", "XGBoost", "RandomForest", "Ridge"]
# one fixed colour per model, the same in every figure (validated categorical slots 1-4)
COLOR = {"CatBoost": "#257de0", "XGBoost": "#f47230", "RandomForest": "#00b894",
         "Ridge": "#f2a600"}
TEXT, TEXT2, GRID, FLOOR_INK = "#191919", "#666666", "#e6e6e6", "#666666"
TIERS = ["Commercial", "Premium", "Specialty"]
FLOOR = 11.3
N_BOOT = 2000
SEED = 42
DPI = 300

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": TEXT2,
    "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "legend.frameon": False,
})


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def xgrid(ax):
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def spread(values, min_gap):
    """Nudge label positions apart so close values do not overprint each other."""
    order = np.argsort(values)
    out = np.array(values, dtype=float)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out


def save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# ---------------------------------------------------------------------------
def load(d):
    res = pd.read_csv(os.path.join(d, "outputs", "tables", "modeling_results.csv"))
    hp = pd.read_csv(os.path.join(d, "outputs", "tables", "holdout_predictions.csv"))
    md = open(os.path.join(d, "outputs", "reports", "modeling_report.md"), encoding="utf-8").read()
    sec8 = md.split("## 8.", 1)[1].split("\n## 9.", 1)[0] if "## 8." in md else ""
    abl = [(m.group(1).strip(), float(m.group(2)))
           for m in re.finditer(r"^\| ([^|]+?) \| ([0-9.]+) \| [0-9.]+ \| [+\-−]?[0-9.]+ \|$",
                                sec8, flags=re.M)]
    return res, hp, abl


def boot_mae(hp):
    """Paired bootstrap: every resample draws the same rows for all four models."""
    y = hp["actual_price_usd_kg"].to_numpy()
    err = {m: np.abs(hp[f"pred_{m}"].to_numpy() - y) for m in MODELS}
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
    return {m: err[m][idx].mean(axis=1) for m in MODELS}, err


# ---------------------------------------------------------------------------
def fig1_mae_ci(ax, res, boots):
    ho = res[res.split == "HOLDOUT_FOLD5"].set_index("model")["mae_usd"]
    order = ho.sort_values(ascending=False).index.tolist()        # best at the top
    for i, m in enumerate(order):
        lo, hi = np.percentile(boots[m], [2.5, 97.5])
        ax.plot([lo, hi], [i, i], color=COLOR[m], linewidth=2.2, solid_capstyle="round")
        ax.plot(ho[m], i, "o", color=COLOR[m], markersize=9,
                markeredgecolor="white", markeredgewidth=2)
        ax.text(hi + 0.012, i, f"{ho[m]:.3f}  [{lo:.2f}–{hi:.2f}]", va="center",
                fontsize=9, color=TEXT2)
    ax.set_yticks(range(len(order)), order)
    for lab in ax.get_yticklabels():
        lab.set_color(TEXT)
    ax.set_xlabel("holdout MAE, USD/kg (dot = estimate, line = 95% bootstrap interval)")
    xmin = min(np.percentile(boots[m], 2.5) for m in MODELS)
    xmax = max(np.percentile(boots[m], 97.5) for m in MODELS)
    ax.set_xlim(xmin - 0.05, xmax + 0.32)
    ax.set_ylim(-0.6, len(order) - 0.4)
    xgrid(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Which model is most accurate on unseen destinations?")


def fig1_paired_note(boots):
    """Share of bootstrap resamples in which each model beats the best one."""
    means = {m: boots[m].mean() for m in MODELS}
    best = min(means, key=means.get)
    return best, {m: float((boots[m] < boots[best]).mean()) for m in MODELS if m != best}


def fig2_cv_vs_holdout(ax, res):
    cv = res[res.split == "CV_folds0-3"].set_index("model")["mae_usd"]
    ho = res[res.split == "HOLDOUT_FOLD5"].set_index("model")["mae_usd"]
    for m in MODELS:
        ax.plot([0, 1], [cv[m], ho[m]], color=COLOR[m], linewidth=2, marker="o",
                markersize=8, markeredgecolor="white", markeredgewidth=2)
    span = max(cv.max(), ho.max()) - min(cv.min(), ho.min())
    gap = span * 0.075
    ly = spread([cv[m] for m in MODELS], gap)
    ry = spread([ho[m] for m in MODELS], gap)
    for m, yl, yr in zip(MODELS, ly, ry):
        ax.text(-0.04, yl, f"{m}  {cv[m]:.3f}", ha="right", va="center", fontsize=9)
        ax.text(1.04, yr, f"{ho[m]:.3f}  {m}", ha="left", va="center", fontsize=9)
    ax.set_xticks([0, 1], ["CV\n(folds 0–3, out-of-fold)", "Holdout\n(fold 4, unseen)"])
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylabel("MAE, USD/kg (lower is better)")
    ygrid(ax)
    rk_cv = cv.sort_values().index.tolist()
    rk_ho = ho.sort_values().index.tolist()
    same = rk_cv == rk_ho
    ax.set_title("Does the ranking hold from cross-validation to the holdout?")
    ax.text(0.5, -0.2, ("Ranking is identical in CV and holdout." if same else
                        f"Ranking changes: CV best = {rk_cv[0]}, holdout best = {rk_ho[0]}."),
            transform=ax.transAxes, ha="center", fontsize=9, color=TEXT2)


def tier_mape(hp):
    y = hp["actual_price_usd_kg"].to_numpy()
    out = {}
    for m in MODELS:
        ape = np.abs(hp[f"pred_{m}"].to_numpy() - y) / y * 100
        out[m] = [ape[hp["actual_tier"].to_numpy() == t].mean() for t in TIERS]
    counts = [(hp["actual_tier"] == t).sum() for t in TIERS]
    return out, counts


def fig3_error_by_tier(ax, hp):
    mape, counts = tier_mape(hp)
    n = len(MODELS)
    w = 0.8 / n
    for j, m in enumerate(MODELS):
        xs = np.arange(len(TIERS)) + (j - (n - 1) / 2) * w
        ax.bar(xs, mape[m], width=w * 0.86, color=COLOR[m], label=m, linewidth=0)
    ax.axhline(FLOOR, color=FLOOR_INK, linewidth=1.2)
    ax.text(1.01, FLOOR, f"noise\nfloor\n{FLOOR}%", va="center", ha="left", fontsize=8.5,
            color=TEXT2, transform=ax.get_yaxis_transform(), clip_on=False)
    ax.set_xticks(range(len(TIERS)), [f"{t}\n(n = {c:,})" for t, c in zip(TIERS, counts)])
    ax.set_ylabel("MAPE, % (lower is better)")
    ygrid(ax)
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.0), fontsize=8.5,
              handlelength=1.0, columnspacing=1.0)
    top = max(max(v) for v in mape.values())
    ax.set_ylim(0, top * 1.22)
    ax.set_title("Where do the models make their errors? (actual price tier)")


def fig4_error_cdf(ax, hp):
    y = hp["actual_price_usd_kg"].to_numpy()
    xs = np.linspace(0, 100, 401)
    at20 = {}
    for m in MODELS:
        ape = np.sort(np.abs(hp[f"pred_{m}"].to_numpy() - y) / y * 100)
        share = np.searchsorted(ape, xs, side="right") / len(ape) * 100
        ax.plot(xs, share, color=COLOR[m], linewidth=2, label=m)
        at20[m] = (ape <= 20).mean() * 100
    ax.axvline(FLOOR, color=FLOOR_INK, linewidth=1.2)
    ax.text(FLOOR + 1, 4, f"noise floor {FLOOR}%", fontsize=8.5, color=TEXT2)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("absolute percentage error, %")
    ax.set_ylabel("share of holdout lots within that error, %")
    ygrid(ax)
    xgrid(ax)
    ax.legend(loc="lower right", fontsize=8.5,
              labels=[f"{m}: {at20[m]:.0f}% within 20%" for m in MODELS])
    ax.set_title("How many lots are priced within X% of the truth?")


def tier_scores(hp):
    acc, f1 = {}, {}
    for m in MODELS:
        acc[m] = (hp["actual_tier"] == hp[f"tier_{m}"]).mean()
        f1[m] = f1_score(hp["actual_tier"], hp[f"tier_{m}"], labels=TIERS, average="macro",
                         zero_division=0)
    return acc, f1


def fig5_tier_accuracy(axes, hp):
    acc, f1 = tier_scores(hp)
    for ax, vals, name in [(axes[0], acc, "Accuracy"), (axes[1], f1, "Macro F1")]:
        order = sorted(MODELS, key=lambda m: vals[m])
        for i, m in enumerate(order):
            ax.barh(i, vals[m], height=0.6, color=COLOR[m], linewidth=0)
            ax.text(vals[m] + 0.01, i, f"{vals[m]:.3f}", va="center", fontsize=9)
        ax.set_yticks(range(len(order)), order)
        ax.set_xlim(0, 1)
        ax.axvline(1 / 3, color=FLOOR_INK, linewidth=1.0)
        ax.text(1 / 3 + 0.01, -0.75, "chance (3 tiers)", fontsize=8, color=TEXT2)
        ax.set_ylim(-0.9, len(order) - 0.4)
        xgrid(ax)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(name)


def fig6_ablation(ax, abl):
    labels = [c.replace(" (as written in grade_monotone_map.csv)", "\n(shipped map)")
              .replace(" (data-verified)", "\n(data-verified, used)")
              .replace(" (unconstrained)", "\n(unconstrained)") for c, _ in abl]
    vals = [v for _, v in abl]
    ax.bar(range(len(vals)), vals, width=0.55, color=COLOR["CatBoost"], linewidth=0)
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.015, f"{v:.3f}", ha="center", fontsize=9.5)
    ax.set_xticks(range(len(vals)), labels)
    ax.set_ylabel("CatBoost holdout MAE, USD/kg")
    ax.set_ylim(0, max(vals) * 1.15)
    ygrid(ax)
    ax.set_title("Does the direction of the grade constraint matter?")
    spread_ = max(vals) - min(vals)
    ax.text(0.5, -0.27, f"largest difference between settings: {spread_:.3f} USD/kg",
            transform=ax.transAxes, ha="center", fontsize=9, color=TEXT2)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    args = ap.parse_args()
    out = os.path.join(args.dir, "outputs", "figures")
    os.makedirs(out, exist_ok=True)
    res, hp, abl = load(args.dir)
    boots, _ = boot_mae(hp)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    fig1_mae_ci(ax, res, boots)
    best, beats = fig1_paired_note(boots)
    note = "; ".join(f"{m} beats {best} in {100 * p:.0f}%" for m, p in beats.items())
    fig.text(0.01, -0.04, f"Paired bootstrap ({N_BOOT:,} resamples of the {len(hp):,} holdout "
             f"lots): {note} of resamples.", fontsize=8.5, color=TEXT2)
    save(fig, os.path.join(out, "fig1_holdout_mae_ci.png"))

    fig, ax = plt.subplots(figsize=(7.5, 5))
    fig2_cv_vs_holdout(ax, res)
    save(fig, os.path.join(out, "fig2_cv_vs_holdout.png"))

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    fig3_error_by_tier(ax, hp)
    save(fig, os.path.join(out, "fig3_error_by_tier.png"))

    fig, ax = plt.subplots(figsize=(7.5, 5))
    fig4_error_cdf(ax, hp)
    save(fig, os.path.join(out, "fig4_error_cdf.png"))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    fig5_tier_accuracy(axes, hp)
    fig.suptitle("Price-tier classification on the holdout (tiers read off predicted price)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11.5)
    fig.tight_layout()
    save(fig, os.path.join(out, "fig5_tier_accuracy.png"))

    if abl:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        fig6_ablation(ax, abl)
        save(fig, os.path.join(out, "fig6_monotone_ablation.png"))
    else:
        print("  skipped fig6: no ablation table found in modeling_report.md §8")

    fig = plt.figure(figsize=(15, 10.5))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.42, top=0.92)
    fig1_mae_ci(fig.add_subplot(gs[0, 0]), res, boots)
    fig2_cv_vs_holdout(fig.add_subplot(gs[0, 1]), res)
    fig3_error_by_tier(fig.add_subplot(gs[1, 0]), hp)
    fig4_error_cdf(fig.add_subplot(gs[1, 1]), hp)
    fig.suptitle("Coffee unit-value models — holdout evaluation (fold 4, destinations never "
                 "seen in training)", x=0.06, ha="left", fontsize=14, fontweight="bold")
    save(fig, os.path.join(out, "fig7_overview.png"))


if __name__ == "__main__":
    main()
