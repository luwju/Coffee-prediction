"""Run the whole coffee-price pipeline, from the raw customs sheet to every report.

    python src/run_pipeline.py              # all steps
    python src/run_pipeline.py --from 6     # resume at step 6

Each step is a separate script run as a subprocess from the project root. A step that
exits non-zero stops the run. Every step's console output is kept in outputs/logs/;
the model-training log is also written to outputs/reports/model_run.txt, which the
training audit (step 7) reads.

No network access is needed: the World Bank files are in data/external/.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "final coffee data-Sheet1.csv")
LOGS = os.path.join(ROOT, "outputs", "logs")

STEPS = [
    ("cleaning", "clean_coffee.py", "clean and parse the raw customs records"),
    ("cleaning", "verify.py", "independently re-check the cleaned file against the raw file"),
    ("cleaning", "audit_coffee.py", "integrity audit and the 11.3% noise floor"),
    ("features", "build_features.py", "features and GroupKFold-by-destination folds"),
    ("features", "prepare_model_ready.py", "missing-data rules, fold-4 holdout, model matrix"),
    ("models", "train_models.py", "CatBoost / XGBoost / RandomForest / Ridge, CV + holdout"),
    ("models", "audit_training_run.py", "read-only audit of the training run"),
    ("models", "make_figures.py", "thesis figures from the training outputs"),
    ("models", "make_classification_tables.py", "price-tier classification tables"),
    ("fx_audit", "fx_reform_analysis.py", "exchange-rate audit, quality-adjusted price index"),
    ("time_series", "ts_step1_aggregate.py", "monthly aggregation and gap report"),
    ("time_series", "ts_step2_features.py", "monthly features, primary and de-duplicated"),
    ("time_series", "ts_step3_models.py", "Random Forest vs benchmarks on block 3"),
    ("fx_audit", "world_price_analysis.py", "world Arabica price vs the 2024 reform"),
    ("fx_audit", "fx_step3_models.py", "world price as a control + readable baseline"),
    ("fx_audit", "fx_step3_lag_sensitivity.py", "training-only lag re-selection"),
]


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    raw_before = md5(RAW)
    t_all = time.time()
    for i, (mod, script, what) in enumerate(STEPS, 1):
        if i < args.start:
            continue
        path = os.path.join(ROOT, "src", mod, script)
        log = (os.path.join(ROOT, "outputs", "reports", "model_run.txt")
               if script == "train_models.py"
               else os.path.join(LOGS, f"{i:02d}_{script[:-3]}.log"))
        print(f"[{i:2d}/{len(STEPS)}] {mod}/{script:<32s} {what}", flush=True)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.run([sys.executable, "-u", path], cwd=ROOT, env=env,
                                stdout=fh, stderr=subprocess.STDOUT).returncode
        secs = time.time() - t0
        if rc != 0:
            tail = open(log, encoding="utf-8", errors="replace").read().splitlines()[-15:]
            print(f"        FAILED (exit {rc}) after {secs:.0f}s -- last lines of {log}:")
            print("\n".join("        | " + line for line in tail))
            sys.exit(1)
        print(f"        ok in {secs:.0f}s", flush=True)
    if md5(RAW) != raw_before:
        print("FAILED: the raw input file changed during the run")
        sys.exit(1)
    print(f"\nraw input unchanged (md5 {raw_before})")
    print(f"total time {(time.time() - t_all) / 60:.1f} min")
    print("All steps completed successfully.")


if __name__ == "__main__":
    main()
