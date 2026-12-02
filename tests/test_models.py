"""Models module: the read-only training audit and the classification cross-checks pass."""
from tests.helpers import assert_outputs, run_script


def test_training_audit_passes():
    out = run_script("models", "audit_training_run.py")
    assert "RUN STATUS: COMPLETE" in out
    assert "LEAKAGE: NONE" in out
    assert "NOISE FLOOR: PASS" in out


def test_classification_tables_cross_check():
    out = run_script("models", "make_classification_tables.py")
    assert "ALL CHECKS PASSED" in out


def test_model_outputs_exist():
    assert_outputs(["outputs/tables/modeling_results.csv", "outputs/tables/holdout_predictions.csv",
                    "outputs/reports/modeling_report.md", "outputs/reports/classification_report.txt",
                    "outputs/reports/verification_report.txt", "outputs/figures/shap_summary.png",
                    "outputs/figures/model_comparison.png", "outputs/figures/confusion_matrices.png",
                    "outputs/figures/actual_vs_predicted.png"])
