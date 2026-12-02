"""Features module: the missing-data step re-runs its assertions and reproduces the matrix."""
from tests.helpers import assert_outputs, md5, run_script

MATRIX = "data/processed/model_ready_coffee.csv"


def test_model_matrix_is_reproduced():
    before = md5(MATRIX)
    run_script("features", "prepare_model_ready.py")
    assert md5(MATRIX) == before, "re-running prepare_model_ready.py changed the model matrix"


def test_feature_outputs_exist():
    assert_outputs(["data/processed/features_coffee.csv", "data/processed/fold_assignments.csv",
                    "data/processed/split_assignments.csv", MATRIX, "docs/feature_manifest.md",
                    "outputs/reports/feature_engineering_report.txt",
                    "outputs/reports/missing_data_report.txt"])
