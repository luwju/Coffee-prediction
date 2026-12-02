"""Time-series module: the three steps re-run with their own assertions."""
from tests.helpers import assert_outputs, run_script


def test_step1_aggregation():
    out = run_script("time_series", "ts_step1_aggregate.py")
    assert "all 11 assertions passed" in out


def test_step2_features():
    out = run_script("time_series", "ts_step2_features.py")
    assert "FAIL" not in out


def test_step3_models():
    out = run_script("time_series", "ts_step3_models.py")
    assert "FAIL" not in out


def test_time_series_outputs_exist():
    assert_outputs(["data/processed/monthly_aggregated.csv", "data/processed/monthly_features.csv",
                    "data/processed/monthly_features_dedup.csv",
                    "outputs/reports/step1_aggregation_report.txt",
                    "outputs/reports/step2_feature_report.txt", "outputs/reports/step3_results.md",
                    "outputs/tables/sensitivity_results.csv",
                    "outputs/figures/rf_vs_benchmarks.png",
                    "outputs/figures/predictions_vs_actual.png"])
