"""Cleaning module: the independent verifier passes against the raw file."""
from tests.helpers import assert_outputs, md5, run_script

RAW = "data/raw/final coffee data-Sheet1.csv"


def test_cleaning_verifier_passes():
    raw_before = md5(RAW)
    out = run_script("cleaning", "verify.py")
    assert "ALL INDEPENDENT CHECKS PASSED" in out
    assert md5(RAW) == raw_before, "the raw input changed"


def test_cleaning_outputs_exist():
    assert_outputs(["data/processed/cleaned_coffee.csv", "data/processed/cleaning_log.csv",
                    "data/processed/coverage_audit.csv", "outputs/reports/cleaning_report.txt",
                    "outputs/reports/integrity_audit.txt"])
