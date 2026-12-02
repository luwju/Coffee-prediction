"""FX-audit module: the exchange-rate analysis re-runs, and every FX output is present."""
from tests.helpers import assert_outputs, run_script


def test_fx_reform_analysis_runs():
    run_script("fx_audit", "fx_reform_analysis.py")


def test_fx_outputs_exist():
    assert_outputs(["outputs/tables/fx_monthly.csv", "outputs/tables/hedonic_month_index.csv",
                    "outputs/tables/premiums_pre_post.csv", "outputs/tables/reform_vs_world.csv",
                    "outputs/tables/sensitivity_world_price.csv",
                    "outputs/tables/baseline_grade_regression.csv",
                    "outputs/tables/lag_selection_sensitivity.csv",
                    "outputs/figures/fx_regimes.png", "outputs/figures/reform_vs_world.png",
                    "outputs/figures/sensitivity_world_price.png",
                    "outputs/figures/baseline_grade_premiums.png",
                    "outputs/reports/fx_reform_report.md",
                    "outputs/reports/step2_world_price_report.md",
                    "outputs/reports/step3_fx_models_report.md", "data/external/world_prices.csv"])


def test_step3_report_has_lag_section():
    import os
    from tests.helpers import ROOT
    text = open(os.path.join(ROOT, "outputs/reports/step3_fx_models_report.md"), encoding="utf-8").read()
    assert text.count("§ 5 — Lag-selection sensitivity") == 1
