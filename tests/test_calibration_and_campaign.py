"""Tests for nonlinear calibration, Sobol sensitivity, Monte Carlo UQ, and full campaign."""

from __future__ import annotations

import json
from pathlib import Path

from cryo_titer.calibration import (
    calibrate_langmuir_isotherm,
    calibrate_lyo_heat_and_mass_transfer,
    run_monte_carlo_vial_uq,
    run_sobol_lyo_sensitivity,
)
from cryo_titer.campaign import (
    export_campaign_json,
    run_biologics_campaign,
    run_numerical_benchmarks,
)
from cryo_titer.models import CampaignConfig, DispositionStatus, LyophilizationConfig


def test_nonlinear_least_squares_parameter_recovery() -> None:
    true_cfg = LyophilizationConfig()
    lyo_cal = calibrate_lyo_heat_and_mass_transfer(true_cfg, noise_level=0.01, seed=11)
    assert lyo_cal["kv_fit"]["r2"] > 0.98
    assert lyo_cal["rp_fit"]["r2"] > 0.98
    assert abs(lyo_cal["kv_fit"]["estimated"]["kv_c0"] - true_cfg.kv_c0_w_m2_k) < 1.5

    iso_cal = calibrate_langmuir_isotherm(true_qmax=65.0, true_keq=4.2, noise_std=0.35, seed=11)
    assert iso_cal["r2"] > 0.99
    assert abs(iso_cal["est_qmax"] - 65.0) < 2.5
    assert abs(iso_cal["est_keq"] - 4.2) < 0.6


def test_sobol_sensitivity_bounds_and_mc_reproducibility() -> None:
    cfg = LyophilizationConfig(n_vials=800)
    sobol = run_sobol_lyo_sensitivity(cfg, n_base=14, seed=21)
    assert sobol["total_evaluations"] == 14 * 7
    for factor, s1 in sobol["primary_drying_time_S1"].items():
        st = sobol["primary_drying_time_ST"][factor]
        assert 0.0 <= s1 <= st <= 1.0
    # Shelf temperature or cake resistance must show meaningful sensitivity
    assert max(sobol["primary_drying_time_ST"].values()) > 0.15

    mc1 = run_monte_carlo_vial_uq(cfg, n_samples=25, seed=99)
    mc2 = run_monte_carlo_vial_uq(cfg, n_samples=25, seed=99)
    assert mc1 == mc2
    assert 0.0 <= mc1["design_space_pass_rate_pct"] <= 100.0
    assert mc1["drying_time_p95_h"] >= mc1["drying_time_mean_h"]


def test_end_to_end_coupled_biologics_campaign_and_json_export(
    fast_campaign_cfg: CampaignConfig,
    tmp_path: Path,
) -> None:
    res = run_biologics_campaign(fast_campaign_cfg)
    assert res.batch_id == fast_campaign_cfg.batch_id
    assert res.plc_verification["passed"]
    assert res.isa88_summary["final_state"] == "COMPLETE"
    assert res.gmp_audit["verified"]
    assert res.gmp_audit["genealogy"]["reconciled"]
    assert res.dscsa_summary["gtin14_valid"]
    assert res.overall_yield_pct > 50.0
    assert res.cycle_time_saved_pct > 0.0
    assert res.disposition == DispositionStatus.RELEASE

    out_file = export_campaign_json(res, tmp_path / "campaign_out.json")
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["batch_id"] == fast_campaign_cfg.batch_id
    assert loaded["disposition"] == "RELEASE"


def test_numerical_benchmarks_pass_conservation_and_plc_proof() -> None:
    bench = run_numerical_benchmarks()
    grid_rows = bench["chromatography_grid_convergence"]
    assert len(grid_rows) == 3
    assert grid_rows[1]["l2_err_vs_64"] < grid_rows[0]["l2_err_vs_64"]
    assert all(r["mass_balance_err_pct"] < 0.05 for r in grid_rows)
    assert bench["plc_formal_verification"]["passed"]
    assert bench["plc_formal_verification"]["states_checked"] == 1024
