"""Tests for continuous ATF perfusion bioreactor, viral nanofiltration, and UF/DF skids."""

from __future__ import annotations

import numpy as np
import pytest

from cryo_titer.filtration import (
    compute_mab_viscosity_pa_s,
    compute_osmotic_pressure_bar,
    run_filtration_skid,
    simulate_viral_nanofiltration,
    solve_uf_flux_and_wall_conc,
)
from cryo_titer.models import CryoTiterError, FiltrationConfig, PerfusionConfig
from cryo_titer.perfusion import (
    compute_bleed_rate_vvd,
    compute_glycoform_targets,
    compute_sieving_coefficient,
    compute_tmp_bar,
    run_perfusion_bioreactor,
)


def test_perfusion_mass_and_glycoform_simplex_conservation(fast_perfusion_cfg: PerfusionConfig) -> None:
    res = run_perfusion_bioreactor(fast_perfusion_cfg)
    assert res.total_harvest_volume_l > 500.0
    assert res.total_mab_harvested_g > 100.0
    assert res.mean_harvest_titer_g_l > 0.2
    # Exact differential mAb mass balance closure
    assert res.mass_balance_error_pct < 0.05
    # Exact Fc N-glycoform simplex conservation sum(g_k) == 1
    assert res.glycoform_simplex_max_err < 1e-6
    assert 0.05 < res.mean_galactosylation_index < 0.85


def test_perfusion_bleed_homeostasis_and_fouling_tmp(fast_perfusion_cfg: PerfusionConfig) -> None:
    res = run_perfusion_bioreactor(fast_perfusion_cfg)
    assert float(np.max(res.vcd_e6_ml)) > fast_perfusion_cfg.seed_vcd_e6_ml
    assert float(np.max(res.bleed_rate_vvd)) <= fast_perfusion_cfg.max_bleed_rate_vvd + 1e-9
    # ATF cake resistance grows during perfusion, increasing TMP monotonically from clean start
    assert float(res.cake_resistance_inv_m[-1]) > float(res.cake_resistance_inv_m[0])
    assert res.peak_tmp_bar > float(res.tmp_bar[0])
    assert np.all(res.glucose_mm >= 0.0)
    assert np.all(res.do_pct > 5.0)


def test_perfusion_glycoform_ammonia_and_glucose_sensitivity() -> None:
    g_low_amm = compute_glycoform_targets(glucose_mm=20.0, ammonia_mm=0.5, do_pct=45.0)
    g_high_amm = compute_glycoform_targets(glucose_mm=20.0, ammonia_mm=10.0, do_pct=45.0)
    assert abs(float(np.sum(g_low_amm)) - 1.0) < 1e-12
    # High ammonia suppresses galactosylation -> higher G0F, lower G1F+G2F
    assert g_high_amm[0] > g_low_amm[0]
    assert (g_high_amm[1] + g_high_amm[2]) < (g_low_amm[1] + g_low_amm[2])

    # Low glucose elevates immature high-mannose Man5
    g_starved = compute_glycoform_targets(glucose_mm=0.5, ammonia_mm=1.0, do_pct=45.0)
    assert g_starved[3] > g_low_amm[3]


def test_perfusion_sieving_tmp_and_invalid_config() -> None:
    cfg = PerfusionConfig()
    assert compute_bleed_rate_vvd(10.0, cfg) == 0.0
    assert compute_bleed_rate_vvd(60.0, cfg) > 0.0
    assert compute_sieving_coefficient(0.0, cfg.clean_membrane_res_inv_m) > compute_sieving_coefficient(
        5e11, cfg.clean_membrane_res_inv_m
    )
    assert compute_tmp_bar(1.2, 2e11, cfg) > compute_tmp_bar(1.2, 0.0, cfg)
    with pytest.raises(CryoTiterError):
        run_perfusion_bioreactor(PerfusionConfig(working_volume_l=-10.0))


def test_viral_nanofiltration_hermia_fouling_and_pause_penalty(
    fast_filtration_cfg: FiltrationConfig,
) -> None:
    _, flux_ok, v_ok, lrv_ok, y_ok = simulate_viral_nanofiltration(
        fast_filtration_cfg, pressure_pause_event=False
    )
    _, _, _, lrv_pause, _ = simulate_viral_nanofiltration(
        fast_filtration_cfg, pressure_pause_event=True
    )
    # Flux strictly decays due to Hermia pore-blocking + cake filtration
    assert float(flux_ok[-1]) < float(flux_ok[0])
    assert float(v_ok[-1]) > 0.0
    assert lrv_ok >= 4.0
    assert lrv_pause < lrv_ok
    assert 0.95 < y_ok <= 1.0


def test_ufdf_osmotic_pressure_diafiltration_and_mass_closure(
    fast_filtration_cfg: FiltrationConfig,
) -> None:
    # Virial + Donnan osmotic pressure and viscosity increase strictly with mAb concentration
    assert compute_mab_viscosity_pa_s(120.0) > compute_mab_viscosity_pa_s(20.0)
    assert compute_osmotic_pressure_bar(120.0, 20.0) > compute_osmotic_pressure_bar(20.0, 20.0)
    # Lower ionic strength amplifies Donnan electrostatic exclusion
    assert compute_osmotic_pressure_bar(90.0, 10.0) > compute_osmotic_pressure_bar(90.0, 200.0)

    j_lo, cw_lo, _ = solve_uf_flux_and_wall_conc(15.0, 100.0, fast_filtration_cfg)
    j_hi, cw_hi, _ = solve_uf_flux_and_wall_conc(95.0, 25.0, fast_filtration_cfg)
    assert j_lo > j_hi > 0.0
    assert cw_lo >= 15.0 and cw_hi >= 95.0

    res = run_filtration_skid(fast_filtration_cfg)
    assert res.final_mab_g_l >= fast_filtration_cfg.uf2_target_g_l * 0.95
    assert res.final_salt_mm < 25.0
    # 7 diavolumes yields exp(7) ~ 1096x buffer clearance
    assert res.diafiltration_clearance_ratio > 200.0
    assert res.mass_balance_error_pct < 1e-4
    assert res.step_yield_pct > 90.0
    assert res.final_hmw_pct >= fast_filtration_cfg.feed_hmw_pct


def test_filtration_rejects_nonpositive_feed() -> None:
    with pytest.raises(CryoTiterError):
        run_filtration_skid(FiltrationConfig(feed_volume_l=0.0))
