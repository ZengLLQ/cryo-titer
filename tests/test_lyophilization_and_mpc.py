"""Tests for Stefan lyophilization PDE physics and receding-horizon NMPC."""

from __future__ import annotations

import pytest

from cryo_titer.control_isa88 import run_lyo_with_nmpc
from cryo_titer.lyophilization import (
    cake_resistance_rp,
    choked_vapor_flow_kg_s,
    compute_initial_cake_geometry,
    gordon_taylor_tg_prime_c,
    ice_vapor_pressure_pa,
    run_lyophilization,
    solve_sublimation_state,
    vial_heat_transfer_kv,
)
from cryo_titer.models import CryoTiterError, LyophilizationConfig, MPCConfig


def test_lyophilization_thermodynamic_monotonicity() -> None:
    # Clausius-Clapeyron ice vapor pressure increases sharply with temperature
    p_m40 = ice_vapor_pressure_pa(-40.0)
    p_m25 = ice_vapor_pressure_pa(-25.0)
    p_m10 = ice_vapor_pressure_pa(-10.0)
    assert 10.0 < p_m40 < p_m25 < p_m10 < 300.0

    cfg = LyophilizationConfig()
    # Gas conduction K_v increases with chamber pressure and saturates
    assert vial_heat_transfer_kv(20.0, cfg) > vial_heat_transfer_kv(8.0, cfg) > cfg.kv_c0_w_m2_k
    # Cake resistance grows monotonically with dried layer thickness
    assert cake_resistance_rp(0.010, cfg) > cake_resistance_rp(0.002, cfg) > cfg.rp0_m_s
    # Gordon-Taylor plasticization: water depresses T_g
    assert gordon_taylor_tg_prime_c(0.01) > gordon_taylor_tg_prime_c(0.15)


def test_edge_vial_radiation_heating_bias(fast_lyo_cfg: LyophilizationConfig) -> None:
    l0_m, _, _ = compute_initial_cake_geometry(fast_lyo_cfg)
    ti_c, tb_c, mdot_c = solve_sublimation_state(
        -10.0, 12.0, 0.004, l0_m, fast_lyo_cfg, kv_multiplier=1.0
    )
    ti_e, _, mdot_e = solve_sublimation_state(
        -10.0, 12.0, 0.004, l0_m, fast_lyo_cfg, kv_multiplier=fast_lyo_cfg.edge_radiation_factor
    )
    assert tb_c >= ti_c
    # Radiation-exposed edge vials run warmer and sublime faster than center vials
    assert ti_e > ti_c
    assert mdot_e > mdot_c > 0.0


def test_classical_lyophilization_water_mass_balance_and_moisture(
    fast_lyo_cfg: LyophilizationConfig,
) -> None:
    res = run_lyophilization(fast_lyo_cfg)
    assert 5.0 < res.primary_drying_hours < 50.0
    assert res.total_cycle_hours > res.primary_drying_hours
    # Exact water mass closure across Stefan moving boundary
    assert res.water_mass_balance_error_pct < 1e-4
    # Secondary drying reaches target residual moisture (< 1%)
    assert res.final_moisture_pct <= fast_lyo_cfg.target_residual_moisture * 100.0 + 0.05
    assert not res.collapse_violated
    assert not res.choked_flow_violated


def test_choked_flow_detection_on_undersized_duct() -> None:
    m_small = choked_vapor_flow_kg_s(10.0, duct_diameter_m=0.05)
    m_large = choked_vapor_flow_kg_s(10.0, duct_diameter_m=0.22)
    assert m_large > 10.0 * m_small

    # Severe overload: 15,000 vials through tiny 5 cm duct must trigger choked flow flag
    bad_cfg = LyophilizationConfig(n_vials=15000, duct_diameter_m=0.05, dt_min=10.0)
    res = run_lyophilization(bad_cfg)
    assert res.choked_flow_violated
    assert res.max_choked_flow_ratio >= 1.0


def test_nmpc_accelerates_primary_drying_without_collapse(
    fast_lyo_cfg: LyophilizationConfig,
    fast_mpc_cfg: MPCConfig,
) -> None:
    classical = run_lyophilization(fast_lyo_cfg, control_mode="classical")
    nmpc_res, solves = run_lyo_with_nmpc(fast_lyo_cfg, fast_mpc_cfg)

    assert solves > 10
    assert nmpc_res.control_mode == "nmpc"
    assert not nmpc_res.collapse_violated
    assert not nmpc_res.choked_flow_violated
    # NMPC maintains safe collapse margin below T_c while speeding up primary drying
    assert nmpc_res.min_collapse_margin_c >= fast_lyo_cfg.collapse_margin_c - 0.35
    assert nmpc_res.primary_drying_hours < classical.primary_drying_hours
    assert nmpc_res.water_mass_balance_error_pct < 1e-4


def test_lyo_rejects_invalid_vials() -> None:
    with pytest.raises(CryoTiterError):
        run_lyophilization(LyophilizationConfig(n_vials=0))


def test_aggressive_shelf_recipe_triggers_collapse_violation() -> None:
    # Uncontrolled +25 C shelf during primary drying drives edge ice above T_c (-24.5 C)
    aggressive = LyophilizationConfig(
        n_vials=800,
        shelf_temp_primary_c=25.0,
        chamber_pressure_pa=22.0,
        dt_min=5.0,
    )
    res = run_lyophilization(aggressive, control_mode="aggressive_open_loop")
    assert res.collapse_violated
    assert res.min_collapse_margin_c < 0.0
    assert res.water_mass_balance_error_pct < 1e-4


def test_lyophilization_timestep_convergence() -> None:
    r15 = run_lyophilization(LyophilizationConfig(n_vials=600, dt_min=15.0))
    r5 = run_lyophilization(LyophilizationConfig(n_vials=600, dt_min=5.0))
    r2 = run_lyophilization(LyophilizationConfig(n_vials=600, dt_min=2.0))
    assert abs(r5.primary_drying_hours - r2.primary_drying_hours) <= abs(
        r15.primary_drying_hours - r2.primary_drying_hours
    ) + 0.05
    assert r2.water_mass_balance_error_pct < 1e-4
