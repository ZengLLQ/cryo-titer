"""Tests for 3-column Periodic Counter-Current (PCC) chromatography PDE solver."""

from __future__ import annotations

import numpy as np
import pytest

from cryo_titer.chromatography import (
    compute_cfl_timestep,
    evaluate_isotherm_equilibrium,
    run_pcc_chromatography,
    simulate_single_column_breakthrough,
)
from cryo_titer.models import ChromatographyConfig, CryoTiterError, IsothermModel


def test_single_column_breakthrough_exact_mass_conservation() -> None:
    cfg = ChromatographyConfig(n_cells=32, load_time_s=700.0)
    t_s, out_mab, dbc_10, err_pct = simulate_single_column_breakthrough(cfg, duration_s=900.0)
    assert t_s.size > 20
    assert np.all(out_mab >= 0.0)
    assert dbc_10 > 5.0
    # Finite-volume SSPRK2 flux conservation holds to tight tolerance
    assert err_pct < 0.05


def test_chromatography_pde_spatial_grid_convergence() -> None:
    cfg_16 = ChromatographyConfig(n_cells=16, feed_mab_g_l=6.5)
    cfg_32 = ChromatographyConfig(n_cells=32, feed_mab_g_l=6.5)
    cfg_64 = ChromatographyConfig(n_cells=64, feed_mab_g_l=6.5)

    t16, c16, _, _ = simulate_single_column_breakthrough(cfg_16, duration_s=1500.0)
    t32, c32, _, _ = simulate_single_column_breakthrough(cfg_32, duration_s=1500.0)
    t64, c64, _, _ = simulate_single_column_breakthrough(cfg_64, duration_s=1500.0)

    e16 = float(np.sqrt(np.mean((np.interp(t64, t16, c16) - c64) ** 2)))
    e32 = float(np.sqrt(np.mean((np.interp(t64, t32, c32) - c64) ** 2)))
    # Refining spatial grid from 16 -> 32 cells reduces L2 error against 64-cell reference
    assert e16 > 1e-4
    assert e32 < e16


def test_pcc_three_column_langmuir_capture_purity_and_conservation(
    fast_chrom_cfg: ChromatographyConfig,
) -> None:
    res = run_pcc_chromatography(fast_chrom_cfg)
    assert len(res.switch_events) == fast_chrom_cfg.n_cycles * fast_chrom_cfg.n_columns
    assert res.pool_volume_l > 0.0
    assert res.pool_mab_g_l > fast_chrom_cfg.feed_mab_g_l
    assert res.mab_yield_pct > 55.0
    assert res.hcp_lrv > 0.4
    assert res.resin_utilization_pct > 5.0
    assert res.mass_balance_error_pct < 0.05


def test_pcc_steric_mass_action_salt_elution() -> None:
    cfg_sma = ChromatographyConfig(
        n_cells=24,
        n_cycles=2,
        isotherm=IsothermModel.STERIC_MASS_ACTION,
        load_salt_mm=45.0,
        elute_salt_mm=480.0,
        load_time_s=600.0,
    )
    c_test = np.full((3, 6), 1.5, dtype=np.float64)
    q_zero = np.zeros((3, 6), dtype=np.float64)
    q_low_salt = evaluate_isotherm_equilibrium(c_test, q_zero, np.full(6, 45.0), cfg_sma)
    q_high_salt = evaluate_isotherm_equilibrium(c_test, q_zero, np.full(6, 480.0), cfg_sma)
    # SMA physics: high counter-ion salt suppresses protein binding drastically
    assert float(np.mean(q_low_salt[0])) > 10.0 * float(np.mean(q_high_salt[0]))

    res = run_pcc_chromatography(cfg_sma)
    assert res.pool_volume_l > 0.0
    assert res.mass_balance_error_pct < 0.05


def test_cfl_timestep_and_validation() -> None:
    dt_coarse = compute_cfl_timestep(ChromatographyConfig(n_cells=20))
    dt_fine = compute_cfl_timestep(ChromatographyConfig(n_cells=60))
    assert 0.0 < dt_fine < dt_coarse
    with pytest.raises(CryoTiterError):
        run_pcc_chromatography(ChromatographyConfig(n_columns=2))
    with pytest.raises(CryoTiterError):
        run_pcc_chromatography(ChromatographyConfig(n_cells=4))
