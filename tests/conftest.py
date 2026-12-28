"""Shared deterministic pytest fixtures for CryoTiter verification suites."""

from __future__ import annotations

import pytest

from cryo_titer.models import (
    CampaignConfig,
    ChromatographyConfig,
    ColdChainProfile,
    FiltrationConfig,
    LyophilizationConfig,
    MPCConfig,
    PerfusionConfig,
)


@pytest.fixture
def fast_perfusion_cfg() -> PerfusionConfig:
    return PerfusionConfig(duration_days=8.0, dt_hours=2.0)


@pytest.fixture
def fast_chrom_cfg() -> ChromatographyConfig:
    return ChromatographyConfig(n_cells=28, n_cycles=2, load_time_s=720.0)


@pytest.fixture
def fast_filtration_cfg() -> FiltrationConfig:
    return FiltrationConfig(feed_volume_l=36.0, feed_mab_g_l=12.0)


@pytest.fixture
def fast_lyo_cfg() -> LyophilizationConfig:
    return LyophilizationConfig(n_vials=1500, dt_min=5.0)


@pytest.fixture
def fast_mpc_cfg() -> MPCConfig:
    return MPCConfig(horizon_steps=3, control_dt_min=20.0)


@pytest.fixture
def fast_campaign_cfg(
    fast_perfusion_cfg: PerfusionConfig,
    fast_chrom_cfg: ChromatographyConfig,
    fast_filtration_cfg: FiltrationConfig,
    fast_lyo_cfg: LyophilizationConfig,
    fast_mpc_cfg: MPCConfig,
) -> CampaignConfig:
    return CampaignConfig(
        batch_id="CT-TEST-2026-001",
        seed=123,
        perfusion=fast_perfusion_cfg,
        chromatography=fast_chrom_cfg,
        filtration=fast_filtration_cfg,
        lyophilization=fast_lyo_cfg,
        mpc=fast_mpc_cfg,
        cold_chain=ColdChainProfile(lot_id="CT-TEST-2026-001", excursion_hours=6.0),
    )
