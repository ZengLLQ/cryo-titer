"""Domain data models, physical constants, configuration schemas, and exceptions.

All physical and chemical quantities follow explicit SI or standard bioprocess
engineering units documented on every dataclass attribute to preserve dimensional
consistency across coupled unit operations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# Fundamental physical constants
R_GAS_J_MOL_K: float = 8.314462618  # Universal gas constant [J / (mol * K)]
WATER_MOLAR_MASS_KG_MOL: float = 0.01801528  # Water molar mass [kg / mol]
SUBLIMATION_ENTHALPY_J_KG: float = 2.838e6  # Latent heat of ice sublimation [J / kg]
ICE_DENSITY_KG_M3: float = 917.0  # Density of ice at -20 C [kg / m^3]
ICE_THERMAL_COND_W_M_K: float = 2.30  # Thermal conductivity of ice [W / (m * K)]
MAB_MOLAR_MASS_KG_MOL: float = 150.0  # IgG1 monoclonal antibody molar mass (150 kDa) [kg / mol]
KELVIN_OFFSET: float = 273.15  # 0 degC in Kelvin [K]


class CryoTiterError(Exception):
    """Base exception for all CryoTiter domain and numerical failures."""


class SafetyInterlockError(CryoTiterError):
    """Raised when a PLC safety interlock invariant or physical safety limit is violated."""


class MassBalanceError(CryoTiterError):
    """Raised when stoichiometric or lot genealogy mass closure fails tolerance."""


class AuditTamperError(CryoTiterError):
    """Raised when 21 CFR Part 11 hash chain, Merkle proof, or signature verification fails."""


class PLCCompileError(CryoTiterError):
    """Raised when IEC 61131-3 Structured Text or Ladder Logic syntax/type checks fail."""


class IsothermModel(str, Enum):
    """Supported chromatography adsorption isotherm formulations."""

    COMPETITIVE_LANGMUIR = "competitive_langmuir"
    STERIC_MASS_ACTION = "steric_mass_action"


class DispositionStatus(str, Enum):
    """Qualified Person (QP) GMP lot release disposition outcomes."""

    RELEASE = "RELEASE"
    QUARANTINE = "QUARANTINE"
    REJECT = "REJECT"


@dataclass(frozen=True)
class PerfusionConfig:
    """Configuration for the continuous ATF hollow-fiber perfusion bioreactor.

    Attributes:
        working_volume_l: Bioreactor working liquid volume [L].
        duration_days: Total perfusion campaign duration [days].
        dt_hours: Telemetry sampling output grid interval [h].
        perfusion_rate_vvd: Vessel volumes exchanged per day [1/day].
        target_vcd_e6_ml: Target steady-state viable cell density [10^6 cells/mL].
        max_bleed_rate_vvd: Upper saturation bound on cell bleed dilution rate [1/day].
        glucose_feed_mm: Fresh medium glucose concentration [mM].
        glutamine_feed_mm: Fresh medium glutamine concentration [mM].
        mu_max_per_h: Maximum specific CHO cell growth rate [1/h].
        kd_base_per_h: Basal specific cell death rate [1/h].
        ks_glc_mm: Monod half-saturation constant for glucose [mM].
        ks_gln_mm: Monod half-saturation constant for glutamine [mM].
        ki_lac_mm: Lactate growth inhibition constant [mM].
        ki_amm_mm: Ammonia growth inhibition constant [mM].
        qp_base_pg_cell_day: Basal specific mAb productivity [pg/(cell*day)].
        do_setpoint_pct: Dissolved oxygen control setpoint [% air saturation].
        kla_base_per_h: Basal volumetric oxygen transfer coefficient [1/h].
        membrane_area_m2: ATF hollow-fiber filtration membrane area [m^2].
        clean_membrane_res_inv_m: Clean hollow-fiber hydraulic resistance [1/m].
        tmp_alarm_bar: Maximum allowable transmembrane pressure [bar].
        seed_vcd_e6_ml: Initial inoculation viable cell density [10^6 cells/mL].
    """

    working_volume_l: float = 200.0
    duration_days: float = 12.0
    dt_hours: float = 2.0
    perfusion_rate_vvd: float = 1.5
    target_vcd_e6_ml: float = 45.0
    max_bleed_rate_vvd: float = 0.45
    glucose_feed_mm: float = 42.0
    glutamine_feed_mm: float = 8.0
    mu_max_per_h: float = 0.032
    kd_base_per_h: float = 0.0022
    ks_glc_mm: float = 1.5
    ks_gln_mm: float = 0.35
    ki_lac_mm: float = 35.0
    ki_amm_mm: float = 6.5
    qp_base_pg_cell_day: float = 58.0
    do_setpoint_pct: float = 45.0
    kla_base_per_h: float = 18.0
    membrane_area_m2: float = 4.2
    clean_membrane_res_inv_m: float = 1.2e13
    tmp_alarm_bar: float = 0.65
    seed_vcd_e6_ml: float = 8.0


@dataclass
class PerfusionResult:
    """Time-series and summary outputs from the ATF perfusion bioreactor."""

    time_hours: FloatArray
    vcd_e6_ml: FloatArray
    dead_e6_ml: FloatArray
    glucose_mm: FloatArray
    glutamine_mm: FloatArray
    lactate_mm: FloatArray
    ammonia_mm: FloatArray
    mab_titer_g_l: FloatArray
    harvest_mab_g_l: FloatArray
    do_pct: FloatArray
    bleed_rate_vvd: FloatArray
    cake_resistance_inv_m: FloatArray
    tmp_bar: FloatArray
    glycoforms: Dict[str, FloatArray]
    total_harvest_volume_l: float
    total_mab_harvested_g: float
    mean_harvest_titer_g_l: float
    mean_hcp_mg_l: float
    mean_hmw_pct: float
    mean_galactosylation_index: float
    peak_tmp_bar: float
    mass_balance_error_pct: float
    glycoform_simplex_max_err: float


@dataclass(frozen=True)
class ChromatographyConfig:
    """Configuration for 3-column Periodic Counter-Current (PCC) chromatography.

    Attributes:
        column_length_m: Packed resin bed height [m].
        column_diameter_m: Column inner diameter [m].
        total_porosity: Combined interstitial + pore porosity epsilon_t [-].
        axial_dispersion_m2_s: Axial dispersion coefficient D_ax [m^2/s].
        superficial_velocity_m_s: Superficial mobile-phase velocity u_s [m/s].
        n_cells: Number of finite-volume spatial cells along bed height [-].
        n_columns: Number of columns in PCC skid (typically 3 or 4).
        n_cycles: Number of complete PCC switching cycles to simulate.
        isotherm: Choice of Competitive Langmuir or Steric Mass Action (SMA).
        feed_mab_g_l: Clarified harvest mAb feed concentration [g/L].
        feed_hcp_g_l: Host cell protein impurity feed concentration [g/L].
        feed_hmw_g_l: High-molecular-weight aggregate feed concentration [g/L].
        load_time_s: Duration of each PCC load phase per switch [s].
        wash_time_s: Wash phase duration [s].
        elute_time_s: Elution phase duration [s].
        qmax_mab_g_l: Resin saturation capacity for mAb (Langmuir) [g/L resin].
        qmax_hcp_g_l: Resin saturation capacity for HCP [g/L resin].
        qmax_hmw_g_l: Resin saturation capacity for HMW aggregates [g/L resin].
        keq_mab_l_g: Langmuir binding affinity for mAb [L/g].
        keq_hcp_l_g: Langmuir binding affinity for HCP [L/g].
        keq_hmw_l_g: Langmuir binding affinity for HMW [L/g].
        km_mab_per_s: Linear driving force mass-transfer rate for mAb [1/s].
        km_hcp_per_s: LDF mass-transfer rate for HCP [1/s].
        km_hmw_per_s: LDF mass-transfer rate for HMW [1/s].
        sma_ionic_capacity_mm: SMA ligand charge density Lambda [mM].
        load_salt_mm: Salt modifier concentration during load/wash [mM].
        elute_salt_mm: Salt modifier concentration during elution [mM].
        elute_affinity_drop: Factor reducing Protein-A affinity at low pH elution [-].
    """

    column_length_m: float = 0.15
    column_diameter_m: float = 0.20
    total_porosity: float = 0.68
    axial_dispersion_m2_s: float = 1.8e-6
    superficial_velocity_m_s: float = 8.5e-4
    n_cells: int = 36
    n_columns: int = 3
    n_cycles: int = 2
    isotherm: IsothermModel = IsothermModel.COMPETITIVE_LANGMUIR
    feed_mab_g_l: float = 2.4
    feed_hcp_g_l: float = 0.35
    feed_hmw_g_l: float = 0.12
    load_time_s: float = 900.0
    wash_time_s: float = 240.0
    elute_time_s: float = 360.0
    qmax_mab_g_l: float = 65.0
    qmax_hcp_g_l: float = 12.0
    qmax_hmw_g_l: float = 22.0
    keq_mab_l_g: float = 4.2
    keq_hcp_l_g: float = 0.28
    keq_hmw_l_g: float = 1.65
    km_mab_per_s: float = 0.045
    km_hcp_per_s: float = 0.080
    km_hmw_per_s: float = 0.032
    sma_ionic_capacity_mm: float = 420.0
    load_salt_mm: float = 45.0
    elute_salt_mm: float = 480.0
    elute_affinity_drop: float = 0.015


@dataclass
class ChromatographyResult:
    """Chromatograms, purity, yield, and conservation audit from PCC simulation."""

    time_s: FloatArray
    uv280_au: FloatArray
    outlet_mab_g_l: FloatArray
    outlet_hcp_g_l: FloatArray
    outlet_hmw_g_l: FloatArray
    outlet_salt_mm: FloatArray
    breakthrough_col1_g_l: FloatArray
    pool_volume_l: float
    pool_mab_g_l: float
    pool_hcp_mg_l: float
    pool_hmw_pct: float
    mab_yield_pct: float
    hcp_lrv: float
    hmw_clearance_pct: float
    dbc_10pct_g_l_resin: float
    resin_utilization_pct: float
    mass_balance_error_pct: float
    switch_events: List[Dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class FiltrationConfig:
    """Configuration for viral nanofiltration and UF/DF concentration-diafiltration."""

    feed_volume_l: float = 45.0
    feed_mab_g_l: float = 12.0
    feed_hcp_mg_l: float = 85.0
    feed_hmw_pct: float = 2.4
    feed_salt_mm: float = 180.0
    nanofilter_area_m2: float = 0.85
    nanofilter_tmp_bar: float = 2.0
    initial_nano_flux_lmh: float = 75.0
    hermia_kb_per_m: float = 0.0085
    hermia_kc_s_m6: float = 1.2e-4
    uf_membrane_area_m2: float = 2.2
    uf_crossflow_m_s: float = 0.85
    uf_channel_height_m: float = 0.0007
    uf_tmp_bar: float = 1.6
    uf1_target_g_l: float = 55.0
    uf2_target_g_l: float = 110.0
    diafiltration_volumes: float = 7.0
    target_salt_mm: float = 15.0
    temperature_k: float = 295.15


@dataclass
class FiltrationResult:
    """Combined viral nanofiltration and UF/DF telemetry and mass-balance metrics."""

    nano_time_min: FloatArray
    nano_flux_lmh: FloatArray
    nano_throughput_l_m2: FloatArray
    viral_lrv: float
    uf_time_min: FloatArray
    uf_mab_g_l: FloatArray
    uf_flux_lmh: FloatArray
    uf_osmotic_bar: FloatArray
    uf_salt_mm: FloatArray
    uf_hmw_pct: FloatArray
    final_volume_l: float
    final_mab_g_l: float
    final_salt_mm: float
    final_hmw_pct: float
    step_yield_pct: float
    diafiltration_clearance_ratio: float
    mass_balance_error_pct: float


@dataclass(frozen=True)
class LyophilizationConfig:
    """Configuration for moving-boundary Stefan lyophilization of a sterile vial array.

    Attributes:
        n_vials: Total vials loaded on lyophilizer shelves [-].
        edge_vial_fraction: Fraction of vials exposed to wall radiation bias [-].
        edge_radiation_factor: Multiplicative heat-transfer boost on edge vials [-].
        vial_area_m2: Outer glass vial cross-sectional heat-transfer area A_v [m^2].
        product_area_m2: Inner frozen cake sublimation area A_p [m^2].
        fill_volume_ml: Liquid formulation fill volume per vial [mL].
        solid_mass_fraction: Dissolved excipient + mAb solid fraction w_s [-].
        kv_c0_w_m2_k: Direct glass-shelf contact heat transfer K_c0 [W/(m^2*K)].
        kv_kp_w_m2_k_pa: Gas-conduction pressure coefficient K_p [W/(m^2*K*Pa)].
        kv_kd_inv_pa: Gas-conduction saturation parameter K_d [1/Pa].
        rp0_m_s: Initial dried-cake mass-transfer resistance R_p0 [m/s].
        rp_a1_inv_s: Linear cake-resistance growth parameter A_1 [1/s].
        rp_a2_inv_m: Cake-resistance curvature parameter A_2 [1/m].
        collapse_temp_c: Critical formulation collapse temperature T_c [degC].
        collapse_margin_c: Mandatory safety buffer below T_c [degC].
        shelf_temp_primary_c: Classical recipe primary-drying shelf setpoint [degC].
        shelf_temp_secondary_c: Secondary-drying desorption shelf setpoint [degC].
        chamber_pressure_pa: Primary-drying chamber vacuum setpoint [Pa].
        initial_temp_c: Frozen product initial temperature post-annealing [degC].
        initial_bound_moisture: Initial bound water mass fraction at secondary onset [-].
        target_residual_moisture: Release limit on final moisture mass fraction [-].
        desorption_k0_per_s: Secondary drying Arrhenius pre-exponential factor [1/s].
        desorption_ea_j_mol: Secondary drying activation energy E_d [J/mol].
        duct_diameter_m: Chamber-to-condenser vapor duct diameter [m].
        condenser_temp_c: Condenser coil temperature [degC].
        condenser_capacity_kg: Maximum condenser ice trapping capacity [kg].
        dt_min: Simulation integration step [min].
        max_hours: Hard timeout bound for drying simulation [h].
    """

    n_vials: int = 2000
    edge_vial_fraction: float = 0.14
    edge_radiation_factor: float = 1.24
    vial_area_m2: float = 3.80e-4
    product_area_m2: float = 3.14e-4
    fill_volume_ml: float = 4.0
    solid_mass_fraction: float = 0.10
    kv_c0_w_m2_k: float = 5.2
    kv_kp_w_m2_k_pa: float = 1.35
    kv_kd_inv_pa: float = 0.048
    rp0_m_s: float = 9.0e4
    rp_a1_inv_s: float = 3.2e7
    rp_a2_inv_m: float = 85.0
    collapse_temp_c: float = -24.5
    collapse_margin_c: float = 1.8
    shelf_temp_primary_c: float = -12.0
    shelf_temp_secondary_c: float = 28.0
    chamber_pressure_pa: float = 12.0
    initial_temp_c: float = -40.0
    initial_bound_moisture: float = 0.075
    target_residual_moisture: float = 0.009
    desorption_k0_per_s: float = 160.0
    desorption_ea_j_mol: float = 3.45e4
    duct_diameter_m: float = 0.22
    condenser_temp_c: float = -72.0
    condenser_capacity_kg: float = 25.0
    dt_min: float = 5.0
    max_hours: float = 72.0


@dataclass
class LyophilizationResult:
    """Telemetry and safety/conservation diagnostics from freeze-drying simulation."""

    time_hours: FloatArray
    shelf_temp_c: FloatArray
    chamber_pressure_pa: FloatArray
    center_ice_temp_c: FloatArray
    edge_ice_temp_c: FloatArray
    center_bottom_temp_c: FloatArray
    dried_layer_mm: FloatArray
    sublimation_flux_g_h: FloatArray
    vapor_mach_ratio: FloatArray
    residual_moisture_pct: FloatArray
    primary_drying_hours: float
    total_cycle_hours: float
    peak_edge_ice_temp_c: float
    min_collapse_margin_c: float
    max_choked_flow_ratio: float
    final_moisture_pct: float
    collapse_violated: bool
    choked_flow_violated: bool
    water_mass_balance_error_pct: float
    control_mode: str = "classical"


@dataclass(frozen=True)
class MPCConfig:
    """Configuration for Receding-Horizon Nonlinear MPC of sterile lyophilization."""

    horizon_steps: int = 4
    control_dt_min: float = 15.0
    shelf_min_c: float = -35.0
    shelf_max_c: float = 22.0
    pressure_min_pa: float = 6.0
    pressure_max_pa: float = 26.0
    max_shelf_slew_c_per_h: float = 18.0
    max_pressure_slew_pa_per_h: float = 12.0
    choked_flow_limit_ratio: float = 0.85
    smoothness_weight: float = 0.015
    collapse_penalty_weight: float = 400.0


@dataclass(frozen=True)
class ColdChainProfile:
    """Cold-chain temperature log and Arrhenius stability parameters."""

    lot_id: str
    nominal_temp_c: float = 5.0
    storage_hours: float = 720.0
    excursion_temp_c: float = 22.0
    excursion_hours: float = 12.0
    activation_energy_kj_mol: float = 83.144
    agg_k_ref_per_day: float = 2.8e-5
    deam_k_ref_per_day: float = 4.5e-5
    ref_temp_c: float = 5.0
    max_hmw_limit_pct: float = 5.0
    initial_hmw_pct: float = 1.2
    target_shelf_life_months: float = 24.0


@dataclass(frozen=True)
class CampaignConfig:
    """Top-level configuration linking all CryoTiter manufacturing subsystems."""

    batch_id: str = "CT-MAB-2026-001"
    product_code: str = "MAB-IGG1-LYO"
    gtin14: str = "00312345678906"
    seed: int = 42
    use_nmpc: bool = True
    perfusion: PerfusionConfig = field(default_factory=PerfusionConfig)
    chromatography: ChromatographyConfig = field(default_factory=ChromatographyConfig)
    filtration: FiltrationConfig = field(default_factory=FiltrationConfig)
    lyophilization: LyophilizationConfig = field(default_factory=LyophilizationConfig)
    mpc: MPCConfig = field(default_factory=MPCConfig)
    cold_chain: ColdChainProfile = field(
        default_factory=lambda: ColdChainProfile(lot_id="CT-MAB-2026-001")
    )


@dataclass
class CampaignResult:
    """Aggregated outputs across an entire continuous biologics campaign."""

    batch_id: str
    perfusion: PerfusionResult
    chromatography: ChromatographyResult
    filtration: FiltrationResult
    lyo_classical: LyophilizationResult
    lyo_active: LyophilizationResult
    plc_verification: Dict[str, Any]
    plc_scan_summary: Dict[str, Any]
    isa88_summary: Dict[str, Any]
    pat_summary: Dict[str, Any]
    gmp_audit: Dict[str, Any]
    dscsa_summary: Dict[str, Any]
    cold_chain_summary: Dict[str, Any]
    overall_yield_pct: float
    cycle_time_saved_pct: float
    disposition: DispositionStatus
    telemetry_summary: Dict[str, Any] = field(default_factory=dict)
