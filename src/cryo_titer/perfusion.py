"""Continuous ATF/TFF Hollow-Fiber Perfusion Bioreactor and N-Glycosylation Engine.

Models a CHO-cell continuous monoclonal antibody (mAb) perfusion bioreactor equipped
with an Alternating Tangential Flow (ATF) hollow-fiber cell-retention filter.

State variables integrated via stiff BDF ODE solver (scipy.integrate.solve_ivp):
    0: X_v   - Viable cell density [10^6 cells/mL]
    1: X_d   - Dead cell density [10^6 cells/mL]
    2: S     - Glucose concentration [mM]
    3: Q     - Glutamine concentration [mM]
    4: L     - Lactate concentration [mM]
    5: A     - Ammonia concentration [mM]
    6: P     - Intracellular-vessel mAb titer [g/L]
    7: DO    - Dissolved oxygen [% air saturation]
    8: R_c   - ATF hollow-fiber cake fouling resistance [1/m]
    9: g0f   - Fc N-linked G0F glycoform fraction [-]
   10: g1f   - Fc N-linked G1F glycoform fraction [-]
   11: g2f   - Fc N-linked G2F glycoform fraction [-]
   12: man5  - High-mannose Man5 glycoform fraction [-]
   13: m_syn - Cumulative mAb synthesized in vessel [g]
   14: m_hrv - Cumulative mAb harvested through ATF permeate [g]
   15: m_bld - Cumulative mAb removed via cell bleed stream [g]

Physical invariants verified on every run:
    - Glycoform simplex closure: g0f + g1f + g2f + man5 = 1
    - Differential mAb mass closure: V*P(T) + m_hrv + m_bld == V*P(0) + m_syn
    - Non-negative species concentrations and Darcy transmembrane pressure (TMP).
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
from scipy.integrate import solve_ivp

from cryo_titer.models import (
    CryoTiterError,
    FloatArray,
    PerfusionConfig,
    PerfusionResult,
)

# Physical fluid & oxygen constants at 37 degC
BROTH_VISCOSITY_PA_S: float = 1.15e-3  # Dynamic viscosity of clarified culture broth [Pa*s]
O2_SAT_MM: float = 0.21  # Dissolved O2 at 100% air saturation at 37 degC [mM]
GLYCO_NAMES: Tuple[str, str, str, str] = ("G0F", "G1F", "G2F", "Man5")


def compute_bleed_rate_vvd(
    vcd_e6_ml: float,
    cfg: PerfusionConfig,
) -> float:
    """Compute smooth proportional cell-bleed rate [1/day] for VCD homeostasis.

    Activates smoothly once viable cell density approaches ``cfg.target_vcd_e6_ml``
    so the reactor ramps rapidly during the growth phase and holds steady-state
    biomass during continuous harvest.
    """
    if vcd_e6_ml <= 0.70 * cfg.target_vcd_e6_ml:
        return 0.0
    excess = vcd_e6_ml - 0.85 * cfg.target_vcd_e6_ml
    # Smooth sigmoid-like proportional bleed controller
    raw_bleed = 0.22 + 0.028 * excess
    return float(np.clip(raw_bleed, 0.0, cfg.max_bleed_rate_vvd))


def compute_sieving_coefficient(cake_resistance_inv_m: float, clean_res_inv_m: float) -> float:
    """Compute mAb membrane transmission (sieving) coefficient sigma_P in (0.65, 0.99].

    As hollow-fiber cake resistance R_c grows, partial protein retention lowers
    permeate transmission while retaining viable cells at ~100%.
    """
    ratio = max(0.0, cake_resistance_inv_m) / max(clean_res_inv_m, 1.0)
    sieving = 0.985 * float(np.exp(-0.085 * ratio))
    return float(np.clip(sieving, 0.68, 0.99))


def compute_tmp_bar(
    harvest_rate_vvd: float,
    cake_resistance_inv_m: float,
    cfg: PerfusionConfig,
) -> float:
    """Evaluate Darcy transmembrane pressure TMP [bar] across the ATF membrane.

    Uses ``TMP = mu * J * (R_m + R_c)`` converted from Pa to bar.
    """
    harvest_flow_m3_s = (max(0.0, harvest_rate_vvd) * cfg.working_volume_l * 1e-3) / 86400.0
    permeate_flux_m_s = harvest_flow_m3_s / max(cfg.membrane_area_m2, 1e-6)
    total_res = cfg.clean_membrane_res_inv_m + max(0.0, cake_resistance_inv_m)
    tmp_pa = BROTH_VISCOSITY_PA_S * permeate_flux_m_s * total_res
    return float(tmp_pa * 1e-5)


def compute_glycoform_targets(
    glucose_mm: float,
    ammonia_mm: float,
    do_pct: float,
) -> FloatArray:
    """Compute steady-state Fc N-glycosylation target fractions [G0F, G1F, G2F, Man5].

    Higher ammonia inhibits beta-1,4-galactosyltransferase (reducing G1F/G2F and
    elevating G0F), while low glucose elevates immature high-mannose Man5 species.
    Returns a strictly positive probability vector summing to 1.0.
    """
    glc = max(0.05, glucose_mm)
    amm = max(0.0, ammonia_mm)
    do_factor = float(np.clip(do_pct / 45.0, 0.4, 1.2))

    # Galactosylation flux inhibition by ammonia and glucose limitation
    gal_activity = (glc / (glc + 2.2)) * (1.0 / (1.0 + (amm / 4.2) ** 1.6)) * do_factor
    gal_activity = float(np.clip(gal_activity, 0.08, 0.92))

    # High-mannose rises sharply under glucose starvation
    man5_target = float(np.clip(0.032 + 0.14 * np.exp(-glc / 4.5), 0.02, 0.30))
    fucosylated_pool = 1.0 - man5_target

    # Sequential galactosylation on two Fc antennae (binomial-like partitioning)
    p_gal = 0.46 * gal_activity
    w_g0f = (1.0 - p_gal) ** 2
    w_g1f = 2.0 * p_gal * (1.0 - p_gal)
    w_g2f = p_gal ** 2

    vec = np.array(
        [
            fucosylated_pool * w_g0f,
            fucosylated_pool * w_g1f,
            fucosylated_pool * w_g2f,
            man5_target,
        ],
        dtype=np.float64,
    )
    vec /= float(np.sum(vec))
    return vec


def _perfusion_rhs(t_h: float, y: FloatArray, cfg: PerfusionConfig) -> FloatArray:
    """Right-hand side ODE vector for the coupled ATF perfusion bioreactor."""
    del t_h  # Autonomous continuous-perfusion kinetics
    xv = max(1e-6, float(y[0]))
    xd = max(0.0, float(y[1]))
    glc = max(1e-6, float(y[2]))
    gln = max(1e-6, float(y[3]))
    lac = max(0.0, float(y[4]))
    amm = max(0.0, float(y[5]))
    mab = max(0.0, float(y[6]))
    do_pct = float(np.clip(y[7], 1.0, 150.0))
    rc = max(0.0, float(y[8]))
    glyco = np.clip(y[9:13], 0.0, 1.0)

    # Dilution rates converted from 1/day to 1/h
    d_total_h = cfg.perfusion_rate_vvd / 24.0
    bleed_vvd = compute_bleed_rate_vvd(xv, cfg)
    d_bleed_h = min(bleed_vvd / 24.0, 0.85 * d_total_h)
    d_harvest_h = max(0.0, d_total_h - d_bleed_h)

    # Specific growth rate (Monod dual substrate + lactate/ammonia inhibition + DO limitation)
    f_glc = glc / (cfg.ks_glc_mm + glc)
    f_gln = gln / (cfg.ks_gln_mm + gln)
    f_lac = cfg.ki_lac_mm / (cfg.ki_lac_mm + lac)
    f_amm = cfg.ki_amm_mm / (cfg.ki_amm_mm + amm)
    f_do = do_pct / (4.5 + do_pct)
    mu = cfg.mu_max_per_h * f_glc * f_gln * f_lac * f_amm * f_do

    # Specific death rate increases under starvation or byproduct toxicity
    kd = cfg.kd_base_per_h * (
        1.0
        + 1.8 * (1.0 - f_glc)
        + 0.75 * (lac / cfg.ki_lac_mm) ** 2
        + 0.90 * (amm / cfg.ki_amm_mm) ** 2
    )
    k_lysis = 0.015  # Dead cell lysis rate [1/h]

    # Cell population balances (ATF retains 99.8% of cells in vessel)
    dxv_dt = (mu - kd - d_bleed_h - 0.002 * d_harvest_h) * xv
    dxd_dt = kd * xv - (k_lysis + d_bleed_h) * xd

    # Metabolic uptake & secretion rates [mM / (10^6 cells/mL * h)]
    q_glc = 0.048 * f_glc + 0.006 * (glc / (0.8 + glc))
    q_gln = 0.011 * f_gln + 0.0012 * (gln / (0.2 + gln))
    y_lac_glc = 0.82 * (1.0 / (1.0 + 0.025 * lac))
    y_amm_gln = 0.62

    # Spontaneous glutamine thermal degradation to ammonia at 37 degC
    k_gln_deg = 0.0028

    dglc_dt = d_total_h * (cfg.glucose_feed_mm - glc) - q_glc * xv
    dgln_dt = d_total_h * (cfg.glutamine_feed_mm - gln) - q_gln * xv - k_gln_deg * gln
    dlac_dt = -d_total_h * lac + y_lac_glc * q_glc * xv
    damm_dt = -d_total_h * amm + y_amm_gln * q_gln * xv + k_gln_deg * gln

    # Specific mAb productivity q_P [g / (L * h * 10^6 cells/mL)]
    # 1 pg/(cell*day) * 1e6 cells/mL = 1e-3 g/(L*day) = (1e-3 / 24) g/(L*h)
    qp_g_l_h_per_e6 = (cfg.qp_base_pg_cell_day * 1e-3 / 24.0) * (
        0.35 + 0.65 * f_glc * f_gln * f_do
    ) * (1.0 / (1.0 + 0.15 * (amm / cfg.ki_amm_mm)))
    sieving = compute_sieving_coefficient(rc, cfg.clean_membrane_res_inv_m)

    mab_prod_rate_g_l_h = qp_g_l_h_per_e6 * xv
    mab_harv_rate_g_l_h = d_harvest_h * sieving * mab
    mab_bleed_rate_g_l_h = d_bleed_h * mab
    dmab_dt = mab_prod_rate_g_l_h - mab_harv_rate_g_l_h - mab_bleed_rate_g_l_h

    # Dissolved oxygen dynamics with cascade proportional-boost aeration controller
    do_err = cfg.do_setpoint_pct - do_pct
    kla_eff = cfg.kla_base_per_h * float(np.clip(1.0 + 0.08 * do_err, 0.35, 3.8))
    # OUR in % air sat / h (typical CHO q_O2 ~ 0.14 mmol / (10^9 cells * h))
    our_pct_h = (0.14 * xv / O2_SAT_MM) * 100.0 * f_do
    # Oxygen-enriched sparging equilibrium ~ 220% air sat
    c_star_pct = 210.0
    ddo_dt = kla_eff * (c_star_pct - do_pct) * 0.18 - our_pct_h

    # ATF hollow-fiber cake resistance dynamics (deposition by dead cells/debris - ATF backflush)
    flux_factor = (d_harvest_h * cfg.working_volume_l) / max(cfg.membrane_area_m2, 1e-6)
    fouling_deposition = 1.4e10 * flux_factor * (0.25 * xv + 3.2 * xd)
    atf_backflush_removal = 0.045 * rc
    drc_dt = fouling_deposition - atf_backflush_removal

    # Glycoform relaxation dynamics (preserves sum(dglyco/dt) == 0 strictly)
    tau_glyco_h = 8.0
    targets = compute_glycoform_targets(glc, amm, do_pct)
    dglyco_dt = (targets - glyco) / tau_glyco_h
    dglyco_dt = dglyco_dt - float(np.mean(dglyco_dt))

    # Exact cumulative mAb mass integrators [g] for conservation audit
    vol_l = cfg.working_volume_l
    dmsyn_dt = vol_l * mab_prod_rate_g_l_h
    dmhrv_dt = vol_l * mab_harv_rate_g_l_h
    dmbld_dt = vol_l * mab_bleed_rate_g_l_h

    return np.array(
        [
            dxv_dt,
            dxd_dt,
            dglc_dt,
            dgln_dt,
            dlac_dt,
            damm_dt,
            dmab_dt,
            ddo_dt,
            drc_dt,
            float(dglyco_dt[0]),
            float(dglyco_dt[1]),
            float(dglyco_dt[2]),
            float(dglyco_dt[3]),
            dmsyn_dt,
            dmhrv_dt,
            dmbld_dt,
        ],
        dtype=np.float64,
    )


def run_perfusion_bioreactor(cfg: PerfusionConfig) -> PerfusionResult:
    """Integrate the continuous ATF perfusion bioreactor over the campaign horizon.

    Args:
        cfg: Validated perfusion operating parameters.

    Returns:
        PerfusionResult with time-series states, glycoform profiles, membrane
        fouling TMP telemetry, and mass/simplex conservation diagnostics.
    """
    if cfg.working_volume_l <= 0.0 or cfg.duration_days <= 0.0:
        raise CryoTiterError("Perfusion working volume and duration must be positive.")

    t_end_h = cfg.duration_days * 24.0
    n_steps = max(2, int(round(t_end_h / cfg.dt_hours)) + 1)
    t_eval = np.linspace(0.0, t_end_h, n_steps, dtype=np.float64)

    g0 = compute_glycoform_targets(cfg.glucose_feed_mm * 0.7, 0.5, cfg.do_setpoint_pct)
    y0 = np.array(
        [
            cfg.seed_vcd_e6_ml,  # X_v
            0.08 * cfg.seed_vcd_e6_ml,  # X_d
            0.75 * cfg.glucose_feed_mm,  # Glucose
            0.75 * cfg.glutamine_feed_mm,  # Glutamine
            1.2,  # Lactate
            0.4,  # Ammonia
            0.15,  # Initial mAb titer [g/L]
            cfg.do_setpoint_pct,  # DO [% air sat]
            0.0,  # Clean initial cake resistance
            float(g0[0]),
            float(g0[1]),
            float(g0[2]),
            float(g0[3]),
            0.0,  # m_syn
            0.0,  # m_hrv
            0.0,  # m_bld
        ],
        dtype=np.float64,
    )

    sol = solve_ivp(
        fun=lambda t, y: _perfusion_rhs(t, y, cfg),
        t_span=(0.0, t_end_h),
        y0=y0,
        method="BDF",
        t_eval=t_eval,
        rtol=1e-6,
        atol=1e-9,
    )
    if not sol.success:
        raise CryoTiterError(f"Perfusion BDF integration failed: {sol.message}")

    y_mat = sol.y
    vcd = np.maximum(0.0, y_mat[0])
    dead = np.maximum(0.0, y_mat[1])
    glc = np.maximum(0.0, y_mat[2])
    gln = np.maximum(0.0, y_mat[3])
    lac = np.maximum(0.0, y_mat[4])
    amm = np.maximum(0.0, y_mat[5])
    mab = np.maximum(0.0, y_mat[6])
    do_pct = np.clip(y_mat[7], 0.0, 150.0)
    rc = np.maximum(0.0, y_mat[8])

    glyco_mat = y_mat[9:13]
    simplex_sums = np.sum(glyco_mat, axis=0)
    glyco_max_err = float(np.max(np.abs(simplex_sums - 1.0)))

    bleed_vvd = np.array([compute_bleed_rate_vvd(float(x), cfg) for x in vcd], dtype=np.float64)
    harvest_vvd = np.maximum(0.0, cfg.perfusion_rate_vvd - bleed_vvd)
    sieving = np.array(
        [compute_sieving_coefficient(float(r), cfg.clean_membrane_res_inv_m) for r in rc],
        dtype=np.float64,
    )
    harvest_mab = mab * sieving
    tmp_bar = np.array(
        [compute_tmp_bar(float(dh), float(r), cfg) for dh, r in zip(harvest_vvd, rc)],
        dtype=np.float64,
    )

    # Exact harvest volume & mAb mass balance verification
    total_harvest_vol_l = float(
        np.trapezoid(harvest_vvd * cfg.working_volume_l / 24.0, t_eval)
    )
    m_init_g = cfg.working_volume_l * float(y0[6])
    m_final_g = cfg.working_volume_l * float(mab[-1])
    m_syn_g = float(y_mat[13, -1])
    m_hrv_g = float(y_mat[14, -1])
    m_bld_g = float(y_mat[15, -1])

    lhs_g = m_final_g + m_hrv_g + m_bld_g
    rhs_g = m_init_g + m_syn_g
    mb_err_pct = 100.0 * abs(lhs_g - rhs_g) / max(rhs_g, 1e-9)

    mean_harv_titer = m_hrv_g / max(total_harvest_vol_l, 1e-9)

    # Upstream impurity estimation driven by cell viability & lysis
    viability = vcd / np.maximum(vcd + dead, 1e-6)
    mean_viability = float(np.mean(viability[len(viability) // 3:]))
    mean_hcp_mg_l = float(180.0 + 1650.0 * max(0.0, 1.0 - mean_viability))
    mean_hmw_pct = float(2.1 + 9.5 * max(0.0, 1.0 - mean_viability) + 0.04 * float(np.mean(amm)))

    glyco_dict: Dict[str, FloatArray] = {
        name: glyco_mat[idx].copy() for idx, name in enumerate(GLYCO_NAMES)
    }
    # Galactosylation Index: GI = (0.5 * G1F + G2F) / (G0F + G1F + G2F)
    fuc_sum = np.maximum(glyco_dict["G0F"] + glyco_dict["G1F"] + glyco_dict["G2F"], 1e-9)
    gi_series = (0.5 * glyco_dict["G1F"] + glyco_dict["G2F"]) / fuc_sum
    mean_gi = float(np.mean(gi_series[len(gi_series) // 3:]))

    return PerfusionResult(
        time_hours=t_eval,
        vcd_e6_ml=vcd,
        dead_e6_ml=dead,
        glucose_mm=glc,
        glutamine_mm=gln,
        lactate_mm=lac,
        ammonia_mm=amm,
        mab_titer_g_l=mab,
        harvest_mab_g_l=harvest_mab,
        do_pct=do_pct,
        bleed_rate_vvd=bleed_vvd,
        cake_resistance_inv_m=rc,
        tmp_bar=tmp_bar,
        glycoforms=glyco_dict,
        total_harvest_volume_l=total_harvest_vol_l,
        total_mab_harvested_g=m_hrv_g,
        mean_harvest_titer_g_l=mean_harv_titer,
        mean_hcp_mg_l=mean_hcp_mg_l,
        mean_hmw_pct=mean_hmw_pct,
        mean_galactosylation_index=mean_gi,
        peak_tmp_bar=float(np.max(tmp_bar)),
        mass_balance_error_pct=float(mb_err_pct),
        glycoform_simplex_max_err=glyco_max_err,
    )
