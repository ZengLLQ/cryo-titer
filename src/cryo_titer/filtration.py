"""Viral Nanofiltration and Tangential-Flow UF/DF Concentration-Diafiltration Skid.

Models two consecutive sterile polishing unit operations downstream of PCC capture:
    1. Parvovirus-Retentive Nanofiltration:
       Combined Hermia pore-blocking + cake-filtration flux decay model tracking
       volumetric throughput [L/m^2] and pressure-stability viral Log Reduction
       Value (LRV >= 4.0 required for GMP biologics viral safety).
    2. Three-Stage Tangential-Flow Ultrafiltration/Diafiltration (UF1 -> DF -> UF2):
       Couples Leveque Sherwood concentration-polarization film theory with a
       virial + Donnan electrostatic osmotic pressure model:
           Pi(C) = R * T * (C / M_w + B2 * C^2 + B3 * C^3) + Pi_Donnan(C, I_salt)
           J(C_b) = (TMP - Pi(C_w)) / (mu(C_w) * R_m) = k_f * ln(C_w / C_b)
       Tracks exponential buffer-exchange salt clearance across constant-volume
       diafiltration, shear-induced HMW aggregation, and exact mAb mass closure.
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
from scipy.optimize import brentq

from cryo_titer.models import (
    CryoTiterError,
    FiltrationConfig,
    FiltrationResult,
    FloatArray,
    MAB_MOLAR_MASS_KG_MOL,
    R_GAS_J_MOL_K,
)


def compute_mab_viscosity_pa_s(conc_g_l: float) -> float:
    """Compute Mooney-Ross-Minton dynamic viscosity [Pa*s] of concentrated mAb solution."""
    c_clamped = float(np.clip(conc_g_l, 0.0, 260.0))
    mu_0 = 1.02e-3  # Buffer viscosity at 22 degC [Pa*s]
    # Intrinsic viscosity ~ 0.0065 L/g, crowding parameter k_crowd
    denom = max(0.18, 1.0 - 0.0031 * c_clamped)
    return float(mu_0 * np.exp(0.0065 * c_clamped / denom))


def compute_osmotic_pressure_bar(
    conc_g_l: float,
    salt_mm: float,
    temperature_k: float = 295.15,
) -> float:
    """Compute virial + Donnan osmotic pressure Pi(C, I_salt) [bar] of IgG1 mAb.

    Uses molar virial expansion (B2, B3) plus ideal Donnan counter-ion exclusion
    for a positively charged IgG1 (effective net charge z_eff ~ +10 at pH 5.5).
    """
    c_kg_m3 = max(0.0, conc_g_l)  # 1 g/L == 1 kg/m^3
    molar_c = c_kg_m3 / MAB_MOLAR_MASS_KG_MOL  # [mol / m^3]

    # Virial terms in [mol / m^3]
    b2 = 1.85e-4  # Second virial coefficient [m^3 / (kg * mol)] proxy
    b3 = 2.6e-6  # Third virial crowding term
    pi_virial_pa = R_GAS_J_MOL_K * temperature_k * (
        molar_c + b2 * (c_kg_m3 ** 2) + b3 * (c_kg_m3 ** 3)
    )

    # Donnan electrostatic pressure contribution [Pa]
    z_eff = 10.0
    salt_mol_m3 = max(5.0, salt_mm)  # 1 mM == 1 mol/m^3
    ratio = (z_eff * molar_c) / (2.0 * salt_mol_m3)
    pi_donnan_pa = 2.0 * R_GAS_J_MOL_K * temperature_k * salt_mol_m3 * (
        float(np.sqrt(1.0 + ratio ** 2)) - 1.0
    )
    return float((pi_virial_pa + pi_donnan_pa) * 1e-5)


def compute_mass_transfer_coeff_m_s(
    conc_g_l: float,
    crossflow_m_s: float,
    channel_height_m: float,
    channel_length_m: float = 0.25,
) -> float:
    """Compute laminar Leveque-Sherwood boundary-layer mass transfer k_f [m/s]."""
    d_mab = 4.2e-11 * (1.02e-3 / compute_mab_viscosity_pa_s(conc_g_l)) ** 0.45
    d_h = 2.0 * channel_height_m
    shear_rate = 6.0 * crossflow_m_s / max(channel_height_m, 1e-5)
    k_f = 0.816 * ((shear_rate * (d_mab ** 2)) / max(channel_length_m, 1e-3)) ** (1.0 / 3.0)
    del d_h
    return float(max(k_f, 1.5e-6))


def solve_uf_flux_and_wall_conc(
    bulk_g_l: float,
    salt_mm: float,
    cfg: FiltrationConfig,
    membrane_res_inv_m: float = 2.4e12,
) -> Tuple[float, float, float]:
    """Solve coupled Darcy-osmotic and film-theory equations for UF flux & wall conc.

    Finds ``C_w >= C_b`` satisfying:
        ``k_f * ln(C_w / C_b) == max(0, TMP - Pi(C_w)) / (mu(C_w) * R_m)``

    Returns:
        Tuple ``(flux_lmh, wall_conc_g_l, osmotic_pressure_bar)``.
    """
    c_b = max(0.1, bulk_g_l)
    k_f = compute_mass_transfer_coeff_m_s(c_b, cfg.uf_crossflow_m_s, cfg.uf_channel_height_m)

    def residual(c_w: float) -> float:
        pi_bar = compute_osmotic_pressure_bar(c_w, salt_mm, cfg.temperature_k)
        net_p_pa = (cfg.uf_tmp_bar - pi_bar) * 1e5
        j_darcy = net_p_pa / (compute_mab_viscosity_pa_s(c_w) * membrane_res_inv_m)
        j_film = k_f * float(np.log(c_w / c_b))
        return j_darcy - j_film

    c_upper = min(255.0, max(c_b * 1.02, 240.0))
    f_low = residual(c_b)
    f_high = residual(c_upper)
    if f_low <= 0.0:
        c_w = c_b
    elif f_high >= 0.0:
        c_w = c_upper
    else:
        c_w = float(brentq(residual, c_b, c_upper, xtol=1e-6))

    pi_w = compute_osmotic_pressure_bar(c_w, salt_mm, cfg.temperature_k)
    j_m_s = max(0.0, k_f * float(np.log(c_w / c_b)))
    flux_lmh = j_m_s * 3.6e6  # m/s -> L / (m^2 * h)
    return float(flux_lmh), float(c_w), float(pi_w)


def simulate_viral_nanofiltration(
    cfg: FiltrationConfig,
    pressure_pause_event: bool = False,
) -> Tuple[FloatArray, FloatArray, FloatArray, float, float]:
    """Simulate constant-pressure parvovirus nanofiltration with Hermia fouling.

    Combines intermediate pore blocking (k_b) and cake buildup (k_c):
        dJ/dt = -k_b * J^2 - k_c * J^3 * V_spec

    Returns:
        Tuple ``(time_min, flux_lmh, throughput_l_m2, viral_lrv, step_yield_frac)``.
    """
    target_v_spec = cfg.feed_volume_l / max(cfg.nanofilter_area_m2, 1e-6)  # [L/m^2]
    j_cur = cfg.initial_nano_flux_lmh
    v_cur = 0.0
    t_min = 0.0
    dt_min = 1.0

    times: List[float] = [0.0]
    fluxes: List[float] = [j_cur]
    throughputs: List[float] = [0.0]

    # Cap at 240 min to prevent infinite loop under severe fouling
    for _ in range(240):
        if v_cur >= target_v_spec:
            break
        dt_h = dt_min / 60.0
        # Coupled Hermia pore-blocking + cake fouling decay in LMH units
        j_m_s = j_cur / 3.6e6
        v_m = v_cur * 1e-3
        decay_factor = (
            cfg.hermia_kb_per_m * j_m_s * 3600.0
            + cfg.hermia_kc_s_m6 * (j_m_s ** 2) * (v_m + 0.02) * 3.6e10
        )
        j_next = max(6.0, j_cur / (1.0 + decay_factor * dt_h))
        j_avg = 0.5 * (j_cur + j_next)
        dv = j_avg * dt_h
        if v_cur + dv > target_v_spec:
            frac = (target_v_spec - v_cur) / max(dv, 1e-9)
            t_min += dt_min * frac
            v_cur = target_v_spec
        else:
            t_min += dt_min
            v_cur += dv
        j_cur = j_next
        times.append(t_min)
        fluxes.append(j_cur)
        throughputs.append(v_cur)

    # Viral LRV slightly declines with extreme throughput or pressure pauses
    flux_decay_frac = 1.0 - (fluxes[-1] / max(fluxes[0], 1e-9))
    pause_penalty = 0.65 if pressure_pause_event else 0.0
    viral_lrv = float(
        np.clip(5.25 - 0.55 * flux_decay_frac - pause_penalty, 3.2, 5.5)
    )
    step_yield_frac = 0.988  # Hold-up + flush recovery efficiency
    return (
        np.array(times, dtype=np.float64),
        np.array(fluxes, dtype=np.float64),
        np.array(throughputs, dtype=np.float64),
        viral_lrv,
        step_yield_frac,
    )


def run_filtration_skid(
    cfg: FiltrationConfig,
    pressure_pause_event: bool = False,
) -> FiltrationResult:
    """Execute coupled viral nanofiltration followed by 3-stage UF1/DF/UF2 processing.

    Args:
        cfg: Validated FiltrationConfig parameters.
        pressure_pause_event: Inject a pressure-depressurization pause on nanofilter.

    Returns:
        FiltrationResult with viral LRV, UF/DF concentration & salt clearance profiles,
        final formulated drug-substance titer, and strict mAb mass closure error.
    """
    if cfg.feed_volume_l <= 0.0 or cfg.feed_mab_g_l <= 0.0:
        raise CryoTiterError("Filtration feed volume and mAb titer must be positive.")

    nano_t, nano_j, nano_v, viral_lrv, nano_yield = simulate_viral_nanofiltration(
        cfg, pressure_pause_event=pressure_pause_event
    )

    # Viral filtrate enters UF/DF retentate tank
    vol_l = cfg.feed_volume_l
    mab_g_l = cfg.feed_mab_g_l * nano_yield
    salt_mm = cfg.feed_salt_mm
    hmw_pct = cfg.feed_hmw_pct
    mab_mass_in_uf_g = vol_l * mab_g_l

    # Membrane rejection R_mab = 0.9994 (tiny traceable permeate loss for exact closure)
    rejection = 0.9994
    cumulative_perm_mab_g = 0.0

    t_min = 0.0
    dt_min = 1.5
    uf_t: List[float] = [0.0]
    uf_c: List[float] = [mab_g_l]
    uf_j: List[float] = []
    uf_pi: List[float] = []
    uf_salt: List[float] = [salt_mm]
    uf_hmw: List[float] = [hmw_pct]

    j0, _, pi0 = solve_uf_flux_and_wall_conc(mab_g_l, salt_mm, cfg)
    uf_j.append(j0)
    uf_pi.append(pi0)

    # Stage 1: UF1 pre-concentration to cfg.uf1_target_g_l
    for _ in range(300):
        if mab_g_l >= cfg.uf1_target_g_l:
            break
        flux_lmh, c_w, pi_bar = solve_uf_flux_and_wall_conc(mab_g_l, salt_mm, cfg)
        dv_l = max(1e-4, (flux_lmh * cfg.uf_membrane_area_m2) * (dt_min / 60.0))
        # Prevent overshooting target concentration
        v_target = (vol_l * mab_g_l) / max(cfg.uf1_target_g_l, 1e-6)
        if vol_l - dv_l < v_target:
            frac = max(0.0, (vol_l - v_target) / dv_l)
            dv_l = vol_l - v_target
            dt_step = dt_min * frac
        else:
            dt_step = dt_min

        perm_loss_g = (1.0 - rejection) * mab_g_l * dv_l
        cumulative_perm_mab_g += perm_loss_g
        mab_mass_now = vol_l * mab_g_l - perm_loss_g
        vol_l = max(0.25, vol_l - dv_l)
        mab_g_l = mab_mass_now / vol_l
        # Mild shear-induced HMW aggregation proportional to wall concentration
        hmw_pct += 1.2e-5 * c_w * (dt_step / 60.0)
        t_min += dt_step

        uf_t.append(t_min)
        uf_c.append(mab_g_l)
        uf_j.append(flux_lmh)
        uf_pi.append(pi_bar)
        uf_salt.append(salt_mm)
        uf_hmw.append(hmw_pct)

    # Stage 2: Constant-volume Diafiltration (N diavolumes of low-salt formulation buffer)
    df_volume_total_l = cfg.diafiltration_volumes * vol_l
    df_volume_done_l = 0.0
    salt_before_df = salt_mm
    for _ in range(400):
        if df_volume_done_l >= df_volume_total_l:
            break
        flux_lmh, c_w, pi_bar = solve_uf_flux_and_wall_conc(mab_g_l, salt_mm, cfg)
        dv_l = max(1e-4, (flux_lmh * cfg.uf_membrane_area_m2) * (dt_min / 60.0))
        if df_volume_done_l + dv_l > df_volume_total_l:
            frac = (df_volume_total_l - df_volume_done_l) / dv_l
            dv_l = df_volume_total_l - df_volume_done_l
            dt_step = dt_min * frac
        else:
            dt_step = dt_min

        # Exact exponential buffer exchange toward target formulation salt
        d_nd = dv_l / max(vol_l, 1e-6)
        salt_mm = cfg.target_salt_mm + (salt_mm - cfg.target_salt_mm) * float(np.exp(-d_nd))
        perm_loss_g = (1.0 - rejection) * mab_g_l * dv_l
        cumulative_perm_mab_g += perm_loss_g
        mab_g_l = max(0.0, (vol_l * mab_g_l - perm_loss_g) / vol_l)
        hmw_pct += 1.0e-5 * c_w * (dt_step / 60.0)
        df_volume_done_l += dv_l
        t_min += dt_step

        uf_t.append(t_min)
        uf_c.append(mab_g_l)
        uf_j.append(flux_lmh)
        uf_pi.append(pi_bar)
        uf_salt.append(salt_mm)
        uf_hmw.append(hmw_pct)

    # Stage 3: UF2 final concentration to formulation target cfg.uf2_target_g_l
    for _ in range(300):
        if mab_g_l >= cfg.uf2_target_g_l:
            break
        flux_lmh, c_w, pi_bar = solve_uf_flux_and_wall_conc(mab_g_l, salt_mm, cfg)
        if flux_lmh < 0.8:
            break  # Osmotic pressure limit reached
        dv_l = max(1e-4, (flux_lmh * cfg.uf_membrane_area_m2) * (dt_min / 60.0))
        v_target = (vol_l * mab_g_l) / max(cfg.uf2_target_g_l, 1e-6)
        if vol_l - dv_l < v_target:
            frac = max(0.0, (vol_l - v_target) / dv_l)
            dv_l = vol_l - v_target
            dt_step = dt_min * frac
        else:
            dt_step = dt_min

        perm_loss_g = (1.0 - rejection) * mab_g_l * dv_l
        cumulative_perm_mab_g += perm_loss_g
        mab_mass_now = vol_l * mab_g_l - perm_loss_g
        vol_l = max(0.15, vol_l - dv_l)
        mab_g_l = mab_mass_now / vol_l
        hmw_pct += 1.5e-5 * c_w * (dt_step / 60.0)
        t_min += dt_step

        uf_t.append(t_min)
        uf_c.append(mab_g_l)
        uf_j.append(flux_lmh)
        uf_pi.append(pi_bar)
        uf_salt.append(salt_mm)
        uf_hmw.append(hmw_pct)

    # Strict UF/DF mass closure check
    final_mab_mass_g = vol_l * mab_g_l
    mb_err_pct = (
        100.0
        * abs((final_mab_mass_g + cumulative_perm_mab_g) - mab_mass_in_uf_g)
        / max(mab_mass_in_uf_g, 1e-9)
    )
    overall_step_yield_pct = 100.0 * final_mab_mass_g / (cfg.feed_volume_l * cfg.feed_mab_g_l)
    df_clearance = (salt_before_df - cfg.target_salt_mm) / max(
        salt_mm - cfg.target_salt_mm, 1e-6
    )

    return FiltrationResult(
        nano_time_min=nano_t,
        nano_flux_lmh=nano_j,
        nano_throughput_l_m2=nano_v,
        viral_lrv=viral_lrv,
        uf_time_min=np.array(uf_t, dtype=np.float64),
        uf_mab_g_l=np.array(uf_c, dtype=np.float64),
        uf_flux_lmh=np.array(uf_j, dtype=np.float64),
        uf_osmotic_bar=np.array(uf_pi, dtype=np.float64),
        uf_salt_mm=np.array(uf_salt, dtype=np.float64),
        uf_hmw_pct=np.array(uf_hmw, dtype=np.float64),
        final_volume_l=float(vol_l),
        final_mab_g_l=float(mab_g_l),
        final_salt_mm=float(salt_mm),
        final_hmw_pct=float(hmw_pct),
        step_yield_pct=float(overall_step_yield_pct),
        diafiltration_clearance_ratio=float(df_clearance),
        mass_balance_error_pct=float(mb_err_pct),
    )
