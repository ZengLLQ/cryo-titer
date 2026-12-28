"""Sterile Lyophilization Moving-Boundary Stefan PDE & Vial-Array Physics Engine.

Models primary sublimation drying and secondary bound-water desorption across
both center vials and radiation-exposed edge vials on temperature-controlled
lyophilizer shelves:

    1. Shelf-to-vial heat transfer (gas conduction + contact + radiation):
           K_v(P_c) = K_c0 + (K_p * P_c) / (1 + K_d * P_c)
    2. Dried-cake Knudsen/viscous vapor resistance:
           R_p(L_dry) = R_p0 + (A_1 * L_dry) / (1 + A_2 * L_dry)
    3. Ice sublimation vapor pressure (Murphy-Koop Clausius-Clapeyron):
           P_i(T_i) = exp(9.550426 - 5723.265/T_i + 3.53068*ln(T_i) - 0.00728332*T_i)
    4. Coupled energy-mass Stefan boundary condition:
           dm_sub/dt = A_p * (P_i(T_i) - P_c) / R_p(L_dry)
           Q_shelf   = A_v * K_v_eff * (T_shelf - T_b) = dm_sub/dt * Delta_H_s
           T_b - T_i = (Q_shelf * L_ice) / (A_p * k_ice)
           dL_dry/dt = (dm_sub/dt) / (rho_ice * eps_c * A_p)
    5. Sonic choked-flow condenser duct constraint (Mach = 1 limit):
           M_choked  = C_d * A_duct * P_c * sqrt(gamma * M_w / (R * T_v))
                       * (2 / (gamma + 1))^((gamma + 1) / (2 * (gamma - 1)))
    6. Secondary drying Arrhenius bound-water desorption:
           dw/dt = -k_d0 * exp(-E_d / (R * T_p)) * (w - w_eq(P_c, T_p))

Exact safeguarded Brent root-finding solves T_i(t) at every step, verifying ice
mass conservation and checking both edge-vial collapse margin and choked flow.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple
import numpy as np
from scipy.optimize import brentq

from cryo_titer.models import (
    CryoTiterError,
    ICE_DENSITY_KG_M3,
    ICE_THERMAL_COND_W_M_K,
    KELVIN_OFFSET,
    LyophilizationConfig,
    LyophilizationResult,
    R_GAS_J_MOL_K,
    SUBLIMATION_ENTHALPY_J_KG,
    WATER_MOLAR_MASS_KG_MOL,
)

SetpointSchedule = Callable[[float, float, float, float], Tuple[float, float]]


def ice_vapor_pressure_pa(temp_c: float) -> float:
    """Compute equilibrium ice sublimation vapor pressure P_i(T) [Pa] via Murphy-Koop."""
    t_k = max(180.0, temp_c + KELVIN_OFFSET)
    ln_p = (
        9.550426
        - 5723.265 / t_k
        + 3.53068 * float(np.log(t_k))
        - 0.00728332 * t_k
    )
    return float(np.exp(ln_p))


def vial_heat_transfer_kv(pressure_pa: float, cfg: LyophilizationConfig) -> float:
    """Compute shelf-to-vial heat transfer coefficient K_v(P_c) [W / (m^2 * K)]."""
    p_pos = max(0.5, pressure_pa)
    return float(cfg.kv_c0_w_m2_k + (cfg.kv_kp_w_m2_k_pa * p_pos) / (1.0 + cfg.kv_kd_inv_pa * p_pos))


def cake_resistance_rp(dried_layer_m: float, cfg: LyophilizationConfig) -> float:
    """Compute dried-cake mass-transfer resistance R_p(L_dry) [m/s]."""
    l_pos = max(0.0, dried_layer_m)
    return float(cfg.rp0_m_s + (cfg.rp_a1_inv_s * l_pos) / (1.0 + cfg.rp_a2_inv_m * l_pos))


def gordon_taylor_tg_prime_c(
    moisture_frac: float,
    tg_dry_c: float = 112.0,
    tg_water_c: float = -135.0,
    k_gt: float = 5.2,
) -> float:
    """Compute Gordon-Taylor glass transition temperature T_g(w) [degC] of cake matrix."""
    w = float(np.clip(moisture_frac, 0.0, 0.99))
    w_s = 1.0 - w
    t_s = tg_dry_c + KELVIN_OFFSET
    t_w = tg_water_c + KELVIN_OFFSET
    tg_k = (w_s * t_s + k_gt * w * t_w) / max(w_s + k_gt * w, 1e-9)
    return float(tg_k - KELVIN_OFFSET)


def choked_vapor_flow_kg_s(
    pressure_pa: float,
    duct_diameter_m: float,
    vapor_temp_c: float = -25.0,
    discharge_coeff: float = 0.72,
) -> float:
    """Compute sonic choked-flow (Mach 1) mass flow ceiling [kg/s] in chamber duct."""
    gamma = 1.33  # Water vapor heat-capacity ratio
    area_duct = 0.25 * np.pi * (duct_diameter_m ** 2)
    t_v = max(180.0, vapor_temp_c + KELVIN_OFFSET)
    p_pos = max(0.5, pressure_pa)
    critical_factor = (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
    sonic_term = float(np.sqrt((gamma * WATER_MOLAR_MASS_KG_MOL) / (R_GAS_J_MOL_K * t_v)))
    return float(discharge_coeff * area_duct * p_pos * sonic_term * critical_factor)


def compute_initial_cake_geometry(cfg: LyophilizationConfig) -> Tuple[float, float, float]:
    """Compute per-vial frozen cake height L_0 [m], ice mass m_ice0 [kg], and porosity eps_c."""
    fill_m3 = cfg.fill_volume_ml * 1e-6
    rho_sol = 1030.0
    total_mass_kg = fill_m3 * rho_sol
    solid_mass_kg = total_mass_kg * cfg.solid_mass_fraction
    ice_mass_kg = total_mass_kg * (1.0 - cfg.solid_mass_fraction)
    # Cake porosity accounts for volume occupied by ice prior to sublimation
    solid_vol_m3 = solid_mass_kg / 1450.0
    ice_vol_m3 = ice_mass_kg / ICE_DENSITY_KG_M3
    total_cake_vol_m3 = ice_vol_m3 + solid_vol_m3
    porosity = ice_vol_m3 / max(total_cake_vol_m3, 1e-12)
    l0_m = total_cake_vol_m3 / max(cfg.product_area_m2, 1e-9)
    return float(l0_m), float(ice_mass_kg), float(porosity)


def solve_sublimation_state(
    shelf_temp_c: float,
    pressure_pa: float,
    dried_layer_m: float,
    total_height_m: float,
    cfg: LyophilizationConfig,
    kv_multiplier: float = 1.0,
) -> Tuple[float, float, float]:
    """Solve pseudo-steady coupled Stefan heat-mass balance for a single vial class.

    Solves for sublimation front temperature ``T_i`` [degC] where shelf heat flux
    (through bottom ice conduction) equals sublimation latent heat sink:
        ``Q_shelf(T_i) == dm_sub(T_i)/dt * Delta_H_s``

    Args:
        shelf_temp_c: Shelf fluid temperature setpoint [degC].
        pressure_pa: Chamber vacuum pressure [Pa].
        dried_layer_m: Current dried cake thickness L_dry [m].
        total_height_m: Initial frozen cake height L_0 [m].
        cfg: Lyophilization configuration.
        kv_multiplier: 1.0 for center vials, >1.0 for radiation-heated edge vials.

    Returns:
        Tuple ``(t_ice_c, t_bottom_c, mdot_sub_kg_s)``.
    """
    kv = vial_heat_transfer_kv(pressure_pa, cfg) * kv_multiplier
    rp = cake_resistance_rp(dried_layer_m, cfg)
    l_ice = max(1e-5, total_height_m - dried_layer_m)

    # Effective thermal conductance from shelf to sublimation interface [W/K]
    r_shelf = 1.0 / max(cfg.vial_area_m2 * kv, 1e-9)
    r_ice = l_ice / max(cfg.product_area_m2 * ICE_THERMAL_COND_W_M_K, 1e-9)
    u_eff = 1.0 / (r_shelf + r_ice)

    def energy_balance(t_i_c: float) -> float:
        q_in = u_eff * (shelf_temp_c - t_i_c)
        p_i = ice_vapor_pressure_pa(t_i_c)
        mdot = cfg.product_area_m2 * max(0.0, p_i - pressure_pa) / rp
        q_sub = mdot * SUBLIMATION_ENTHALPY_J_KG
        return q_in - q_sub

    t_low = -68.0
    t_high = max(shelf_temp_c + 2.0, 20.0)
    f_low = energy_balance(t_low)
    f_high = energy_balance(t_high)

    if f_low <= 0.0:
        t_i = t_low
    elif f_high >= 0.0:
        t_i = shelf_temp_c
    else:
        t_i = float(brentq(energy_balance, t_low, t_high, xtol=1e-6))

    p_i = ice_vapor_pressure_pa(t_i)
    mdot = cfg.product_area_m2 * max(0.0, p_i - pressure_pa) / rp
    q_sub = mdot * SUBLIMATION_ENTHALPY_J_KG
    t_bottom = t_i + q_sub * r_ice
    return float(t_i), float(t_bottom), float(mdot)


def equilibrium_bound_moisture(temp_c: float, pressure_pa: float) -> float:
    """Compute GAB-like residual equilibrium bound water fraction w_eq(T, P_c) [-]."""
    p_sat = max(ice_vapor_pressure_pa(min(temp_c, 0.0)), 611.0 * float(np.exp(0.068 * max(0.0, temp_c))))
    rh = float(np.clip(pressure_pa / max(p_sat, 1.0), 1e-5, 0.25))
    return float(np.clip(0.0022 + 0.045 * (rh ** 0.55), 0.0015, 0.025))


def run_lyophilization(
    cfg: LyophilizationConfig,
    schedule_fn: Optional[SetpointSchedule] = None,
    control_mode: str = "classical",
) -> LyophilizationResult:
    """Simulate full primary + secondary sterile lyophilization over a vial array.

    If ``schedule_fn`` is provided, it is queried during primary drying with
    ``(time_h, l_dry_center_m, l0_m, current_shelf_c)`` and returns
    ``(shelf_temp_c, chamber_pressure_pa)``. Otherwise a conservative classical
    ramped shelf recipe is used.

    Args:
        cfg: Validated LyophilizationConfig.
        schedule_fn: Optional closed-loop controller or NMPC setpoint callback.
        control_mode: Label stored in result metadata (e.g. ``'classical'`` or ``'nmpc'``).

    Returns:
        LyophilizationResult containing thermal trajectories, collapse margin audit,
        choked-flow Mach ratio, residual moisture, and exact water mass closure.
    """
    if cfg.n_vials <= 0 or cfg.fill_volume_ml <= 0.0:
        raise CryoTiterError("Lyophilization requires positive vial count and fill volume.")

    l0_m, ice_mass_vial_kg, porosity = compute_initial_cake_geometry(cfg)
    dt_s = cfg.dt_min * 60.0
    max_steps = max(10, int(np.ceil((cfg.max_hours * 60.0) / cfg.dt_min)))

    l_center = 0.0
    l_edge = 0.0
    sublimed_center_kg = 0.0
    shelf_cur = cfg.initial_temp_c
    pressure_cur = cfg.chamber_pressure_pa
    moisture = cfg.initial_bound_moisture

    primary_done = False
    primary_hours = cfg.max_hours

    t_list: List[float] = []
    shelf_list: List[float] = []
    press_list: List[float] = []
    ti_c_list: List[float] = []
    ti_e_list: List[float] = []
    tb_c_list: List[float] = []
    ldry_mm_list: List[float] = []
    mdot_gh_list: List[float] = []
    mach_list: List[float] = []
    moist_pct_list: List[float] = []

    peak_edge_ti = -100.0
    max_mach = 0.0

    for step in range(max_steps + 1):
        t_h = (step * cfg.dt_min) / 60.0

        if not primary_done:
            if schedule_fn is not None:
                target_shelf, target_p = schedule_fn(t_h, l_center, l0_m, shelf_cur)
                # Respect physical refrigeration/heater slew rate (30 C/h max)
                max_delta_t = 30.0 * (cfg.dt_min / 60.0)
                shelf_cur = float(
                    np.clip(target_shelf, shelf_cur - max_delta_t, shelf_cur + max_delta_t)
                )
                pressure_cur = float(np.clip(target_p, 4.0, 45.0))
            else:
                # Classical conservative shelf ramp (18 C/h to primary setpoint)
                ramp_step = 18.0 * (cfg.dt_min / 60.0)
                if shelf_cur < cfg.shelf_temp_primary_c:
                    shelf_cur = min(cfg.shelf_temp_primary_c, shelf_cur + ramp_step)
                else:
                    shelf_cur = cfg.shelf_temp_primary_c
                pressure_cur = cfg.chamber_pressure_pa

            # Solve center vial and radiation-heated edge vial sublimation fronts
            ti_c, tb_c, mdot_c = solve_sublimation_state(
                shelf_cur, pressure_cur, l_center, l0_m, cfg, kv_multiplier=1.0
            )
            if l_edge < l0_m:
                ti_e, _, mdot_e = solve_sublimation_state(
                    shelf_cur,
                    pressure_cur,
                    l_edge,
                    l0_m,
                    cfg,
                    kv_multiplier=cfg.edge_radiation_factor,
                )
            else:
                ti_e = min(shelf_cur, cfg.collapse_temp_c - 0.5)
                mdot_e = 0.0

            # Total batch vapor flux & duct Mach ratio
            n_edge = cfg.n_vials * cfg.edge_vial_fraction
            n_center = cfg.n_vials - n_edge
            total_mdot_kg_s = n_center * mdot_c + n_edge * mdot_e
            m_choked = choked_vapor_flow_kg_s(pressure_cur, cfg.duct_diameter_m, ti_c)
            mach_ratio = total_mdot_kg_s / max(m_choked, 1e-12)

            if l_edge < l0_m and ti_e > peak_edge_ti:
                peak_edge_ti = ti_e
            if mach_ratio > max_mach:
                max_mach = mach_ratio

            # Record telemetry
            t_list.append(t_h)
            shelf_list.append(shelf_cur)
            press_list.append(pressure_cur)
            ti_c_list.append(ti_c)
            ti_e_list.append(ti_e)
            tb_c_list.append(tb_c)
            ldry_mm_list.append(l_center * 1000.0)
            mdot_gh_list.append(mdot_c * 3.6e6)  # kg/s -> g/h per vial
            mach_list.append(mach_ratio)
            moist_pct_list.append(moisture * 100.0)

            # Advance Stefan sublimation front (exact mass increment capped at L_0)
            denom_front = ICE_DENSITY_KG_M3 * porosity * cfg.product_area_m2
            dl_c = (mdot_c * dt_s) / max(denom_front, 1e-12)
            if l_center + dl_c >= l0_m:
                rem_l = l0_m - l_center
                sublimed_center_kg += rem_l * denom_front
                l_center = l0_m
                primary_done = True
                primary_hours = t_h + (cfg.dt_min / 60.0) * (rem_l / max(dl_c, 1e-12))
            else:
                l_center += dl_c
                sublimed_center_kg += mdot_c * dt_s

            if l_edge < l0_m:
                dl_e = (mdot_e * dt_s) / max(denom_front, 1e-12)
                l_edge = min(l0_m, l_edge + dl_e)
        else:
            # Secondary drying: ramp shelf to desorption temperature & remove bound water
            ramp_step = 20.0 * (cfg.dt_min / 60.0)
            shelf_cur = min(cfg.shelf_temp_secondary_c, shelf_cur + ramp_step)
            pressure_cur = min(cfg.chamber_pressure_pa, 10.0)

            # Product temperature lags shelf slightly with first-order thermal inertia
            t_prod_prev = ti_c_list[-1] if ti_c_list else shelf_cur
            t_prod = t_prod_prev + 0.35 * (shelf_cur - t_prod_prev)
            t_prod_k = t_prod + KELVIN_OFFSET
            k_d = cfg.desorption_k0_per_s * float(
                np.exp(-cfg.desorption_ea_j_mol / (R_GAS_J_MOL_K * t_prod_k))
            )
            w_eq = equilibrium_bound_moisture(t_prod, pressure_cur)
            moisture = w_eq + (moisture - w_eq) * float(np.exp(-k_d * dt_s))

            t_list.append(t_h)
            shelf_list.append(shelf_cur)
            press_list.append(pressure_cur)
            ti_c_list.append(t_prod)
            ti_e_list.append(min(shelf_cur, t_prod + 0.8))
            tb_c_list.append(t_prod)
            ldry_mm_list.append(l0_m * 1000.0)
            mdot_gh_list.append(0.0)
            mach_list.append(0.01)
            moist_pct_list.append(moisture * 100.0)

            if moisture <= cfg.target_residual_moisture and (t_h - primary_hours) >= 2.0:
                break

    # Exact primary-drying ice water mass balance check
    remaining_ice_kg = max(0.0, l0_m - l_center) * ICE_DENSITY_KG_M3 * porosity * cfg.product_area_m2
    water_err_pct = (
        100.0
        * abs((sublimed_center_kg + remaining_ice_kg) - ice_mass_vial_kg)
        / max(ice_mass_vial_kg, 1e-12)
    )

    min_margin = cfg.collapse_temp_c - peak_edge_ti
    collapse_violated = bool(peak_edge_ti > (cfg.collapse_temp_c - 0.15))
    choked_violated = bool(max_mach >= 1.0)

    return LyophilizationResult(
        time_hours=np.array(t_list, dtype=np.float64),
        shelf_temp_c=np.array(shelf_list, dtype=np.float64),
        chamber_pressure_pa=np.array(press_list, dtype=np.float64),
        center_ice_temp_c=np.array(ti_c_list, dtype=np.float64),
        edge_ice_temp_c=np.array(ti_e_list, dtype=np.float64),
        center_bottom_temp_c=np.array(tb_c_list, dtype=np.float64),
        dried_layer_mm=np.array(ldry_mm_list, dtype=np.float64),
        sublimation_flux_g_h=np.array(mdot_gh_list, dtype=np.float64),
        vapor_mach_ratio=np.array(mach_list, dtype=np.float64),
        residual_moisture_pct=np.array(moist_pct_list, dtype=np.float64),
        primary_drying_hours=float(primary_hours),
        total_cycle_hours=float(t_list[-1]),
        peak_edge_ice_temp_c=float(peak_edge_ti),
        min_collapse_margin_c=float(min_margin),
        max_choked_flow_ratio=float(max_mach),
        final_moisture_pct=float(moisture * 100.0),
        collapse_violated=collapse_violated,
        choked_flow_violated=choked_violated,
        water_mass_balance_error_pct=float(water_err_pct),
        control_mode=control_mode,
    )
