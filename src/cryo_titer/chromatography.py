"""Continuous 3-Column Periodic Counter-Current (PCC) Chromatography PDE Solver.

Implements a 1D finite-volume Transport-Dispersive Model (TDM) with Koren TVD
flux-limited advection, central axial dispersion, and conservative implicit
linear-driving-force (LDF) adsorption kinetics for multi-component monoclonal
antibody purification:

    dc_i/dt + ((1 - eps_t)/eps_t) * dq_i/dt + v * dc_i/dz = D_ax * d^2 c_i / dz^2
    dq_i/dt = k_m,i * (q_i^*(c, I_salt) - q_i)

Supports two mechanistic multi-component adsorption isotherms:
    1. Competitive Multi-Component Langmuir (Protein-A affinity capture, pH switch)
    2. Steric Mass Action / SMA (Cation-Exchange polishing with ionic salt elution)

Operator-split Strang / conservative implicit relaxation preserves total cell mass
``eps_t * c_i + (1 - eps_t) * q_i`` identically during stiff solid-liquid exchange,
yielding unconditional stability and machine-precision solute mass conservation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import numpy as np

from cryo_titer.models import (
    ChromatographyConfig,
    ChromatographyResult,
    CryoTiterError,
    FloatArray,
    IsothermModel,
)

# Species order: 0 = mAb, 1 = HCP, 2 = HMW aggregates
N_SPECIES: int = 3
# UV280 extinction coefficients [AU * L / g]
UV280_COEFFS: FloatArray = np.array([1.42, 0.95, 1.55], dtype=np.float64)


@dataclass
class ColumnState:
    """Finite-volume liquid, solid, and salt profiles inside a single resin column."""

    c: FloatArray  # shape (3, n_cells) [g/L]
    q: FloatArray  # shape (3, n_cells) [g/L resin]
    salt: FloatArray  # shape (n_cells,) [mM]


def _koren_limiter(r: FloatArray) -> FloatArray:
    """Koren third-order TVD slope limiter phi(r) = max(0, min(2r, (1+2r)/3, 2))."""
    return np.maximum(0.0, np.minimum(2.0 * r, np.minimum((1.0 + 2.0 * r) / 3.0, 2.0)))


def _fv_advection_dispersion_rhs(
    u: FloatArray,
    u_in: float,
    velocity_m_s: float,
    d_ax_m2_s: float,
    dz_m: float,
) -> FloatArray:
    """Compute finite-volume advection-dispersion spatial derivative du/dt.

    Uses Koren TVD flux limiting for advection and second-order central differences
    with Danckwerts inlet and zero-gradient outlet boundary conditions.
    """
    n = u.shape[0]
    ext = np.empty(n + 2, dtype=np.float64)
    ext[0] = u_in
    ext[1:n + 1] = u
    ext[n + 1] = u[n - 1]

    flux = np.empty(n + 1, dtype=np.float64)
    # Danckwerts inlet total flux at z=0: F_{-1/2} = v * u_in
    flux[0] = velocity_m_s * u_in

    if n > 1:
        du_up = ext[1:n] - ext[0:n - 1]
        du_dn = ext[2:n + 1] - ext[1:n]
        denom = np.where(np.abs(du_dn) > 1e-14, du_dn, 1e-14)
        ratio = du_up / denom
        phi = _koren_limiter(ratio)
        u_face = ext[1:n] + 0.5 * phi * du_dn
        adv_flux = velocity_m_s * u_face
        diff_flux = -d_ax_m2_s * (ext[2:n + 1] - ext[1:n]) / dz_m
        flux[1:n] = adv_flux + diff_flux

    # Zero-gradient outlet face at z=L
    flux[n] = velocity_m_s * u[n - 1]
    return np.asarray((flux[:-1] - flux[1:]) / dz_m, dtype=np.float64)


def evaluate_isotherm_equilibrium(
    c: FloatArray,
    q: FloatArray,
    salt_mm: FloatArray,
    cfg: ChromatographyConfig,
    elution_mode: bool = False,
) -> FloatArray:
    """Compute equilibrium solid-phase concentration q^*(c, I_salt) [g/L resin]."""
    c_pos = np.maximum(0.0, c)
    qmax = np.array([cfg.qmax_mab_g_l, cfg.qmax_hcp_g_l, cfg.qmax_hmw_g_l], dtype=np.float64)
    keq = np.array([cfg.keq_mab_l_g, cfg.keq_hcp_l_g, cfg.keq_hmw_l_g], dtype=np.float64)

    if cfg.isotherm == IsothermModel.COMPETITIVE_LANGMUIR:
        salt_frac = np.clip(
            (salt_mm - cfg.load_salt_mm) / max(cfg.elute_salt_mm - cfg.load_salt_mm, 1.0),
            0.0,
            1.0,
        )
        affinity_scale = 1.0 - salt_frac * (1.0 - cfg.elute_affinity_drop)
        if elution_mode:
            affinity_scale = np.minimum(affinity_scale, 0.20 + 0.80 * (1.0 - salt_frac))
        keq_eff = keq[:, None] * affinity_scale[None, :]
        denom = 1.0 + np.sum(keq_eff * c_pos, axis=0, keepdims=True)
        return np.asarray((qmax[:, None] * keq_eff * c_pos) / denom, dtype=np.float64)

    # Steric Mass Action (SMA) isotherm for Ion-Exchange chromatography
    del elution_mode
    nu = np.array([4.2, 2.1, 5.0], dtype=np.float64)
    sigma = np.array([18.0, 6.0, 26.0], dtype=np.float64)
    mol_scale = np.array([0.08, 0.14, 0.06], dtype=np.float64)
    q_pos = np.maximum(0.0, q)
    used_charge = np.sum(((nu + sigma) * mol_scale)[:, None] * q_pos, axis=0)
    avail_charge = np.maximum(1.0, cfg.sma_ionic_capacity_mm - used_charge)
    salt_safe = np.maximum(10.0, salt_mm)

    keq_sma = np.array([0.095, 0.018, 0.140], dtype=np.float64)
    ratio = np.clip(avail_charge[None, :] / salt_safe[None, :], 0.05, 14.0)
    q_raw = keq_sma[:, None] * c_pos * (ratio ** nu[:, None])
    q_cap = qmax[:, None] * (q_raw / (qmax[:, None] + q_raw))
    return np.asarray(q_cap, dtype=np.float64)


def _conservative_ldf_relaxation(
    c_arr: FloatArray,
    q_arr: FloatArray,
    salt_arr: FloatArray,
    dt_s: float,
    cfg: ChromatographyConfig,
    elution_mode: bool,
) -> Tuple[FloatArray, FloatArray]:
    """Conservative implicit backward-Euler LDF mass-transfer update.

    Enforces exact local mass invariance in every finite-volume cell:
        ``eps_t * c_new + (1 - eps_t) * q_new == eps_t * c_old + (1 - eps_t) * q_old``
    using damped fixed-point / secant iteration on the linearized isotherm slope
    ``H_i = q_i^* / max(c_i, eps)`` so ``c >= 0`` and ``q >= 0`` hold strictly
    without any non-conservative clamping.
    """
    eps = cfg.total_porosity
    phi = (1.0 - eps) / eps
    km = np.array([cfg.km_mab_per_s, cfg.km_hcp_per_s, cfg.km_hmw_per_s], dtype=np.float64)
    alpha = (km * dt_s)[:, None]
    total_cell_m = c_arr + phi * q_arr  # Conserved quantity (total mass / eps_t)

    c_new = c_arr.copy()
    q_new = q_arr.copy()
    for _ in range(4):
        c_probe = np.maximum(c_new, 1e-9)
        q_star = evaluate_isotherm_equilibrium(
            c_probe, q_new, salt_arr, cfg, elution_mode=elution_mode
        )
        # Effective secant partition slope H = q^*(c) / c >= 0
        h_secant = np.where(c_probe > 1e-8, q_star / c_probe, 0.0)
        # Solve backward Euler:
        #   q_new - q_arr = alpha * (H * c_new - q_new)
        #   => q_new = (q_arr + alpha * H * c_new) / (1 + alpha)
        # Substitute into c_new + phi * q_new = total_cell_m:
        #   c_new * (1 + phi * alpha * H / (1 + alpha)) = total_cell_m - phi * q_arr / (1 + alpha)
        inv_one_plus_a = 1.0 / (1.0 + alpha)
        rhs = total_cell_m - phi * q_arr * inv_one_plus_a
        denom = 1.0 + phi * alpha * h_secant * inv_one_plus_a
        c_next = np.clip(rhs / denom, 0.0, total_cell_m)
        # Exact conservative recovery of q_new from total cell invariant
        q_next = (total_cell_m - c_next) / phi
        if float(np.max(np.abs(c_next - c_new))) < 1e-10:
            c_new, q_new = c_next, q_next
            break
        c_new, q_new = c_next, q_next

    return c_new, q_new


def _step_column_strang(
    state: ColumnState,
    c_in: FloatArray,
    salt_in: float,
    dt_s: float,
    cfg: ChromatographyConfig,
    elution_mode: bool = False,
) -> Tuple[ColumnState, FloatArray]:
    """Advance one column by dt_s via Strang-split conservative FV-SSPRK2 + implicit LDF.

    Returns ``(next_state, c_out_avg)`` satisfying exact discrete mass conservation:
        ``M(t + dt) - M(t) == flow_rate * dt * (c_in - c_out_avg)``.
    """
    v_int = cfg.superficial_velocity_m_s / cfg.total_porosity
    dz = cfg.column_length_m / cfg.n_cells

    # Half-step 1: conservative implicit mass transfer (0.5 * dt)
    c_half, q_half = _conservative_ldf_relaxation(
        state.c, state.q, state.salt, 0.5 * dt_s, cfg, elution_mode
    )

    # Full step: conservative SSPRK2 advection-dispersion on mobile phase & salt
    dc1 = np.empty_like(c_half)
    for sp in range(N_SPECIES):
        dc1[sp] = _fv_advection_dispersion_rhs(
            c_half[sp], float(c_in[sp]), v_int, cfg.axial_dispersion_m2_s, dz
        )
    ds1 = _fv_advection_dispersion_rhs(
        state.salt, salt_in, v_int, cfg.axial_dispersion_m2_s, dz
    )
    c1 = c_half + dt_s * dc1
    s1 = state.salt + dt_s * ds1

    dc2 = np.empty_like(c1)
    for sp in range(N_SPECIES):
        dc2[sp] = _fv_advection_dispersion_rhs(
            c1[sp], float(c_in[sp]), v_int, cfg.axial_dispersion_m2_s, dz
        )
    ds2 = _fv_advection_dispersion_rhs(s1, salt_in, v_int, cfg.axial_dispersion_m2_s, dz)
    c_adv = 0.5 * (c_half + c1 + dt_s * dc2)
    s_next = np.maximum(0.0, 0.5 * (state.salt + s1 + dt_s * ds2))

    # Exact time-averaged outlet flux matching SSPRK2 weights (0.5, 0.5)
    c_out_avg = 0.5 * (c_half[:, -1] + c1[:, -1])

    # Half-step 2: conservative implicit mass transfer (0.5 * dt)
    c_next, q_next = _conservative_ldf_relaxation(
        c_adv, q_half, s_next, 0.5 * dt_s, cfg, elution_mode
    )
    return ColumnState(c=c_next, q=q_next, salt=s_next), np.maximum(0.0, c_out_avg)


def compute_column_total_mass_g(state: ColumnState, cfg: ChromatographyConfig) -> FloatArray:
    """Compute exact solute mass [g] (mobile + stationary phases) in one column."""
    area_m2 = 0.25 * np.pi * (cfg.column_diameter_m ** 2)
    cell_vol_l = (area_m2 * (cfg.column_length_m / cfg.n_cells)) * 1000.0
    eps = cfg.total_porosity
    mobile_mass = eps * cell_vol_l * np.sum(state.c, axis=1)
    solid_mass = (1.0 - eps) * cell_vol_l * np.sum(state.q, axis=1)
    return np.asarray(mobile_mass + solid_mass, dtype=np.float64)


def compute_cfl_timestep(cfg: ChromatographyConfig) -> float:
    """Compute safe CFL + axial dispersion stability time step [s] for FV-SSPRK2."""
    v_int = cfg.superficial_velocity_m_s / cfg.total_porosity
    dz = cfg.column_length_m / cfg.n_cells
    dt_adv = dz / max(v_int, 1e-9)
    dt_diff = 0.5 * (dz ** 2) / max(cfg.axial_dispersion_m2_s, 1e-12)
    return float(min(0.40 * dt_adv, 0.40 * dt_diff, 4.0))


def simulate_single_column_breakthrough(
    cfg: ChromatographyConfig,
    duration_s: float = 1800.0,
) -> Tuple[FloatArray, FloatArray, float, float]:
    """Simulate a single-column frontal breakthrough test for DBC_10% & convergence audits."""
    dt = compute_cfl_timestep(cfg)
    n_steps = max(4, int(np.ceil(duration_s / dt)))
    dt = duration_s / n_steps

    col = ColumnState(
        c=np.zeros((N_SPECIES, cfg.n_cells), dtype=np.float64),
        q=np.zeros((N_SPECIES, cfg.n_cells), dtype=np.float64),
        salt=np.full(cfg.n_cells, cfg.load_salt_mm, dtype=np.float64),
    )
    feed = np.array([cfg.feed_mab_g_l, cfg.feed_hcp_g_l, cfg.feed_hmw_g_l], dtype=np.float64)
    area_m2 = 0.25 * np.pi * (cfg.column_diameter_m ** 2)
    flow_l_s = cfg.superficial_velocity_m_s * area_m2 * 1000.0
    col_vol_l = area_m2 * cfg.column_length_m * 1000.0

    times = np.zeros(n_steps + 1, dtype=np.float64)
    out_mab = np.zeros(n_steps + 1, dtype=np.float64)
    mass_in = np.zeros(N_SPECIES, dtype=np.float64)
    mass_out = np.zeros(N_SPECIES, dtype=np.float64)
    dbc_10pct = 0.0
    dbc_found = False

    for step in range(1, n_steps + 1):
        col, c_out = _step_column_strang(col, feed, cfg.load_salt_mm, dt, cfg, elution_mode=False)
        mass_in += feed * flow_l_s * dt
        mass_out += c_out * flow_l_s * dt
        times[step] = step * dt
        out_mab[step] = float(c_out[0])
        if not dbc_found and float(c_out[0]) >= 0.10 * cfg.feed_mab_g_l:
            dbc_10pct = float((mass_in[0] - mass_out[0]) / max(col_vol_l, 1e-9))
            dbc_found = True

    if not dbc_found:
        dbc_10pct = float((mass_in[0] - mass_out[0]) / max(col_vol_l, 1e-9))

    stored = compute_column_total_mass_g(col, cfg)
    err_pct = (
        100.0
        * abs(float(stored[0] + mass_out[0] - mass_in[0]))
        / max(float(mass_in[0]), 1e-9)
    )
    return times, out_mab, dbc_10pct, float(err_pct)


def run_pcc_chromatography(cfg: ChromatographyConfig) -> ChromatographyResult:
    """Simulate a rotating 3-column Periodic Counter-Current (PCC) chromatography skid."""
    if cfg.n_columns < 3:
        raise CryoTiterError("PCC chromatography requires at least 3 columns.")
    if cfg.n_cells < 8:
        raise CryoTiterError("Chromatography PDE grid requires at least 8 spatial cells.")

    dt = compute_cfl_timestep(cfg)
    switch_duration_s = max(cfg.load_time_s, cfg.wash_time_s + cfg.elute_time_s + 120.0)
    steps_per_switch = max(10, int(np.ceil(switch_duration_s / dt)))
    dt = switch_duration_s / steps_per_switch

    n_switches = cfg.n_cycles * cfg.n_columns
    total_steps = n_switches * steps_per_switch

    area_m2 = 0.25 * np.pi * (cfg.column_diameter_m ** 2)
    flow_l_s = cfg.superficial_velocity_m_s * area_m2 * 1000.0

    feed = np.array([cfg.feed_mab_g_l, cfg.feed_hcp_g_l, cfg.feed_hmw_g_l], dtype=np.float64)
    blank = np.zeros(N_SPECIES, dtype=np.float64)

    columns = [
        ColumnState(
            c=np.zeros((N_SPECIES, cfg.n_cells), dtype=np.float64),
            q=np.zeros((N_SPECIES, cfg.n_cells), dtype=np.float64),
            salt=np.full(cfg.n_cells, cfg.load_salt_mm, dtype=np.float64),
        )
        for _ in range(cfg.n_columns)
    ]

    init_mass_g = np.zeros(N_SPECIES, dtype=np.float64)
    for col in columns:
        init_mass_g += compute_column_total_mass_g(col, cfg)

    stride = max(1, total_steps // 450)
    t_list: List[float] = []
    uv_list: List[float] = []
    mab_list: List[float] = []
    hcp_list: List[float] = []
    hmw_list: List[float] = []
    salt_list: List[float] = []
    bt_list: List[float] = []
    switch_events: List[Dict[str, Any]] = []

    mass_in_g = np.zeros(N_SPECIES, dtype=np.float64)
    mass_out_waste_g = np.zeros(N_SPECIES, dtype=np.float64)
    pool_mass_g = np.zeros(N_SPECIES, dtype=np.float64)
    pool_vol_l = 0.0
    peak_resin_loading_g_l = 0.0

    global_step = 0
    for sw in range(n_switches):
        primary_idx = sw % cfg.n_columns
        guard_idx = (sw + 1) % cfg.n_columns
        recovery_idx = (sw + 2) % cfg.n_columns

        switch_events.append(
            {
                "switch": sw + 1,
                "time_s": round(sw * switch_duration_s, 1),
                "primary_col": primary_idx + 1,
                "guard_col": guard_idx + 1,
                "recovery_col": recovery_idx + 1,
            }
        )

        for local_step in range(steps_per_switch):
            t_local = local_step * dt
            t_global = global_step * dt

            columns[primary_idx], c_prim_out = _step_column_strang(
                columns[primary_idx], feed, cfg.load_salt_mm, dt, cfg, elution_mode=False
            )
            mass_in_g += feed * flow_l_s * dt

            columns[guard_idx], c_guard_out = _step_column_strang(
                columns[guard_idx], c_prim_out, cfg.load_salt_mm, dt, cfg, elution_mode=False
            )
            mass_out_waste_g += c_guard_out * flow_l_s * dt

            if t_local < cfg.wash_time_s:
                rec_salt = cfg.load_salt_mm
                in_elute = False
            elif t_local < cfg.wash_time_s + cfg.elute_time_s:
                rec_salt = cfg.elute_salt_mm
                in_elute = True
            else:
                rec_salt = cfg.load_salt_mm
                in_elute = False

            columns[recovery_idx], c_rec_out = _step_column_strang(
                columns[recovery_idx], blank, rec_salt, dt, cfg, elution_mode=in_elute
            )

            uv_val = float(np.dot(UV280_COEFFS, c_rec_out))
            collect_peak = in_elute and (uv_val >= 0.30) and (float(c_rec_out[0]) >= 0.20)
            if collect_peak:
                pool_mass_g += c_rec_out * flow_l_s * dt
                pool_vol_l += flow_l_s * dt
            else:
                mass_out_waste_g += c_rec_out * flow_l_s * dt

            prim_q_mean = float(np.mean(columns[primary_idx].q[0]))
            if prim_q_mean > peak_resin_loading_g_l:
                peak_resin_loading_g_l = prim_q_mean

            if global_step % stride == 0:
                t_list.append(t_global)
                uv_list.append(uv_val)
                mab_list.append(float(c_rec_out[0]))
                hcp_list.append(float(c_rec_out[1]))
                hmw_list.append(float(c_rec_out[2]))
                salt_list.append(float(columns[recovery_idx].salt[-1]))
                bt_list.append(float(c_prim_out[0]))

            global_step += 1

    final_stored_g = np.zeros(N_SPECIES, dtype=np.float64)
    for col in columns:
        final_stored_g += compute_column_total_mass_g(col, cfg)

    lhs_total = final_stored_g + pool_mass_g + mass_out_waste_g
    rhs_total = init_mass_g + mass_in_g
    mb_err_pct = float(
        100.0 * abs(float(lhs_total[0] - rhs_total[0])) / max(float(rhs_total[0]), 1e-9)
    )

    _, _, dbc_10pct, _ = simulate_single_column_breakthrough(cfg, duration_s=cfg.load_time_s * 2.5)

    pool_mab_g_l = float(pool_mass_g[0] / max(pool_vol_l, 1e-9))
    pool_hcp_mg_l = float((pool_mass_g[1] / max(pool_vol_l, 1e-9)) * 1000.0)
    total_prot_pool = max(float(pool_mass_g[0] + pool_mass_g[2]), 1e-9)
    pool_hmw_pct = float(100.0 * pool_mass_g[2] / total_prot_pool)

    discharged_mab = max(float(pool_mass_g[0] + mass_out_waste_g[0]), 1e-9)
    mab_yield_pct = float(100.0 * pool_mass_g[0] / discharged_mab)

    feed_hcp_per_mab = cfg.feed_hcp_g_l / max(cfg.feed_mab_g_l, 1e-9)
    pool_hcp_per_mab = float(pool_mass_g[1]) / max(float(pool_mass_g[0]), 1e-9)
    hcp_lrv = float(np.log10(max(feed_hcp_per_mab, 1e-12) / max(pool_hcp_per_mab, 1e-12)))

    feed_hmw_pct = 100.0 * cfg.feed_hmw_g_l / max(cfg.feed_mab_g_l + cfg.feed_hmw_g_l, 1e-9)
    hmw_clearance_pct = float(
        np.clip(100.0 * (feed_hmw_pct - pool_hmw_pct) / max(feed_hmw_pct, 1e-9), 0.0, 100.0)
    )

    resin_util_pct = float(
        np.clip(100.0 * peak_resin_loading_g_l / max(cfg.qmax_mab_g_l, 1e-9), 0.0, 100.0)
    )

    return ChromatographyResult(
        time_s=np.array(t_list, dtype=np.float64),
        uv280_au=np.array(uv_list, dtype=np.float64),
        outlet_mab_g_l=np.array(mab_list, dtype=np.float64),
        outlet_hcp_g_l=np.array(hcp_list, dtype=np.float64),
        outlet_hmw_g_l=np.array(hmw_list, dtype=np.float64),
        outlet_salt_mm=np.array(salt_list, dtype=np.float64),
        breakthrough_col1_g_l=np.array(bt_list, dtype=np.float64),
        pool_volume_l=float(pool_vol_l),
        pool_mab_g_l=pool_mab_g_l,
        pool_hcp_mg_l=pool_hcp_mg_l,
        pool_hmw_pct=pool_hmw_pct,
        mab_yield_pct=mab_yield_pct,
        hcp_lrv=hcp_lrv,
        hmw_clearance_pct=hmw_clearance_pct,
        dbc_10pct_g_l_resin=dbc_10pct,
        resin_utilization_pct=resin_util_pct,
        mass_balance_error_pct=mb_err_pct,
        switch_events=switch_events,
    )
