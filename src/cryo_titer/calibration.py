"""Parameter Calibration, Saltelli/Sobol Global Sensitivity, and Monte Carlo UQ.

Provides rigorous scientific verification and uncertainty quantification layers:
    1. Nonlinear Least-Squares Parameter Identification:
       - Recovers lyophilization heat-transfer coefficients (K_c0, K_p, K_d)
         and cake resistance (R_p0, A_1) from synthetic noisy gravimetric/thermal
         sublimation tests via scipy.optimize.least_squares with Jacobian standard
         errors and R^2 / RMSE diagnostics.
       - Recovers competitive Langmuir chromatography isotherm (q_max, K_eq)
         from synthetic batch-uptake measurements.
    2. Saltelli/Jansen Sobol Global Sensitivity Analysis:
       Computes first-order (S_i) and total-effect (S_Ti) variance sensitivity
       indices over lyophilization design-space uncertainties (shelf temperature,
       chamber pressure, vial heat transfer K_v, cake resistance R_p, fill height).
    3. Monte Carlo Vial-Batch Uncertainty Quantification:
       Propagates stochastic vial-to-vial K_v and R_p variability across a virtual
       batch to quantify 95th/99th percentile ice temperature, collapse probability,
       and QbD Design Space pass rate.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List
import numpy as np
from scipy.optimize import least_squares

from cryo_titer.lyophilization import (
    cake_resistance_rp,
    run_lyophilization,
    vial_heat_transfer_kv,
)
from cryo_titer.models import FloatArray, LyophilizationConfig


def calibrate_lyo_heat_and_mass_transfer(
    true_cfg: LyophilizationConfig,
    noise_level: float = 0.015,
    seed: int = 42,
) -> Dict[str, Any]:
    """Identify vial K_v(P_c) and cake resistance R_p(L_dry) via nonlinear least squares."""
    rng = np.random.default_rng(seed)

    # 1. Synthetic gravimetric K_v(P_c) pressure sweep measurements
    pressures = np.linspace(5.0, 35.0, 14, dtype=np.float64)
    kv_true = np.array([vial_heat_transfer_kv(float(p), true_cfg) for p in pressures], dtype=np.float64)
    kv_obs = kv_true * (1.0 + rng.normal(0.0, noise_level, size=pressures.shape))

    def kv_res(theta: FloatArray) -> FloatArray:
        kc0, kp, kd = float(theta[0]), float(theta[1]), float(theta[2])
        pred = kc0 + (kp * pressures) / (1.0 + kd * pressures)
        return np.asarray(pred - kv_obs, dtype=np.float64)

    kv_fit = least_squares(
        kv_res,
        x0=np.array([3.5, 1.0, 0.03], dtype=np.float64),
        bounds=([0.5, 0.1, 0.002], [25.0, 10.0, 0.5]),
    )
    kv_pred = kv_obs + kv_fit.fun
    kv_rmse = float(np.sqrt(np.mean((kv_pred - kv_obs) ** 2)))
    kv_ss_tot = max(float(np.sum((kv_obs - np.mean(kv_obs)) ** 2)), 1e-12)
    kv_r2 = float(1.0 - np.sum((kv_obs - kv_pred) ** 2) / kv_ss_tot)
    # Parameter standard errors from Gauss-Newton Jacobian covariance
    dof_kv = max(1, pressures.size - 3)
    s2_kv = float(np.sum(kv_fit.fun ** 2)) / dof_kv
    cov_kv = np.linalg.pinv(kv_fit.jac.T @ kv_fit.jac) * s2_kv
    se_kv = np.sqrt(np.maximum(0.0, np.diag(cov_kv)))

    # 2. Synthetic cake resistance R_p(L_dry) measurements across dried layer heights
    l_grid = np.linspace(0.0005, 0.013, 14, dtype=np.float64)
    rp_true = np.array([cake_resistance_rp(float(x), true_cfg) for x in l_grid], dtype=np.float64)
    rp_obs = rp_true * (1.0 + rng.normal(0.0, noise_level, size=l_grid.shape))

    # Normalize scale for well-conditioned Jacobian
    scale_rp = 1e5
    scale_a1 = 1e7

    def rp_res(theta: FloatArray) -> FloatArray:
        rp0 = float(theta[0]) * scale_rp
        a1 = float(theta[1]) * scale_a1
        a2 = float(theta[2])
        pred = rp0 + (a1 * l_grid) / (1.0 + a2 * l_grid)
        return np.asarray((pred - rp_obs) / scale_rp, dtype=np.float64)

    rp_fit = least_squares(
        rp_res,
        x0=np.array([0.7, 2.5, 60.0], dtype=np.float64),
        bounds=([0.05, 0.2, 5.0], [10.0, 20.0, 400.0]),
    )
    rp_pred = rp_obs + rp_fit.fun * scale_rp
    rp_rmse = float(np.sqrt(np.mean((rp_pred - rp_obs) ** 2)))
    rp_ss_tot = max(float(np.sum((rp_obs - np.mean(rp_obs)) ** 2)), 1e-12)
    rp_r2 = float(1.0 - np.sum((rp_obs - rp_pred) ** 2) / rp_ss_tot)

    return {
        "kv_fit": {
            "true": {
                "kv_c0": true_cfg.kv_c0_w_m2_k,
                "kv_kp": true_cfg.kv_kp_w_m2_k_pa,
                "kv_kd": true_cfg.kv_kd_inv_pa,
            },
            "estimated": {
                "kv_c0": round(float(kv_fit.x[0]), 4),
                "kv_kp": round(float(kv_fit.x[1]), 4),
                "kv_kd": round(float(kv_fit.x[2]), 5),
            },
            "std_error": {
                "kv_c0": round(float(se_kv[0]), 4),
                "kv_kp": round(float(se_kv[1]), 4),
                "kv_kd": round(float(se_kv[2]), 5),
            },
            "rmse_w_m2_k": round(kv_rmse, 4),
            "r2": round(kv_r2, 5),
        },
        "rp_fit": {
            "true": {
                "rp0_m_s": true_cfg.rp0_m_s,
                "rp_a1_inv_s": true_cfg.rp_a1_inv_s,
                "rp_a2_inv_m": true_cfg.rp_a2_inv_m,
            },
            "estimated": {
                "rp0_m_s": round(float(rp_fit.x[0] * scale_rp), 1),
                "rp_a1_inv_s": round(float(rp_fit.x[1] * scale_a1), 1),
                "rp_a2_inv_m": round(float(rp_fit.x[2]), 2),
            },
            "rmse_m_s": round(rp_rmse, 1),
            "r2": round(rp_r2, 5),
        },
    }


def calibrate_langmuir_isotherm(
    true_qmax: float = 65.0,
    true_keq: float = 4.2,
    noise_std: float = 0.45,
    seed: int = 42,
) -> Dict[str, Any]:
    """Identify Langmuir Protein-A binding parameters (q_max, K_eq) via least squares."""
    rng = np.random.default_rng(seed)
    c_grid = np.array([0.05, 0.12, 0.25, 0.5, 1.0, 1.8, 3.0, 5.0, 8.0, 12.0], dtype=np.float64)
    q_true = (true_qmax * true_keq * c_grid) / (1.0 + true_keq * c_grid)
    q_obs = np.maximum(0.0, q_true + rng.normal(0.0, noise_std, size=c_grid.shape))

    def residual(theta: FloatArray) -> FloatArray:
        qm, ke = float(theta[0]), float(theta[1])
        return np.asarray((qm * ke * c_grid) / (1.0 + ke * c_grid) - q_obs, dtype=np.float64)

    fit = least_squares(residual, x0=np.array([45.0, 2.0]), bounds=([5.0, 0.05], [200.0, 50.0]))
    q_pred = q_obs + fit.fun
    rmse = float(np.sqrt(np.mean((q_pred - q_obs) ** 2)))
    r2 = float(
        1.0 - np.sum((q_obs - q_pred) ** 2) / max(float(np.sum((q_obs - np.mean(q_obs)) ** 2)), 1e-12)
    )
    return {
        "true_qmax": true_qmax,
        "true_keq": true_keq,
        "est_qmax": round(float(fit.x[0]), 3),
        "est_keq": round(float(fit.x[1]), 4),
        "rmse_g_l": round(rmse, 4),
        "r2": round(r2, 5),
    }


def run_sobol_lyo_sensitivity(
    base_cfg: LyophilizationConfig,
    n_base: int = 24,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute Saltelli/Jansen Sobol S_i and S_Ti indices for lyophilization outcomes.

    Uncertain input factors (uniform ranges around nominal):
        0: shelf_temp_primary_c  [-16.0, -8.0] degC
        1: chamber_pressure_pa   [8.0, 18.0] Pa
        2: kv_multiplier         [0.85, 1.15] (-)
        3: rp_multiplier         [0.80, 1.25] (-)
        4: fill_volume_ml        [3.5, 4.5] mL
    """
    factor_names: List[str] = [
        "shelf_temp_c",
        "chamber_pressure_pa",
        "vial_kv_factor",
        "cake_rp_factor",
        "fill_volume_ml",
    ]
    lo = np.array([-16.0, 8.0, 0.85, 0.80, 3.5], dtype=np.float64)
    hi = np.array([-8.0, 18.0, 1.15, 1.25, 4.5], dtype=np.float64)
    k = len(factor_names)

    rng = np.random.default_rng(seed)
    # Stratified random matrices A and B in [0, 1]^k
    a_u = rng.random((n_base, k))
    b_u = rng.random((n_base, k))

    def eval_point(u_row: FloatArray) -> tuple[float, float]:
        x = lo + u_row * (hi - lo)
        cfg_i = replace(
            base_cfg,
            shelf_temp_primary_c=float(x[0]),
            chamber_pressure_pa=float(x[1]),
            kv_c0_w_m2_k=base_cfg.kv_c0_w_m2_k * float(x[2]),
            kv_kp_w_m2_k_pa=base_cfg.kv_kp_w_m2_k_pa * float(x[2]),
            rp0_m_s=base_cfg.rp0_m_s * float(x[3]),
            rp_a1_inv_s=base_cfg.rp_a1_inv_s * float(x[3]),
            fill_volume_ml=float(x[4]),
            dt_min=15.0,  # Coarse fast step for Sobol ensemble
        )
        res = run_lyophilization(cfg_i)
        return res.primary_drying_hours, res.min_collapse_margin_c

    ya_time = np.empty(n_base, dtype=np.float64)
    yb_time = np.empty(n_base, dtype=np.float64)
    ya_marg = np.empty(n_base, dtype=np.float64)
    yb_marg = np.empty(n_base, dtype=np.float64)

    for i in range(n_base):
        ya_time[i], ya_marg[i] = eval_point(a_u[i])
        yb_time[i], yb_marg[i] = eval_point(b_u[i])

    var_time = max(float(np.var(np.concatenate([ya_time, yb_time]))), 1e-12)
    var_marg = max(float(np.var(np.concatenate([ya_marg, yb_marg]))), 1e-12)

    s1_time: Dict[str, float] = {}
    st_time: Dict[str, float] = {}
    s1_marg: Dict[str, float] = {}
    st_marg: Dict[str, float] = {}

    for j, name in enumerate(factor_names):
        ab_j = a_u.copy()
        ab_j[:, j] = b_u[:, j]
        yab_t = np.empty(n_base, dtype=np.float64)
        yab_m = np.empty(n_base, dtype=np.float64)
        for i in range(n_base):
            yab_t[i], yab_m[i] = eval_point(ab_j[i])

        # Jansen (1999) / Saltelli (2010) estimators
        s1_t = 1.0 - float(np.mean((yb_time - yab_t) ** 2)) / (2.0 * var_time)
        st_t = float(np.mean((ya_time - yab_t) ** 2)) / (2.0 * var_time)
        s1_m = 1.0 - float(np.mean((yb_marg - yab_m) ** 2)) / (2.0 * var_marg)
        st_m = float(np.mean((ya_marg - yab_m) ** 2)) / (2.0 * var_marg)

        s1_time[name] = round(float(np.clip(s1_t, 0.0, 1.0)), 4)
        st_time[name] = round(float(np.clip(st_t, s1_time[name], 1.0)), 4)
        s1_marg[name] = round(float(np.clip(s1_m, 0.0, 1.0)), 4)
        st_marg[name] = round(float(np.clip(st_m, s1_marg[name], 1.0)), 4)

    return {
        "n_base_samples": n_base,
        "total_evaluations": n_base * (k + 2),
        "primary_drying_time_S1": s1_time,
        "primary_drying_time_ST": st_time,
        "collapse_margin_S1": s1_marg,
        "collapse_margin_ST": st_marg,
    }


def run_monte_carlo_vial_uq(
    base_cfg: LyophilizationConfig,
    n_samples: int = 80,
    seed: int = 42,
) -> Dict[str, Any]:
    """Propagate vial-to-vial K_v and R_p variability to estimate collapse risk UQ."""
    rng = np.random.default_rng(seed)
    kv_scales = np.clip(rng.normal(1.0, 0.06, size=n_samples), 0.78, 1.25)
    rp_scales = np.clip(rng.normal(1.0, 0.08, size=n_samples), 0.75, 1.32)
    fill_scales = np.clip(rng.normal(1.0, 0.02, size=n_samples), 0.92, 1.08)

    dry_times = np.empty(n_samples, dtype=np.float64)
    peak_temps = np.empty(n_samples, dtype=np.float64)
    margins = np.empty(n_samples, dtype=np.float64)

    for i in range(n_samples):
        cfg_i = replace(
            base_cfg,
            kv_c0_w_m2_k=base_cfg.kv_c0_w_m2_k * float(kv_scales[i]),
            kv_kp_w_m2_k_pa=base_cfg.kv_kp_w_m2_k_pa * float(kv_scales[i]),
            rp0_m_s=base_cfg.rp0_m_s * float(rp_scales[i]),
            rp_a1_inv_s=base_cfg.rp_a1_inv_s * float(rp_scales[i]),
            fill_volume_ml=base_cfg.fill_volume_ml * float(fill_scales[i]),
            dt_min=15.0,
        )
        res = run_lyophilization(cfg_i)
        dry_times[i] = res.primary_drying_hours
        peak_temps[i] = res.peak_edge_ice_temp_c
        margins[i] = res.min_collapse_margin_c

    pass_rate_pct = float(100.0 * np.mean(margins >= 0.0))
    return {
        "n_samples": n_samples,
        "drying_time_mean_h": round(float(np.mean(dry_times)), 2),
        "drying_time_p95_h": round(float(np.percentile(dry_times, 95)), 2),
        "peak_edge_temp_mean_c": round(float(np.mean(peak_temps)), 2),
        "peak_edge_temp_p99_c": round(float(np.percentile(peak_temps, 99)), 2),
        "min_margin_p05_c": round(float(np.percentile(margins, 5)), 2),
        "collapse_probability_pct": round(float(100.0 - pass_rate_pct), 2),
        "design_space_pass_rate_pct": round(pass_rate_pct, 2),
    }
