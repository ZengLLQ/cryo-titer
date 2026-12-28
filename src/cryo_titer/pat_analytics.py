"""Process Analytical Technology (PAT): Inline Raman Spectroscopy, NIPALS PCA/PLS & SPC.

Implements real-time spectroscopic soft-sensing and multivariate statistical process
control (MSPC) for continuous biologics manufacturing and lyophilization:
    1. Synthetic Inline Raman Spectroscopy Forward Model:
       Generates multi-channel Raman shift spectra (400..1800 cm^-1) combining
       Lorentzian/Gaussian vibrational bands for IgG1 amide-I/III (mAb titer),
       glucose, lactate, and residual bound water with multiplicative scatter
       and linear fluorescence baseline drift.
    2. Spectral Preprocessing:
       Standard Normal Variate (SNV) scatter normalization and Savitzky-Golay
       first-derivative smoothing (scipy.signal.savgol_filter).
    3. From-Scratch NIPALS PCA & PLS2 Multivariate Engines:
       - Hotelling's T^2 statistic with exact F-distribution upper control limit
       - Squared Prediction Error (Q-residual / SPE) with Jackson-Mudholkar
         approximate chi-squared control limit
       - Per-wavenumber contribution scores for root-cause fault isolation
       - Online soft-sensor prediction of mAb titer, lactate, and cake moisture
       - EWMA drift monitor for gradual sensor/fouling deviations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import f as f_dist
from scipy.stats import norm

from cryo_titer.models import CryoTiterError, FloatArray


# ---------------------------------------------------------------------------
# Inline Raman Spectral Forward Model & Preprocessing
# ---------------------------------------------------------------------------

def raman_wavenumber_grid(n_channels: int = 80) -> FloatArray:
    """Return Raman shift grid [cm^-1] spanning 450..1750 cm^-1."""
    return np.linspace(450.0, 1750.0, n_channels, dtype=np.float64)


def _lorentzian_band(x: FloatArray, center: float, gamma: float, amp: float) -> FloatArray:
    return np.asarray(amp * (gamma ** 2) / (((x - center) ** 2) + (gamma ** 2)), dtype=np.float64)


def _gaussian_band(x: FloatArray, center: float, sigma: float, amp: float) -> FloatArray:
    return np.asarray(amp * np.exp(-0.5 * ((x - center) / sigma) ** 2), dtype=np.float64)


def generate_raman_spectra(
    mab_g_l: FloatArray,
    lactate_mm: FloatArray,
    moisture_pct: FloatArray,
    n_channels: int = 80,
    noise_std: float = 0.008,
    seed: int = 42,
    inject_outlier_idx: int = -1,
) -> Tuple[FloatArray, FloatArray]:
    """Synthesize realistic inline Raman spectra with scatter & fluorescence drift.

    Spectral band assignments:
        - mAb IgG1 Amide I (1668 cm^-1) + Amide III (1242 cm^-1) + Phe (1004 cm^-1)
        - Lactate C-COO- stretch (856 cm^-1) + C-O (1048 cm^-1)
        - Residual H2O bending / excipient lattice (1625 cm^-1, 610 cm^-1)
    """
    rng = np.random.default_rng(seed)
    wn = raman_wavenumber_grid(n_channels)
    n_samples = mab_g_l.shape[0]

    # Pure component basis spectra
    basis_mab = (
        _lorentzian_band(wn, 1668.0, 26.0, 0.35)
        + _lorentzian_band(wn, 1242.0, 28.0, 0.22)
        + _gaussian_band(wn, 1004.0, 14.0, 0.28)
    )
    basis_lac = (
        _lorentzian_band(wn, 856.0, 22.0, 0.045)
        + _gaussian_band(wn, 1048.0, 18.0, 0.032)
    )
    basis_h2o = (
        _gaussian_band(wn, 1620.0, 40.0, 0.24)
        + _lorentzian_band(wn, 610.0, 32.0, 0.16)
    )
    basis_excipient = _gaussian_band(wn, 1455.0, 22.0, 0.95)

    spectra = np.empty((n_samples, n_channels), dtype=np.float64)
    wn_norm = (wn - wn[0]) / max(wn[-1] - wn[0], 1.0)

    for i in range(n_samples):
        scatter = float(rng.normal(1.0, 0.025))
        slope = float(rng.normal(0.06, 0.015))
        offset = float(rng.normal(0.12, 0.02))
        clean = (
            float(mab_g_l[i]) * basis_mab
            + float(lactate_mm[i]) * basis_lac
            + float(moisture_pct[i]) * basis_h2o
            + basis_excipient
        )
        baseline = offset + slope * wn_norm
        noise = rng.normal(0.0, noise_std, size=n_channels)
        spectra[i] = scatter * clean + baseline + noise

    # Optional anomalous contaminant / protein-unfolding spectral fault injection
    if 0 <= inject_outlier_idx < n_samples:
        spectra[inject_outlier_idx] += _gaussian_band(wn, 1380.0, 24.0, 1.85)
        spectra[inject_outlier_idx] += _lorentzian_band(wn, 745.0, 18.0, 1.25)

    return wn, spectra


def preprocess_spectra_snv_savgol(spectra: FloatArray, window_length: int = 7) -> FloatArray:
    """Apply Savitzky-Golay 1st derivative + internal-reference band normalization.

    Differentiation cancels additive fluorescence offset and linear baseline slope
    while internal-standard scaling against the fixed formulation excipient peak
    (around 1455 cm^-1) corrects multiplicative laser-scatter variance without
    destroying Beer-Lambert analyte concentration linearity.
    """
    if spectra.ndim != 2:
        raise CryoTiterError("Spectra matrix must be 2D (n_samples, n_channels).")
    win = min(
        window_length,
        spectra.shape[1] if spectra.shape[1] % 2 == 1 else spectra.shape[1] - 1,
    )
    win = max(5, win)
    deriv = np.asarray(
        savgol_filter(spectra, window_length=win, polyorder=2, deriv=1, axis=1),
        dtype=np.float64,
    )
    # Normalize each spectrum by the RMS energy of the excipient internal-standard band
    n_ch = spectra.shape[1]
    i0 = max(0, int(0.73 * n_ch))
    i1 = min(n_ch, max(i0 + 3, int(0.81 * n_ch)))
    ref_scale = np.sqrt(np.mean(deriv[:, i0:i1] ** 2, axis=1, keepdims=True))
    return np.asarray(deriv / np.maximum(ref_scale, 1e-6), dtype=np.float64)


# ---------------------------------------------------------------------------
# From-Scratch NIPALS PCA & Multivariate SPC (Hotelling T^2 & Q-Residual)
# ---------------------------------------------------------------------------

@dataclass
class PCASPCResult:
    """Fitted NIPALS PCA model and online Hotelling T^2 / Q-residual diagnostics."""

    n_components: int
    explained_variance_ratio: FloatArray
    t2_scores: FloatArray
    q_residuals: FloatArray
    t2_ucl: float
    q_ucl: float
    t2_alarms: List[int]
    q_alarms: List[int]
    top_fault_channels: List[int]


class NIPALSPCAModel:
    """NIPALS Principal Component Analysis with exact T^2 and Jackson-Mudholkar Q limits."""

    def __init__(self, n_components: int = 4, alpha: float = 0.01) -> None:
        self.n_components = n_components
        self.alpha = alpha
        self.x_mean: FloatArray = np.array([], dtype=np.float64)
        self.x_std: FloatArray = np.array([], dtype=np.float64)
        self.loadings: FloatArray = np.array([], dtype=np.float64)  # (p, k)
        self.eigenvalues: FloatArray = np.array([], dtype=np.float64)  # (k,)
        self.explained_ratio: FloatArray = np.array([], dtype=np.float64)
        self.t2_ucl: float = 0.0
        self.q_ucl: float = 0.0

    def fit(self, x_train: FloatArray) -> NIPALSPCAModel:
        """Fit NIPALS PCA on Normal Operating Condition (NOC) reference matrix."""
        n, p = x_train.shape
        k = min(self.n_components, n - 1, p)
        if k < 1:
            raise CryoTiterError("PCA requires at least 2 samples and 1 feature.")
        self.n_components = k
        self.x_mean = np.mean(x_train, axis=0)
        self.x_std = np.maximum(np.std(x_train, axis=0, ddof=1), 1e-8)
        x_scaled = (x_train - self.x_mean) / self.x_std
        total_var = float(np.sum(x_scaled ** 2) / max(n - 1, 1))

        residual = x_scaled.copy()
        loadings = np.zeros((p, k), dtype=np.float64)
        scores = np.zeros((n, k), dtype=np.float64)
        eigvals = np.zeros(k, dtype=np.float64)

        for comp in range(k):
            # Initialize score vector from column with maximum variance
            col_idx = int(np.argmax(np.sum(residual ** 2, axis=0)))
            t_vec = residual[:, col_idx].copy()
            if float(np.linalg.norm(t_vec)) < 1e-12:
                t_vec = np.ones(n, dtype=np.float64)
            for _ in range(150):
                t_norm2 = float(np.dot(t_vec, t_vec))
                p_vec = (residual.T @ t_vec) / max(t_norm2, 1e-12)
                p_norm = float(np.linalg.norm(p_vec))
                if p_norm < 1e-12:
                    break
                p_vec /= p_norm
                t_new = residual @ p_vec
                if float(np.linalg.norm(t_new - t_vec)) < 1e-9 * max(float(np.linalg.norm(t_new)), 1.0):
                    t_vec = t_new
                    break
                t_vec = t_new
            loadings[:, comp] = p_vec
            scores[:, comp] = t_vec
            eigvals[comp] = float(np.dot(t_vec, t_vec) / max(n - 1, 1))
            residual = residual - np.outer(t_vec, p_vec)

        self.loadings = loadings
        self.eigenvalues = np.maximum(eigvals, 1e-10)
        self.explained_ratio = eigvals / max(total_var, 1e-12)

        # Hotelling's T^2 upper control limit (exact F-distribution)
        f_crit = float(f_dist.ppf(1.0 - self.alpha, k, max(1, n - k)))
        self.t2_ucl = float((k * (n - 1) * (n + 1)) / max(n * (n - k), 1) * f_crit)

        # Jackson-Mudholkar approximate chi-squared Q-residual control limit
        cov_res = (residual.T @ residual) / max(n - 1, 1)
        res_eigs = np.maximum(0.0, np.linalg.eigvalsh(cov_res))
        theta1 = float(np.sum(res_eigs))
        theta2 = float(np.sum(res_eigs ** 2))
        theta3 = float(np.sum(res_eigs ** 3))
        if theta1 > 1e-12 and theta2 > 1e-18:
            h0 = float(np.clip(1.0 - (2.0 * theta1 * theta3) / (3.0 * (theta2 ** 2)), 0.05, 1.0))
            c_alpha = float(norm.ppf(1.0 - self.alpha))
            term = (
                c_alpha * float(np.sqrt(2.0 * theta2 * (h0 ** 2))) / theta1
                + 1.0
                + (theta2 * h0 * (h0 - 1.0)) / (theta1 ** 2)
            )
            self.q_ucl = float(theta1 * (max(0.1, term) ** (1.0 / h0)))
        else:
            q_train = np.sum(residual ** 2, axis=1)
            self.q_ucl = float(np.mean(q_train) + 3.5 * np.std(q_train) + 1e-6)
        return self

    def monitor(self, x_new: FloatArray) -> PCASPCResult:
        """Score incoming observations for Hotelling T^2, Q-residual, and fault channels."""
        x_scaled = (x_new - self.x_mean) / self.x_std
        scores = x_scaled @ self.loadings
        x_hat = scores @ self.loadings.T
        residuals = x_scaled - x_hat

        t2 = np.sum((scores ** 2) / self.eigenvalues[None, :], axis=1)
        q_res = np.sum(residuals ** 2, axis=1)

        t2_alarms = [int(i) for i, v in enumerate(t2) if v > self.t2_ucl]
        q_alarms = [int(i) for i, v in enumerate(q_res) if v > self.q_ucl]

        # Root-cause spectral channel contributions from worst residual sample
        worst_idx = int(np.argmax(q_res))
        channel_contrib = residuals[worst_idx] ** 2
        top_channels = [int(c) for c in np.argsort(channel_contrib)[::-1][:5]]

        return PCASPCResult(
            n_components=self.n_components,
            explained_variance_ratio=self.explained_ratio.copy(),
            t2_scores=t2,
            q_residuals=q_res,
            t2_ucl=self.t2_ucl,
            q_ucl=self.q_ucl,
            t2_alarms=t2_alarms,
            q_alarms=q_alarms,
            top_fault_channels=top_channels,
        )


# ---------------------------------------------------------------------------
# From-Scratch NIPALS PLS2 Soft-Sensor Regression
# ---------------------------------------------------------------------------

class NIPALSPLSModel:
    """Multi-response NIPALS Partial Least Squares (PLS2) chemometric soft sensor."""

    def __init__(self, n_latent: int = 5) -> None:
        self.n_latent = n_latent
        self.x_mean: FloatArray = np.array([], dtype=np.float64)
        self.x_std: FloatArray = np.array([], dtype=np.float64)
        self.y_mean: FloatArray = np.array([], dtype=np.float64)
        self.y_std: FloatArray = np.array([], dtype=np.float64)
        self.beta: FloatArray = np.array([], dtype=np.float64)  # (p, m)

    def fit(self, x_train: FloatArray, y_train: FloatArray) -> NIPALSPLSModel:
        """Fit PLS2 regression mapping preprocessed spectra X -> assay targets Y."""
        y_mat = y_train[:, None] if y_train.ndim == 1 else y_train
        n, p = x_train.shape
        m = y_mat.shape[1]
        n_lv = min(self.n_latent, n - 1, p)
        if n_lv < 1:
            raise CryoTiterError("PLS requires at least 2 training samples.")

        self.x_mean = np.mean(x_train, axis=0)
        self.x_std = np.maximum(np.std(x_train, axis=0, ddof=1), 1e-8)
        self.y_mean = np.mean(y_mat, axis=0)
        self.y_std = np.maximum(np.std(y_mat, axis=0, ddof=1), 1e-8)

        x_res = (x_train - self.x_mean) / self.x_std
        y_res = (y_mat - self.y_mean) / self.y_std

        w_mat = np.zeros((p, n_lv), dtype=np.float64)
        p_mat = np.zeros((p, n_lv), dtype=np.float64)
        q_mat = np.zeros((m, n_lv), dtype=np.float64)

        for lv in range(n_lv):
            u_vec = y_res[:, 0].copy()
            if float(np.linalg.norm(u_vec)) < 1e-12:
                u_vec = np.ones(n, dtype=np.float64)
            w_vec = np.zeros(p, dtype=np.float64)
            t_vec = np.zeros(n, dtype=np.float64)
            q_vec = np.zeros(m, dtype=np.float64)

            for _ in range(120):
                w_vec = x_res.T @ u_vec
                w_norm = float(np.linalg.norm(w_vec))
                if w_norm < 1e-12:
                    break
                w_vec /= w_norm
                t_new = x_res @ w_vec
                t_norm2 = float(np.dot(t_new, t_new))
                q_vec = (y_res.T @ t_new) / max(t_norm2, 1e-12)
                u_new = (y_res @ q_vec) / max(float(np.dot(q_vec, q_vec)), 1e-12)
                if float(np.linalg.norm(t_new - t_vec)) < 1e-9 * max(float(np.linalg.norm(t_new)), 1.0):
                    t_vec = t_new
                    break
                t_vec = t_new
                u_vec = u_new

            t_norm2 = max(float(np.dot(t_vec, t_vec)), 1e-12)
            p_vec = (x_res.T @ t_vec) / t_norm2
            w_mat[:, lv] = w_vec
            p_mat[:, lv] = p_vec
            q_mat[:, lv] = q_vec

            x_res = x_res - np.outer(t_vec, p_vec)
            y_res = y_res - np.outer(t_vec, q_vec)

        # Direct regression matrix B = W (P^T W)^{-1} Q^T
        ptw = p_mat.T @ w_mat + 1e-10 * np.eye(n_lv)
        self.beta = w_mat @ np.linalg.solve(ptw, q_mat.T)
        return self

    def predict(self, x_new: FloatArray) -> FloatArray:
        """Predict multivariate assay outputs from preprocessed spectra."""
        x_scaled = (x_new - self.x_mean) / self.x_std
        y_scaled = x_scaled @ self.beta
        return np.asarray(y_scaled * self.y_std[None, :] + self.y_mean[None, :], dtype=np.float64)


def compute_ewma_monitor(
    series: FloatArray,
    target_mean: float,
    target_std: float,
    lam: float = 0.25,
    l_sigma: float = 3.0,
) -> Dict[str, Any]:
    """Compute Exponentially Weighted Moving Average (EWMA) drift control statistics."""
    n = series.shape[0]
    ewma = np.empty(n, dtype=np.float64)
    ucl = np.empty(n, dtype=np.float64)
    lcl = np.empty(n, dtype=np.float64)
    z_prev = target_mean
    alarms: List[int] = []

    for i in range(n):
        z_cur = lam * float(series[i]) + (1.0 - lam) * z_prev
        ewma[i] = z_cur
        z_prev = z_cur
        sigma_z = target_std * float(np.sqrt((lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2 * (i + 1)))))
        ucl[i] = target_mean + l_sigma * sigma_z
        lcl[i] = target_mean - l_sigma * sigma_z
        if z_cur > ucl[i] or z_cur < lcl[i]:
            alarms.append(i)

    return {
        "ewma": ewma,
        "ucl": ucl,
        "lcl": lcl,
        "alarm_indices": alarms,
        "in_control": len(alarms) == 0,
    }


def run_pat_inline_monitoring(
    mab_series: FloatArray,
    lactate_series: FloatArray,
    moisture_series: FloatArray,
    seed: int = 42,
    inject_fault: bool = False,
) -> Dict[str, Any]:
    """Train Raman NIPALS PCA/PLS on calibration batches and monitor a live batch."""
    rng = np.random.default_rng(seed)
    n_cal = 64
    mab_lo = max(0.05, 0.4 * float(np.min(mab_series)))
    mab_hi = max(mab_lo + 1.0, 1.35 * float(np.max(mab_series)))
    lac_lo = max(0.1, 0.4 * float(np.min(lactate_series)))
    lac_hi = max(lac_lo + 2.0, 1.35 * float(np.max(lactate_series)))
    m_lo = max(0.1, 0.4 * float(np.min(moisture_series)))
    m_hi = max(m_lo + 1.0, 1.35 * float(np.max(moisture_series)))

    cal_mab = rng.uniform(mab_lo, mab_hi, size=n_cal)
    cal_lac = rng.uniform(lac_lo, lac_hi, size=n_cal)
    cal_moist = rng.uniform(m_lo, m_hi, size=n_cal)
    _, raw_cal = generate_raman_spectra(
        cal_mab, cal_lac, cal_moist, noise_std=0.003, seed=seed
    )
    x_cal = preprocess_spectra_snv_savgol(raw_cal)
    y_cal = np.column_stack([cal_mab, cal_lac, cal_moist])

    pls = NIPALSPLSModel(n_latent=5).fit(x_cal, y_cal)

    # Fit PCA on historical Normal Operating Condition (NOC) reference trajectories
    n_noc_batches = 4
    noc_mab = np.concatenate(
        [mab_series * rng.normal(1.0, 0.04, size=mab_series.shape) for _ in range(n_noc_batches)]
    )
    noc_lac = np.concatenate(
        [
            lactate_series * rng.normal(1.0, 0.05, size=lactate_series.shape)
            for _ in range(n_noc_batches)
        ]
    )
    noc_m = np.concatenate(
        [
            moisture_series * rng.normal(1.0, 0.05, size=moisture_series.shape)
            for _ in range(n_noc_batches)
        ]
    )
    _, raw_noc = generate_raman_spectra(
        np.maximum(0.05, noc_mab),
        np.maximum(0.05, noc_lac),
        np.maximum(0.05, noc_m),
        noise_std=0.003,
        seed=seed + 11,
    )
    x_noc = preprocess_spectra_snv_savgol(raw_noc)
    pca = NIPALSPCAModel(n_components=4, alpha=0.01).fit(x_noc)

    # Evaluate online batch
    fault_idx = (mab_series.shape[0] // 2) if inject_fault else -1
    wn, raw_live = generate_raman_spectra(
        mab_series,
        lactate_series,
        moisture_series,
        noise_std=0.003,
        seed=seed + 29,
        inject_outlier_idx=fault_idx,
    )
    x_live = preprocess_spectra_snv_savgol(raw_live)
    y_pred = pls.predict(x_live)
    spc = pca.monitor(x_live)

    # Soft-sensor RMSE and R^2 on mAb titer and moisture
    y_true = np.column_stack([mab_series, lactate_series, moisture_series])
    rmse_mab = float(np.sqrt(np.mean((y_pred[:, 0] - y_true[:, 0]) ** 2)))
    rmse_moist = float(np.sqrt(np.mean((y_pred[:, 2] - y_true[:, 2]) ** 2)))
    ss_tot = float(np.sum((y_true[:, 0] - np.mean(y_true[:, 0])) ** 2))
    ss_res = float(np.sum((y_true[:, 0] - y_pred[:, 0]) ** 2))
    r2_mab = float(1.0 - ss_res / max(ss_tot, 1e-9)) if ss_tot > 1e-9 else 1.0

    ewma_res = compute_ewma_monitor(
        y_pred[:, 0] - y_true[:, 0], target_mean=0.0, target_std=max(rmse_mab, 0.12)
    )

    return {
        "wavenumbers_cm1": wn,
        "predicted_mab_g_l": y_pred[:, 0],
        "predicted_moisture_pct": y_pred[:, 2],
        "rmse_mab_g_l": round(rmse_mab, 4),
        "rmse_moisture_pct": round(rmse_moist, 4),
        "r2_mab": round(r2_mab, 4),
        "spc": spc,
        "t2_max": float(np.max(spc.t2_scores)),
        "t2_ucl": float(spc.t2_ucl),
        "q_max": float(np.max(spc.q_residuals)),
        "q_ucl": float(spc.q_ucl),
        "q_alarm_count": len(spc.q_alarms),
        "t2_alarm_count": len(spc.t2_alarms),
        "ewma_in_control": bool(ewma_res["in_control"]),
        "fault_injected": inject_fault,
    }
