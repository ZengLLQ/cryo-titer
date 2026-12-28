"""Example 02: Sterile Lyophilization Stefan PDE, Receding-Horizon NMPC & QbD UQ.

Demonstrates:
    - Classical fixed-recipe lyophilization vs receding-horizon SLSQP NMPC
    - Edge-vial radiation heating margin against cake collapse temperature T_c
    - Saltelli/Jansen Sobol global sensitivity & Monte Carlo batch collapse risk UQ.
"""

from __future__ import annotations

from cryo_titer.ascii_viz import render_horizontal_bars_ascii, render_lyo_trajectory_ascii
from cryo_titer.calibration import run_monte_carlo_vial_uq, run_sobol_lyo_sensitivity
from cryo_titer.control_isa88 import run_lyo_with_nmpc
from cryo_titer.lyophilization import run_lyophilization
from cryo_titer.models import LyophilizationConfig, MPCConfig


def main() -> None:
    print("=== EXAMPLE 02: STERILE LYOPHILIZATION NMPC & DESIGN-SPACE UQ ===")
    lyo_cfg = LyophilizationConfig(n_vials=1800, dt_min=5.0)
    classical = run_lyophilization(lyo_cfg, control_mode="classical")
    nmpc_res, solves = run_lyo_with_nmpc(lyo_cfg, MPCConfig())

    saved = (
        100.0
        * (classical.primary_drying_hours - nmpc_res.primary_drying_hours)
        / max(classical.primary_drying_hours, 1e-9)
    )
    print(render_lyo_trajectory_ascii(classical, lyo_cfg.collapse_temp_c))
    print("")
    print(render_lyo_trajectory_ascii(nmpc_res, lyo_cfg.collapse_temp_c))
    print(
        f"  Cycle Reduction: {classical.primary_drying_hours:.2f} h -> "
        f"{nmpc_res.primary_drying_hours:.2f} h ({saved:.1f}% saved across {solves} NMPC solves)"
    )
    print("")

    sobol = run_sobol_lyo_sensitivity(lyo_cfg, n_base=16, seed=42)
    print(
        render_horizontal_bars_ascii(
            "SOBOL TOTAL-EFFECT SENSITIVITY (PRIMARY DRYING)",
            sobol["primary_drying_time_ST"],
        )
    )
    print("")

    mc = run_monte_carlo_vial_uq(lyo_cfg, n_samples=40, seed=42)
    print(
        f"  Monte Carlo Batch UQ (n={mc['n_samples']}): Mean={mc['drying_time_mean_h']:.2f} h, "
        f"P95={mc['drying_time_p95_h']:.2f} h, Peak Edge T P99={mc['peak_edge_temp_p99_c']:.2f} C, "
        f"Design Space Pass={mc['design_space_pass_rate_pct']:.1f}%"
    )


if __name__ == "__main__":
    main()
