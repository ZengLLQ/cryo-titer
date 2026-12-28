"""Example 01: Continuous ATF Perfusion Bioreactor Coupled to 3-Column PCC & UF/DF.

Demonstrates:
    - Continuous CHO ATF hollow-fiber perfusion with Darcy TMP fouling & N-glycoforms
    - 3-column Periodic Counter-Current (PCC) Protein-A chromatography PDE solver
    - Viral nanofiltration (Hermia fouling) and 3-stage UF1/DF/UF2 formulation
    - Pure 7-bit ASCII terminal telemetry dashboards.
"""

from __future__ import annotations

from cryo_titer.ascii_viz import render_chromatogram_ascii, render_perfusion_dashboard
from cryo_titer.chromatography import run_pcc_chromatography
from cryo_titer.filtration import run_filtration_skid
from cryo_titer.models import ChromatographyConfig, FiltrationConfig, PerfusionConfig
from cryo_titer.perfusion import run_perfusion_bioreactor


def main() -> None:
    print("=== EXAMPLE 01: CONTINUOUS PERFUSION -> 3-COL PCC -> VIRAL & UF/DF ===")
    perf_cfg = PerfusionConfig(duration_days=10.0, perfusion_rate_vvd=1.5)
    perf_res = run_perfusion_bioreactor(perf_cfg)
    print(render_perfusion_dashboard(perf_res))
    print("")

    chrom_cfg = ChromatographyConfig(
        n_cycles=2,
        n_cells=32,
        feed_mab_g_l=max(1.0, perf_res.mean_harvest_titer_g_l),
        feed_hcp_g_l=max(0.08, perf_res.mean_hcp_mg_l / 1000.0),
    )
    chrom_res = run_pcc_chromatography(chrom_cfg)
    print(render_chromatogram_ascii(chrom_res))
    print("")

    filt_cfg = FiltrationConfig(
        feed_volume_l=40.0,
        feed_mab_g_l=max(8.0, chrom_res.pool_mab_g_l),
        feed_hmw_pct=max(0.8, chrom_res.pool_hmw_pct),
    )
    filt_res = run_filtration_skid(filt_cfg)
    print("=== VIRAL NANOFILTRATION & UF/DF SUMMARY ===")
    print(
        f"  Viral LRV: {filt_res.viral_lrv:.2f} | Final DS Volume: {filt_res.final_volume_l:.2f} L | "
        f"Final mAb: {filt_res.final_mab_g_l:.1f} g/L | Final Salt: {filt_res.final_salt_mm:.2f} mM | "
        f"Mass Err: {filt_res.mass_balance_error_pct:.5f}%"
    )


if __name__ == "__main__":
    main()
