"""Example 04: End-to-End GMP Campaign, PAT Raman SPC, 21 CFR Part 11 EBR & Cold-Chain.

Demonstrates:
    - Full coupled continuous biologics campaign execution
    - Inline PAT Raman NIPALS-PLS soft-sensor and Hotelling T^2 / Q-residual SPC
    - FDA 21 CFR Part 11 SHA-256 Merkle EBR with tamper-detection proof
    - GS1 DSCSA unit serialization and Haynes MKT cold-chain excursion disposition.
"""

from __future__ import annotations

import numpy as np

from cryo_titer.ascii_viz import render_dscsa_tree_ascii, render_pat_spc_ascii
from cryo_titer.campaign import run_biologics_campaign
from cryo_titer.gmp_compliance import evaluate_cold_chain_stability
from cryo_titer.models import (
    CampaignConfig,
    ChromatographyConfig,
    ColdChainProfile,
    LyophilizationConfig,
    PerfusionConfig,
)
from cryo_titer.pat_analytics import run_pat_inline_monitoring


def main() -> None:
    print("=== EXAMPLE 04: COUPLED GMP CAMPAIGN, PAT SPC & COLD-CHAIN RELEASE ===")
    cfg = CampaignConfig(
        batch_id="CT-EX04-2026-001",
        perfusion=PerfusionConfig(duration_days=6.0),
        chromatography=ChromatographyConfig(n_cycles=1, n_cells=24),
        lyophilization=LyophilizationConfig(n_vials=1000),
    )
    res = run_biologics_campaign(cfg)
    print(f"  Batch ID         : {res.batch_id}")
    print(f"  Overall Yield    : {res.overall_yield_pct:.2f}%")
    print(f"  NMPC Cycle Saved : {res.cycle_time_saved_pct:.1f}%")
    print(f"  21 CFR Part 11   : Merkle Root = {res.gmp_audit['merkle_root']}")
    print(f"  Signed Roles     : {', '.join(res.gmp_audit['signed_roles'])}")
    print(f"  Final QP Release : [{res.disposition.value}]")
    print("")

    print(render_dscsa_tree_ascii(res.dscsa_summary))
    print("")

    # Demonstrate PAT Raman Q-residual fault detection on an anomalous spectral sample
    pat_fault = run_pat_inline_monitoring(
        np.linspace(1.6, 3.8, 18),
        np.linspace(5.0, 9.5, 18),
        np.linspace(5.0, 0.8, 18),
        seed=42,
        inject_fault=True,
    )
    print(render_pat_spc_ascii(pat_fault["spc"]))
    print("")

    # Compare mild vs severe cold-chain excursion dispositions
    for label, temp_c, hrs in [("Mild (18 C / 8 h)", 18.0, 8.0), ("Severe (40 C / 240 h)", 40.0, 240.0)]:
        cc = evaluate_cold_chain_stability(
            ColdChainProfile(lot_id=cfg.batch_id, excursion_temp_c=temp_c, excursion_hours=hrs),
            n_mc=200,
            seed=42,
        )
        print(
            f"  Excursion {label:<22} -> MKT={cc['haynes_mkt_c']:5.2f} C | "
            f"HMW={cc['hmw_after_pct']:4.2f}% | P05 Shelf={cc['mc_shelf_life_p05_months']:5.1f} mo | "
            f"DISP=[{cc['disposition']}]"
        )


if __name__ == "__main__":
    main()
