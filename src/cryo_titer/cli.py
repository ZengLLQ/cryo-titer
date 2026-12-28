"""Command-line interface for CryoTiter continuous biologics manufacturing simulator.

Operational subcommands:
    campaign        Run end-to-end coupled perfusion -> PCC -> UF/DF -> lyo -> GMP campaign
    perfusion       Run ATF hollow-fiber perfusion bioreactor & glycoform simulation
    chromatography  Run 3-column PCC Protein-A / SMA chromatography PDE simulation
    lyo             Run sterile lyophilization (classical recipe vs receding-horizon NMPC)
    plc             Compile IEC 61131-3 ST + Ladder, verify safety interlocks & run fault test
    calibrate       Run nonlinear parameter identification, Sobol sensitivity & Monte Carlo UQ
    audit           Run PAT Raman SPC, 21 CFR Part 11 Merkle tamper test, DSCSA & MKT release
    benchmark       Run PDE/ODE grid convergence, conservation-law & timing benchmarks
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional
import numpy as np

from cryo_titer.ascii_viz import (
    ensure_ascii,
    render_chromatogram_ascii,
    render_dscsa_tree_ascii,
    render_horizontal_bars_ascii,
    render_ladder_diagram_ascii,
    render_lyo_trajectory_ascii,
    render_pat_spc_ascii,
    render_perfusion_dashboard,
)
from cryo_titer.calibration import (
    calibrate_langmuir_isotherm,
    calibrate_lyo_heat_and_mass_transfer,
    run_monte_carlo_vial_uq,
    run_sobol_lyo_sensitivity,
)
from cryo_titer.campaign import (
    export_campaign_json,
    run_biologics_campaign,
    run_numerical_benchmarks,
)
from cryo_titer.chromatography import run_pcc_chromatography
from cryo_titer.control_isa88 import ISA88BatchController, run_lyo_with_nmpc
from cryo_titer.gmp_compliance import (
    ElectronicBatchRecord,
    build_dscsa_serialization_tree,
    evaluate_cold_chain_stability,
)
from cryo_titer.lyophilization import run_lyophilization
from cryo_titer.models import (
    AuditTamperError,
    CampaignConfig,
    ChromatographyConfig,
    ColdChainProfile,
    IsothermModel,
    LyophilizationConfig,
    MPCConfig,
    PerfusionConfig,
)
from cryo_titer.pat_analytics import run_pat_inline_monitoring
from cryo_titer.perfusion import run_perfusion_bioreactor
from cryo_titer.plc_compiler import compile_plc_program, verify_safety_interlocks
from cryo_titer.plc_runtime import (
    DEFAULT_BIOPHARMA_LADDER,
    DEFAULT_BIOPHARMA_ST,
    FaultSpec,
    SAFETY_BOOLEAN_INPUTS,
    UNSAFE_DEMO_LADDER,
    VirtualPLCRuntime,
)


def _println(text: str) -> None:
    print(ensure_ascii(text))


def _cmd_campaign(args: argparse.Namespace) -> int:
    cfg = CampaignConfig(
        batch_id=args.batch_id,
        seed=args.seed,
        use_nmpc=not args.no_mpc,
        perfusion=PerfusionConfig(duration_days=args.days),
        chromatography=ChromatographyConfig(n_cycles=args.pcc_cycles, n_cells=args.n_cells),
        lyophilization=LyophilizationConfig(n_vials=args.n_vials),
    )
    res = run_biologics_campaign(cfg)
    _println(f"CRYOTITER END-TO-END BIOLOGICS CAMPAIGN: {res.batch_id}")
    _println("-" * 72)
    _println(render_perfusion_dashboard(res.perfusion))
    _println("")
    _println(render_chromatogram_ascii(res.chromatography))
    _println("")
    _println(render_lyo_trajectory_ascii(res.lyo_active, cfg.lyophilization.collapse_temp_c))
    _println("")
    _println(render_dscsa_tree_ascii(res.dscsa_summary))
    _println("")
    _println("=== CAMPAIGN QUALITY & GMP RELEASE SUMMARY ===")
    _println(
        f"  PLC Formal Proof : {'PASS' if res.plc_verification['passed'] else 'FAIL'} "
        f"({res.plc_verification['states_checked']} states, "
        f"{res.plc_verification['invariants_checked']} invariants)"
    )
    _println(
        f"  ISA-88 / SIP F0  : {res.isa88_summary['final_state']} "
        f"(F0 = {res.isa88_summary['sip']['f0_minutes']:.2f} min >= 15.0 min)"
    )
    _println(
        f"  Viral / UF-DF    : Viral LRV = {res.filtration.viral_lrv:.2f} | "
        f"Final mAb = {res.filtration.final_mab_g_l:.1f} g/L | "
        f"Salt = {res.filtration.final_salt_mm:.1f} mM"
    )
    _println(
        f"  Lyo NMPC Gain    : Classical {res.lyo_classical.primary_drying_hours:.2f} h -> "
        f"Active {res.lyo_active.primary_drying_hours:.2f} h (saved {res.cycle_time_saved_pct:.1f}%)"
    )
    _println(
        f"  PAT Raman PLS    : R2(mAb) = {res.pat_summary['r2_mab']:.4f} | "
        f"Q alarms = {res.pat_summary['q_alarm_count']}"
    )
    _println(
        f"  Cold-Chain MKT   : {res.cold_chain_summary['haynes_mkt_c']:.2f} C | "
        f"Rem Shelf-Life P05 = {res.cold_chain_summary['mc_shelf_life_p05_months']:.1f} mo"
    )
    _println(f"  21 CFR Part 11   : Merkle Root = {res.gmp_audit['merkle_root'][:32]}...")
    _println(
        f"  Overall Yield    : {res.overall_yield_pct:.2f}% | "
        f"QP DISPOSITION = [{res.disposition.value}]"
    )
    if args.export_json:
        out_p = export_campaign_json(res, Path(args.export_json))
        _println(f"  Exported JSON    : {out_p}")
    return 0


def _cmd_perfusion(args: argparse.Namespace) -> int:
    cfg = PerfusionConfig(
        duration_days=args.days,
        perfusion_rate_vvd=args.vvd,
        target_vcd_e6_ml=args.target_vcd,
    )
    res = run_perfusion_bioreactor(cfg)
    _println(render_perfusion_dashboard(res))
    _println(
        "  Glycoforms (final): "
        + ", ".join(f"{k}={float(v[-1]) * 100.0:.1f}%" for k, v in res.glycoforms.items())
        + f" (simplex err={res.glycoform_simplex_max_err:.2e})"
    )
    return 0


def _cmd_chromatography(args: argparse.Namespace) -> int:
    iso = (
        IsothermModel.STERIC_MASS_ACTION
        if args.isotherm == "sma"
        else IsothermModel.COMPETITIVE_LANGMUIR
    )
    cfg = ChromatographyConfig(
        n_cycles=args.cycles,
        n_cells=args.n_cells,
        isotherm=iso,
        feed_mab_g_l=args.feed_mab,
    )
    res = run_pcc_chromatography(cfg)
    _println(render_chromatogram_ascii(res))
    _println(f"  Isotherm: {iso.value} | Switches simulated: {len(res.switch_events)}")
    return 0


def _cmd_lyo(args: argparse.Namespace) -> int:
    cfg = LyophilizationConfig(
        n_vials=args.n_vials,
        shelf_temp_primary_c=args.shelf_c,
        chamber_pressure_pa=args.pressure_pa,
    )
    classical = run_lyophilization(cfg, control_mode="classical")
    _println(render_lyo_trajectory_ascii(classical, cfg.collapse_temp_c))
    if args.compare_mpc:
        nmpc_res, n_solves = run_lyo_with_nmpc(cfg, MPCConfig())
        saved = (
            100.0
            * (classical.primary_drying_hours - nmpc_res.primary_drying_hours)
            / max(classical.primary_drying_hours, 1e-9)
        )
        _println("")
        _println(render_lyo_trajectory_ascii(nmpc_res, cfg.collapse_temp_c))
        _println(
            f"  NMPC vs Classical: {classical.primary_drying_hours:.2f} h -> "
            f"{nmpc_res.primary_drying_hours:.2f} h ({saved:.1f}% faster, {n_solves} SLSQP solves)"
        )
    return 0


def _cmd_plc(args: argparse.Namespace) -> int:
    prog = compile_plc_program(DEFAULT_BIOPHARMA_ST, DEFAULT_BIOPHARMA_LADDER)
    verif = verify_safety_interlocks(prog, SAFETY_BOOLEAN_INPUTS)
    _println("=== IEC 61131-3 PLC COMPILATION & FORMAL VERIFICATION ===")
    _println(
        f"  Safe Program  : {prog.name} | Declarations: {len(prog.declarations)} | "
        f"Rungs: {len(prog.ladder_rungs)}"
    )
    _println(
        f"  Formal Proof  : {'PASS' if verif.passed else 'FAIL'} "
        f"({verif.states_checked} states x {verif.invariants_checked} invariants, "
        f"violations={len(verif.violations)})"
    )

    # Also verify unsafe ladder counterexample detection
    unsafe_prog = compile_plc_program(DEFAULT_BIOPHARMA_ST, UNSAFE_DEMO_LADDER)
    unsafe_verif = verify_safety_interlocks(unsafe_prog, SAFETY_BOOLEAN_INPUTS)
    _println(
        f"  Unsafe Audit  : Caught {len(unsafe_verif.violations)} violations "
        f"(first: {unsafe_verif.violations[0]['invariant_id']})"
    )

    faults: List[FaultSpec] = []
    if args.inject_fault == "estop":
        faults.append(FaultSpec(tag="ESTOP_OK", mode="stuck_at", value=0.0, start_scan=6))
    elif args.inject_fault == "dp_loss":
        faults.append(FaultSpec(tag="GRADE_A_DP_OK", mode="stuck_at", value=0.0, start_scan=6))

    rt = VirtualPLCRuntime(prog, scan_period_ms=100.0, faults=faults)
    for _ in range(10):
        rt.step(
            {
                "ESTOP_OK": True,
                "DOOR_CLOSED": True,
                "GRADE_A_DP_OK": True,
                "CIP_CMD": False,
                "SIP_CMD": False,
                "VAC_CMD": True,
                "HEATER_CMD": True,
                "TRANSFER_CMD": True,
                "TEMP_SAFE": True,
                "CONDENSER_READY": True,
                "SHELF_SP_C": -10.0,
                "SHELF_PV_C": -18.0,
            }
        )
    last = rt.history[-1]
    _println("")
    _println(render_ladder_diagram_ascii(prog.ladder_rungs, last.variables, last.rung_states))
    _println(
        f"  Scan #{last.scan_index} ({last.sim_time_ms:.0f} ms) | "
        f"Faults: {last.active_faults} | ALARM_CODE={last.variables['ALARM_CODE']} | "
        f"HEATER_DUTY={last.variables['HEATER_DUTY_PCT']:.1f}%"
    )

    isa88 = ISA88BatchController(procedure_name="PROC_SIP_CHECK")
    isa_res = isa88.execute_preparation_sequence(plc_interlocks_verified=verif.passed)
    _println(
        f"  ISA-88 PackML : {isa_res['final_state']} | SIP F0 = {isa_res['sip']['f0_minutes']:.2f} min"
    )
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    lyo_cfg = LyophilizationConfig()
    cal_lyo = calibrate_lyo_heat_and_mass_transfer(lyo_cfg, seed=args.seed)
    cal_iso = calibrate_langmuir_isotherm(seed=args.seed)
    sobol = run_sobol_lyo_sensitivity(lyo_cfg, n_base=args.sobol_samples, seed=args.seed)
    mc = run_monte_carlo_vial_uq(lyo_cfg, n_samples=args.mc_samples, seed=args.seed)

    _println("=== NONLINEAR LEAST-SQUARES PARAMETER IDENTIFICATION ===")
    _println(
        f"  Lyo K_v(Pc) Fit  : est={cal_lyo['kv_fit']['estimated']} | "
        f"R2={cal_lyo['kv_fit']['r2']:.5f} | RMSE={cal_lyo['kv_fit']['rmse_w_m2_k']:.4f}"
    )
    _println(
        f"  Lyo R_p(L) Fit   : est={cal_lyo['rp_fit']['estimated']} | "
        f"R2={cal_lyo['rp_fit']['r2']:.5f}"
    )
    _println(
        f"  Langmuir Fit     : qmax={cal_iso['est_qmax']:.2f} (true {cal_iso['true_qmax']}), "
        f"Keq={cal_iso['est_keq']:.3f} (true {cal_iso['true_keq']}) | R2={cal_iso['r2']:.5f}"
    )
    _println("")
    _println(
        render_horizontal_bars_ascii(
            "SOBOL TOTAL-EFFECT SENSITIVITY (PRIMARY DRYING TIME)",
            sobol["primary_drying_time_ST"],
        )
    )
    _println("")
    _println("=== MONTE CARLO VIAL-BATCH UNCERTAINTY QUANTIFICATION ===")
    _println(
        f"  Samples={mc['n_samples']} | "
        f"Drying Mean/P95: {mc['drying_time_mean_h']:.2f}/{mc['drying_time_p95_h']:.2f} h | "
        f"Peak Edge T P99: {mc['peak_edge_temp_p99_c']:.2f} C | "
        f"Design Space Pass Rate: {mc['design_space_pass_rate_pct']:.1f}%"
    )
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    # 1. PAT Raman SPC with fault injection demonstration
    mab = np.linspace(1.8, 3.6, 20)
    lac = np.linspace(6.0, 10.0, 20)
    moist = np.linspace(5.5, 0.8, 20)
    pat = run_pat_inline_monitoring(mab, lac, moist, seed=args.seed, inject_fault=True)
    _println(render_pat_spc_ascii(pat["spc"]))

    # 2. 21 CFR Part 11 Merkle EBR tamper verification
    ebr = ElectronicBatchRecord(batch_id=args.lot_id)
    ebr.record_event("OP_01", "OPERATOR", "PERFUSION", "RUN_OK", {"titer_g_l": 2.45})
    ebr.record_event("OP_01", "OPERATOR", "LYO", "DRY_OK", {"moisture_pct": 0.78})
    ebr.apply_electronic_signature("OPERATOR", "OP_01", "Batch complete")
    ebr.apply_electronic_signature("QA_REVIEWER", "QA_02", "Reviewed")
    ok_res = ebr.verify_integrity()

    # Demonstrate tamper detection on a cloned payload corruption
    ebr.entries[0].payload["titer_g_l"] = 9.99
    tamper_caught = False
    try:
        ebr.verify_integrity()
    except AuditTamperError:
        tamper_caught = True
    _println("")
    _println("=== FDA 21 CFR PART 11 MERKLE EBR AUDIT ===")
    _println(
        f"  Original Verified : {ok_res['verified']} | "
        f"Merkle Root: {ok_res['merkle_root'][:32]}..."
    )
    _println(f"  Tamper Test       : {'CAUGHT (AuditTamperError)' if tamper_caught else 'MISSED'}")

    # 3. DSCSA + Cold-chain MKT excursion
    dscsa = build_dscsa_serialization_tree("00312345678906", args.lot_id, "281228", 1200)
    _println("")
    _println(render_dscsa_tree_ascii(dscsa))

    cc = evaluate_cold_chain_stability(
        ColdChainProfile(
            lot_id=args.lot_id,
            excursion_temp_c=args.excursion_temp_c,
            excursion_hours=args.excursion_hours,
        ),
        n_mc=300,
        seed=args.seed,
    )
    _println("")
    _println("=== HAYNES MKT & ARRHENIUS COLD-CHAIN DISPOSITION ===")
    _println(
        f"  Excursion : {args.excursion_temp_c:.1f} C for {args.excursion_hours:.1f} h | "
        f"Haynes MKT: {cc['haynes_mkt_c']:.2f} C | HMW After: {cc['hmw_after_pct']:.2f}%"
    )
    _println(
        f"  Shelf-Life: P05={cc['mc_shelf_life_p05_months']:.1f} mo, "
        f"P50={cc['mc_shelf_life_p50_months']:.1f} mo | DISPOSITION=[{cc['disposition']}]"
    )
    return 0


def _cmd_benchmark(_args: argparse.Namespace) -> int:
    bench = run_numerical_benchmarks()
    _println("=== CRYOTITER NUMERICAL CONVERGENCE & CONSERVATION BENCHMARKS ===")
    _println("1. Chromatography PDE Spatial Convergence:")
    _println(
        f"  {'N_cells':>8} | {'DBC_10% (g/L)':>13} | {'L2 Err vs 64':>12} | "
        f"{'Mass Err (%)':>12} | {'Time (ms)':>9}"
    )
    for row in bench["chromatography_grid_convergence"]:
        _println(
            f"  {row['n_cells']:>8} | {row['dbc_10pct_g_l']:>13.3f} | "
            f"{row['l2_err_vs_64']:>12.5f} | {row['mass_balance_err_pct']:>12.6f} | "
            f"{row['runtime_ms']:>9.2f}"
        )
    _println("2. Lyophilization Time-Step Convergence:")
    _println(
        f"  {'dt (min)':>8} | {'Primary (h)':>13} | {'Delta vs 2m':>12} | "
        f"{'H2O Err (%)':>12} | {'Time (ms)':>9}"
    )
    for row in bench["lyophilization_timestep_convergence"]:
        _println(
            f"  {row['dt_min']:>8.1f} | {row['primary_h']:>13.3f} | {row['delta_vs_2min_h']:>12.3f} | "
            f"{row['water_mb_err_pct']:>12.6f} | {row['runtime_ms']:>9.2f}"
        )
    pv = bench["plc_formal_verification"]
    _println(
        f"3. PLC Formal Verification: {pv['states_checked']} states x {pv['invariants_checked']} "
        f"invariants -> {'PASS' if pv['passed'] else 'FAIL'} in {pv['runtime_ms']:.2f} ms"
    )
    _println(f"Total Benchmark Runtime: {bench['total_benchmark_ms']:.2f} ms")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build top-level CryoTiter CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="cryo-titer",
        description=(
            "Continuous biologics perfusion, PCC chromatography, lyophilization, "
            "PLC & GMP simulator."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_camp = sub.add_parser("campaign", help="Run full coupled biologics manufacturing campaign")
    p_camp.add_argument("--batch-id", default="CT-MAB-2026-001")
    p_camp.add_argument("--days", type=float, default=10.0)
    p_camp.add_argument("--pcc-cycles", type=int, default=2)
    p_camp.add_argument("--n-cells", type=int, default=32)
    p_camp.add_argument("--n-vials", type=int, default=2000)
    p_camp.add_argument("--no-mpc", action="store_true")
    p_camp.add_argument("--seed", type=int, default=42)
    p_camp.add_argument("--export-json", default="")
    p_camp.set_defaults(func=_cmd_campaign)

    p_perf = sub.add_parser("perfusion", help="Run ATF perfusion bioreactor simulation")
    p_perf.add_argument("--days", type=float, default=12.0)
    p_perf.add_argument("--vvd", type=float, default=1.5)
    p_perf.add_argument("--target-vcd", type=float, default=45.0)
    p_perf.set_defaults(func=_cmd_perfusion)

    p_chrom = sub.add_parser("chromatography", help="Run 3-column PCC chromatography PDE")
    p_chrom.add_argument("--cycles", type=int, default=2)
    p_chrom.add_argument("--n-cells", type=int, default=36)
    p_chrom.add_argument("--isotherm", choices=["langmuir", "sma"], default="langmuir")
    p_chrom.add_argument("--feed-mab", type=float, default=2.4)
    p_chrom.set_defaults(func=_cmd_chromatography)

    p_lyo = sub.add_parser("lyo", help="Run sterile lyophilization & NMPC comparison")
    p_lyo.add_argument("--n-vials", type=int, default=2000)
    p_lyo.add_argument("--shelf-c", type=float, default=-12.0)
    p_lyo.add_argument("--pressure-pa", type=float, default=12.0)
    p_lyo.add_argument("--compare-mpc", action="store_true")
    p_lyo.set_defaults(func=_cmd_lyo)

    p_plc = sub.add_parser("plc", help="Compile & formally verify IEC 61131-3 ST + Ladder PLC")
    p_plc.add_argument("--inject-fault", choices=["none", "estop", "dp_loss"], default="none")
    p_plc.set_defaults(func=_cmd_plc)

    p_cal = sub.add_parser("calibrate", help="Run parameter identification, Sobol & Monte Carlo UQ")
    p_cal.add_argument("--sobol-samples", type=int, default=24)
    p_cal.add_argument("--mc-samples", type=int, default=80)
    p_cal.add_argument("--seed", type=int, default=42)
    p_cal.set_defaults(func=_cmd_calibrate)

    p_aud = sub.add_parser("audit", help="Run PAT SPC, 21 CFR Part 11 Merkle EBR, DSCSA & MKT audit")
    p_aud.add_argument("--lot-id", default="CT-MAB-2026-001")
    p_aud.add_argument("--excursion-temp-c", type=float, default=22.0)
    p_aud.add_argument("--excursion-hours", type=float, default=12.0)
    p_aud.add_argument("--seed", type=int, default=42)
    p_aud.set_defaults(func=_cmd_audit)

    p_bench = sub.add_parser("benchmark", help="Run convergence, conservation & timing benchmarks")
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point for ``cryo-titer`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
