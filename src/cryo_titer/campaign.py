"""End-to-End Coupled Continuous Biologics Campaign Orchestrator and Benchmark Suite.

Couples all CryoTiter scientific, control, and regulatory subsystems into a single
closed-loop continuous manufacturing workflow:
    1. Compile IEC 61131-3 Structured Text + Ladder Logic safety program and run
       exhaustive 2^10 formal safety-interlock verification.
    2. Execute ANSI/ISA-88.01 PackML CIP/SIP preparation with F_0 >= 15 min check.
    3. Simulate continuous ATF perfusion bioreactor (mAb titer, HCP, HMW, glycoforms).
    4. Propagate clarified harvest feed into 3-column PCC Protein-A chromatography PDE.
    5. Propagate PCC elution pool into viral nanofiltration & 3-stage UF/DF skid.
    6. Propagate formulated drug substance into sterile lyophilization (comparing
       classical fixed shelf recipe vs receding-horizon NMPC) supervised by live
       virtual PLC OB1 scan cycles.
    7. Run inline PAT Raman NIPALS-PLS soft-sensor & Hotelling T^2 / Q-residual SPC.
    8. Assemble FDA 21 CFR Part 11 SHA-256 Merkle Electronic Batch Record, reconcile
       Lot Genealogy mass balance, generate GS1 DSCSA unit serialization, and score
       Haynes MKT Arrhenius cold-chain shelf-life for automated QP release disposition.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any, Dict, List
import numpy as np

from cryo_titer.chromatography import (
    run_pcc_chromatography,
    simulate_single_column_breakthrough,
)
from cryo_titer.control_isa88 import ISA88BatchController, run_lyo_with_nmpc
from cryo_titer.filtration import run_filtration_skid
from cryo_titer.gmp_compliance import (
    ElectronicBatchRecord,
    LotGenealogyTracker,
    build_dscsa_serialization_tree,
    evaluate_cold_chain_stability,
)
from cryo_titer.lyophilization import run_lyophilization
from cryo_titer.models import (
    CampaignConfig,
    CampaignResult,
    ChromatographyConfig,
    DispositionStatus,
    FiltrationConfig,
    LyophilizationConfig,
)
from cryo_titer.pat_analytics import run_pat_inline_monitoring
from cryo_titer.perfusion import run_perfusion_bioreactor
from cryo_titer.plc_compiler import compile_plc_program, verify_safety_interlocks
from cryo_titer.plc_runtime import (
    DEFAULT_BIOPHARMA_LADDER,
    DEFAULT_BIOPHARMA_ST,
    SAFETY_BOOLEAN_INPUTS,
    VirtualPLCRuntime,
)


def run_biologics_campaign(cfg: CampaignConfig) -> CampaignResult:
    """Execute a complete coupled continuous biologics manufacturing campaign."""
    ebr = ElectronicBatchRecord(batch_id=cfg.batch_id)

    # 1. IEC 61131-3 PLC compilation & exhaustive formal safety verification
    plc_prog = compile_plc_program(DEFAULT_BIOPHARMA_ST, DEFAULT_BIOPHARMA_LADDER)
    verif_report = verify_safety_interlocks(plc_prog, SAFETY_BOOLEAN_INPUTS)
    ebr.record_event(
        actor_id="AUTO_PLC_VERIFIER",
        role="SYSTEM",
        unit_op="PLC_SAFETY",
        event_type="FORMAL_INTERLOCK_PROOF",
        payload=verif_report.to_dict(),
        timestamp_utc="2026-12-28T07:01:00Z",
    )

    # 2. ANSI/ISA-88.01 CIP/SIP preparation sequence
    isa88 = ISA88BatchController(procedure_name=f"PROC_{cfg.product_code}")
    isa88_summary = isa88.execute_preparation_sequence(
        plc_interlocks_verified=verif_report.passed
    )
    ebr.record_event(
        actor_id="OP_LINDA_04",
        role="OPERATOR",
        unit_op="ISA88_CIP_SIP",
        event_type="SIP_STERILIZATION_COMPLETE",
        payload=isa88_summary["sip"],
        timestamp_utc="2026-12-28T07:45:00Z",
    )

    # 3. Upstream continuous ATF perfusion bioreactor
    perf_res = run_perfusion_bioreactor(cfg.perfusion)
    ebr.record_event(
        actor_id="OP_LINDA_04",
        role="OPERATOR",
        unit_op="ATF_PERFUSION",
        event_type="HARVEST_COMPLETE",
        payload={
            "harvest_volume_l": round(perf_res.total_harvest_volume_l, 2),
            "mab_harvested_g": round(perf_res.total_mab_harvested_g, 2),
            "mean_titer_g_l": round(perf_res.mean_harvest_titer_g_l, 3),
            "galactosylation_index": round(perf_res.mean_galactosylation_index, 4),
            "peak_tmp_bar": round(perf_res.peak_tmp_bar, 4),
        },
        timestamp_utc="2026-12-28T08:30:00Z",
    )

    # 4. Downstream 3-column PCC Protein-A Chromatography fed by perfusion harvest
    chrom_cfg: ChromatographyConfig = replace(
        cfg.chromatography,
        feed_mab_g_l=max(0.8, perf_res.mean_harvest_titer_g_l),
        feed_hcp_g_l=max(0.05, perf_res.mean_hcp_mg_l / 1000.0),
        feed_hmw_g_l=max(
            0.02,
            perf_res.mean_harvest_titer_g_l * (perf_res.mean_hmw_pct / 100.0),
        ),
    )
    chrom_res = run_pcc_chromatography(chrom_cfg)
    ebr.record_event(
        actor_id="OP_LINDA_04",
        role="OPERATOR",
        unit_op="PCC_CHROMATOGRAPHY",
        event_type="ELUTION_POOL_COMPLETE",
        payload={
            "pool_mab_g_l": round(chrom_res.pool_mab_g_l, 3),
            "mab_yield_pct": round(chrom_res.mab_yield_pct, 2),
            "hcp_lrv": round(chrom_res.hcp_lrv, 3),
            "dbc_10pct_g_l": round(chrom_res.dbc_10pct_g_l_resin, 2),
            "mass_balance_err_pct": round(chrom_res.mass_balance_error_pct, 5),
        },
        timestamp_utc="2026-12-28T10:15:00Z",
    )

    # 5. Viral nanofiltration & 3-stage UF/DF concentration-diafiltration
    # Scale feed volume from harvested mAb scaled by PCC capture yield
    pcc_recovered_mab_g = perf_res.total_mab_harvested_g * (chrom_res.mab_yield_pct / 100.0)
    uf_feed_conc = max(6.0, chrom_res.pool_mab_g_l)
    uf_feed_vol = max(12.0, min(120.0, pcc_recovered_mab_g / uf_feed_conc))
    filt_cfg: FiltrationConfig = replace(
        cfg.filtration,
        feed_volume_l=uf_feed_vol,
        feed_mab_g_l=uf_feed_conc,
        feed_hcp_mg_l=max(5.0, chrom_res.pool_hcp_mg_l),
        feed_hmw_pct=max(0.5, chrom_res.pool_hmw_pct),
    )
    filt_res = run_filtration_skid(filt_cfg)
    ebr.record_event(
        actor_id="OP_LINDA_04",
        role="OPERATOR",
        unit_op="VIRAL_UFDF",
        event_type="DRUG_SUBSTANCE_FORMULATED",
        payload={
            "viral_lrv": round(filt_res.viral_lrv, 3),
            "final_mab_g_l": round(filt_res.final_mab_g_l, 2),
            "final_salt_mm": round(filt_res.final_salt_mm, 2),
            "final_hmw_pct": round(filt_res.final_hmw_pct, 3),
            "step_yield_pct": round(filt_res.step_yield_pct, 2),
        },
        timestamp_utc="2026-12-28T12:00:00Z",
    )

    # 6. Sterile Lyophilization: classical baseline vs receding-horizon NMPC + PLC scan loop
    lyo_classical = run_lyophilization(cfg.lyophilization, control_mode="classical")
    if cfg.use_nmpc:
        lyo_active, mpc_solves = run_lyo_with_nmpc(cfg.lyophilization, cfg.mpc)
    else:
        lyo_active, mpc_solves = lyo_classical, 0

    cycle_saved_pct = (
        100.0
        * (lyo_classical.primary_drying_hours - lyo_active.primary_drying_hours)
        / max(lyo_classical.primary_drying_hours, 1e-9)
    )

    # Run closed-loop PLC OB1 scans supervising lyophilizer telemetry points
    plc_rt = VirtualPLCRuntime(plc_prog, scan_period_ms=100.0)
    n_samples_plc = min(20, lyo_active.time_hours.size)
    sample_indices = np.linspace(0, lyo_active.time_hours.size - 1, n_samples_plc, dtype=int)
    alarm_scans = 0
    for idx in sample_indices:
        edge_t = float(lyo_active.edge_ice_temp_c[idx])
        shelf_sp = float(lyo_active.shelf_temp_c[idx])
        temp_safe = edge_t <= (cfg.lyophilization.collapse_temp_c - 0.5)
        snap = plc_rt.step(
            {
                "ESTOP_OK": True,
                "DOOR_CLOSED": True,
                "GRADE_A_DP_OK": True,
                "CIP_CMD": False,
                "SIP_CMD": False,
                "VAC_CMD": True,
                "HEATER_CMD": True,
                "TRANSFER_CMD": False,
                "TEMP_SAFE": temp_safe,
                "CONDENSER_READY": True,
                "SHELF_SP_C": shelf_sp,
                "SHELF_PV_C": shelf_sp - 1.5,
            }
        )
        if int(snap.variables["ALARM_CODE"]) != 0:
            alarm_scans += 1

    plc_scan_summary = {
        "scans_executed": plc_rt.scan_count,
        "mpc_optimizations": mpc_solves,
        "alarm_scans": alarm_scans,
        "final_heater_duty_pct": round(float(plc_rt.variables["HEATER_DUTY_PCT"]), 2),
        "last_rung_states": dict(plc_rt.history[-1].rung_states),
        "last_variables": dict(plc_rt.history[-1].variables),
    }

    ebr.record_event(
        actor_id="AUTO_NMPC_LYO",
        role="SYSTEM",
        unit_op="LYOPHILIZER",
        event_type="FREEZE_DRYING_COMPLETE",
        payload={
            "control_mode": lyo_active.control_mode,
            "primary_drying_h": round(lyo_active.primary_drying_hours, 2),
            "classical_primary_h": round(lyo_classical.primary_drying_hours, 2),
            "cycle_saved_pct": round(cycle_saved_pct, 2),
            "min_collapse_margin_c": round(lyo_active.min_collapse_margin_c, 2),
            "final_moisture_pct": round(lyo_active.final_moisture_pct, 3),
            "water_mb_err_pct": round(lyo_active.water_mass_balance_error_pct, 5),
        },
        timestamp_utc="2026-12-28T16:30:00Z",
    )

    # 7. Inline PAT Raman NIPALS-PLS soft-sensor & multivariate SPC monitoring
    n_pat = 24
    pat_mab = np.interp(
        np.linspace(0, 1, n_pat),
        np.linspace(0, 1, perf_res.harvest_mab_g_l.size),
        perf_res.harvest_mab_g_l,
    )
    pat_lac = np.interp(
        np.linspace(0, 1, n_pat),
        np.linspace(0, 1, perf_res.lactate_mm.size),
        perf_res.lactate_mm,
    )
    pat_moist = np.interp(
        np.linspace(0, 1, n_pat),
        np.linspace(0, 1, lyo_active.residual_moisture_pct.size),
        lyo_active.residual_moisture_pct,
    )
    pat_summary = run_pat_inline_monitoring(
        pat_mab, pat_lac, pat_moist, seed=cfg.seed, inject_fault=False
    )
    ebr.record_event(
        actor_id="AUTO_PAT_RAMAN",
        role="SYSTEM",
        unit_op="PAT_SPECTROSCOPY",
        event_type="MULTIVARIATE_SPC_SUMMARY",
        payload={
            "pls_r2_mab": pat_summary["r2_mab"],
            "pls_rmse_mab_g_l": pat_summary["rmse_mab_g_l"],
            "q_alarm_count": pat_summary["q_alarm_count"],
            "t2_alarm_count": pat_summary["t2_alarm_count"],
        },
        timestamp_utc="2026-12-28T17:00:00Z",
    )

    # 8. Lot Genealogy DAG mass closure, DSCSA serialization, Cold-Chain MKT & EBR sign-off
    genealogy = LotGenealogyTracker()
    m_harv = perf_res.total_mab_harvested_g
    m_pcc_out = m_harv * (chrom_res.mab_yield_pct / 100.0)
    m_pcc_loss = m_harv - m_pcc_out
    m_uf_out = m_pcc_out * (filt_res.step_yield_pct / 100.0)
    m_uf_loss = m_pcc_out - m_uf_out
    lyo_fill_yield = 0.975
    m_vials_out = m_uf_out * lyo_fill_yield
    m_vials_loss = m_uf_out - m_vials_out

    genealogy.add_lot(f"{cfg.batch_id}-HRV", "ATF_PERFUSION", m_harv, 0.0)
    genealogy.add_lot(
        f"{cfg.batch_id}-PCC", "PCC_CAPTURE", m_pcc_out, m_pcc_loss, [f"{cfg.batch_id}-HRV"]
    )
    genealogy.add_lot(
        f"{cfg.batch_id}-DS", "VIRAL_UFDF", m_uf_out, m_uf_loss, [f"{cfg.batch_id}-PCC"]
    )
    genealogy.add_lot(
        f"{cfg.batch_id}-DP", "STERILE_LYO", m_vials_out, m_vials_loss, [f"{cfg.batch_id}-DS"]
    )
    reconciliation = genealogy.reconcile_mass_balance(tolerance_pct=0.5)

    dscsa_summary = build_dscsa_serialization_tree(
        gtin14=cfg.gtin14,
        lot_id=cfg.batch_id,
        expiry_yymmdd="281228",
        n_vials=cfg.lyophilization.n_vials,
    )

    cold_profile = replace(
        cfg.cold_chain,
        lot_id=cfg.batch_id,
        initial_hmw_pct=filt_res.final_hmw_pct,
    )
    cold_chain_summary = evaluate_cold_chain_stability(cold_profile, n_mc=300, seed=cfg.seed)

    ebr.record_event(
        actor_id="QA_MARCUS_12",
        role="QA_REVIEWER",
        unit_op="GMP_RELEASE",
        event_type="GENEALOGY_DSCSA_STABILITY_REVIEW",
        payload={
            "genealogy_reconciled": reconciliation["reconciled"],
            "dscsa_vials": dscsa_summary["total_vials"],
            "haynes_mkt_c": cold_chain_summary["haynes_mkt_c"],
            "cold_chain_disposition": cold_chain_summary["disposition"],
        },
        timestamp_utc="2026-12-28T18:00:00Z",
    )

    # Enforce 21 CFR Part 11 separation of duties across 3 distinct actors
    ebr.apply_electronic_signature("OPERATOR", "OP_LINDA_04", "Executed continuous batch")
    ebr.apply_electronic_signature("QA_REVIEWER", "QA_MARCUS_12", "Verified EBR, PAT & mass closure")
    ebr.apply_electronic_signature("QP_RELEASE", "QP_DR_CHEN_01", "Authorized final lot disposition")
    ebr_integrity = ebr.verify_integrity()
    ebr_integrity["genealogy"] = reconciliation

    # Final integrated QP disposition gating
    if (
        verif_report.passed
        and not lyo_active.collapse_violated
        and not lyo_active.choked_flow_violated
        and lyo_active.final_moisture_pct <= cfg.lyophilization.target_residual_moisture * 100.0 + 0.15
        and filt_res.viral_lrv >= 4.0
        and cold_chain_summary["disposition"] == DispositionStatus.RELEASE.value
    ):
        final_disp = DispositionStatus.RELEASE
    elif (
        not verif_report.passed
        or lyo_active.collapse_violated
        or cold_chain_summary["disposition"] == DispositionStatus.REJECT.value
    ):
        final_disp = DispositionStatus.REJECT
    else:
        final_disp = DispositionStatus.QUARANTINE

    overall_yield_pct = float(100.0 * m_vials_out / max(m_harv, 1e-9))

    telemetry_summary = {
        "batch_id": cfg.batch_id,
        "overall_yield_pct": round(overall_yield_pct, 2),
        "cycle_time_saved_pct": round(cycle_saved_pct, 2),
        "disposition": final_disp.value,
        "merkle_root": ebr_integrity["merkle_root"],
        "pallet_sscc18": dscsa_summary["pallet_sscc18"],
    }

    return CampaignResult(
        batch_id=cfg.batch_id,
        perfusion=perf_res,
        chromatography=chrom_res,
        filtration=filt_res,
        lyo_classical=lyo_classical,
        lyo_active=lyo_active,
        plc_verification=verif_report.to_dict(),
        plc_scan_summary=plc_scan_summary,
        isa88_summary=isa88_summary,
        pat_summary=pat_summary,
        gmp_audit=ebr_integrity,
        dscsa_summary=dscsa_summary,
        cold_chain_summary=cold_chain_summary,
        overall_yield_pct=overall_yield_pct,
        cycle_time_saved_pct=cycle_saved_pct,
        disposition=final_disp,
        telemetry_summary=telemetry_summary,
    )


def export_campaign_json(result: CampaignResult, output_path: Path) -> Path:
    """Write structured JSON telemetry summary of a campaign run to disk."""
    payload = {
        "batch_id": result.batch_id,
        "disposition": result.disposition.value,
        "overall_yield_pct": round(result.overall_yield_pct, 3),
        "cycle_time_saved_pct": round(result.cycle_time_saved_pct, 3),
        "perfusion": {
            "total_harvest_volume_l": round(result.perfusion.total_harvest_volume_l, 3),
            "total_mab_harvested_g": round(result.perfusion.total_mab_harvested_g, 3),
            "mean_harvest_titer_g_l": round(result.perfusion.mean_harvest_titer_g_l, 4),
            "mean_galactosylation_index": round(result.perfusion.mean_galactosylation_index, 4),
            "peak_tmp_bar": round(result.perfusion.peak_tmp_bar, 4),
            "mass_balance_error_pct": round(result.perfusion.mass_balance_error_pct, 6),
        },
        "chromatography": {
            "pool_mab_g_l": round(result.chromatography.pool_mab_g_l, 3),
            "mab_yield_pct": round(result.chromatography.mab_yield_pct, 3),
            "hcp_lrv": round(result.chromatography.hcp_lrv, 3),
            "dbc_10pct_g_l_resin": round(result.chromatography.dbc_10pct_g_l_resin, 3),
            "mass_balance_error_pct": round(result.chromatography.mass_balance_error_pct, 6),
        },
        "filtration": {
            "viral_lrv": round(result.filtration.viral_lrv, 3),
            "final_mab_g_l": round(result.filtration.final_mab_g_l, 3),
            "final_salt_mm": round(result.filtration.final_salt_mm, 3),
            "step_yield_pct": round(result.filtration.step_yield_pct, 3),
            "mass_balance_error_pct": round(result.filtration.mass_balance_error_pct, 6),
        },
        "lyophilization": {
            "classical_primary_h": round(result.lyo_classical.primary_drying_hours, 3),
            "active_primary_h": round(result.lyo_active.primary_drying_hours, 3),
            "min_collapse_margin_c": round(result.lyo_active.min_collapse_margin_c, 3),
            "final_moisture_pct": round(result.lyo_active.final_moisture_pct, 4),
            "water_mass_balance_error_pct": round(result.lyo_active.water_mass_balance_error_pct, 6),
        },
        "plc_verification": result.plc_verification,
        "isa88": {
            "final_state": result.isa88_summary["final_state"],
            "sip_f0_min": result.isa88_summary["sip"]["f0_minutes"],
        },
        "gmp_audit": result.gmp_audit,
        "dscsa": {
            "gtin14": result.dscsa_summary["gtin14"],
            "pallet_sscc18": result.dscsa_summary["pallet_sscc18"],
            "hierarchy_counts": result.dscsa_summary["hierarchy_counts"],
        },
        "cold_chain": result.cold_chain_summary,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def run_numerical_benchmarks() -> Dict[str, Any]:
    """Run PDE spatial grid convergence, conservation-law, and throughput benchmarks."""
    t0 = time.perf_counter()

    # 1. Chromatography PDE spatial grid convergence (N = 16, 32, 64) across breakthrough wave
    grid_rows: List[Dict[str, Any]] = []
    ref_cfg = ChromatographyConfig(n_cells=64, feed_mab_g_l=6.5, load_time_s=900.0)
    t_ref, c_ref, dbc_ref, err_ref = simulate_single_column_breakthrough(ref_cfg, duration_s=1600.0)
    for n_cells in (16, 32, 64):
        cfg_n = ChromatographyConfig(n_cells=n_cells, feed_mab_g_l=6.5, load_time_s=900.0)
        ts = time.perf_counter()
        t_n, c_n, dbc_n, err_n = simulate_single_column_breakthrough(cfg_n, duration_s=1600.0)
        elapsed_ms = (time.perf_counter() - ts) * 1000.0
        c_interp = np.interp(t_ref, t_n, c_n)
        l2_err = float(np.sqrt(np.mean((c_interp - c_ref) ** 2)))
        grid_rows.append(
            {
                "n_cells": n_cells,
                "dbc_10pct_g_l": round(dbc_n, 3),
                "l2_err_vs_64": round(l2_err, 5),
                "mass_balance_err_pct": round(err_n, 6),
                "runtime_ms": round(elapsed_ms, 2),
            }
        )
    del dbc_ref, err_ref

    # 2. Lyophilization time-step convergence (dt = 15, 5, 2 min)
    lyo_rows: List[Dict[str, Any]] = []
    lyo_ref = run_lyophilization(LyophilizationConfig(dt_min=2.0, n_vials=1000))
    for dt_min in (15.0, 5.0, 2.0):
        ts = time.perf_counter()
        res_l = run_lyophilization(LyophilizationConfig(dt_min=dt_min, n_vials=1000))
        elapsed_ms = (time.perf_counter() - ts) * 1000.0
        lyo_rows.append(
            {
                "dt_min": dt_min,
                "primary_h": round(res_l.primary_drying_hours, 3),
                "delta_vs_2min_h": round(
                    abs(res_l.primary_drying_hours - lyo_ref.primary_drying_hours), 3
                ),
                "water_mb_err_pct": round(res_l.water_mass_balance_error_pct, 6),
                "runtime_ms": round(elapsed_ms, 2),
            }
        )

    # 3. PLC exhaustive formal verification benchmark (2^10 = 1024 states)
    ts_plc = time.perf_counter()
    prog = compile_plc_program(DEFAULT_BIOPHARMA_ST, DEFAULT_BIOPHARMA_LADDER)
    verif = verify_safety_interlocks(prog, SAFETY_BOOLEAN_INPUTS)
    plc_ms = (time.perf_counter() - ts_plc) * 1000.0

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "chromatography_grid_convergence": grid_rows,
        "lyophilization_timestep_convergence": lyo_rows,
        "plc_formal_verification": {
            "states_checked": verif.states_checked,
            "invariants_checked": verif.invariants_checked,
            "passed": verif.passed,
            "runtime_ms": round(plc_ms, 2),
        },
        "total_benchmark_ms": round(total_ms, 2),
    }
