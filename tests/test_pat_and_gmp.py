"""Tests for PAT Raman NIPALS PCA/PLS, 21 CFR Part 11 Merkle EBR, DSCSA & Haynes MKT."""

from __future__ import annotations

import numpy as np
import pytest

from cryo_titer.gmp_compliance import (
    ElectronicBatchRecord,
    LotGenealogyTracker,
    build_dscsa_serialization_tree,
    compute_gs1_check_digit,
    compute_haynes_mkt_c,
    evaluate_cold_chain_stability,
    validate_gtin14,
)
from cryo_titer.models import (
    AuditTamperError,
    ColdChainProfile,
    CryoTiterError,
    DispositionStatus,
    MassBalanceError,
)
from cryo_titer.pat_analytics import (
    NIPALSPCAModel,
    NIPALSPLSModel,
    compute_ewma_monitor,
    generate_raman_spectra,
    preprocess_spectra_snv_savgol,
    run_pat_inline_monitoring,
)


def test_pat_raman_pls_soft_sensor_and_q_residual_fault_detection() -> None:
    mab = np.linspace(1.5, 4.5, 22)
    lac = np.linspace(4.0, 11.0, 22)
    moist = np.linspace(6.0, 0.9, 22)

    clean = run_pat_inline_monitoring(mab, lac, moist, seed=7, inject_fault=False)
    assert clean["r2_mab"] > 0.85
    assert clean["rmse_mab_g_l"] < 0.45

    faulty = run_pat_inline_monitoring(mab, lac, moist, seed=7, inject_fault=True)
    # Injected anomalous unfolding band must trigger Q-residual (SPE) alarm at midpoint
    assert faulty["q_alarm_count"] >= 1
    assert (mab.size // 2) in faulty["spc"].q_alarms
    assert faulty["q_max"] > clean["q_max"]


def test_nipals_pca_pls_and_ewma_primitives() -> None:
    rng = np.random.default_rng(19)
    mab = rng.uniform(1.0, 9.0, 40)
    lac = rng.uniform(1.0, 15.0, 40)
    moist = rng.uniform(0.5, 7.0, 40)
    _, raw = generate_raman_spectra(mab, lac, moist, seed=19)
    x = preprocess_spectra_snv_savgol(raw)

    pca = NIPALSPCAModel(n_components=3).fit(x)
    assert pca.t2_ucl > 0.0 and pca.q_ucl > 0.0
    assert float(np.sum(pca.explained_ratio)) > 0.50

    pls = NIPALSPLSModel(n_latent=4).fit(x[:30], np.column_stack([mab[:30], moist[:30]]))
    pred = pls.predict(x[30:])
    assert float(np.sqrt(np.mean((pred[:, 0] - mab[30:]) ** 2))) < 0.8

    # EWMA catches persistent positive drift
    drifted = np.concatenate([np.zeros(8), np.full(10, 4.0)])
    ewma = compute_ewma_monitor(drifted, target_mean=0.0, target_std=0.5)
    assert not ewma["in_control"]
    assert len(ewma["alarm_indices"]) >= 5


def test_ebr_merkle_proof_tamper_detection_and_separation_of_duties() -> None:
    ebr = ElectronicBatchRecord(batch_id="CT-EBR-01")
    e1 = ebr.record_event("OP_A", "OPERATOR", "PERF", "START", {"vcd": 42.1})
    e2 = ebr.record_event("OP_A", "OPERATOR", "PCC", "ELUTE", {"yield": 92.5})
    e3 = ebr.record_event("QA_B", "QA_REVIEWER", "LYO", "VERIFY", {"moisture": 0.72})

    root = ebr.compute_merkle_root()
    for idx, entry in enumerate([e1, e2, e3]):
        proof = ebr.generate_merkle_proof(idx)
        assert ebr.verify_merkle_proof(entry.entry_hash, proof, root)

    ebr.apply_electronic_signature("OPERATOR", "OP_A", "Executed")
    # Separation of duties: OP_A cannot also sign as QA_REVIEWER
    with pytest.raises(AuditTamperError):
        ebr.apply_electronic_signature("QA_REVIEWER", "OP_A", "Self-approved")

    ebr.apply_electronic_signature("QA_REVIEWER", "QA_B", "Reviewed")
    ebr.apply_electronic_signature("QP_RELEASE", "QP_C", "Released")
    ver = ebr.verify_integrity()
    assert ver["verified"]
    assert ver["entry_count"] == 3

    # Mutate payload post-signing -> must raise AuditTamperError
    ebr.entries[1].payload["yield"] = 99.9
    with pytest.raises(AuditTamperError):
        ebr.verify_integrity()


def test_lot_genealogy_mass_closure_and_failure_detection() -> None:
    gen = LotGenealogyTracker()
    gen.add_lot("L1", "PERFUSION", 500.0, 0.0)
    gen.add_lot("L2", "PCC", 460.0, 40.0, ["L1"])
    gen.add_lot("L3", "UFDF", 442.0, 18.0, ["L2"])
    rec = gen.reconcile_mass_balance(tolerance_pct=0.1)
    assert rec["reconciled"]
    assert rec["max_closure_error_pct"] == 0.0

    # Inject unaccounted 50 g loss -> raises MassBalanceError
    gen_bad = LotGenealogyTracker()
    gen_bad.add_lot("L1", "PERFUSION", 500.0, 0.0)
    gen_bad.add_lot("L2", "PCC", 400.0, 50.0, ["L1"])
    with pytest.raises(MassBalanceError):
        gen_bad.reconcile_mass_balance(tolerance_pct=1.0)


def test_gs1_dscsa_check_digit_and_aggregation() -> None:
    base13 = "0031234567890"
    cd = compute_gs1_check_digit(base13)
    gtin14 = base13 + cd
    assert validate_gtin14(gtin14)
    assert not validate_gtin14(base13 + str((int(cd) + 1) % 10))

    tree = build_dscsa_serialization_tree(gtin14, "LOT-26", "281228", n_vials=250)
    assert tree["total_vials"] == 250
    assert tree["total_cartons"] == 25
    assert tree["total_cases"] == 3
    assert len(tree["pallet_sscc18"]) == 18
    assert tree["sample_units"][0]["gs1_128"].startswith(f"(01){gtin14}(21)SN00000001")

    with pytest.raises(CryoTiterError):
        build_dscsa_serialization_tree("00312345678909", "LOT-26", "281228", n_vials=10)


def test_haynes_mkt_identity_and_cold_chain_excursion_disposition() -> None:
    # Exact mathematical identity: constant temperature T yields MKT == T
    t_const = np.full(10, 5.0)
    assert abs(compute_haynes_mkt_c(t_const) - 5.0) < 1e-9

    # Nonlinear Jensen inequality: MKT > arithmetic mean for non-constant temperatures
    t_mix = np.array([2.0, 28.0])
    assert compute_haynes_mkt_c(t_mix) > float(np.mean(t_mix))

    # Nominal cold storage -> RELEASE
    ok = evaluate_cold_chain_stability(
        ColdChainProfile(lot_id="OK-1", excursion_temp_c=8.0, excursion_hours=2.0),
        n_mc=200,
        seed=5,
    )
    assert ok["disposition"] == DispositionStatus.RELEASE.value
    assert ok["haynes_mkt_c"] <= 8.0

    # Severe 45 C tarmac excursion for 400 h -> REJECT with HMW > 5.0%
    bad = evaluate_cold_chain_stability(
        ColdChainProfile(lot_id="BAD-1", excursion_temp_c=45.0, excursion_hours=400.0),
        n_mc=200,
        seed=5,
    )
    assert bad["disposition"] == DispositionStatus.REJECT.value
    assert bad["hmw_after_pct"] > 5.0


def test_ebr_catches_broken_chain_forged_hmac_and_bad_merkle_proof() -> None:
    ebr = ElectronicBatchRecord(batch_id="CT-SEC-99")
    e1 = ebr.record_event("OP_1", "OPERATOR", "PERF", "E1", {"v": 1})
    e2 = ebr.record_event("OP_1", "OPERATOR", "PCC", "E2", {"v": 2})
    root = ebr.compute_merkle_root()
    proof = ebr.generate_merkle_proof(0)
    assert ebr.verify_merkle_proof(e1.entry_hash, proof, root)
    assert not ebr.verify_merkle_proof("f" * 64, proof, root)

    # Corrupt HMAC signature directly
    orig_sig = e2.signature_hmac
    e2.signature_hmac = "0" * 64
    with pytest.raises(AuditTamperError):
        ebr.verify_integrity()
    e2.signature_hmac = orig_sig

    # Corrupt previous-hash link
    e2.prev_hash = "a" * 64
    with pytest.raises(AuditTamperError):
        ebr.verify_integrity()


def test_genealogy_rejects_unknown_parent_lot() -> None:
    gen = LotGenealogyTracker()
    with pytest.raises(MassBalanceError):
        gen.add_lot("CHILD", "PCC", 100.0, 0.0, parents=["MISSING_PARENT"])
