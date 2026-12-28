"""FDA 21 CFR Part 11 Merkle EBR, Lot Genealogy, GS1 DSCSA & Haynes MKT Cold-Chain.

Implements four regulated GMP pharmaceutical quality and traceability systems:
    1. Electronic Batch Record (EBR) complying with 21 CFR Part 11 & ALCOA+:
       - Append-only SHA-256 hash chain (prev_hash -> entry_hash)
       - Binary SHA-256 Merkle tree root & cryptographic inclusion proofs
       - Role-scoped HMAC-SHA256 electronic signatures enforcing separation of
         duties (OPERATOR != QA_REVIEWER != QP_RELEASE)
       - Full tamper-detection audit verifying zero altered/deleted entries.
    2. Lot Genealogy DAG & Mass-Balance Reconciliation:
       Tracks upstream perfusion harvest -> PCC capture pool -> viral/UFDF drug
       substance -> lyophilized sterile vials with unit-step mass closure checks.
    3. GS1 DSCSA Unit-Level Serialization & Packaging Aggregation:
       Generates and verifies GS1 GTIN-14 Mod-10 check digits, GS1-128 AI strings
       ``(01)GTIN(21)SERIAL(17)YYMMDD(10)LOT``, SGTIN-96 EPC URIs, and 4-tier
       parent-child aggregation (Vial -> Carton -> Case -> Pallet).
    4. Haynes Mean Kinetic Temperature (MKT) & Arrhenius Cold-Chain Stability:
       Integrates multi-pathway IgG1 degradation (HMW aggregation + Asn deamidation)
       across refrigerated storage + thermal excursion profiles with Monte Carlo
       shelf-life uncertainty quantification and automated QP lot disposition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from cryo_titer.models import (
    AuditTamperError,
    ColdChainProfile,
    CryoTiterError,
    DispositionStatus,
    KELVIN_OFFSET,
    MassBalanceError,
    R_GAS_J_MOL_K,
)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# 1. FDA 21 CFR Part 11 Cryptographic EBR & Merkle Tree
# ---------------------------------------------------------------------------

@dataclass
class AuditEntry:
    """Single ALCOA+ immutable electronic batch record event."""

    sequence: int
    timestamp_utc: str
    actor_id: str
    role: str
    unit_op: str
    event_type: str
    payload: Dict[str, Any]
    prev_hash: str
    entry_hash: str
    signature_hmac: str


class ElectronicBatchRecord:
    """Append-only SHA-256 hash-chained and Merkle-indexed GMP batch record."""

    def __init__(self, batch_id: str, signing_key: str = "CRYOTITER-GMP-DEMO-KEY") -> None:
        self.batch_id = batch_id
        self._signing_key = signing_key.encode("utf-8")
        self.entries: List[AuditEntry] = []
        self.signatures: Dict[str, Dict[str, str]] = {}

    def _compute_entry_hash(
        self,
        sequence: int,
        timestamp_utc: str,
        actor_id: str,
        role: str,
        unit_op: str,
        event_type: str,
        payload: Dict[str, Any],
        prev_hash: str,
    ) -> str:
        canonical = json.dumps(
            {
                "batch_id": self.batch_id,
                "sequence": sequence,
                "timestamp_utc": timestamp_utc,
                "actor_id": actor_id,
                "role": role,
                "unit_op": unit_op,
                "event_type": event_type,
                "payload": payload,
                "prev_hash": prev_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return _sha256_hex(canonical)

    def _sign_digest(self, actor_id: str, role: str, digest_hex: str) -> str:
        msg = f"{actor_id}|{role}|{digest_hex}".encode("utf-8")
        return hmac.new(self._signing_key, msg, hashlib.sha256).hexdigest()

    def record_event(
        self,
        actor_id: str,
        role: str,
        unit_op: str,
        event_type: str,
        payload: Dict[str, Any],
        timestamp_utc: str = "2026-12-28T07:00:00Z",
    ) -> AuditEntry:
        """Append a signed, hash-chained ALCOA+ event to the batch record."""
        seq = len(self.entries) + 1
        prev_hash = self.entries[-1].entry_hash if self.entries else ("0" * 64)
        entry_hash = self._compute_entry_hash(
            seq, timestamp_utc, actor_id, role, unit_op, event_type, payload, prev_hash
        )
        sig = self._sign_digest(actor_id, role, entry_hash)
        entry = AuditEntry(
            sequence=seq,
            timestamp_utc=timestamp_utc,
            actor_id=actor_id,
            role=role,
            unit_op=unit_op,
            event_type=event_type,
            payload=dict(payload),
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            signature_hmac=sig,
        )
        self.entries.append(entry)
        return entry

    def compute_merkle_root(self) -> str:
        """Compute canonical binary SHA-256 Merkle root over all recorded entries."""
        if not self.entries:
            return _sha256_hex(b"EMPTY-EBR")
        level = [e.entry_hash for e in self.entries]
        while len(level) > 1:
            if len(level) % 2 == 1:
                level.append(level[-1])
            next_level: List[str] = []
            for i in range(0, len(level), 2):
                combined = (level[i] + level[i + 1]).encode("utf-8")
                next_level.append(_sha256_hex(combined))
            level = next_level
        return level[0]

    def generate_merkle_proof(self, index: int) -> List[Tuple[str, str]]:
        """Generate Merkle inclusion proof ``[(side, sibling_hash), ...]`` for entry index."""
        if index < 0 or index >= len(self.entries):
            raise CryoTiterError(f"Merkle proof index {index} out of range.")
        level = [e.entry_hash for e in self.entries]
        proof: List[Tuple[str, str]] = []
        idx = index
        while len(level) > 1:
            if len(level) % 2 == 1:
                level.append(level[-1])
            if idx % 2 == 0:
                proof.append(("R", level[idx + 1]))
            else:
                proof.append(("L", level[idx - 1]))
            next_level: List[str] = []
            for i in range(0, len(level), 2):
                next_level.append(_sha256_hex((level[i] + level[i + 1]).encode("utf-8")))
            level = next_level
            idx //= 2
        return proof

    @staticmethod
    def verify_merkle_proof(
        leaf_hash: str,
        proof: List[Tuple[str, str]],
        expected_root: str,
    ) -> bool:
        """Verify cryptographic inclusion of ``leaf_hash`` under ``expected_root``."""
        cur = leaf_hash
        for side, sibling in proof:
            if side == "R":
                cur = _sha256_hex((cur + sibling).encode("utf-8"))
            else:
                cur = _sha256_hex((sibling + cur).encode("utf-8"))
        return hmac.compare_digest(cur, expected_root)

    def apply_electronic_signature(
        self,
        role: str,
        actor_id: str,
        meaning: str,
    ) -> Dict[str, str]:
        """Apply 21 CFR Part 11 role-scoped electronic signature with separation of duties."""
        valid_roles = {"OPERATOR", "QA_REVIEWER", "QP_RELEASE"}
        if role not in valid_roles:
            raise CryoTiterError(f"Unsupported GMP signing role '{role}'.")
        # Separation of duties: QA_REVIEWER and QP_RELEASE cannot be the same actor as OPERATOR
        for existing_role, meta in self.signatures.items():
            if existing_role != role and meta["actor_id"] == actor_id:
                raise AuditTamperError(
                    f"Separation-of-duties violation: actor '{actor_id}' "
                    f"already signed as '{existing_role}'."
                )
        root = self.compute_merkle_root()
        sig = self._sign_digest(actor_id, role, f"{root}|{meaning}")
        sig_record = {
            "role": role,
            "actor_id": actor_id,
            "meaning": meaning,
            "merkle_root": root,
            "signature_hmac": sig,
        }
        self.signatures[role] = sig_record
        return sig_record

    def verify_integrity(self) -> Dict[str, Any]:
        """Verify entire hash chain, entry signatures, Merkle proofs, and release signatures."""
        expected_prev = "0" * 64
        for idx, entry in enumerate(self.entries):
            if entry.sequence != idx + 1:
                raise AuditTamperError(f"Broken EBR sequence numbering at index {idx}.")
            if entry.prev_hash != expected_prev:
                raise AuditTamperError(f"Broken hash chain link at sequence {entry.sequence}.")
            recomputed = self._compute_entry_hash(
                entry.sequence,
                entry.timestamp_utc,
                entry.actor_id,
                entry.role,
                entry.unit_op,
                entry.event_type,
                entry.payload,
                entry.prev_hash,
            )
            if not hmac.compare_digest(recomputed, entry.entry_hash):
                raise AuditTamperError(
                    f"Tampering detected in EBR entry {entry.sequence} ({entry.unit_op})."
                )
            expected_sig = self._sign_digest(entry.actor_id, entry.role, entry.entry_hash)
            if not hmac.compare_digest(expected_sig, entry.signature_hmac):
                raise AuditTamperError(f"Forged HMAC signature at sequence {entry.sequence}.")
            expected_prev = entry.entry_hash

        root = self.compute_merkle_root()
        if self.entries:
            proof_last = self.generate_merkle_proof(len(self.entries) - 1)
            if not self.verify_merkle_proof(self.entries[-1].entry_hash, proof_last, root):
                raise AuditTamperError("Merkle inclusion proof failed for tail EBR entry.")

        for role, meta in self.signatures.items():
            if not hmac.compare_digest(meta["merkle_root"], root):
                raise AuditTamperError(
                    f"Release signature '{role}' root mismatch (record modified post-signing)."
                )
            exp = self._sign_digest(meta["actor_id"], role, f"{root}|{meta['meaning']}")
            if not hmac.compare_digest(exp, meta["signature_hmac"]):
                raise AuditTamperError(f"Invalid release electronic signature for role '{role}'.")

        return {
            "batch_id": self.batch_id,
            "verified": True,
            "entry_count": len(self.entries),
            "merkle_root": root,
            "signed_roles": sorted(self.signatures.keys()),
        }


# ---------------------------------------------------------------------------
# 2. Lot Genealogy DAG & Mass-Balance Reconciliation
# ---------------------------------------------------------------------------

@dataclass
class LotNode:
    """Material lot vertex in the pharmaceutical manufacturing genealogy DAG."""

    lot_id: str
    stage: str
    mass_mab_g: float
    waste_or_loss_g: float
    parents: List[str] = field(default_factory=list)


class LotGenealogyTracker:
    """Directed Acyclic Graph tracking material lots and step-wise mAb mass closure."""

    def __init__(self) -> None:
        self.nodes: Dict[str, LotNode] = {}

    def add_lot(
        self,
        lot_id: str,
        stage: str,
        mass_mab_g: float,
        waste_or_loss_g: float = 0.0,
        parents: Optional[List[str]] = None,
    ) -> LotNode:
        parent_list = list(parents or [])
        for p_id in parent_list:
            if p_id not in self.nodes:
                raise MassBalanceError(f"Unknown parent lot '{p_id}' referenced by '{lot_id}'.")
        node = LotNode(
            lot_id=lot_id,
            stage=stage,
            mass_mab_g=float(mass_mab_g),
            waste_or_loss_g=float(waste_or_loss_g),
            parents=parent_list,
        )
        self.nodes[lot_id] = node
        return node

    def reconcile_mass_balance(self, tolerance_pct: float = 1.5) -> Dict[str, Any]:
        """Check ``mass_out + loss == sum(parent_mass)`` for every derived lot."""
        checks: List[Dict[str, Any]] = []
        max_err = 0.0
        for lot in self.nodes.values():
            if not lot.parents:
                continue
            in_mass = sum(self.nodes[p].mass_mab_g for p in lot.parents)
            out_total = lot.mass_mab_g + lot.waste_or_loss_g
            err_pct = 100.0 * abs(out_total - in_mass) / max(in_mass, 1e-9)
            max_err = max(max_err, err_pct)
            checks.append(
                {
                    "lot_id": lot.lot_id,
                    "stage": lot.stage,
                    "input_g": round(in_mass, 3),
                    "output_g": round(lot.mass_mab_g, 3),
                    "loss_g": round(lot.waste_or_loss_g, 3),
                    "closure_error_pct": round(err_pct, 4),
                    "closed": err_pct <= tolerance_pct,
                }
            )
            if err_pct > tolerance_pct:
                raise MassBalanceError(
                    f"Genealogy mass-balance failure at '{lot.lot_id}': "
                    f"{err_pct:.2f}% > {tolerance_pct}%"
                )
        return {
            "lot_count": len(self.nodes),
            "reconciled": True,
            "max_closure_error_pct": round(max_err, 4),
            "stage_checks": checks,
        }


# ---------------------------------------------------------------------------
# 3. GS1 DSCSA Unit Serialization & Aggregation Hierarchy
# ---------------------------------------------------------------------------

def compute_gs1_check_digit(digits_without_check: str) -> str:
    """Compute standard GS1 Mod-10 check digit for GTIN-14 / SSCC-18 strings."""
    if not digits_without_check.isdigit():
        raise CryoTiterError("GS1 identifier base must contain numeric digits only.")
    total = 0
    for idx, ch in enumerate(reversed(digits_without_check)):
        weight = 3 if idx % 2 == 0 else 1
        total += int(ch) * weight
    return str((10 - (total % 10)) % 10)


def validate_gtin14(gtin14: str) -> bool:
    """Return True iff ``gtin14`` is 14 digits with a valid GS1 Mod-10 check digit."""
    if len(gtin14) != 14 or not gtin14.isdigit():
        return False
    return compute_gs1_check_digit(gtin14[:-1]) == gtin14[-1]


def build_dscsa_serialization_tree(
    gtin14: str,
    lot_id: str,
    expiry_yymmdd: str,
    n_vials: int,
    vials_per_carton: int = 10,
    cartons_per_case: int = 10,
) -> Dict[str, Any]:
    """Generate DSCSA serialized units (GS1-128 + SGTIN-96 URI) and 4-tier aggregation."""
    if not validate_gtin14(gtin14):
        # Auto-correct check digit only if caller explicitly wants valid GTIN; here enforce strictness
        raise CryoTiterError(f"Invalid GS1 GTIN-14 check digit: '{gtin14}'")
    if n_vials <= 0:
        raise CryoTiterError("DSCSA serialization requires at least 1 vial.")

    company_prefix = gtin14[1:8]
    item_ref = gtin14[0] + gtin14[8:13]
    sample_vials: List[Dict[str, str]] = []
    n_preview = min(n_vials, 12)
    for i in range(1, n_preview + 1):
        serial = f"SN{i:08d}"
        gs1_128 = f"(01){gtin14}(21){serial}(17){expiry_yymmdd}(10){lot_id}"
        sgtin_uri = f"urn:epc:id:sgtin:{company_prefix}.{item_ref}.{i:08d}"
        sample_vials.append({"serial": serial, "gs1_128": gs1_128, "sgtin_uri": sgtin_uri})

    n_cartons = int(np.ceil(n_vials / max(vials_per_carton, 1)))
    n_cases = int(np.ceil(n_cartons / max(cartons_per_case, 1)))
    sscc_base = f"0{company_prefix}{abs(hash(lot_id)) % 1000000000:09d}"[:17]
    pallet_sscc = sscc_base + compute_gs1_check_digit(sscc_base)

    return {
        "gtin14": gtin14,
        "gtin14_valid": True,
        "lot_id": lot_id,
        "expiry_yymmdd": expiry_yymmdd,
        "total_vials": n_vials,
        "total_cartons": n_cartons,
        "total_cases": n_cases,
        "total_pallets": 1,
        "pallet_sscc18": pallet_sscc,
        "sample_units": sample_vials,
        "hierarchy_counts": {
            "pallet": 1,
            "cases": n_cases,
            "cartons": n_cartons,
            "vials": n_vials,
        },
    }


# ---------------------------------------------------------------------------
# 4. Haynes Mean Kinetic Temperature (MKT) & Arrhenius Cold-Chain Stability
# ---------------------------------------------------------------------------

def compute_haynes_mkt_c(
    temps_c: np.ndarray,
    delta_h_kj_mol: float = 83.144,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Compute USP <1079> Haynes Mean Kinetic Temperature (MKT) [degC].

    Formula:
        T_K = (Delta_H / R) / (-ln(sum_i w_i * exp(-Delta_H / (R * T_i))))
    """
    if temps_c.size == 0:
        raise CryoTiterError("Temperature array for Haynes MKT cannot be empty.")
    t_k = np.asarray(temps_c, dtype=np.float64) + KELVIN_OFFSET
    if np.any(t_k <= 0.0):
        raise CryoTiterError("Temperatures must be above absolute zero.")
    w = (
        np.full(t_k.shape, 1.0 / t_k.size, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64) / float(np.sum(weights))
    )
    ea_over_r = (delta_h_kj_mol * 1000.0) / R_GAS_J_MOL_K
    # Log-sum-exp stabilization for extreme temperatures
    exponents = -ea_over_r / t_k
    max_exp = float(np.max(exponents))
    mean_exp = max_exp + float(np.log(np.sum(w * np.exp(exponents - max_exp))))
    mkt_k = ea_over_r / (-mean_exp)
    return float(mkt_k - KELVIN_OFFSET)


def evaluate_cold_chain_stability(
    profile: ColdChainProfile,
    n_mc: int = 300,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate cold-chain MKT, multi-pathway Arrhenius degradation, and Monte Carlo shelf life."""
    temps = np.array([profile.nominal_temp_c, profile.excursion_temp_c], dtype=np.float64)
    durations = np.array([profile.storage_hours, profile.excursion_hours], dtype=np.float64)
    mkt_c = compute_haynes_mkt_c(temps, profile.activation_energy_kj_mol, weights=durations)

    ea_j = profile.activation_energy_kj_mol * 1000.0
    t_ref_k = profile.ref_temp_c + KELVIN_OFFSET

    def accel_factor(temp_c: float) -> float:
        t_k = temp_c + KELVIN_OFFSET
        return float(np.exp((ea_j / R_GAS_J_MOL_K) * (1.0 / t_ref_k - 1.0 / t_k)))

    eq_days_storage = (profile.storage_hours / 24.0) * accel_factor(profile.nominal_temp_c)
    eq_days_excursion = (profile.excursion_hours / 24.0) * accel_factor(profile.excursion_temp_c)
    total_eq_days = eq_days_storage + eq_days_excursion

    # Deterministic HMW aggregation + deamidation progression
    hmw_after = profile.initial_hmw_pct + (profile.agg_k_ref_per_day * 100.0) * total_eq_days
    deam_pct = (profile.deam_k_ref_per_day * 100.0) * total_eq_days
    remaining_hmw_budget = max(0.0, profile.max_hmw_limit_pct - hmw_after)
    rem_shelf_months = (remaining_hmw_budget / max(profile.agg_k_ref_per_day * 100.0, 1e-9)) / 30.4375

    # Monte Carlo UQ over activation energy (+-6%) & aggregation rate (+-12%)
    rng = np.random.default_rng(seed)
    ea_samples = rng.normal(ea_j, 0.06 * ea_j, size=n_mc)
    k_samples = np.maximum(
        1e-6,
        rng.normal(profile.agg_k_ref_per_day, 0.12 * profile.agg_k_ref_per_day, size=n_mc),
    )
    t_exc_k = profile.excursion_temp_c + KELVIN_OFFSET
    t_nom_k = profile.nominal_temp_c + KELVIN_OFFSET
    af_nom = np.exp((ea_samples / R_GAS_J_MOL_K) * (1.0 / t_ref_k - 1.0 / t_nom_k))
    af_exc = np.exp((ea_samples / R_GAS_J_MOL_K) * (1.0 / t_ref_k - 1.0 / t_exc_k))
    eq_days_mc = (profile.storage_hours / 24.0) * af_nom + (profile.excursion_hours / 24.0) * af_exc
    hmw_mc = profile.initial_hmw_pct + (k_samples * 100.0) * eq_days_mc
    rem_months_mc = np.maximum(
        0.0,
        (profile.max_hmw_limit_pct - hmw_mc) / np.maximum(k_samples * 100.0, 1e-9) / 30.4375,
    )

    p05_months = float(np.percentile(rem_months_mc, 5))
    p50_months = float(np.percentile(rem_months_mc, 50))
    p95_months = float(np.percentile(rem_months_mc, 95))

    # Automated QP disposition criteria
    if (
        mkt_c <= 8.0
        and hmw_after < profile.max_hmw_limit_pct
        and p05_months >= 0.70 * profile.target_shelf_life_months
    ):
        disposition = DispositionStatus.RELEASE
    elif hmw_after < profile.max_hmw_limit_pct and p05_months >= 6.0:
        disposition = DispositionStatus.QUARANTINE
    else:
        disposition = DispositionStatus.REJECT

    return {
        "lot_id": profile.lot_id,
        "haynes_mkt_c": round(mkt_c, 3),
        "equivalent_5c_days": round(total_eq_days, 2),
        "excursion_equiv_days": round(eq_days_excursion, 2),
        "hmw_after_pct": round(hmw_after, 3),
        "deamidation_pct": round(deam_pct, 3),
        "remaining_shelf_life_months": round(rem_shelf_months, 2),
        "mc_shelf_life_p05_months": round(p05_months, 2),
        "mc_shelf_life_p50_months": round(p50_months, 2),
        "mc_shelf_life_p95_months": round(p95_months, 2),
        "disposition": disposition.value,
    }
