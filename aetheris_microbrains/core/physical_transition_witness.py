"""Embodied Physical Transition Witness Verifier (`physical-witness/2`, `v0.58.0`).

Pure Python standard library (zero NumPy, zero bare `assert` statements; safe under `python -O -I -S`).
Closes Claim 3 (`physical_transition_observed`) in `effect-bundle/3` with:
  - Ed25519-signed MCAP v0 actuation flight-window receipt bound to `(slot_id, attempt_id, target_resource)`
  - >= 2 independent physical sensor lineages with distinct `calibration_digest` values
  - Zero tolerance for software/DB readback lineages masquerading as physical evidence
  - Bit-exact `#![no_std]` Rust/Python fixed-point verification of dwell continuity,
    non-frozen sensor delta (anti-replay), peak contact force, and plant-innovation residual.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .causal_effect_kernel import canonical_digest
from .evidence_provenance_kernel import EvidenceProvenanceKernel
from .native_rt_bridge import verify_physical_dwell_and_innovation_witness_py

NON_PHYSICAL_LINEAGES_V2: frozenset[str] = frozenset(
    {
        "orders_db",
        "receiver_receipt_readback",
        "database",
        "sql_readback",
        "software_receipt",
        "work_order_db",
        "llm_self_report",
        "controller_claim",
    }
)

_WITNESS_VERDICT_REASONS: Dict[int, str] = {
    0: "physical_witness_v2_verified",
    1: "physical_witness_sig_or_binding_invalid",
    2: "physical_witness_non_physical_lineage_rejected",
    3: "physical_witness_insufficient_independent_lineages",
    4: "physical_witness_dwell_incomplete",
    5: "physical_witness_pose_tolerance_breach",
    6: "physical_witness_frozen_sensor_replay",
    7: "physical_witness_force_overload",
    8: "physical_witness_plant_residual_breach",
}


def build_physical_witness_v2(
    *,
    slot_id: str,
    attempt_id: str,
    target_resource: str,
    actuation_start_tick: int,
    dwell_end_tick: int,
    dwell_ticks: int,
    min_dwell_ticks: int,
    max_pos_err_um: int,
    pos_tol_um: int,
    sensor_delta_um: int,
    min_sensor_delta_um: int,
    peak_force_mn: int,
    max_safe_force_mn: int,
    plant_residual_um: int,
    max_residual_um: int,
    lineages: Sequence[Mapping[str, Any]],
    mcap_summary_digest: str,
    signing_seed32: bytes,
    signer_principal: str = "workcell_flight_recorder",
    issued_at_ns: Optional[int] = None,
    ttl_ns: int = 3600_000_000_000,
) -> Dict[str, Any]:
    """Build an Ed25519-signed `physical-witness/2` envelope bound to a slot and MCAP window."""
    norm_lineages: List[Dict[str, Any]] = [
        {
            "sensor_lineage_id": str(item.get("sensor_lineage_id") or "").strip(),
            "modality": str(item.get("modality") or "").strip(),
            "calibration_digest": str(item.get("calibration_digest") or "").strip(),
            "sample_count": int(item.get("sample_count") or 0),
            "satisfied": bool(item.get("satisfied", False)),
        }
        for item in lineages
    ]
    window_payload: Dict[str, Any] = {
        "schema": "physical-witness/2",
        "slot_id": str(slot_id),
        "attempt_id": str(attempt_id),
        "target_resource": str(target_resource),
        "actuation_start_tick": int(actuation_start_tick),
        "dwell_end_tick": int(dwell_end_tick),
        "dwell_ticks": int(dwell_ticks),
        "min_dwell_ticks": int(min_dwell_ticks),
        "max_pos_err_um": int(max_pos_err_um),
        "pos_tol_um": int(pos_tol_um),
        "sensor_delta_um": int(sensor_delta_um),
        "min_sensor_delta_um": int(min_sensor_delta_um),
        "peak_force_mn": int(peak_force_mn),
        "max_safe_force_mn": int(max_safe_force_mn),
        "plant_residual_um": int(plant_residual_um),
        "max_residual_um": int(max_residual_um),
        "lineages": norm_lineages,
        "mcap_summary_digest": str(mcap_summary_digest),
    }
    receipt = EvidenceProvenanceKernel.mint_signed_receipt(
        receipt_kind="mcap_physical_actuation_window_v2",
        payload=window_payload,
        signer_principal=signer_principal,
        signing_seed32=signing_seed32,
        issued_at_ns=issued_at_ns,
        ttl_ns=ttl_ns,
    )
    out = dict(window_payload)
    out["mcap_flight_window_receipt"] = receipt
    out["witness_digest"] = canonical_digest(window_payload)
    return out


def verify_physical_witness_v2(
    witness: Any,
    *,
    expected_slot_id: str = "",
    expected_target_resource: str = "",
    trusted_pubkeys_hex: Sequence[str] = (),
    now_ns: Optional[int] = None,
    use_native: bool = True,
) -> Tuple[str, List[str]]:
    """Verify a `physical-witness/2` envelope and return Kleene verdict (`pass | fail | unknown`)."""
    if witness is None:
        return "unknown", ["physical_witness_missing"]
    if not isinstance(witness, Mapping) or witness.get("schema") != "physical-witness/2":
        return "fail", ["physical_witness_invalid_schema"]

    receipt = witness.get("mcap_flight_window_receipt")
    if not isinstance(receipt, Mapping):
        return "fail", ["physical_witness_missing_signed_receipt"]

    # Enforce Ed25519 verification against pinned pubkey(s) or embedded pubkey (tamper detection)
    pinned_keys = [str(k).strip().lower() for k in trusted_pubkeys_hex if str(k).strip()]
    if not pinned_keys:
        emb_pk = str(receipt.get("pubkey_hex") or "").strip().lower()
        if emb_pk:
            pinned_keys = [emb_pk]

    sig_check = EvidenceProvenanceKernel.verify_signed_receipt(
        receipt,
        expected_kind="mcap_physical_actuation_window_v2",
        trusted_pubkeys_hex=pinned_keys,
        now_ns=now_ns,
    )
    if not sig_check.get("ok"):
        return "fail", [f"physical_witness_sig_invalid:{sig_check.get('reason_code')}"]

    signed_payload = sig_check.get("payload") or {}
    # Reject any mismatch between top-level fields and the Ed25519-signed MCAP payload
    checked_fields = (
        "slot_id",
        "attempt_id",
        "target_resource",
        "actuation_start_tick",
        "dwell_end_tick",
        "dwell_ticks",
        "min_dwell_ticks",
        "max_pos_err_um",
        "pos_tol_um",
        "sensor_delta_um",
        "min_sensor_delta_um",
        "peak_force_mn",
        "max_safe_force_mn",
        "plant_residual_um",
        "max_residual_um",
        "mcap_summary_digest",
        "lineages",
    )
    for field in checked_fields:
        if witness.get(field) != signed_payload.get(field):
            return "fail", [f"physical_witness_tampered_field:{field}"]

    slot_ok = (not expected_slot_id) or (str(witness.get("slot_id") or "") == str(expected_slot_id))
    target_ok = (not expected_target_resource) or (
        str(witness.get("target_resource") or "") == str(expected_target_resource)
    )
    attempt_ok = bool(str(witness.get("attempt_id") or "").strip())
    slot_and_attempt_bound = bool(slot_ok and target_ok and attempt_ok)

    lineages = witness.get("lineages") or ()
    phys_mask = 0
    sw_mask = 0
    cal_set: set[str] = set()
    phys_idx = 0
    sw_idx = 0
    unsatisfied_phys = False
    for item in lineages:
        if not isinstance(item, Mapping):
            continue
        lid = str(item.get("sensor_lineage_id") or "").strip().lower()
        cal = str(item.get("calibration_digest") or "").strip()
        sc = int(item.get("sample_count") or 0)
        sat = bool(item.get("satisfied", False))
        if not lid:
            continue
        if lid in NON_PHYSICAL_LINEAGES_V2 or lid.endswith("_db"):
            sw_mask |= 1 << min(sw_idx, 7)
            sw_idx += 1
            continue
        if not sat:
            unsatisfied_phys = True
        if sat and sc > 0:
            phys_mask |= 1 << min(phys_idx, 7)
            phys_idx += 1
            if cal:
                cal_set.add(cal)

    def _safe_int(val: Any, default: int = -1) -> int:
        if isinstance(val, bool) or val is None:
            return default
        if isinstance(val, float) and not math.isfinite(val):
            return default
        try:
            return int(val)
        except (TypeError, ValueError):
            return default

    verdict, _flags = verify_physical_dwell_and_innovation_witness_py(
        mcap_sig_valid=True,
        slot_and_attempt_bound=slot_and_attempt_bound,
        physical_lineage_mask=phys_mask,
        software_lineage_mask=sw_mask,
        distinct_calibrations=len(cal_set),
        dwell_ticks=_safe_int(witness.get("dwell_ticks"), 0),
        min_dwell_ticks=_safe_int(witness.get("min_dwell_ticks"), 50),
        max_pos_err_um=_safe_int(witness.get("max_pos_err_um"), -1),
        pos_tol_um=_safe_int(witness.get("pos_tol_um"), -1),
        sensor_delta_um=_safe_int(witness.get("sensor_delta_um"), 0),
        min_sensor_delta_um=_safe_int(witness.get("min_sensor_delta_um"), 0),
        peak_force_mn=_safe_int(witness.get("peak_force_mn"), -1),
        max_safe_force_mn=_safe_int(witness.get("max_safe_force_mn"), 0),
        plant_residual_um=_safe_int(witness.get("plant_residual_um"), -1),
        max_residual_um=_safe_int(witness.get("max_residual_um"), -1),
        use_native=use_native,
    )
    if verdict == 0 and not unsatisfied_phys:
        return "pass", []
    if unsatisfied_phys and verdict == 0:
        return "fail", ["physical_witness_lineage_unsatisfied"]
    return "fail", [_WITNESS_VERDICT_REASONS.get(int(verdict), f"physical_witness_failed:{verdict}")]


__all__ = [
    "NON_PHYSICAL_LINEAGES_V2",
    "build_physical_witness_v2",
    "verify_physical_witness_v2",
]
