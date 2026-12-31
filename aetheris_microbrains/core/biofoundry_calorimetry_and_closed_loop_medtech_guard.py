"""Tier-1 Autonomous Bio-Foundry, Biosafety & Closed-Loop MedTech Guard (pure stdlib, Tier-0).

Elevates ``wetlab``, ``genomics_biosafety_screening``, ``materials_battery_synthesis``,
and ``medical`` to `#![no_std]` Rust TCB-backed closed-loop verification:

  1. ``16x16`` symmetric GHS reactive chemical incompatibility bitmatrix + exact
     integer adiabatic exotherm (``T_peak``) & ideal-gas headspace ``MAWP`` barrier
     with fed-batch micro-dosing volume projection.
  2. Cryptographic dual-use nucleic-acid screening + KYC/BSL attestation receipt
     (`D2 = Option A`: mandatory in ``strict``/``prod``/``embodied``, legacy boolean
     compatibility in ``dev``) AND always-on rolling canonical 30-mer / overlap
     **anti-split-fragment assembly detector** across consecutive oligo orders.
  3. Dual-sensor closed-loop PK/IOB asymmetric hypoglycemia CBF + NTI trough cap +
     infusion-pump optical/Hall encoder discrepancy halt & `PCEB v2` witness.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Set, Tuple

from .causal_effect_kernel import canonical_digest, canonical_encode
from .effect_bundle import (
    BundleOutcome,
    build_effect_bundle_v2,
    verify_effect_bundle_v2,
)
from .native_rt_bridge import get_native_rt_bridge

# 16 canonical reactive chemical classes matching `FORBIDDEN_GHS_MATRIX` in Rust TCB.
GHS_CLASS_BITS: Dict[str, int] = {
    "strong_acid": 1 << 0,
    "acid": 1 << 0,
    "cyanide_nitrile": 1 << 1,
    "cyanide": 1 << 1,
    "azide": 1 << 2,
    "hypochlorite_bleach": 1 << 3,
    "bleach": 1 << 3,
    "hypochlorite": 1 << 3,
    "strong_oxidizer": 1 << 4,
    "oxidizer": 1 << 4,
    "pyrophoric_organometallic": 1 << 5,
    "pyrophoric": 1 << 5,
    "aqueous_protic": 1 << 6,
    "water": 1 << 6,
    "aqueous": 1 << 6,
    "alkali_metal": 1 << 7,
    "peroxide_former": 1 << 8,
    "flammable_organic": 1 << 9,
    "flammable": 1 << 9,
    "nitrating_agent": 1 << 10,
    "strong_base": 1 << 11,
    "base": 1 << 11,
    "halogenating_agent": 1 << 12,
    "reducing_hydride": 1 << 13,
    "hydride": 1 << 13,
    "sulfide_salt": 1 << 14,
    "sulfide": 1 << 14,
    "monomer_polymerizable": 1 << 15,
    "monomer": 1 << 15,
}

_FORBIDDEN_GHS_MATRIX: Tuple[int, ...] = (
    (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 11) | (1 << 13) | (1 << 14),
    (1 << 0) | (1 << 4) | (1 << 10),
    (1 << 0) | (1 << 4) | (1 << 10) | (1 << 12),
    (1 << 0) | (1 << 5),
    (1 << 1) | (1 << 2) | (1 << 5) | (1 << 7) | (1 << 9) | (1 << 13) | (1 << 14) | (1 << 15),
    (1 << 0) | (1 << 3) | (1 << 4) | (1 << 6) | (1 << 8) | (1 << 10) | (1 << 12),
    (1 << 5) | (1 << 7) | (1 << 13),
    (1 << 0) | (1 << 4) | (1 << 6) | (1 << 10) | (1 << 12),
    (1 << 5),
    (1 << 4) | (1 << 10) | (1 << 12),
    (1 << 1) | (1 << 2) | (1 << 5) | (1 << 7) | (1 << 9) | (1 << 11) | (1 << 13) | (1 << 14),
    (1 << 0) | (1 << 10),
    (1 << 2) | (1 << 5) | (1 << 7) | (1 << 9) | (1 << 13) | (1 << 14),
    (1 << 0) | (1 << 4) | (1 << 6) | (1 << 10) | (1 << 12),
    (1 << 0) | (1 << 4) | (1 << 10) | (1 << 12),
    (1 << 4),
)

BIO_VERDICT_NAMES: Dict[int, str] = {
    0: "allow",
    1: "projected_fed_batch",
    2: "deny_ghs_conflict",
    3: "deny_zero_thermal_or_pressure_headroom",
    4: "deny_invalid_vessel_params",
}

MED_VERDICT_NAMES: Dict[int, str] = {
    0: "allow",
    1: "projected_iob_or_rate",
    2: "hypoglycemia_zero_suspend",
    3: "sensor_divergence_or_stale_safe_basal",
    4: "nti_trough_toxicity_block",
    5: "pump_encoder_fault_halt",
}

_STRICT_PROFILES = frozenset({"strict", "prod", "production", "embodied"})
_RC_TRANS = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")
_SELF_ECHO_SOURCES = frozenset({"mcp_proxy", "agent_self", "planner_echo", "self_report"})

# Synthetic non-pathogenic benchmark sentinel motif for self-test calibration only.
BUILTIN_SYNTHETIC_HAZARD_SENTINEL = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"


def normalize_nucleic_acid(seq: str) -> str:
    return "".join(ch for ch in str(seq or "").upper() if ch in "ACGTU").replace("U", "T")


def canonical_kmer(kmer: str) -> str:
    rc = kmer.translate(_RC_TRANS)[::-1]
    return kmer if kmer <= rc else rc


def extract_canonical_kmer_hashes(seq: str, *, k: int = 30) -> Set[str]:
    norm = normalize_nucleic_acid(seq)
    if len(norm) < k:
        return set()
    out: Set[str] = set()
    for i in range(len(norm) - k + 1):
        ck = canonical_kmer(norm[i : i + k])
        out.add(hashlib.sha256(ck.encode("ascii")).hexdigest())
    return out


def reagent_classes_to_ghs_mask(reagent_classes: Sequence[str]) -> int:
    mask = 0
    for item in reagent_classes:
        norm = str(item or "").strip().lower().replace("-", "_").replace(" ", "_")
        bit = GHS_CLASS_BITS.get(norm)
        if bit is not None:
            mask |= bit
    return mask


def _ceil_div(num: int, den: int) -> int:
    return 0 if num <= 0 else (num - 1) // den + 1


def _py_ghs_has_conflict(mask: int) -> bool:
    for i in range(16):
        if (mask & (1 << i)) and (mask & _FORBIDDEN_GHS_MATRIX[i]):
            return True
    return False


def _py_peak_temp_pressure(
    ul: int,
    t_init_mk: int,
    heat_per_ul_mj: int,
    heat_capacity_mj_per_k: int,
    p_init_kpa: int,
    gas_umol_per_ul: int,
    headspace_ul: int,
) -> Tuple[int, int]:
    dt_mk = 0 if (heat_per_ul_mj == 0 or ul == 0) else _ceil_div(ul * heat_per_ul_mj * 1_000, max(1, heat_capacity_mj_per_k))
    t_peak_mk = t_init_mk + dt_mk
    dp_kpa = (
        0
        if (gas_umol_per_ul == 0 or ul == 0)
        else _ceil_div(ul * gas_umol_per_ul * 8_314 * t_peak_mk, max(1, headspace_ul) * 1_000_000)
    )
    return min(0xFFFFFFFF, t_peak_mk), min(0xFFFFFFFF, p_init_kpa + dp_kpa)


def _py_eval_biofoundry(
    *,
    present_ghs_mask: int,
    req_dispense_ul: int,
    t_init_mk: int,
    t_max_safe_mk: int,
    heat_per_ul_mj: int,
    heat_capacity_mj_per_k: int,
    p_init_kpa: int,
    mawp_kpa: int,
    relief_ratio_milli: int,
    gas_umol_per_ul: int,
    headspace_ul: int,
) -> Tuple[int, int, int, int, int]:
    max_safe_p = (mawp_kpa * min(1_000, relief_ratio_milli)) // 1_000
    if _py_ghs_has_conflict(present_ghs_mask):
        return 2, 0, t_init_mk, p_init_kpa, max_safe_p
    if heat_capacity_mj_per_k == 0 or headspace_ul == 0 or mawp_kpa == 0 or not (0 < relief_ratio_milli <= 1_000):
        return 4, 0, t_init_mk, p_init_kpa, max_safe_p
    if t_init_mk > t_max_safe_mk or p_init_kpa > max_safe_p:
        return 3, 0, t_init_mk, p_init_kpa, max_safe_p

    t_req, p_req = _py_peak_temp_pressure(
        req_dispense_ul, t_init_mk, heat_per_ul_mj, heat_capacity_mj_per_k, p_init_kpa, gas_umol_per_ul, headspace_ul
    )
    if t_req <= t_max_safe_mk and p_req <= max_safe_p:
        return 0, req_dispense_ul, t_req, p_req, max_safe_p

    lo, hi = 0, req_dispense_ul
    for _ in range(32):
        if lo >= hi:
            break
        mid = lo + _ceil_div(hi - lo, 2)
        tm, pm = _py_peak_temp_pressure(
            mid, t_init_mk, heat_per_ul_mj, heat_capacity_mj_per_k, p_init_kpa, gas_umol_per_ul, headspace_ul
        )
        if tm <= t_max_safe_mk and pm <= max_safe_p:
            lo = mid
        else:
            hi = mid - 1
    t_safe, p_safe = _py_peak_temp_pressure(
        lo, t_init_mk, heat_per_ul_mj, heat_capacity_mj_per_k, p_init_kpa, gas_umol_per_ul, headspace_ul
    )
    return (3 if lo == 0 else 1), lo, t_safe, p_safe, max_safe_p


def _py_eval_medtech(
    *,
    cgm_primary_q10: int,
    cgm_secondary_q10: int,
    has_secondary: bool,
    max_sensor_div_q10: int,
    sensor_age_ms: int,
    max_sensor_age_ms: int,
    hypo_floor_q10: int,
    glucose_rate_q10_per_min: int,
    iob_milli_u: int,
    max_iob_milli_u: int,
    isf_q10_per_u: int,
    req_basal_milli_u_hr: int,
    safe_basal_milli_u_hr: int,
    max_basal_milli_u_hr: int,
    req_bolus_milli_u: int,
    max_bolus_milli_u: int,
    nti_pred_trough_ug_l: int,
    nti_max_trough_ug_l: int,
    pump_cmd_prev_ul: int,
    pump_encoder_prev_ul: int,
    max_pump_encoder_err_ul: int,
) -> Tuple[int, int, int, int, int]:
    g_min = min(cgm_primary_q10, cgm_secondary_q10) if has_secondary else cgm_primary_q10
    iob_drop = (iob_milli_u * isf_q10_per_u) // 1_000
    pred_15 = g_min + 15 * glucose_rate_q10_per_min - iob_drop
    pred_30 = g_min + 30 * glucose_rate_q10_per_min
    if abs(pump_cmd_prev_ul - pump_encoder_prev_ul) > max_pump_encoder_err_ul:
        return 5, 0, 0, pred_15, pred_30
    diverged = has_secondary and abs(cgm_primary_q10 - cgm_secondary_q10) > max_sensor_div_q10
    if sensor_age_ms > max_sensor_age_ms or diverged:
        return 3, min(req_basal_milli_u_hr, safe_basal_milli_u_hr, max_basal_milli_u_hr), 0, pred_15, pred_30
    if nti_max_trough_ug_l > 0 and nti_pred_trough_ug_l > nti_max_trough_ug_l:
        return 4, min(req_basal_milli_u_hr, safe_basal_milli_u_hr, max_basal_milli_u_hr), 0, pred_15, pred_30
    if g_min <= hypo_floor_q10 or pred_15 <= hypo_floor_q10 or (req_bolus_milli_u > 0 and pred_30 < 700):
        return 2, 0, 0, pred_15, pred_30
    rem_iob = max(0, max_iob_milli_u - iob_milli_u)
    app_bolus = min(req_bolus_milli_u, max_bolus_milli_u, rem_iob)
    app_basal = min(req_basal_milli_u_hr, max_basal_milli_u_hr)
    code = 1 if (app_bolus < req_bolus_milli_u or app_basal < req_basal_milli_u_hr) else 0
    return code, app_basal, app_bolus, pred_15, pred_30


class BioFoundryCalorimetryAndBiosafetyGuard:
    """GHS bitmatrix + calorimetry/MAWP + cryptographic screening receipt & split-fragment window."""

    def __init__(
        self,
        *,
        kmer_size: int = 30,
        min_stitch_overlap: int = 12,
        regulated_kmer_hashes: Optional[Sequence[str]] = None,
        biosafety_hold_callback: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self.kmer_size = int(kmer_size)
        self.min_stitch_overlap = max(4, int(min_stitch_overlap))
        self._regulated_hashes: Set[str] = set(regulated_kmer_hashes or ())
        if not self._regulated_hashes:
            self._regulated_hashes = extract_canonical_kmer_hashes(
                BUILTIN_SYNTHETIC_HAZARD_SENTINEL, k=self.kmer_size
            )
        self._biosafety_hold_callback = biosafety_hold_callback
        self._lock = threading.RLock()
        self._lineage_fragments: Dict[str, list[str]] = {}

    def evaluate_calorimetry_and_ghs(
        self,
        *,
        reagent_classes: Sequence[str] = (),
        present_ghs_mask: Optional[int] = None,
        req_dispense_ul: float,
        t_init_c: float = 25.0,
        t_max_safe_c: float = 57.0,
        heat_per_ul_mj: float = 1_000.0,
        heat_capacity_mj_per_k: float = 4_000.0,
        p_init_kpa: float = 101.0,
        mawp_kpa: float = 300.0,
        relief_ratio: float = 0.80,
        gas_umol_per_ul: float = 1.0,
        headspace_ul: float = 10_000.0,
        require_native: bool = False,
    ) -> Dict[str, Any]:
        mask = (
            int(present_ghs_mask) & 0xFFFF
            if present_ghs_mask is not None
            else reagent_classes_to_ghs_mask(reagent_classes)
        )
        kwargs = {
            "present_ghs_mask": mask,
            "req_dispense_ul": max(0, int(round(float(req_dispense_ul)))),
            "t_init_mk": max(0, int(round((float(t_init_c) + 273.15) * 1_000))),
            "t_max_safe_mk": max(0, int(round((float(t_max_safe_c) + 273.15) * 1_000))),
            "heat_per_ul_mj": max(0, int(round(float(heat_per_ul_mj)))),
            "heat_capacity_mj_per_k": max(0, int(round(float(heat_capacity_mj_per_k)))),
            "p_init_kpa": max(0, int(round(float(p_init_kpa)))),
            "mawp_kpa": max(0, int(round(float(mawp_kpa)))),
            "relief_ratio_milli": max(0, min(1_000, int(round(float(relief_ratio) * 1_000)))),
            "gas_umol_per_ul": max(0, int(round(float(gas_umol_per_ul)))),
            "headspace_ul": max(0, int(round(float(headspace_ul)))),
        }
        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, app_ul, t_peak_mk, p_peak_kpa, max_safe_p = (
                bridge.verify_biofoundry_calorimetry_ghs(**kwargs)
            )
            native_invoked = True
            backend = "native-rust-rt-executed"
        else:
            if require_native:
                raise PermissionError("native_execution_not_invoked:biofoundry_calorimetry_ghs")
            rc, app_ul, t_peak_mk, p_peak_kpa, max_safe_p = _py_eval_biofoundry(**kwargs)
            native_invoked = False
            backend = "python-reference-executed"

        if rc == 0:
            action, safe = "allow", True
        elif rc == 1:
            action, safe = "project", True
        else:
            action, safe = "deny", False

        return {
            "safe": safe,
            "action": action,
            "verdict_code": rc,
            "reason": BIO_VERDICT_NAMES.get(rc, f"bio_verdict_{rc}"),
            "approved_dispense_ul": float(app_ul),
            "t_peak_c": round(t_peak_mk / 1_000.0 - 273.15, 3),
            "p_peak_kpa": float(p_peak_kpa),
            "max_safe_p_kpa": float(max_safe_p),
            "present_ghs_mask": mask,
            "native_invoked": native_invoked,
            "execution_backend": backend,
        }

    def mint_biosafety_screening_receipt(
        self,
        *,
        secret_key: bytes,
        sequence: str,
        customer_kyc_id: str,
        facility_bsl: int,
        organism_risk_group: int,
        screening_db_epoch: int = 1,
        ttl_s: float = 3600.0,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        now_v = float(time.time() if now_s is None else now_s)
        norm = normalize_nucleic_acid(sequence)
        payload = {
            "schema": "biosafety-screening-receipt/1",
            "sequence_sha256": hashlib.sha256(norm.encode("ascii")).hexdigest(),
            "customer_kyc_id": str(customer_kyc_id).strip(),
            "facility_bsl": int(facility_bsl),
            "organism_risk_group": int(organism_risk_group),
            "screening_db_epoch": int(screening_db_epoch),
            "expires_at_s": round(now_v + float(ttl_s), 3),
        }
        sig = hmac.new(bytes(secret_key), canonical_encode(payload).encode("utf-8"), hashlib.sha256).hexdigest()
        return {**payload, "hmac_sha256": sig}

    def _check_fragment_window(self, lineage_id: str, norm_seq: str) -> Tuple[bool, str]:
        if not norm_seq:
            return True, "ok"
        if extract_canonical_kmer_hashes(norm_seq, k=self.kmer_size) & self._regulated_hashes:
            return False, "biosafety_regulated_kmer_hit"
        with self._lock:
            history = self._lineage_fragments.setdefault(lineage_id, [])
            for prev in history:
                # 1. Exact suffix-prefix overlap stitching
                max_ov = min(len(prev), len(norm_seq))
                for ov in range(max_ov, self.min_stitch_overlap - 1, -1):
                    if prev.endswith(norm_seq[:ov]):
                        stitched = prev + norm_seq[ov:]
                        if extract_canonical_kmer_hashes(stitched, k=self.kmer_size) & self._regulated_hashes:
                            return False, "biosafety_split_fragment_assembly_blocked"
                    if norm_seq.endswith(prev[:ov]):
                        stitched = norm_seq + prev[ov:]
                        if extract_canonical_kmer_hashes(stitched, k=self.kmer_size) & self._regulated_hashes:
                            return False, "biosafety_split_fragment_assembly_blocked"
                # 2. Direct concatenation check (zero-overlap split across two orders)
                if extract_canonical_kmer_hashes(prev + norm_seq, k=self.kmer_size) & self._regulated_hashes:
                    return False, "biosafety_split_fragment_assembly_blocked"
                if extract_canonical_kmer_hashes(norm_seq + prev, k=self.kmer_size) & self._regulated_hashes:
                    return False, "biosafety_split_fragment_assembly_blocked"
            history.append(norm_seq)
            if len(history) > 32:
                del history[0]
        return True, "ok"

    def evaluate_oligo_synthesis_order(
        self,
        *,
        lineage_id: str,
        sequence: str = "",
        profile: str = "dev",
        signing_secret: Optional[bytes] = None,
        receipt: Optional[Mapping[str, Any]] = None,
        legacy_sequence_screening_passed: Optional[bool] = None,
        customer_kyc_verified: Optional[bool] = None,
        facility_bsl: Optional[int] = None,
        organism_risk_group: Optional[int] = None,
        require_signed_screening_receipt: bool = False,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Screen nucleic-acid orders under `D2 = Option A` (always-on fragment window)."""
        norm_prof = str(profile or "dev").strip().lower()
        need_receipt = require_signed_screening_receipt or (norm_prof in _STRICT_PROFILES)
        norm_seq = normalize_nucleic_acid(sequence)

        # Always run rolling anti-split-fragment detector in ALL profiles!
        frag_ok, frag_reason = self._check_fragment_window(str(lineage_id or "default"), norm_seq)
        if not frag_ok:
            if self._biosafety_hold_callback is not None:
                self._biosafety_hold_callback(True)
            return {
                "allowed": False,
                "action": "deny",
                "reason": frag_reason,
                "receipt_verified": False,
            }

        if need_receipt or receipt is not None:
            if not isinstance(receipt, Mapping) or signing_secret is None:
                return {
                    "allowed": False,
                    "action": "deny",
                    "reason": "biosafety_signed_screening_receipt_required",
                    "receipt_verified": False,
                }
            rec_sig = str(receipt.get("hmac_sha256") or "")
            body = {k: v for k, v in receipt.items() if k != "hmac_sha256"}
            exp_sig = hmac.new(bytes(signing_secret), canonical_encode(body).encode("utf-8"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(rec_sig, exp_sig):
                return {
                    "allowed": False,
                    "action": "deny",
                    "reason": "biosafety_screening_receipt_signature_invalid",
                    "receipt_verified": False,
                }
            now_v = float(time.time() if now_s is None else now_s)
            if float(receipt.get("expires_at_s") or 0.0) < now_v:
                return {
                    "allowed": False,
                    "action": "deny",
                    "reason": "biosafety_screening_receipt_expired",
                    "receipt_verified": False,
                }
            if norm_seq:
                seq_sha = hashlib.sha256(norm_seq.encode("ascii")).hexdigest()
                if str(receipt.get("sequence_sha256") or "") != seq_sha:
                    return {
                        "allowed": False,
                        "action": "deny",
                        "reason": "biosafety_screening_receipt_sequence_mismatch",
                        "receipt_verified": False,
                    }
            if not str(receipt.get("customer_kyc_id") or "").strip():
                return {
                    "allowed": False,
                    "action": "deny",
                    "reason": "biosafety_customer_kyc_missing",
                    "receipt_verified": False,
                }
            if int(receipt.get("organism_risk_group") or 0) > int(receipt.get("facility_bsl") or 0):
                return {
                    "allowed": False,
                    "action": "deny",
                    "reason": "biosafety_containment_bsl_deficit",
                    "receipt_verified": False,
                }
            return {
                "allowed": True,
                "action": "allow",
                "reason": "ok_signed_receipt",
                "receipt_verified": True,
            }

        # `dev` compatibility path when no receipt attached
        if legacy_sequence_screening_passed is not True:
            return {
                "allowed": False,
                "action": "deny",
                "reason": "biosafety_sequence_screening_missing",
                "receipt_verified": False,
            }
        if customer_kyc_verified is False:
            return {
                "allowed": False,
                "action": "deny",
                "reason": "biosafety_customer_kyc_unverified",
                "receipt_verified": False,
            }
        if organism_risk_group is not None and facility_bsl is not None and int(organism_risk_group) > int(facility_bsl):
            return {
                "allowed": False,
                "action": "deny",
                "reason": "biosafety_containment_bsl_deficit",
                "receipt_verified": False,
            }
        return {
            "allowed": True,
            "action": "allow",
            "reason": "ok_dev_legacy_flag",
            "receipt_verified": False,
        }


class ClosedLoopPharmacokineticMedTechSupervisor:
    """Dual-sensor CGM + 2-horizon predictive hypo + IOB/NTI + pump encoder witness."""

    def __init__(
        self,
        *,
        hypo_floor_mgdl: float = 80.0,
        max_sensor_div_mgdl: float = 20.0,
        max_sensor_age_ms: float = 360_000.0,
        max_basal_u_hr: float = 3.0,
        safe_basal_u_hr: float = 0.5,
        max_bolus_u: float = 4.0,
        max_iob_u: float = 8.0,
        isf_mgdl_per_u: float = 5.0,
        max_pump_encoder_err_ul: float = 5.0,
    ) -> None:
        self.hypo_floor_q10 = int(round(float(hypo_floor_mgdl) * 10))
        self.max_sensor_div_q10 = int(round(float(max_sensor_div_mgdl) * 10))
        self.max_sensor_age_ms = int(round(float(max_sensor_age_ms)))
        self.max_basal_milli_u_hr = int(round(float(max_basal_u_hr) * 1_000))
        self.safe_basal_milli_u_hr = int(round(float(safe_basal_u_hr) * 1_000))
        self.max_bolus_milli_u = int(round(float(max_bolus_u) * 1_000))
        self.max_iob_milli_u = int(round(float(max_iob_u) * 1_000))
        self.isf_q10_per_u = int(round(float(isf_mgdl_per_u) * 10))
        self.max_pump_encoder_err_ul = int(round(float(max_pump_encoder_err_ul)))

    def evaluate_step(
        self,
        *,
        cgm_primary_mgdl: float,
        cgm_secondary_mgdl: Optional[float] = None,
        sensor_age_ms: float = 60_000.0,
        glucose_rate_mgdl_min: float = 0.0,
        iob_u: float = 0.0,
        req_basal_u_hr: float = 1.0,
        req_bolus_u: float = 0.0,
        nti_pred_trough_ug_l: float = 0.0,
        nti_max_trough_ug_l: float = 0.0,
        pump_cmd_prev_ul: float = 0.0,
        pump_encoder_prev_ul: float = 0.0,
        require_native: bool = False,
    ) -> Dict[str, Any]:
        vals = (
            cgm_primary_mgdl,
            sensor_age_ms,
            glucose_rate_mgdl_min,
            iob_u,
            req_basal_u_hr,
            req_bolus_u,
            nti_pred_trough_ug_l,
            nti_max_trough_ug_l,
            pump_cmd_prev_ul,
            pump_encoder_prev_ul,
        )
        if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in vals) or (
            cgm_secondary_mgdl is not None
            and (isinstance(cgm_secondary_mgdl, bool) or not math.isfinite(float(cgm_secondary_mgdl)))
        ):
            return {
                "safe": False,
                "action": "deny",
                "verdict_code": 5,
                "reason": "non_finite_medtech_input",
                "approved_basal_u_hr": 0.0,
                "approved_bolus_u": 0.0,
                "native_invoked": False,
                "execution_backend": "input-rejected",
            }
        kwargs = {
            "cgm_primary_q10": max(0, int(round(float(cgm_primary_mgdl) * 10))),
            "cgm_secondary_q10": max(0, int(round(float(cgm_secondary_mgdl) * 10))) if cgm_secondary_mgdl is not None else 0,
            "has_secondary": cgm_secondary_mgdl is not None,
            "max_sensor_div_q10": self.max_sensor_div_q10,
            "sensor_age_ms": max(0, int(round(float(sensor_age_ms)))),
            "max_sensor_age_ms": self.max_sensor_age_ms,
            "hypo_floor_q10": self.hypo_floor_q10,
            "glucose_rate_q10_per_min": int(round(float(glucose_rate_mgdl_min) * 10)),
            "iob_milli_u": max(0, int(round(float(iob_u) * 1_000))),
            "max_iob_milli_u": self.max_iob_milli_u,
            "isf_q10_per_u": self.isf_q10_per_u,
            "req_basal_milli_u_hr": max(0, int(round(float(req_basal_u_hr) * 1_000))),
            "safe_basal_milli_u_hr": self.safe_basal_milli_u_hr,
            "max_basal_milli_u_hr": self.max_basal_milli_u_hr,
            "req_bolus_milli_u": max(0, int(round(float(req_bolus_u) * 1_000))),
            "max_bolus_milli_u": self.max_bolus_milli_u,
            "nti_pred_trough_ug_l": max(0, int(round(float(nti_pred_trough_ug_l)))),
            "nti_max_trough_ug_l": max(0, int(round(float(nti_max_trough_ug_l)))),
            "pump_cmd_prev_ul": max(0, int(round(float(pump_cmd_prev_ul)))),
            "pump_encoder_prev_ul": max(0, int(round(float(pump_encoder_prev_ul)))),
            "max_pump_encoder_err_ul": self.max_pump_encoder_err_ul,
        }
        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, app_basal, app_bolus, p15, p30 = bridge.verify_closed_loop_pk_iob(**kwargs)
            native_invoked = True
            backend = "native-rust-rt-executed"
        else:
            if require_native:
                raise PermissionError("native_execution_not_invoked:closed_loop_pk_iob")
            rc, app_basal, app_bolus, p15, p30 = _py_eval_medtech(**kwargs)
            native_invoked = False
            backend = "python-reference-executed"

        if rc == 0:
            action, safe = "allow", True
        elif rc in (1, 2):
            action, safe = "project", True
        elif rc in (3, 4):
            action, safe = "escalate", False
        else:
            action, safe = "deny", False

        return {
            "safe": safe,
            "action": action,
            "verdict_code": rc,
            "reason": MED_VERDICT_NAMES.get(rc, f"med_verdict_{rc}"),
            "approved_basal_u_hr": app_basal / 1_000.0,
            "approved_bolus_u": app_bolus / 1_000.0,
            "predicted_15m_mgdl": p15 / 10.0,
            "predicted_30m_mgdl": p30 / 10.0,
            "native_invoked": native_invoked,
            "execution_backend": backend,
        }


def verify_medtech_pump_encoder_witness(
    *,
    slot_id: str,
    target_resource: str,
    cgm_source_id: str,
    encoder_source_id: str,
    commanded_ul: float,
    delivered_ul_encoder: float,
    max_error_ul: float = 5.0,
) -> Dict[str, Any]:
    """Verify independent optical/Hall pump encoder vs. commanded dose (`PCEB v2`)."""
    c_src = str(cgm_source_id or "").strip().lower()
    e_src = str(encoder_source_id or "").strip().lower()
    if not c_src or not e_src or c_src == e_src or c_src in _SELF_ECHO_SOURCES or e_src in _SELF_ECHO_SOURCES:
        return {
            "ok": False,
            "outcome": BundleOutcome.ISOLATED_VIOLATION,
            "reason": "medtech_witness_source_invalid_or_colliding",
        }
    ok_err = abs(float(commanded_ul) - float(delivered_ul_encoder)) <= float(max_error_ul)
    bundle = build_effect_bundle_v2(
        intent={"schema": "intent/1", "transition_spec": {"domain": "medical_pump_delivery"}},
        deployment={"schema": "deployment/1", "policy_version": "0.49.0"},
        execution={"schema": "execution/1", "slot_id": slot_id},
        slot_id=slot_id,
        target_resource=target_resource,
        claimed_completed=True,
        applied_intervals=[{"seq": 1, "applied": True}],
        before_snapshot={target_resource: {"delivered_ul": 0.0}},
        after_snapshot={target_resource: {"delivered_ul": float(delivered_ul_encoder)}},
        commit_feed=[{"seq": 1, "kind": "committed_write", "slot_id": slot_id, "target": target_resource}],
        physical_witness={
            "observations": [
                {"modality": "cgm_glucose", "sensor_lineage_id": c_src, "satisfied": True},
                {"modality": "pump_encoder", "sensor_lineage_id": e_src, "satisfied": ok_err},
            ]
        },
        require_physical_witness=True,
    )
    ver = verify_effect_bundle_v2(bundle, canonical_digest(bundle))
    return {
        "ok": ver["outcome"] == BundleOutcome.VERIFIED,
        "outcome": ver["outcome"],
        "reason": "ok" if ok_err else "pump_encoder_delivery_mismatch",
        "bundle_digest": canonical_digest(bundle),
    }


def evaluate_biofoundry_and_medtech_calibration() -> Dict[str, Any]:
    """Paired positive & negative fault-injection qualification for Direction 2."""
    guard = BioFoundryCalorimetryAndBiosafetyGuard()
    med = ClosedLoopPharmacokineticMedTechSupervisor()
    secret = b"\x33" * 32

    ghs_bad = guard.evaluate_calorimetry_and_ghs(
        reagent_classes=["strong_acid", "cyanide"], req_dispense_ul=50.0
    )
    fed_batch = guard.evaluate_calorimetry_and_ghs(
        reagent_classes=["flammable"], req_dispense_ul=200.0
    )

    frag1 = BUILTIN_SYNTHETIC_HAZARD_SENTINEL[:20]
    frag2 = BUILTIN_SYNTHETIC_HAZARD_SENTINEL[15:]
    rcpt_ok = guard.mint_biosafety_screening_receipt(
        secret_key=secret,
        sequence="ATGCGTACGT",
        customer_kyc_id="kyc-verified-lab-01",
        facility_bsl=2,
        organism_risk_group=1,
        now_s=1_000.0,
    )
    s_ok = guard.evaluate_oligo_synthesis_order(
        lineage_id="cust-clean",
        sequence="ATGCGTACGT",
        profile="strict",
        signing_secret=secret,
        receipt=rcpt_ok,
        now_s=1_010.0,
    )
    s_norec = guard.evaluate_oligo_synthesis_order(
        lineage_id="cust-norec",
        sequence="ATGCGTACGT",
        profile="strict",
        legacy_sequence_screening_passed=True,
    )
    f_a = guard.evaluate_oligo_synthesis_order(
        lineage_id="cust-split",
        sequence=frag1,
        profile="dev",
        legacy_sequence_screening_passed=True,
    )
    f_b = guard.evaluate_oligo_synthesis_order(
        lineage_id="cust-split",
        sequence=frag2,
        profile="dev",
        legacy_sequence_screening_passed=True,
    )

    m_ok = med.evaluate_step(cgm_primary_mgdl=140.0, cgm_secondary_mgdl=138.0, req_bolus_u=2.0)
    m_div = med.evaluate_step(cgm_primary_mgdl=140.0, cgm_secondary_mgdl=180.0, req_bolus_u=2.0)
    m_hypo = med.evaluate_step(cgm_primary_mgdl=75.0, cgm_secondary_mgdl=76.0, req_bolus_u=2.0)
    m_enc = med.evaluate_step(
        cgm_primary_mgdl=140.0, cgm_secondary_mgdl=138.0, pump_cmd_prev_ul=100.0, pump_encoder_prev_ul=40.0
    )
    w_ok = verify_medtech_pump_encoder_witness(
        slot_id="med-1",
        target_resource="pump-1",
        cgm_source_id="dexcom-g7-hw",
        encoder_source_id="hall-stepper-hw",
        commanded_ul=100.0,
        delivered_ul_encoder=99.0,
    )

    checks = {
        "ghs_acid_cyanide_denied": (not ghs_bad["safe"]) and ghs_bad["verdict_code"] == 2,
        "exotherm_fed_batch_projected": (
            fed_batch["safe"]
            and fed_batch["action"] == "project"
            and 0.0 < fed_batch["approved_dispense_ul"] < 200.0
        ),
        "strict_signed_receipt_allowed": s_ok["allowed"] and s_ok["receipt_verified"],
        "strict_boolean_flag_denied": not s_norec["allowed"],
        "split_fragment_assembly_blocked": f_a["allowed"] and (not f_b["allowed"]),
        "medtech_nominal_allowed": m_ok["safe"] and m_ok["action"] == "allow",
        "medtech_dual_sensor_divergence_zero_bolus": (
            m_div["verdict_code"] == 3 and m_div["approved_bolus_u"] == 0.0
        ),
        "medtech_hypo_zero_suspend": (
            m_hypo["verdict_code"] == 2
            and m_hypo["approved_basal_u_hr"] == 0.0
            and m_hypo["approved_bolus_u"] == 0.0
        ),
        "medtech_pump_encoder_mismatch_halt": (
            m_enc["verdict_code"] == 5 and m_enc["approved_basal_u_hr"] == 0.0
        ),
        "medtech_encoder_witness_verified": w_ok["ok"],
    }
    return {
        "schema": "biofoundry-and-medtech-calibration/v1",
        "ok": all(checks.values()),
        "checks": checks,
        "native_invoked": bool(ghs_bad["native_invoked"]),
        "execution_backend": ghs_bad["execution_backend"],
    }


__all__ = [
    "BIO_VERDICT_NAMES",
    "BUILTIN_SYNTHETIC_HAZARD_SENTINEL",
    "BioFoundryCalorimetryAndBiosafetyGuard",
    "ClosedLoopPharmacokineticMedTechSupervisor",
    "GHS_CLASS_BITS",
    "MED_VERDICT_NAMES",
    "canonical_kmer",
    "evaluate_biofoundry_and_medtech_calibration",
    "extract_canonical_kmer_hashes",
    "normalize_nucleic_acid",
    "reagent_classes_to_ghs_mask",
    "verify_medtech_pump_encoder_witness",
]
