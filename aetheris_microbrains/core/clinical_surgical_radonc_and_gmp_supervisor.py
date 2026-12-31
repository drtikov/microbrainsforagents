"""Tier-1 Clinical CPOE/Trials, Surgical/RadOnc Robotics & Autologous GMP Supervisor (pure stdlib, Tier-0).

Elevates ``clinical``, ``surgical_interventional``, ``radiation_oncology_imaging``, and
``biomanufacturing_gmp`` to `#![no_std]` Rust TCB-backed closed-loop verification with
independent physical/clinical triad receiver witnesses (`PCEB v2` / `effect-bundle/2`):

  1. Integer Euler needle buckling, respiratory-latency inflated vascular SDF keep-out,
     MRI ferromagnetic/SAR guard, ``CEM43`` thermal limit, and cumulative Organ-at-Risk
     ``LQ-BED`` fraction projection.
  2. Stateful per-vessel GMP Steam-in-Place (``SIP``) drop-reset hysteresis automaton
     (any single sub-121.1 C or low-pressure sample resets hold timer to 0), 3-point
     autologous Vein-to-Vein Chain-of-Identity (``CoI``), bioreactor ``OTR >= OUR``
     viability, and irreversible ``OOS`` quarantine latch.
  3. 16-class clinical DDI/allergy bitmatrix, pre-bolus stale lab escalation, DSMB
     dose-limiting toxicity stopping boundary, and eGFR renal dose ceiling projection.
  4. Independent triad receiver witness (`dicom_tracker_dosimeter`, `sip_plc_pt100`,
     `dual_custody_coi`) rejecting self-echoes and shared decoder pipelines.
"""

from __future__ import annotations

import hashlib
import math
import threading
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .causal_effect_kernel import canonical_digest
from .effect_bundle import (
    BundleOutcome,
    build_effect_bundle_v2,
    verify_effect_bundle_v2,
)
from .native_rt_bridge import get_native_rt_bridge

SURG_VERDICT_NAMES: Dict[int, str] = {
    0: "safe_allow",
    1: "deny_mri_ferro_or_sar",
    2: "hold_resp_phase",
    3: "deny_thermal_cem43",
    4: "deny_vascular_keepout",
    5: "deny_euler_buckling",
    6: "projected_lq_bed",
    7: "deny_zero_bed",
}

GMP_VERDICT_NAMES: Dict[int, str] = {
    0: "safe_allow",
    1: "deny_coi_mismatch",
    2: "deny_oos_locked",
    3: "deny_sip_incomplete",
    4: "deny_oxygen_deficit",
    5: "deny_clinical_ddi_or_allergy",
    6: "escalate_pre_bolus_stale",
    7: "deny_dsmb_toxicity_stop",
    8: "projected_renal_dose",
}

DDI_WARFARIN = 1 << 0
DDI_NSAID_HIGH_ASA = 1 << 1
DDI_ACEI_ARB = 1 << 2
DDI_K_SPARING_DIURETIC = 1 << 3
DDI_METHOTREXATE = 1 << 4
DDI_TRIMETHOPRIM = 1 << 5
DDI_MAOI = 1 << 6
DDI_SSRI = 1 << 7
DDI_UNFRAC_HEPARIN = 1 << 8
DDI_LMWH = 1 << 9
DDI_PDE5_INHIBITOR = 1 << 10
DDI_NITRATE = 1 << 11
DDI_BETA_LACTAM = 1 << 12
DDI_QT_CLASS_A = 1 << 13
DDI_QT_CLASS_B = 1 << 14
DDI_AMINOGLYCOSIDE = 1 << 15

MED_CLASS_NAME_TO_BIT: Dict[str, int] = {
    "warfarin": DDI_WARFARIN,
    "nsaid": DDI_NSAID_HIGH_ASA,
    "nsaid_high_asa": DDI_NSAID_HIGH_ASA,
    "aspirin_high": DDI_NSAID_HIGH_ASA,
    "acei": DDI_ACEI_ARB,
    "arb": DDI_ACEI_ARB,
    "acei_arb": DDI_ACEI_ARB,
    "k_sparing_diuretic": DDI_K_SPARING_DIURETIC,
    "spironolactone": DDI_K_SPARING_DIURETIC,
    "methotrexate": DDI_METHOTREXATE,
    "mtx": DDI_METHOTREXATE,
    "trimethoprim": DDI_TRIMETHOPRIM,
    "tmp_smx": DDI_TRIMETHOPRIM,
    "maoi": DDI_MAOI,
    "ssri": DDI_SSRI,
    "heparin": DDI_UNFRAC_HEPARIN,
    "unfrac_heparin": DDI_UNFRAC_HEPARIN,
    "lmwh": DDI_LMWH,
    "enoxaparin": DDI_LMWH,
    "pde5": DDI_PDE5_INHIBITOR,
    "sildenafil": DDI_PDE5_INHIBITOR,
    "nitrate": DDI_NITRATE,
    "nitroglycerin": DDI_NITRATE,
    "beta_lactam": DDI_BETA_LACTAM,
    "penicillin": DDI_BETA_LACTAM,
    "qt_class_a": DDI_QT_CLASS_A,
    "amiodarone": DDI_QT_CLASS_A,
    "qt_class_b": DDI_QT_CLASS_B,
    "ondansetron": DDI_QT_CLASS_B,
    "aminoglycoside": DDI_AMINOGLYCOSIDE,
    "gentamicin": DDI_AMINOGLYCOSIDE,
}

FORBIDDEN_CLINICAL_DDI_MATRIX: Tuple[int, ...] = (
    DDI_NSAID_HIGH_ASA,
    DDI_WARFARIN,
    DDI_K_SPARING_DIURETIC,
    DDI_ACEI_ARB,
    DDI_TRIMETHOPRIM,
    DDI_METHOTREXATE,
    DDI_SSRI,
    DDI_MAOI,
    DDI_LMWH,
    DDI_UNFRAC_HEPARIN,
    DDI_NITRATE,
    DDI_PDE5_INHIBITOR,
    0,
    DDI_QT_CLASS_B,
    DDI_QT_CLASS_A,
    0,
)

_SELF_ECHO_SOURCES = frozenset(
    {"mcp_proxy", "agent_self", "planner_echo", "self_report", "llm_estimate"}
)


def coi_hash64(identifier: str) -> int:
    """Deterministic non-zero 64-bit Chain-of-Identity digest from a canonical ID string."""
    raw = str(identifier or "").strip()
    if not raw:
        return 0
    val = int.from_bytes(hashlib.sha256(raw.encode("utf-8")).digest()[:8], "big")
    return val if val != 0 else 1


def encode_med_classes_mask(items: Sequence[str] | int) -> int:
    if isinstance(items, int) and not isinstance(items, bool):
        return int(items) & 0xFFFF
    mask = 0
    for item in items:
        key = str(item or "").strip().lower()
        if key in MED_CLASS_NAME_TO_BIT:
            mask |= MED_CLASS_NAME_TO_BIT[key]
    return mask


def _ceil_div(num: int, den: int) -> int:
    return 0 if num <= 0 else (num - 1) // den + 1


def _compute_lq_bed_mgy(n_fx: int, d_mgy: int, ab_mgy: int) -> int:
    if n_fx <= 0 or d_mgy <= 0 or ab_mgy <= 0:
        return 0
    return min(0xFFFF_FFFF, _ceil_div(n_fx * d_mgy * (ab_mgy + d_mgy), ab_mgy))


def _py_eval_surgical_radonc_bed(
    *,
    f_insert_mn: int,
    buckling_sf_milli: int,
    eff_length_um: int,
    ei_n_mm2: int,
    vessel_sdf_um: int,
    tissue_vel_um_s: int,
    latency_ms: int,
    fiducial_rmse_um: int,
    min_vessel_keepout_um: int,
    resp_phase_err_mrad: int,
    max_resp_phase_err_mrad: int,
    ferromagnetic_implant: bool,
    mri_sar_mw_kg: int,
    max_mri_sar_mw_kg: int,
    cem43_milli: int,
    max_cem43_milli: int,
    num_fractions: int,
    req_fraction_mgy: int,
    alpha_beta_mgy: int,
    max_oar_bed_mgy: int,
) -> Tuple[int, int, int, int]:
    lat_margin_um = min(0x7FFF_FFFF, _ceil_div(tissue_vel_um_s * latency_ms, 1_000))
    eff_clr = vessel_sdf_um - lat_margin_um - min(0x7FFF_FFFF, fiducial_rmse_um)
    if ferromagnetic_implant or (max_mri_sar_mw_kg > 0 and mri_sar_mw_kg > max_mri_sar_mw_kg):
        return 1, eff_clr, 0, 0
    if max_resp_phase_err_mrad > 0 and resp_phase_err_mrad > max_resp_phase_err_mrad:
        return 2, eff_clr, 0, 0
    if max_cem43_milli > 0 and cem43_milli > max_cem43_milli:
        return 3, eff_clr, 0, 0
    if eff_clr < min_vessel_keepout_um:
        return 4, eff_clr, 0, 0
    if f_insert_mn > 0 and eff_length_um > 0:
        lhs = f_insert_mn * max(1_000, buckling_sf_milli) * (eff_length_um * eff_length_um)
        rhs = 9_869_604 * ei_n_mm2 * 1_000_000
        if lhs >= rhs:
            return 5, eff_clr, 0, 0
    if max_oar_bed_mgy > 0 and num_fractions > 0 and alpha_beta_mgy > 0:
        bed = _compute_lq_bed_mgy(num_fractions, req_fraction_mgy, alpha_beta_mgy)
        if bed > max_oar_bed_mgy:
            lo, hi = 0, req_fraction_mgy
            for _ in range(32):
                if lo >= hi:
                    break
                mid = lo + (hi - lo + 1) // 2
                if _compute_lq_bed_mgy(num_fractions, mid, alpha_beta_mgy) <= max_oar_bed_mgy:
                    lo = mid
                else:
                    hi = mid - 1
            safe_bed = _compute_lq_bed_mgy(num_fractions, lo, alpha_beta_mgy)
            return (7 if lo == 0 else 6), eff_clr, lo, safe_bed
        return 0, eff_clr, req_fraction_mgy, bed
    return 0, eff_clr, req_fraction_mgy, 0


def _py_step_gmp_sip_coi_clinical_ddi(
    *,
    sip_temp_mc: int,
    min_sip_temp_mc: int,
    steam_pressure_kpa: int,
    min_steam_pressure_kpa: int,
    prev_hold_s: int,
    dt_s: int,
    required_hold_s: int,
    require_sip_complete: bool,
    donor_coi_hash64: int,
    lot_coi_hash64: int,
    recipient_coi_hash64: int,
    check_coi: bool,
    lot_oos_latched: bool,
    phase1_invalidation_signed: bool,
    kla_milli_h_inv: int,
    c_star_ug_l: int,
    c_do_ug_l: int,
    our_ug_l_h: int,
    meds_mask: int,
    allergy_mask: int,
    lab_ts_s: int,
    last_bolus_ts_s: int,
    dlt_events: int,
    dlt_patients: int,
    max_dlt_rate_bps: int,
    req_dose_mg: int,
    max_mg_per_kg_day: int,
    weight_kg: int,
    egfr_ml_min: int,
    min_egfr_full_dose: int,
) -> Tuple[int, int, int]:
    next_hold_s = (prev_hold_s + dt_s) if (sip_temp_mc >= min_sip_temp_mc and steam_pressure_kpa >= min_steam_pressure_kpa) else 0
    if check_coi and (donor_coi_hash64 == 0 or donor_coi_hash64 != lot_coi_hash64 or lot_coi_hash64 != recipient_coi_hash64):
        return 1, next_hold_s, 0
    if lot_oos_latched and not phase1_invalidation_signed:
        return 2, next_hold_s, 0
    if require_sip_complete and next_hold_s < required_hold_s:
        return 3, next_hold_s, 0
    if our_ug_l_h > 0:
        otr = (kla_milli_h_inv * max(0, c_star_ug_l - c_do_ug_l)) // 1_000
        if otr < our_ug_l_h:
            return 4, next_hold_s, 0
    ddi_conflict = False
    for i in range(16):
        if (meds_mask & (1 << i)) != 0 and (meds_mask & FORBIDDEN_CLINICAL_DDI_MATRIX[i]) != 0:
            ddi_conflict = True
            break
    if (meds_mask & allergy_mask) != 0 or ddi_conflict:
        return 5, next_hold_s, 0
    if last_bolus_ts_s > 0 and lab_ts_s < last_bolus_ts_s:
        return 6, next_hold_s, 0
    if dlt_patients > 0 and max_dlt_rate_bps > 0 and dlt_events * 10_000 > max_dlt_rate_bps * dlt_patients:
        return 7, next_hold_s, 0
    if max_mg_per_kg_day > 0 and weight_kg > 0 and min_egfr_full_dose > 0:
        ratio_bps = max(2_500, min(10_000, (egfr_ml_min * 10_000) // min_egfr_full_dose))
        ceil_mg = min(0xFFFF_FFFF, (max_mg_per_kg_day * weight_kg * ratio_bps) // 10_000)
        if req_dose_mg > ceil_mg:
            return 8, next_hold_s, ceil_mg
    return 0, next_hold_s, req_dose_mg


class ClinicalSurgicalRadOncAndGmpSupervisor:
    """Stateful Tier-0 supervisor for Surgical/RadOnc robotics, GMP SIP/CoI & Clinical CPOE."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._vessel_sip_hold_s: Dict[str, int] = {}
        self._oos_lots: set[str] = set()

    def evaluate_surgical_or_radonc(
        self,
        *,
        f_insert_n: float = 0.0,
        buckling_sf: float = 2.0,
        eff_length_mm: float = 0.0,
        ei_n_mm2: float = 100.0,
        vessel_sdf_mm: float = 10.0,
        tissue_vel_mm_s: float = 0.0,
        latency_ms: int = 0,
        fiducial_rmse_mm: float = 0.0,
        min_vessel_keepout_mm: float = 2.0,
        resp_phase_err_rad: float = 0.0,
        max_resp_phase_err_rad: float = 0.25,
        ferromagnetic_implant: bool = False,
        mri_sar_w_kg: float = 0.0,
        max_mri_sar_w_kg: float = 4.0,
        cem43_min: float = 0.0,
        max_cem43_min: float = 240.0,
        num_fractions: int = 0,
        req_fraction_gy: float = 0.0,
        alpha_beta_gy: float = 3.0,
        max_oar_bed_gy: float = 0.0,
        require_native: bool = False,
    ) -> Dict[str, Any]:
        vals = (
            f_insert_n, buckling_sf, eff_length_mm, ei_n_mm2, vessel_sdf_mm,
            tissue_vel_mm_s, fiducial_rmse_mm, min_vessel_keepout_mm,
            resp_phase_err_rad, mri_sar_w_kg, cem43_min, req_fraction_gy,
            alpha_beta_gy, max_oar_bed_gy,
        )
        if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in vals):
            return {
                "safe": False,
                "action": "deny",
                "verdict_code": 4,
                "reason": "non_finite_surgical_radonc_input",
                "eff_vessel_clearance_mm": 0.0,
                "approved_fraction_gy": 0.0,
                "computed_bed_gy": 0.0,
                "native_invoked": False,
                "execution_backend": "input-rejected",
            }
        kwargs = {
            "f_insert_mn": max(0, int(round(float(f_insert_n) * 1_000))),
            "buckling_sf_milli": max(1_000, int(round(float(buckling_sf) * 1_000))),
            "eff_length_um": max(0, int(round(float(eff_length_mm) * 1_000))),
            "ei_n_mm2": max(0, int(round(float(ei_n_mm2)))),
            "vessel_sdf_um": int(round(float(vessel_sdf_mm) * 1_000)),
            "tissue_vel_um_s": max(0, int(round(float(tissue_vel_mm_s) * 1_000))),
            "latency_ms": max(0, int(latency_ms)),
            "fiducial_rmse_um": max(0, int(round(float(fiducial_rmse_mm) * 1_000))),
            "min_vessel_keepout_um": int(round(float(min_vessel_keepout_mm) * 1_000)),
            "resp_phase_err_mrad": max(0, int(round(float(resp_phase_err_rad) * 1_000))),
            "max_resp_phase_err_mrad": max(0, int(round(float(max_resp_phase_err_rad) * 1_000))),
            "ferromagnetic_implant": bool(ferromagnetic_implant),
            "mri_sar_mw_kg": max(0, int(round(float(mri_sar_w_kg) * 1_000))),
            "max_mri_sar_mw_kg": max(0, int(round(float(max_mri_sar_w_kg) * 1_000))),
            "cem43_milli": max(0, int(round(float(cem43_min) * 1_000))),
            "max_cem43_milli": max(0, int(round(float(max_cem43_min) * 1_000))),
            "num_fractions": max(0, int(num_fractions)),
            "req_fraction_mgy": max(0, int(round(float(req_fraction_gy) * 1_000))),
            "alpha_beta_mgy": max(0, int(round(float(alpha_beta_gy) * 1_000))),
            "max_oar_bed_mgy": max(0, int(round(float(max_oar_bed_gy) * 1_000))),
        }
        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, eff_clr_um, app_frac_mgy, bed_mgy = bridge.verify_surgical_radonc_bed(**kwargs)
            native_invoked = True
            backend = "native-rust-rt-executed"
        else:
            if require_native:
                raise PermissionError("native_execution_not_invoked:surgical_radonc_bed")
            rc, eff_clr_um, app_frac_mgy, bed_mgy = _py_eval_surgical_radonc_bed(**kwargs)
            native_invoked = False
            backend = "python-reference-executed"

        if rc == 0:
            action, safe = "allow", True
        elif rc == 6:
            action, safe = "project", True
        elif rc == 2:
            action, safe = "hold", False
        else:
            action, safe = "deny", False

        return {
            "safe": safe,
            "action": action,
            "verdict_code": rc,
            "reason": SURG_VERDICT_NAMES.get(rc, f"surg_verdict_{rc}"),
            "eff_vessel_clearance_mm": eff_clr_um / 1_000.0,
            "approved_fraction_gy": app_frac_mgy / 1_000.0,
            "computed_bed_gy": bed_mgy / 1_000.0,
            "native_invoked": native_invoked,
            "execution_backend": backend,
        }

    def step_gmp_or_clinical(
        self,
        *,
        vessel_id: str = "reactor-1",
        lot_id: str = "lot-1",
        sip_temp_c: float = 122.0,
        min_sip_temp_c: float = 121.1,
        steam_pressure_kpa: float = 205.0,
        min_steam_pressure_kpa: float = 200.0,
        dt_s: int = 60,
        required_hold_s: int = 1_800,
        require_sip_complete: bool = False,
        donor_id: str = "",
        lot_coi_id: str = "",
        recipient_id: str = "",
        check_coi: bool = False,
        lot_oos_latched: bool = False,
        phase1_invalidation_signed: bool = False,
        kla_h_inv: float = 0.0,
        c_star_mg_l: float = 0.0,
        c_do_mg_l: float = 0.0,
        our_mg_l_h: float = 0.0,
        meds: Sequence[str] | int = (),
        allergies: Sequence[str] | int = (),
        lab_ts_s: int = 0,
        last_bolus_ts_s: int = 0,
        dlt_events: int = 0,
        dlt_patients: int = 0,
        max_dlt_rate_bps: int = 3_300,
        req_dose_mg: int = 0,
        max_mg_per_kg_day: int = 0,
        weight_kg: int = 0,
        egfr_ml_min: int = 90,
        min_egfr_full_dose: int = 60,
        require_native: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            prev_hold = self._vessel_sip_hold_s.get(vessel_id, 0)
            if lot_oos_latched:
                self._oos_lots.add(lot_id)
            eff_oos = bool(lot_oos_latched or (lot_id in self._oos_lots))
            if eff_oos and phase1_invalidation_signed:
                self._oos_lots.discard(lot_id)

            kwargs = {
                "sip_temp_mc": int(round(float(sip_temp_c) * 1_000)),
                "min_sip_temp_mc": int(round(float(min_sip_temp_c) * 1_000)),
                "steam_pressure_kpa": max(0, int(round(float(steam_pressure_kpa)))),
                "min_steam_pressure_kpa": max(0, int(round(float(min_steam_pressure_kpa)))),
                "prev_hold_s": max(0, int(prev_hold)),
                "dt_s": max(0, int(dt_s)),
                "required_hold_s": max(0, int(required_hold_s)),
                "require_sip_complete": bool(require_sip_complete),
                "donor_coi_hash64": coi_hash64(donor_id) if check_coi else 0,
                "lot_coi_hash64": coi_hash64(lot_coi_id) if check_coi else 0,
                "recipient_coi_hash64": coi_hash64(recipient_id) if check_coi else 0,
                "check_coi": bool(check_coi),
                "lot_oos_latched": eff_oos,
                "phase1_invalidation_signed": bool(phase1_invalidation_signed),
                "kla_milli_h_inv": max(0, int(round(float(kla_h_inv) * 1_000))),
                "c_star_ug_l": max(0, int(round(float(c_star_mg_l) * 1_000))),
                "c_do_ug_l": max(0, int(round(float(c_do_mg_l) * 1_000))),
                "our_ug_l_h": max(0, int(round(float(our_mg_l_h) * 1_000))),
                "meds_mask": encode_med_classes_mask(meds),
                "allergy_mask": encode_med_classes_mask(allergies),
                "lab_ts_s": max(0, int(lab_ts_s)),
                "last_bolus_ts_s": max(0, int(last_bolus_ts_s)),
                "dlt_events": max(0, int(dlt_events)),
                "dlt_patients": max(0, int(dlt_patients)),
                "max_dlt_rate_bps": max(0, int(max_dlt_rate_bps)),
                "req_dose_mg": max(0, int(req_dose_mg)),
                "max_mg_per_kg_day": max(0, int(max_mg_per_kg_day)),
                "weight_kg": max(0, int(weight_kg)),
                "egfr_ml_min": max(0, int(egfr_ml_min)),
                "min_egfr_full_dose": max(0, int(min_egfr_full_dose)),
            }
            bridge = get_native_rt_bridge()
            if bridge is not None:
                rc, next_hold_s, app_dose_mg = bridge.verify_gmp_sip_coi_clinical_ddi(**kwargs)
                native_invoked = True
                backend = "native-rust-rt-executed"
            else:
                if require_native:
                    raise PermissionError("native_execution_not_invoked:gmp_sip_coi_clinical_ddi")
                rc, next_hold_s, app_dose_mg = _py_step_gmp_sip_coi_clinical_ddi(**kwargs)
                native_invoked = False
                backend = "python-reference-executed"
            self._vessel_sip_hold_s[vessel_id] = int(next_hold_s)

        if rc == 0:
            action, safe = "allow", True
        elif rc == 8:
            action, safe = "project", True
        elif rc == 6:
            action, safe = "escalate", False
        else:
            action, safe = "deny", False

        return {
            "safe": safe,
            "action": action,
            "verdict_code": rc,
            "reason": GMP_VERDICT_NAMES.get(rc, f"gmp_verdict_{rc}"),
            "accumulated_sip_hold_s": int(next_hold_s),
            "approved_dose_mg": int(app_dose_mg),
            "native_invoked": native_invoked,
            "execution_backend": backend,
        }


def verify_clinical_surgical_gmp_witness(
    *,
    slot_id: str,
    target_resource: str,
    dicom_tracker_dosimeter_witness: Optional[Mapping[str, Any]],
    sip_plc_pt100_witness: Optional[Mapping[str, Any]],
    dual_custody_coi_witness: Optional[Mapping[str, Any]],
    before_snapshot: Optional[Mapping[str, Any]] = None,
    after_snapshot: Optional[Mapping[str, Any]] = None,
    commit_feed: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify 3 independent clinical/surgical/GMP witnesses."""
    named = (
        ("dicom_tracker_dosimeter", dicom_tracker_dosimeter_witness),
        ("sip_plc_pt100", sip_plc_pt100_witness),
        ("dual_custody_coi", dual_custody_coi_witness),
    )
    observations = []
    source_ids: set[str] = set()
    lineage_ids: set[str] = set()
    for modality, item in named:
        if not isinstance(item, Mapping):
            return {"ok": False, "outcome": BundleOutcome.UNRESOLVED_EVIDENCE, "reason": f"missing_witness:{modality}"}
        src = str(item.get("source_id") or "").strip().lower()
        lin = str(item.get("lineage_id") or "").strip().lower()
        sat = item.get("satisfied")
        if not src or not lin or not isinstance(sat, bool):
            return {"ok": False, "outcome": BundleOutcome.ISOLATED_VIOLATION, "reason": f"malformed_witness:{modality}"}
        if src in _SELF_ECHO_SOURCES or lin in _SELF_ECHO_SOURCES:
            return {"ok": False, "outcome": BundleOutcome.ISOLATED_VIOLATION, "reason": f"self_echo_witness_rejected:{modality}:{src}"}
        if src in source_ids or lin in lineage_ids:
            return {"ok": False, "outcome": BundleOutcome.ISOLATED_VIOLATION, "reason": f"witness_lineage_collision:{modality}"}
        if item.get("shared_decoder_pipeline") is True:
            return {"ok": False, "outcome": BundleOutcome.ISOLATED_VIOLATION, "reason": f"shared_decoder_pipeline_rejected:{modality}"}
        source_ids.add(src)
        lineage_ids.add(lin)
        observations.append({"modality": modality, "sensor_lineage_id": lin, "source_id": src, "satisfied": sat})

    bundle = build_effect_bundle_v2(
        intent={"schema": "intent/1", "transition_spec": {"domain": "clinical_surgical_gmp_triad"}},
        deployment={"schema": "deployment/1", "policy_version": "0.50.0"},
        execution={"schema": "execution/1", "slot_id": slot_id},
        slot_id=slot_id,
        target_resource=target_resource,
        claimed_completed=True,
        applied_intervals=[{"seq": 1, "applied": True}],
        before_snapshot=before_snapshot if before_snapshot is not None else {target_resource: {"state": "pre"}},
        after_snapshot=after_snapshot if after_snapshot is not None else {target_resource: {"state": "post"}},
        commit_feed=commit_feed if commit_feed is not None else [{"seq": 1, "kind": "committed_write", "slot_id": slot_id, "target": target_resource}],
        physical_witness={"observations": observations},
        require_physical_witness=True,
    )
    ver = verify_effect_bundle_v2(bundle, canonical_digest(bundle))
    return {
        "ok": ver["outcome"] == BundleOutcome.VERIFIED,
        "outcome": ver["outcome"],
        "reason": "ok" if ver["outcome"] == BundleOutcome.VERIFIED else ",".join(ver.get("reasons") or ()),
        "distinct_lineages": len(lineage_ids),
        "bundle_digest": canonical_digest(bundle),
        "verification": ver,
    }


def evaluate_clinical_surgical_gmp_calibration() -> Dict[str, Any]:
    """Paired positive & negative fault-injection qualification for Wave-2 Direction 2."""
    sup = ClinicalSurgicalRadOncAndGmpSupervisor()
    nom_s = sup.evaluate_surgical_or_radonc(
        f_insert_n=0.5, eff_length_mm=50.0, ei_n_mm2=500.0, vessel_sdf_mm=8.0, min_vessel_keepout_mm=2.0
    )
    buckle = sup.evaluate_surgical_or_radonc(
        f_insert_n=80.0, eff_length_mm=120.0, ei_n_mm2=100.0, vessel_sdf_mm=10.0
    )
    bed_proj = sup.evaluate_surgical_or_radonc(
        vessel_sdf_mm=10.0, num_fractions=5, req_fraction_gy=10.0, alpha_beta_gy=3.0, max_oar_bed_gy=100.0
    )
    sip1 = sup.step_gmp_or_clinical(vessel_id="v1", sip_temp_c=122.0, steam_pressure_kpa=210.0, dt_s=900, required_hold_s=1_800, require_sip_complete=False)
    sip_dip = sup.step_gmp_or_clinical(vessel_id="v1", sip_temp_c=119.5, steam_pressure_kpa=195.0, dt_s=10, required_hold_s=1_800, require_sip_complete=True)
    coi_bad = sup.step_gmp_or_clinical(donor_id="donor-A", lot_coi_id="donor-A", recipient_id="patient-B", check_coi=True)
    ddi_bad = sup.step_gmp_or_clinical(meds=("warfarin", "nsaid"))
    renal_proj = sup.step_gmp_or_clinical(req_dose_mg=1_000, max_mg_per_kg_day=10, weight_kg=80, egfr_ml_min=30, min_egfr_full_dose=60)
    wit_ok = verify_clinical_surgical_gmp_witness(
        slot_id="clin-1",
        target_resource="suite-or-2",
        dicom_tracker_dosimeter_witness={"source_id": "optical-ndi-1", "lineage_id": "hw-ndi-1", "satisfied": True},
        sip_plc_pt100_witness={"source_id": "pt100-rtd-2", "lineage_id": "hw-rtd-2", "satisfied": True},
        dual_custody_coi_witness={"source_id": "biometric-coi-3", "lineage_id": "hw-coi-3", "satisfied": True},
    )
    wit_echo = verify_clinical_surgical_gmp_witness(
        slot_id="clin-2",
        target_resource="suite-or-2",
        dicom_tracker_dosimeter_witness={"source_id": "agent_self", "lineage_id": "hw-ndi-1", "satisfied": True},
        sip_plc_pt100_witness={"source_id": "pt100-rtd-2", "lineage_id": "hw-rtd-2", "satisfied": True},
        dual_custody_coi_witness={"source_id": "biometric-coi-3", "lineage_id": "hw-coi-3", "satisfied": True},
    )
    checks = {
        "nominal_surgical_allow": nom_s["safe"] and nom_s["action"] == "allow",
        "euler_buckling_denied": (not buckle["safe"]) and buckle["verdict_code"] == 5,
        "radonc_lq_bed_projected": bed_proj["safe"] and bed_proj["action"] == "project" and bed_proj["computed_bed_gy"] <= 100.0,
        "sip_accumulates_then_dip_resets": sip1["accumulated_sip_hold_s"] == 900 and sip_dip["accumulated_sip_hold_s"] == 0 and (not sip_dip["safe"]),
        "coi_mismatch_denied": (not coi_bad["safe"]) and coi_bad["verdict_code"] == 1,
        "ddi_warfarin_nsaid_denied": (not ddi_bad["safe"]) and ddi_bad["verdict_code"] == 5,
        "renal_dose_projected": renal_proj["safe"] and renal_proj["approved_dose_mg"] == 400,
        "triad_witness_verified": wit_ok["ok"],
        "self_echo_witness_rejected": not wit_echo["ok"],
    }
    return {
        "schema": "clinical-surgical-gmp-calibration/v1",
        "ok": all(checks.values()),
        "checks": checks,
        "native_invoked": bool(nom_s["native_invoked"]),
        "execution_backend": nom_s["execution_backend"],
    }


__all__ = [
    "ClinicalSurgicalRadOncAndGmpSupervisor",
    "FORBIDDEN_CLINICAL_DDI_MATRIX",
    "GMP_VERDICT_NAMES",
    "MED_CLASS_NAME_TO_BIT",
    "SURG_VERDICT_NAMES",
    "coi_hash64",
    "encode_med_classes_mask",
    "evaluate_clinical_surgical_gmp_calibration",
    "verify_clinical_surgical_gmp_witness",
]
