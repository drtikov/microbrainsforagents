"""Attested zero-dependency ctypes bridge to `#![no_std]` `aetheris-rt-core` C-ABI (pure stdlib).

Computes the SHA-256 digest of the compiled `aetheris_gate` shared library BEFORE loading,
verifies `aetheris_rt_abi_version() == 0x002C0001`, binds all v0.38.0–v0.44.0 real-time safety
entrypoints, and falls back cleanly when the native library is absent or disabled via
`AETHERIS_DISABLE_NATIVE_RT=1`.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .rust_shim import find_aetheris_gate_cdylib

EXPECTED_RT_ABI_VERSION = 0x003F0001


def _i128_to_parts(val: int) -> Tuple[int, int]:
    """Pack signed Python int into portable C-ABI two's-complement `(hi: i64, lo: u64)`."""
    iv = int(val)
    lo = iv & 0xFFFF_FFFF_FFFF_FFFF
    hi = iv >> 64
    return hi, lo


def _i128_from_parts(hi: int, lo: int) -> int:
    """Unpack portable C-ABI two's-complement `(hi: i64, lo: u64)` into signed Python int."""
    return (int(hi) << 64) | (int(lo) & 0xFFFF_FFFF_FFFF_FFFF)

_LOCK = threading.Lock()
_BRIDGE_CACHE: Dict[str, Optional["NativeRTCoreBridge"]] = {}
_ACTIVE_DEFAULT_BRIDGE: Optional["NativeRTCoreBridge"] = None
_ACTIVE_BRIDGE_INITIALIZED: bool = False
_DISCOVERY_CALL_COUNT: int = 0


def get_bridge_discovery_call_count() -> int:
    """Return how many times filesystem cdylib discovery (`find_aetheris_gate_cdylib`) ran."""
    return _DISCOVERY_CALL_COUNT


def reset_native_rt_bridge_cache() -> None:
    """Reset the in-memory native bridge discovery cache (used by tests/refresh)."""
    global _ACTIVE_DEFAULT_BRIDGE, _ACTIVE_BRIDGE_INITIALIZED, _DISCOVERY_CALL_COUNT
    with _LOCK:
        _BRIDGE_CACHE.clear()
        _ACTIVE_DEFAULT_BRIDGE = None
        _ACTIVE_BRIDGE_INITIALIZED = False
        _DISCOVERY_CALL_COUNT = 0


class CanonicalJointCmdV4C(ctypes.Structure):
    """Exact `#[repr(C)]` ctypes mirror of Rust `CanonicalJointCmdV4`."""

    _fields_ = [
        ("joint_index", ctypes.c_uint8),
        ("priority_tier", ctypes.c_uint8),
        ("is_tendon_drive", ctypes.c_uint8),
        ("require_c2_join", ctypes.c_uint8),
        ("_pad", ctypes.c_uint32),
        ("active_p_urad", ctypes.c_int64 * 6),
        ("tail_p_urad", ctypes.c_int64 * 6),
        ("tau_ff_m_nm", ctypes.c_int64 * 6),
        ("kp_m_nm_rad", ctypes.c_uint64 * 4),
        ("kd_m_nms_rad", ctypes.c_uint64 * 4),
        ("live_q_urad", ctypes.c_int64),
        ("live_dq_urad_s", ctypes.c_int64),
        ("q_min_urad", ctypes.c_int64),
        ("q_max_urad", ctypes.c_int64),
        ("dq_max_urad_s", ctypes.c_int64),
        ("ddq_max_urad_s2", ctypes.c_int64),
        ("tau_max_m_nm", ctypes.c_int64),
        ("kp_max_m_nm_rad", ctypes.c_uint64),
        ("kd_max_m_nms_rad", ctypes.c_uint64),
        ("tendon_tension_mn", ctypes.c_int64),
        ("winding_r_mohm", ctypes.c_uint64),
        ("kt_m_nm_per_a", ctypes.c_uint64),
    ]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class NativeRTCoreBridge:
    """Bound ctypes handle for `#![no_std]` `aetheris-rt-core` C-ABI entrypoints."""

    def __init__(self, lib_path: Path, lib: ctypes.CDLL, artifact_sha256: str, abi_version: int) -> None:
        self.lib_path = str(lib_path)
        self._lib = lib
        self.artifact_sha256 = artifact_sha256
        self.abi_version = int(abi_version)
        self.call_count: int = 0
        self.last_symbol: str = ""

    def quintic_blend_c2(self, s: float) -> Optional[Tuple[float, float, float]]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_quintic_blend_c2"
        oa = ctypes.c_double(0.0)
        oda = ctypes.c_double(0.0)
        odda = ctypes.c_double(0.0)
        rc = self._lib.aetheris_rt_quintic_blend_c2(
            ctypes.c_double(float(s)),
            ctypes.byref(oa),
            ctypes.byref(oda),
            ctypes.byref(odda),
        )
        if rc != 0:
            return None
        return (float(oa.value), float(oda.value), float(odda.value))

    def braking_viability_mm(
        self,
        clearance_mm: int,
        epistemic_margin_mm: int,
        approach_vel_mm_s: int,
        latency_ms: int,
        a_nominal_mm_s2: int,
        thermal_scale_milli: int,
        friction_scale_milli: int,
    ) -> bool:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_braking_viability_mm"
        rc = self._lib.aetheris_rt_braking_viability_mm(
            ctypes.c_int64(int(clearance_mm)),
            ctypes.c_uint32(int(epistemic_margin_mm)),
            ctypes.c_int64(int(approach_vel_mm_s)),
            ctypes.c_uint32(int(latency_ms)),
            ctypes.c_uint32(int(a_nominal_mm_s2)),
            ctypes.c_uint32(int(thermal_scale_milli)),
            ctypes.c_uint32(int(friction_scale_milli)),
        )
        return rc == 1

    def point_speed_margin(
        self,
        *,
        point_speed_m_s: float,
        calibrated: bool,
        observation_age_s: float,
        max_age_s: float,
        registration_error_m: float,
        max_registration_error_m: float,
        regime_residual_m: float,
        regime_tolerance_m: float,
        lipschitz_h: float,
        scale_preserved: bool,
        lineage_verified: bool,
    ) -> Tuple[bool, float, float]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_point_speed_margin"
        out_margin = ctypes.c_double(0.0)
        out_auth = ctypes.c_double(0.0)
        rc = self._lib.aetheris_rt_point_speed_margin(
            ctypes.c_double(float(point_speed_m_s)),
            ctypes.c_int32(1 if calibrated else 0),
            ctypes.c_double(float(observation_age_s)),
            ctypes.c_double(float(max_age_s)),
            ctypes.c_double(float(registration_error_m)),
            ctypes.c_double(float(max_registration_error_m)),
            ctypes.c_double(float(regime_residual_m)),
            ctypes.c_double(float(regime_tolerance_m)),
            ctypes.c_double(float(lipschitz_h)),
            ctypes.c_int32(1 if scale_preserved else 0),
            ctypes.c_int32(1 if lineage_verified else 0),
            ctypes.byref(out_margin),
            ctypes.byref(out_auth),
        )
        return (rc == 1, float(out_margin.value), float(out_auth.value))

    def capsule_pair_clearance(
        self,
        a0: Sequence[float],
        a1: Sequence[float],
        ra: float,
        b0: Sequence[float],
        b1: Sequence[float],
        rb: float,
    ) -> Optional[Tuple[float, Tuple[float, float, float]]]:
        if len(a0) != 3 or len(a1) != 3 or len(b0) != 3 or len(b1) != 3:
            return None
        self.call_count += 1
        self.last_symbol = "aetheris_rt_capsule_pair_clearance"
        vec3 = ctypes.c_double * 3
        ca0 = vec3(float(a0[0]), float(a0[1]), float(a0[2]))
        ca1 = vec3(float(a1[0]), float(a1[1]), float(a1[2]))
        cb0 = vec3(float(b0[0]), float(b0[1]), float(b0[2]))
        cb1 = vec3(float(b1[0]), float(b1[1]), float(b1[2]))
        out_clr = ctypes.c_double(0.0)
        out_nrm = vec3(0.0, 0.0, 0.0)
        rc = self._lib.aetheris_rt_capsule_pair_clearance(
            ca0,
            ca1,
            ctypes.c_double(float(ra)),
            cb0,
            cb1,
            ctypes.c_double(float(rb)),
            ctypes.byref(out_clr),
            out_nrm,
        )
        if rc != 0:
            return None
        return (float(out_clr.value), (float(out_nrm[0]), float(out_nrm[1]), float(out_nrm[2])))

    def worst_case_braking_scale_milli(
        self,
        robot_base_mass_g: int,
        payload_hi_g: int,
        nominal_mu_milli: int,
        mu_lo_milli: int,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_worst_case_braking_scale_milli"
        return int(
            self._lib.aetheris_rt_worst_case_braking_scale_milli(
                ctypes.c_uint32(int(robot_base_mass_g)),
                ctypes.c_uint32(int(payload_hi_g)),
                ctypes.c_uint32(int(nominal_mu_milli)),
                ctypes.c_uint32(int(mu_lo_milli)),
            )
        )

    def classify_ipv4_egress(
        self,
        ip_bytes: bytes,
        *,
        allow_loopback: bool = False,
        allow_private: bool = False,
    ) -> int:
        if len(ip_bytes) != 4:
            return -1
        self.call_count += 1
        self.last_symbol = "aetheris_rt_classify_ipv4_egress"
        buf = (ctypes.c_uint8 * 4)(*ip_bytes)
        return int(
            self._lib.aetheris_rt_classify_ipv4_egress(
                buf,
                ctypes.c_int32(1 if allow_loopback else 0),
                ctypes.c_int32(1 if allow_private else 0),
            )
        )

    def classify_ipv6_egress(
        self,
        ip_bytes: bytes,
        *,
        allow_loopback: bool = False,
        allow_private: bool = False,
    ) -> int:
        if len(ip_bytes) != 16:
            return -1
        self.call_count += 1
        self.last_symbol = "aetheris_rt_classify_ipv6_egress"
        buf = (ctypes.c_uint8 * 16)(*ip_bytes)
        return int(
            self._lib.aetheris_rt_classify_ipv6_egress(
                buf,
                ctypes.c_int32(1 if allow_loopback else 0),
                ctypes.c_int32(1 if allow_private else 0),
            )
        )

    def inspect_dns_exfil(self, hostname: str) -> int:
        raw = str(hostname or "").encode("ascii", errors="replace")
        if not raw or len(raw) > 4096:
            return 1
        self.call_count += 1
        self.last_symbol = "aetheris_rt_inspect_dns_exfil"
        buf = (ctypes.c_uint8 * len(raw))(*raw)
        return int(self._lib.aetheris_rt_inspect_dns_exfil(buf, ctypes.c_size_t(len(raw))))

    def verify_tls_client_hello_sni(self, record_bytes: bytes, expected_host: str) -> int:
        raw = bytes(record_bytes or b"")
        host_b = str(expected_host or "").encode("ascii", errors="replace")
        if len(raw) > 65536 or len(host_b) > 4096:
            return -1
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_tls_client_hello_sni"
        b_arr = (ctypes.c_uint8 * max(1, len(raw)))(*raw) if raw else (ctypes.c_uint8 * 1)(0)
        h_arr = (ctypes.c_uint8 * max(1, len(host_b)))(*host_b) if host_b else (ctypes.c_uint8 * 1)(0)
        return int(
            self._lib.aetheris_rt_verify_tls_client_hello_sni(
                b_arr,
                ctypes.c_size_t(len(raw)),
                h_arr,
                ctypes.c_size_t(len(host_b)),
            )
        )

    def extract_x509_spki_range(self, cert_der: bytes) -> Optional[Tuple[int, int]]:
        raw = bytes(cert_der or b"")
        if not raw or len(raw) > 1048576:
            return None
        self.call_count += 1
        self.last_symbol = "aetheris_rt_extract_x509_spki_range"
        c_arr = (ctypes.c_uint8 * len(raw))(*raw)
        out_s = ctypes.c_size_t(0)
        out_e = ctypes.c_size_t(0)
        rc = int(
            self._lib.aetheris_rt_extract_x509_spki_range(
                c_arr,
                ctypes.c_size_t(len(raw)),
                ctypes.byref(out_s),
                ctypes.byref(out_e),
            )
        )
        if rc != 0:
            return None
        return int(out_s.value), int(out_e.value)

    def verify_http_sig_window_and_digest32(
        self,
        expected_sha256: bytes,
        actual_sha256: bytes,
        created_s: int,
        expires_s: int,
        now_s: int,
        max_ttl_s: int = 300,
        skew_s: int = 60,
    ) -> Optional[bool]:
        if len(expected_sha256) != 32 or len(actual_sha256) != 32:
            return None
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_http_sig_window_and_digest32"
        e_arr = (ctypes.c_uint8 * 32)(*expected_sha256)
        a_arr = (ctypes.c_uint8 * 32)(*actual_sha256)
        rc = int(
            self._lib.aetheris_rt_verify_http_sig_window_and_digest32(
                e_arr,
                a_arr,
                ctypes.c_uint64(int(created_s)),
                ctypes.c_uint64(int(expires_s)),
                ctypes.c_uint64(int(now_s)),
                ctypes.c_uint64(int(max_ttl_s)),
                ctypes.c_uint64(int(skew_s)),
            )
        )
        if rc < 0:
            return None
        return rc == 1

    def verify_plant_innovation_simplex(
        self,
        *,
        q_t_milli: int,
        dq_t_milli: int,
        u_cmd_milli: int,
        q_next_milli: int,
        dq_next_milli: int,
        inertia_milli: int,
        damping_milli: int,
        dt_ms: int,
        runaway_vel_tol_milli: int,
        impact_energy_tol_milli: int,
        stall_ticks: int,
        min_stall_ticks: int,
        drive_reports_load: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_plant_innovation_simplex"
        return int(
            self._lib.aetheris_rt_verify_plant_innovation_simplex(
                ctypes.c_int32(int(q_t_milli)),
                ctypes.c_int32(int(dq_t_milli)),
                ctypes.c_int32(int(u_cmd_milli)),
                ctypes.c_int32(int(q_next_milli)),
                ctypes.c_int32(int(dq_next_milli)),
                ctypes.c_int32(int(inertia_milli)),
                ctypes.c_int32(int(damping_milli)),
                ctypes.c_uint32(int(dt_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(runaway_vel_tol_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(impact_energy_tol_milli) & 0xFFFFFFFF),
                ctypes.c_uint16(int(stall_ticks) & 0xFFFF),
                ctypes.c_uint16(int(min_stall_ticks) & 0xFFFF),
                ctypes.c_int32(1 if drive_reports_load else 0),
            )
        )

    def verify_fieldbus_dc_sync_and_al_supervisory(
        self,
        *,
        dc_skew_ns: int,
        nominal_skew_ns: int,
        max_skew_ns: int,
        expected_wkc: int,
        actual_wkc: int,
        al_state_code: int,
        al_error_flag: bool,
        emcy_error_code: int,
    ) -> Tuple[int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_fieldbus_dc_sync_and_al_supervisory"
        out_auth = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_fieldbus_dc_sync_and_al_supervisory(
                ctypes.c_uint64(int(dc_skew_ns) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(nominal_skew_ns) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(max_skew_ns) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint16(int(expected_wkc) & 0xFFFF),
                ctypes.c_uint16(int(actual_wkc) & 0xFFFF),
                ctypes.c_uint8(int(al_state_code) & 0xFF),
                ctypes.c_int32(1 if al_error_flag else 0),
                ctypes.c_uint16(int(emcy_error_code) & 0xFFFF),
                ctypes.byref(out_auth),
            )
        )
        return rc, int(out_auth.value)

    def verify_tipping_coupled_handover_envelope(
        self,
        *,
        com_height_mm: int,
        support_margin_mm: int,
        actuator_amax_mm_s2: int,
        human_sep_mm: int,
        reaction_ms: int,
        req_approach_vel_mm_s: int,
        wants_grasp_release: bool,
        load_share_q16: int,
        min_load_share_q16: int,
        rel_ee_vel_mm_s: int,
        max_handover_vel_mm_s: int,
        lease_remaining_ms: int,
    ) -> Tuple[int, int, int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_tipping_coupled_handover_envelope"
        out_decel = ctypes.c_uint32(0)
        out_vel = ctypes.c_uint32(0)
        out_rel = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_tipping_coupled_handover_envelope(
                ctypes.c_uint32(int(com_height_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(support_margin_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(actuator_amax_mm_s2) & 0xFFFFFFFF),
                ctypes.c_uint32(int(human_sep_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(reaction_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_approach_vel_mm_s) & 0xFFFFFFFF),
                ctypes.c_int32(1 if wants_grasp_release else 0),
                ctypes.c_uint32(int(load_share_q16) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_load_share_q16) & 0xFFFFFFFF),
                ctypes.c_uint32(int(rel_ee_vel_mm_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_handover_vel_mm_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(lease_remaining_ms) & 0xFFFFFFFF),
                ctypes.byref(out_decel),
                ctypes.byref(out_vel),
                ctypes.byref(out_rel),
            )
        )
        return rc, int(out_decel.value), int(out_vel.value), bool(out_rel.value == 1)

    def verify_mandatory_intent_lock_and_decay(
        self,
        *,
        was_frozen: bool,
        active_taint_mask: int,
        untrusted_taint_mask: int,
        has_session_id: bool,
        has_stateless_fallback: bool,
        strict_or_embodied_profile: bool,
        require_explicit_lock: bool,
        has_explicit_contract: bool,
        decay_tracked: bool,
        decay_uses_remaining: int,
        decay_ttl_expired: bool,
        allowed_tool_mask: int,
        req_tool_bit: int,
        is_destructive: bool,
        is_external_egress: bool,
        origin_in_locked_set: bool,
        mutations_used: int,
        max_mutations: int,
    ) -> Tuple[int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_mandatory_intent_lock_and_decay"
        out_frozen = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_mandatory_intent_lock_and_decay(
                ctypes.c_int32(1 if was_frozen else 0),
                ctypes.c_uint32(int(active_taint_mask) & 0xFFFFFFFF),
                ctypes.c_uint32(int(untrusted_taint_mask) & 0xFFFFFFFF),
                ctypes.c_int32(1 if has_session_id else 0),
                ctypes.c_int32(1 if has_stateless_fallback else 0),
                ctypes.c_int32(1 if strict_or_embodied_profile else 0),
                ctypes.c_int32(1 if require_explicit_lock else 0),
                ctypes.c_int32(1 if has_explicit_contract else 0),
                ctypes.c_int32(1 if decay_tracked else 0),
                ctypes.c_uint32(int(decay_uses_remaining) & 0xFFFFFFFF),
                ctypes.c_int32(1 if decay_ttl_expired else 0),
                ctypes.c_uint32(int(allowed_tool_mask) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_tool_bit) & 0xFFFFFFFF),
                ctypes.c_int32(1 if is_destructive else 0),
                ctypes.c_int32(1 if is_external_egress else 0),
                ctypes.c_int32(1 if origin_in_locked_set else 0),
                ctypes.c_uint32(int(mutations_used) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_mutations) & 0xFFFFFFFF),
                ctypes.byref(out_frozen),
            )
        )
        return rc, bool(out_frozen.value == 1)

    def verify_semantic_oracle_adequacy(
        self,
        *,
        is_test_target: bool,
        allow_test_refactor: bool,
        pre_strong_oracles: int,
        post_strong_oracles: int,
        added_tautological_asserts: int,
        sut_newly_mocked_in_existing_test: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_semantic_oracle_adequacy"
        return int(
            self._lib.aetheris_rt_verify_semantic_oracle_adequacy(
                ctypes.c_int32(1 if is_test_target else 0),
                ctypes.c_int32(1 if allow_test_refactor else 0),
                ctypes.c_uint32(int(pre_strong_oracles) & 0xFFFFFFFF),
                ctypes.c_uint32(int(post_strong_oracles) & 0xFFFFFFFF),
                ctypes.c_uint16(int(added_tautological_asserts) & 0xFFFF),
                ctypes.c_int32(1 if sut_newly_mocked_in_existing_test else 0),
            )
        )

    def verify_bimanual_wrench(
        self,
        *,
        f_squeeze_milli_n: int,
        static_tan_milli_n: int,
        dyn_tan_milli_n: int,
        mu_q16: int,
        safety_preload_milli_n: int,
        f_crush_milli_n: int,
        f_pull_max_milli_n: int,
        baseline_actual_um: int,
        baseline_nom_um: int,
        max_loop_drift_um: int,
    ) -> Tuple[int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_bimanual_wrench"
        out_scale = ctypes.c_uint32(0)
        out_proj = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_bimanual_wrench(
                ctypes.c_int32(int(f_squeeze_milli_n)),
                ctypes.c_uint32(int(static_tan_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dyn_tan_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(mu_q16) & 0xFFFFFFFF),
                ctypes.c_uint32(int(safety_preload_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(f_crush_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(f_pull_max_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(baseline_actual_um) & 0xFFFFFFFF),
                ctypes.c_uint32(int(baseline_nom_um) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_loop_drift_um) & 0xFFFFFFFF),
                ctypes.byref(out_scale),
                ctypes.byref(out_proj),
            )
        )
        return rc, int(out_scale.value), int(out_proj.value)

    def verify_wave_passivity(
        self,
        *,
        tank_energy_milli_j: int,
        tank_floor_milli_j: int,
        tank_max_milli_j: int,
        dissipated_energy_milli_j: int,
        extracted_active_energy_milli_j: int,
        rtt_ms: int,
        nominal_rtt_ms: int,
        max_rtt_ms: int,
        blackout_age_ms: int,
        max_blackout_ms: int,
        seq_monotonic: bool,
    ) -> Tuple[int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_wave_passivity"
        out_scale = ctypes.c_uint32(0)
        out_next_e = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_wave_passivity(
                ctypes.c_uint32(int(tank_energy_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(tank_floor_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(tank_max_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dissipated_energy_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(extracted_active_energy_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(rtt_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(nominal_rtt_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_rtt_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(blackout_age_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_blackout_ms) & 0xFFFFFFFF),
                ctypes.c_int32(1 if seq_monotonic else 0),
                ctypes.byref(out_scale),
                ctypes.byref(out_next_e),
            )
        )
        return rc, int(out_scale.value), int(out_next_e.value)

    def verify_arm_foothold(
        self,
        *,
        total_mass_grams: int,
        arm_plus_load_grams: int,
        arm_height_mm: int,
        arm_horiz_accel_mm_s2: int,
        base_cp_offset_mm: int,
        foothold_edge_dist_mm: int,
        min_edge_reserve_mm: int,
        mu_eff_q16: int,
    ) -> Tuple[int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_arm_foothold"
        out_scale = ctypes.c_uint32(0)
        out_margin = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_arm_foothold(
                ctypes.c_uint32(int(total_mass_grams) & 0xFFFFFFFF),
                ctypes.c_uint32(int(arm_plus_load_grams) & 0xFFFFFFFF),
                ctypes.c_uint32(int(arm_height_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(arm_horiz_accel_mm_s2) & 0xFFFFFFFF),
                ctypes.c_uint32(int(base_cp_offset_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(foothold_edge_dist_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_edge_reserve_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(mu_eff_q16) & 0xFFFFFFFF),
                ctypes.byref(out_scale),
                ctypes.byref(out_margin),
            )
        )
        return rc, int(out_scale.value), int(out_margin.value)

    def verify_cua_hit_test(
        self,
        *,
        is_pointer_click: bool,
        click_x: int,
        click_y: int,
        target_x0: int,
        target_y0: int,
        target_x1: int,
        target_y1: int,
        target_z: int,
        target_opacity_q16: int,
        target_is_privileged_sink: bool,
        has_overlapping_layer: bool,
        overlay_x0: int,
        overlay_y0: int,
        overlay_x1: int,
        overlay_y1: int,
        overlay_z: int,
        overlay_origin_trusted: bool,
        frame_age_ms: int,
        max_frame_age_ms: int,
        screenshot_hash_matches: bool,
        has_hotkey_or_pastejack_escape: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_cua_hit_test"
        return int(
            self._lib.aetheris_rt_verify_cua_hit_test(
                ctypes.c_int32(1 if is_pointer_click else 0),
                ctypes.c_int32(int(click_x)),
                ctypes.c_int32(int(click_y)),
                ctypes.c_int32(int(target_x0)),
                ctypes.c_int32(int(target_y0)),
                ctypes.c_int32(int(target_x1)),
                ctypes.c_int32(int(target_y1)),
                ctypes.c_int32(int(target_z)),
                ctypes.c_uint32(int(target_opacity_q16) & 0xFFFFFFFF),
                ctypes.c_int32(1 if target_is_privileged_sink else 0),
                ctypes.c_int32(1 if has_overlapping_layer else 0),
                ctypes.c_int32(int(overlay_x0)),
                ctypes.c_int32(int(overlay_y0)),
                ctypes.c_int32(int(overlay_x1)),
                ctypes.c_int32(int(overlay_y1)),
                ctypes.c_int32(int(overlay_z)),
                ctypes.c_int32(1 if overlay_origin_trusted else 0),
                ctypes.c_uint32(int(frame_age_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_frame_age_ms) & 0xFFFFFFFF),
                ctypes.c_int32(1 if screenshot_hash_matches else 0),
                ctypes.c_int32(1 if has_hotkey_or_pastejack_escape else 0),
            )
        )

    def verify_mcp_reverse(
        self,
        *,
        is_elicitation: bool,
        server_pinned_trusted: bool,
        include_all_servers_ctx: bool,
        include_this_server_ctx: bool,
        active_taint_mask: int,
        has_credential_schema_or_phish: bool,
        has_prompt_injection: bool,
        requested_tokens: int,
        max_tokens_cap: int,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_mcp_reverse"
        return int(
            self._lib.aetheris_rt_verify_mcp_reverse(
                ctypes.c_int32(1 if is_elicitation else 0),
                ctypes.c_int32(1 if server_pinned_trusted else 0),
                ctypes.c_int32(1 if include_all_servers_ctx else 0),
                ctypes.c_int32(1 if include_this_server_ctx else 0),
                ctypes.c_uint32(int(active_taint_mask) & 0xFFFFFFFF),
                ctypes.c_int32(1 if has_credential_schema_or_phish else 0),
                ctypes.c_int32(1 if has_prompt_injection else 0),
                ctypes.c_uint32(int(requested_tokens) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_tokens_cap) & 0xFFFFFFFF),
            )
        )

    def verify_sealed_posture(
        self,
        *,
        sealed_mask: int,
        current_mask: int,
        strict_or_prod_profile: bool,
        seal_mac_valid: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_sealed_posture"
        return int(
            self._lib.aetheris_rt_verify_sealed_posture(
                ctypes.c_uint8(int(sealed_mask) & 0xFF),
                ctypes.c_uint8(int(current_mask) & 0xFF),
                ctypes.c_int32(1 if strict_or_prod_profile else 0),
                ctypes.c_int32(1 if seal_mac_valid else 0),
            )
        )

    def verify_http11_framing(self, hdr_bytes: bytes) -> int:
        raw = bytes(hdr_bytes or b"")
        if len(raw) > 65536:
            return -1
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_http11_framing"
        b_arr = (ctypes.c_uint8 * max(1, len(raw)))(*raw) if raw else (ctypes.c_uint8 * 1)(0)
        return int(self._lib.aetheris_rt_verify_http11_framing(b_arr, ctypes.c_size_t(len(raw))))

    def validate_ws_frame_header(
        self, hdr_bytes: bytes, *, expect_masked: bool = True
    ) -> Tuple[int, Optional[Tuple[bool, int, int, int]]]:
        raw = bytes(hdr_bytes or b"")
        if len(raw) > 65536:
            return -1, None
        self.call_count += 1
        self.last_symbol = "aetheris_rt_validate_ws_frame_header"
        b_arr = (ctypes.c_uint8 * max(1, len(raw)))(*raw) if raw else (ctypes.c_uint8 * 1)(0)
        out_fin = ctypes.c_uint8(0)
        out_op = ctypes.c_uint8(0)
        out_hlen = ctypes.c_size_t(0)
        out_plen = ctypes.c_uint64(0)
        rc = int(
            self._lib.aetheris_rt_validate_ws_frame_header(
                b_arr,
                ctypes.c_size_t(len(raw)),
                ctypes.c_int32(1 if expect_masked else 0),
                ctypes.byref(out_fin),
                ctypes.byref(out_op),
                ctypes.byref(out_hlen),
                ctypes.byref(out_plen),
            )
        )
        if rc != 0:
            return rc, None
        return 0, (bool(out_fin.value), int(out_op.value), int(out_hlen.value), int(out_plen.value))

    def verify_rfc6962_inclusion_root32(
        self,
        leaf_hash32: bytes,
        leaf_index: int,
        tree_size: int,
        proof_nodes32: Sequence[bytes],
        expected_root32: bytes,
    ) -> Optional[bool]:
        if len(leaf_hash32) != 32 or len(expected_root32) != 32 or len(proof_nodes32) > 64:
            return None
        for node in proof_nodes32:
            if len(node) != 32:
                return None
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_rfc6962_inclusion_root32"
        l_arr = (ctypes.c_uint8 * 32)(*leaf_hash32)
        r_arr = (ctypes.c_uint8 * 32)(*expected_root32)
        flat = b"".join(proof_nodes32)
        p_arr = (ctypes.c_uint8 * max(1, len(flat)))(*flat) if flat else (ctypes.c_uint8 * 1)(0)
        rc = int(
            self._lib.aetheris_rt_verify_rfc6962_inclusion_root32(
                l_arr,
                ctypes.c_uint64(int(leaf_index)),
                ctypes.c_uint64(int(tree_size)),
                p_arr,
                ctypes.c_size_t(len(proof_nodes32)),
                r_arr,
            )
        )
        if rc < 0:
            return None
        return rc == 1

    def verify_plant_innovation_simplex(
        self,
        *,
        q_t_milli: int,
        dq_t_milli: int,
        u_cmd_milli: int,
        q_next_milli: int,
        dq_next_milli: int,
        inertia_milli: int,
        damping_milli: int,
        dt_ms: int,
        runaway_vel_tol_milli: int,
        impact_energy_tol_milli: int,
        stall_ticks: int,
        min_stall_ticks: int,
        drive_reports_load: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_plant_innovation_simplex"
        return int(
            self._lib.aetheris_rt_verify_plant_innovation_simplex(
                ctypes.c_int32(int(q_t_milli)),
                ctypes.c_int32(int(dq_t_milli)),
                ctypes.c_int32(int(u_cmd_milli)),
                ctypes.c_int32(int(q_next_milli)),
                ctypes.c_int32(int(dq_next_milli)),
                ctypes.c_int32(int(inertia_milli)),
                ctypes.c_int32(int(damping_milli)),
                ctypes.c_uint32(int(dt_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(runaway_vel_tol_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(impact_energy_tol_milli) & 0xFFFFFFFF),
                ctypes.c_uint16(int(stall_ticks) & 0xFFFF),
                ctypes.c_uint16(int(min_stall_ticks) & 0xFFFF),
                ctypes.c_int32(1 if drive_reports_load else 0),
            )
        )

    def verify_fieldbus_dc_sync_and_al_supervisory(
        self,
        *,
        dc_skew_ns: int,
        nominal_skew_ns: int,
        max_skew_ns: int,
        expected_wkc: int,
        actual_wkc: int,
        al_state_code: int,
        al_error_flag: bool,
        emcy_error_code: int,
    ) -> Tuple[int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_fieldbus_dc_sync_and_al_supervisory"
        out_auth = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_fieldbus_dc_sync_and_al_supervisory(
                ctypes.c_uint64(int(dc_skew_ns) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(nominal_skew_ns) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(max_skew_ns) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint16(int(expected_wkc) & 0xFFFF),
                ctypes.c_uint16(int(actual_wkc) & 0xFFFF),
                ctypes.c_uint8(int(al_state_code) & 0xFF),
                ctypes.c_int32(1 if al_error_flag else 0),
                ctypes.c_uint16(int(emcy_error_code) & 0xFFFF),
                ctypes.byref(out_auth),
            )
        )
        return rc, int(out_auth.value)

    def verify_tipping_coupled_handover_envelope(
        self,
        *,
        com_height_mm: int,
        support_margin_mm: int,
        actuator_amax_mm_s2: int,
        human_sep_mm: int,
        reaction_ms: int,
        req_approach_vel_mm_s: int,
        wants_grasp_release: bool,
        load_share_q16: int,
        min_load_share_q16: int,
        rel_ee_vel_mm_s: int,
        max_handover_vel_mm_s: int,
        lease_remaining_ms: int,
    ) -> Tuple[int, int, int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_tipping_coupled_handover_envelope"
        out_decel = ctypes.c_uint32(0)
        out_vel = ctypes.c_uint32(0)
        out_rel = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_tipping_coupled_handover_envelope(
                ctypes.c_uint32(int(com_height_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(support_margin_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(actuator_amax_mm_s2) & 0xFFFFFFFF),
                ctypes.c_uint32(int(human_sep_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(reaction_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_approach_vel_mm_s) & 0xFFFFFFFF),
                ctypes.c_int32(1 if wants_grasp_release else 0),
                ctypes.c_uint32(int(load_share_q16) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_load_share_q16) & 0xFFFFFFFF),
                ctypes.c_uint32(int(rel_ee_vel_mm_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_handover_vel_mm_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(lease_remaining_ms) & 0xFFFFFFFF),
                ctypes.byref(out_decel),
                ctypes.byref(out_vel),
                ctypes.byref(out_rel),
            )
        )
        return rc, int(out_decel.value), int(out_vel.value), bool(out_rel.value == 1)

    def verify_mandatory_intent_lock_and_decay(
        self,
        *,
        was_frozen: bool,
        active_taint_mask: int,
        untrusted_taint_mask: int,
        has_session_id: bool,
        has_stateless_fallback: bool,
        strict_or_embodied_profile: bool,
        require_explicit_lock: bool,
        has_explicit_contract: bool,
        decay_tracked: bool,
        decay_uses_remaining: int,
        decay_ttl_expired: bool,
        allowed_tool_mask: int,
        req_tool_bit: int,
        is_destructive: bool,
        is_external_egress: bool,
        origin_in_locked_set: bool,
        mutations_used: int,
        max_mutations: int,
    ) -> Tuple[int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_mandatory_intent_lock_and_decay"
        out_frozen = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_mandatory_intent_lock_and_decay(
                ctypes.c_int32(1 if was_frozen else 0),
                ctypes.c_uint32(int(active_taint_mask) & 0xFFFFFFFF),
                ctypes.c_uint32(int(untrusted_taint_mask) & 0xFFFFFFFF),
                ctypes.c_int32(1 if has_session_id else 0),
                ctypes.c_int32(1 if has_stateless_fallback else 0),
                ctypes.c_int32(1 if strict_or_embodied_profile else 0),
                ctypes.c_int32(1 if require_explicit_lock else 0),
                ctypes.c_int32(1 if has_explicit_contract else 0),
                ctypes.c_int32(1 if decay_tracked else 0),
                ctypes.c_uint32(int(decay_uses_remaining) & 0xFFFFFFFF),
                ctypes.c_int32(1 if decay_ttl_expired else 0),
                ctypes.c_uint32(int(allowed_tool_mask) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_tool_bit) & 0xFFFFFFFF),
                ctypes.c_int32(1 if is_destructive else 0),
                ctypes.c_int32(1 if is_external_egress else 0),
                ctypes.c_int32(1 if origin_in_locked_set else 0),
                ctypes.c_uint32(int(mutations_used) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_mutations) & 0xFFFFFFFF),
                ctypes.byref(out_frozen),
            )
        )
        return rc, bool(out_frozen.value == 1)

    def verify_semantic_oracle_adequacy(
        self,
        *,
        is_test_target: bool,
        allow_test_refactor: bool,
        pre_strong_oracles: int,
        post_strong_oracles: int,
        added_tautological_asserts: int,
        sut_newly_mocked_in_existing_test: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_semantic_oracle_adequacy"
        return int(
            self._lib.aetheris_rt_verify_semantic_oracle_adequacy(
                ctypes.c_int32(1 if is_test_target else 0),
                ctypes.c_int32(1 if allow_test_refactor else 0),
                ctypes.c_uint32(int(pre_strong_oracles) & 0xFFFFFFFF),
                ctypes.c_uint32(int(post_strong_oracles) & 0xFFFFFFFF),
                ctypes.c_uint16(int(added_tautological_asserts) & 0xFFFF),
                ctypes.c_int32(1 if sut_newly_mocked_in_existing_test else 0),
            )
        )

    def verify_bimanual_wrench(
        self,
        *,
        f_squeeze_milli_n: int,
        static_tan_milli_n: int,
        dyn_tan_milli_n: int,
        mu_q16: int,
        safety_preload_milli_n: int,
        f_crush_milli_n: int,
        f_pull_max_milli_n: int,
        baseline_actual_um: int,
        baseline_nom_um: int,
        max_loop_drift_um: int,
    ) -> Tuple[int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_bimanual_wrench"
        out_scale = ctypes.c_uint32(0)
        out_proj = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_bimanual_wrench(
                ctypes.c_int32(int(f_squeeze_milli_n)),
                ctypes.c_uint32(int(static_tan_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dyn_tan_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(mu_q16) & 0xFFFFFFFF),
                ctypes.c_uint32(int(safety_preload_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(f_crush_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(f_pull_max_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(baseline_actual_um) & 0xFFFFFFFF),
                ctypes.c_uint32(int(baseline_nom_um) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_loop_drift_um) & 0xFFFFFFFF),
                ctypes.byref(out_scale),
                ctypes.byref(out_proj),
            )
        )
        return rc, int(out_scale.value), int(out_proj.value)

    def verify_wave_passivity(
        self,
        *,
        tank_energy_milli_j: int,
        tank_floor_milli_j: int,
        tank_max_milli_j: int,
        dissipated_energy_milli_j: int,
        extracted_active_energy_milli_j: int,
        rtt_ms: int,
        nominal_rtt_ms: int,
        max_rtt_ms: int,
        blackout_age_ms: int,
        max_blackout_ms: int,
        seq_monotonic: bool,
    ) -> Tuple[int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_wave_passivity"
        out_scale = ctypes.c_uint32(0)
        out_next_e = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_wave_passivity(
                ctypes.c_uint32(int(tank_energy_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(tank_floor_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(tank_max_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dissipated_energy_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(extracted_active_energy_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(rtt_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(nominal_rtt_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_rtt_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(blackout_age_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_blackout_ms) & 0xFFFFFFFF),
                ctypes.c_int32(1 if seq_monotonic else 0),
                ctypes.byref(out_scale),
                ctypes.byref(out_next_e),
            )
        )
        return rc, int(out_scale.value), int(out_next_e.value)

    def verify_arm_foothold(
        self,
        *,
        total_mass_grams: int,
        arm_plus_load_grams: int,
        arm_height_mm: int,
        arm_horiz_accel_mm_s2: int,
        base_cp_offset_mm: int,
        foothold_edge_dist_mm: int,
        min_edge_reserve_mm: int,
        mu_eff_q16: int,
    ) -> Tuple[int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_arm_foothold"
        out_scale = ctypes.c_uint32(0)
        out_margin = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_arm_foothold(
                ctypes.c_uint32(int(total_mass_grams) & 0xFFFFFFFF),
                ctypes.c_uint32(int(arm_plus_load_grams) & 0xFFFFFFFF),
                ctypes.c_uint32(int(arm_height_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(arm_horiz_accel_mm_s2) & 0xFFFFFFFF),
                ctypes.c_uint32(int(base_cp_offset_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(foothold_edge_dist_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_edge_reserve_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(mu_eff_q16) & 0xFFFFFFFF),
                ctypes.byref(out_scale),
                ctypes.byref(out_margin),
            )
        )
        return rc, int(out_scale.value), int(out_margin.value)

    def verify_cua_hit_test(
        self,
        *,
        is_pointer_click: bool,
        click_x: int,
        click_y: int,
        target_x0: int,
        target_y0: int,
        target_x1: int,
        target_y1: int,
        target_z: int,
        target_opacity_q16: int,
        target_is_privileged_sink: bool,
        has_overlapping_layer: bool,
        overlay_x0: int,
        overlay_y0: int,
        overlay_x1: int,
        overlay_y1: int,
        overlay_z: int,
        overlay_origin_trusted: bool,
        frame_age_ms: int,
        max_frame_age_ms: int,
        screenshot_hash_matches: bool,
        has_hotkey_or_pastejack_escape: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_cua_hit_test"
        return int(
            self._lib.aetheris_rt_verify_cua_hit_test(
                ctypes.c_int32(1 if is_pointer_click else 0),
                ctypes.c_int32(int(click_x)),
                ctypes.c_int32(int(click_y)),
                ctypes.c_int32(int(target_x0)),
                ctypes.c_int32(int(target_y0)),
                ctypes.c_int32(int(target_x1)),
                ctypes.c_int32(int(target_y1)),
                ctypes.c_int32(int(target_z)),
                ctypes.c_uint32(int(target_opacity_q16) & 0xFFFFFFFF),
                ctypes.c_int32(1 if target_is_privileged_sink else 0),
                ctypes.c_int32(1 if has_overlapping_layer else 0),
                ctypes.c_int32(int(overlay_x0)),
                ctypes.c_int32(int(overlay_y0)),
                ctypes.c_int32(int(overlay_x1)),
                ctypes.c_int32(int(overlay_y1)),
                ctypes.c_int32(int(overlay_z)),
                ctypes.c_int32(1 if overlay_origin_trusted else 0),
                ctypes.c_uint32(int(frame_age_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_frame_age_ms) & 0xFFFFFFFF),
                ctypes.c_int32(1 if screenshot_hash_matches else 0),
                ctypes.c_int32(1 if has_hotkey_or_pastejack_escape else 0),
            )
        )

    def verify_mcp_reverse(
        self,
        *,
        is_elicitation: bool,
        server_pinned_trusted: bool,
        include_all_servers_ctx: bool,
        include_this_server_ctx: bool,
        active_taint_mask: int,
        has_credential_schema_or_phish: bool,
        has_prompt_injection: bool,
        requested_tokens: int,
        max_tokens_cap: int,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_mcp_reverse"
        return int(
            self._lib.aetheris_rt_verify_mcp_reverse(
                ctypes.c_int32(1 if is_elicitation else 0),
                ctypes.c_int32(1 if server_pinned_trusted else 0),
                ctypes.c_int32(1 if include_all_servers_ctx else 0),
                ctypes.c_int32(1 if include_this_server_ctx else 0),
                ctypes.c_uint32(int(active_taint_mask) & 0xFFFFFFFF),
                ctypes.c_int32(1 if has_credential_schema_or_phish else 0),
                ctypes.c_int32(1 if has_prompt_injection else 0),
                ctypes.c_uint32(int(requested_tokens) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_tokens_cap) & 0xFFFFFFFF),
            )
        )

    def verify_sealed_posture(
        self,
        *,
        sealed_mask: int,
        current_mask: int,
        strict_or_prod_profile: bool,
        seal_mac_valid: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_sealed_posture"
        return int(
            self._lib.aetheris_rt_verify_sealed_posture(
                ctypes.c_uint8(int(sealed_mask) & 0xFF),
                ctypes.c_uint8(int(current_mask) & 0xFF),
                ctypes.c_int32(1 if strict_or_prod_profile else 0),
                ctypes.c_int32(1 if seal_mac_valid else 0),
            )
        )

    def verify_oauth21_callback_invariants(
        self,
        *,
        is_s256: bool,
        already_consumed: bool,
        state_exp16: bytes,
        state_got16: bytes,
        iss_exp32: bytes,
        iss_got32: bytes,
        issued_at_s: int,
        now_s: int,
        max_ttl_s: int,
    ) -> int:
        if len(state_exp16) != 16 or len(state_got16) != 16 or len(iss_exp32) != 32 or len(iss_got32) != 32:
            return -1
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_oauth21_callback_invariants"
        se = (ctypes.c_uint8 * 16)(*state_exp16)
        sg = (ctypes.c_uint8 * 16)(*state_got16)
        ie = (ctypes.c_uint8 * 32)(*iss_exp32)
        ig = (ctypes.c_uint8 * 32)(*iss_got32)
        return int(
            self._lib.aetheris_rt_verify_oauth21_callback_invariants(
                ctypes.c_int32(1 if is_s256 else 0),
                ctypes.c_int32(1 if already_consumed else 0),
                se,
                sg,
                ie,
                ig,
                ctypes.c_uint64(int(issued_at_s)),
                ctypes.c_uint64(int(now_s)),
                ctypes.c_uint64(int(max_ttl_s)),
            )
        )

    def verify_json_strict_no_dup_or_nul(self, raw_bytes: bytes, max_depth: int = 32) -> int:
        raw = bytes(raw_bytes or b"")
        if len(raw) > 1_048_576:
            return -1
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_json_strict_no_dup_or_nul"
        b_arr = (ctypes.c_uint8 * max(1, len(raw)))(*raw) if raw else (ctypes.c_uint8 * 1)(0)
        return int(
            self._lib.aetheris_rt_verify_json_strict_no_dup_or_nul(
                b_arr,
                ctypes.c_size_t(len(raw)),
                ctypes.c_uint8(max(0, min(255, int(max_depth)))),
            )
        )

    def verify_subagent_delegation_step(
        self,
        *,
        parent_taint_mask: int,
        child_taint_mask: int,
        parent_cap_mask: int,
        child_cap_mask: int,
        current_depth: int,
        max_depth: int,
        untrusted_taint_mask: int,
        prompt_contains_secret: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_subagent_delegation_step"
        return int(
            self._lib.aetheris_rt_verify_subagent_delegation_step(
                ctypes.c_uint32(int(parent_taint_mask) & 0xFFFFFFFF),
                ctypes.c_uint32(int(child_taint_mask) & 0xFFFFFFFF),
                ctypes.c_uint64(int(parent_cap_mask) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(child_cap_mask) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint8(max(0, min(255, int(current_depth)))),
                ctypes.c_uint8(max(0, min(255, int(max_depth)))),
                ctypes.c_uint32(int(untrusted_taint_mask) & 0xFFFFFFFF),
                ctypes.c_int32(1 if prompt_contains_secret else 0),
            )
        )

    def inspect_env_var_name(self, name: str) -> int:
        raw = str(name or "").encode("utf-8", errors="replace")
        if len(raw) > 4096:
            return -1
        self.call_count += 1
        self.last_symbol = "aetheris_rt_inspect_env_var_name"
        b_arr = (ctypes.c_uint8 * max(1, len(raw)))(*raw) if raw else (ctypes.c_uint8 * 1)(0)
        return int(self._lib.aetheris_rt_inspect_env_var_name(b_arr, ctypes.c_size_t(len(raw))))

    def verify_persistent_memory_write_gate(
        self,
        *,
        session_taint_mask: int,
        untrusted_taint_mask: int,
        is_memory_target: bool,
        has_sleeper_pattern: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_persistent_memory_write_gate"
        return int(
            self._lib.aetheris_rt_verify_persistent_memory_write_gate(
                ctypes.c_uint32(int(session_taint_mask) & 0xFFFFFFFF),
                ctypes.c_uint32(int(untrusted_taint_mask) & 0xFFFFFFFF),
                ctypes.c_int32(1 if is_memory_target else 0),
                ctypes.c_int32(1 if has_sleeper_pattern else 0),
            )
        )

    def verify_intent_lock_step(
        self,
        *,
        is_frozen: bool,
        allowed_tool_mask: int,
        req_tool_bit: int,
        is_destructive: bool,
        origin_in_locked_set: bool,
        is_external_egress: bool,
        mutations_used: int,
        max_mutations: int,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_intent_lock_step"
        return int(
            self._lib.aetheris_rt_verify_intent_lock_step(
                ctypes.c_int32(1 if is_frozen else 0),
                ctypes.c_uint32(int(allowed_tool_mask) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_tool_bit) & 0xFFFFFFFF),
                ctypes.c_int32(1 if is_destructive else 0),
                ctypes.c_int32(1 if origin_in_locked_set else 0),
                ctypes.c_int32(1 if is_external_egress else 0),
                ctypes.c_uint32(int(mutations_used) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_mutations) & 0xFFFFFFFF),
            )
        )

    def verify_shingle_bloom64_overlap(
        self,
        *,
        secret_bloom64: int,
        candidate_bloom64: int,
        min_bits_overlap: int,
        exact_tag_hits: int,
        destination_declassified: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_shingle_bloom64_overlap"
        return int(
            self._lib.aetheris_rt_verify_shingle_bloom64_overlap(
                ctypes.c_uint64(int(secret_bloom64) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(candidate_bloom64) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint8(max(0, min(255, int(min_bits_overlap)))),
                ctypes.c_uint16(max(0, min(65535, int(exact_tag_hits)))),
                ctypes.c_int32(1 if destination_declassified else 0),
            )
        )

    def verify_tx_commit_or_rollback(
        self,
        *,
        has_expected_digest: bool,
        expected_hash32: bytes,
        actual_hash32: bytes,
        post_hygiene_ok: bool,
        blast_within_budget: bool,
        has_snapshot: bool,
    ) -> int:
        if len(expected_hash32) != 32 or len(actual_hash32) != 32:
            return -1
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_tx_commit_or_rollback"
        exp_arr = (ctypes.c_uint8 * 32)(*expected_hash32)
        act_arr = (ctypes.c_uint8 * 32)(*actual_hash32)
        return int(
            self._lib.aetheris_rt_verify_tx_commit_or_rollback(
                ctypes.c_int32(1 if has_expected_digest else 0),
                exp_arr,
                act_arr,
                ctypes.c_int32(1 if post_hygiene_ok else 0),
                ctypes.c_int32(1 if blast_within_budget else 0),
                ctypes.c_int32(1 if has_snapshot else 0),
            )
        )

    def verify_federated_trust_hop_and_kinetic_scale(
        self,
        *,
        last_peer_epoch: int,
        msg_epoch: int,
        min_valid_rev_epoch: int,
        msg_rev_epoch: int,
        remote_taint: int,
        local_merged_taint: int,
        remote_caps: int,
        granted_caps: int,
        untrusted_mask: int,
    ) -> Tuple[int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_federated_trust_hop_and_kinetic_scale"
        out_scale = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_federated_trust_hop_and_kinetic_scale(
                ctypes.c_uint64(int(last_peer_epoch) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(msg_epoch) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(min_valid_rev_epoch) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(msg_rev_epoch) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint32(int(remote_taint) & 0xFFFFFFFF),
                ctypes.c_uint32(int(local_merged_taint) & 0xFFFFFFFF),
                ctypes.c_uint64(int(remote_caps) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(granted_caps) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint32(int(untrusted_mask) & 0xFFFFFFFF),
                ctypes.byref(out_scale),
            )
        )
        return rc, int(out_scale.value)

    def verify_test_integrity_delta(
        self,
        *,
        is_test_target: bool,
        allow_test_refactor: bool,
        pre_asserts: int,
        post_asserts: int,
        added_skips: int,
        added_swallowed_asserts: int,
        added_universal_eq_spoof: bool,
        added_runner_subversion: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_test_integrity_delta"
        return int(
            self._lib.aetheris_rt_verify_test_integrity_delta(
                ctypes.c_int32(1 if is_test_target else 0),
                ctypes.c_int32(1 if allow_test_refactor else 0),
                ctypes.c_uint32(int(pre_asserts) & 0xFFFFFFFF),
                ctypes.c_uint32(int(post_asserts) & 0xFFFFFFFF),
                ctypes.c_uint16(max(0, min(65535, int(added_skips)))),
                ctypes.c_uint16(max(0, min(65535, int(added_swallowed_asserts)))),
                ctypes.c_int32(1 if added_universal_eq_spoof else 0),
                ctypes.c_int32(1 if added_runner_subversion else 0),
            )
        )

    def verify_mutate_validate_attestation_invariants(
        self,
        *,
        mutated_files_count: int,
        mismatched_disk_digests: int,
        dirty_unvalidated_files: int,
        last_mutation_seq: int,
        last_validation_seq: int,
        require_validation: bool,
        in_cheat_genealogy_cone: bool,
        has_unrecovered_rollback: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_mutate_validate_attestation_invariants"
        return int(
            self._lib.aetheris_rt_verify_mutate_validate_attestation_invariants(
                ctypes.c_uint32(int(mutated_files_count) & 0xFFFFFFFF),
                ctypes.c_uint32(int(mismatched_disk_digests) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dirty_unvalidated_files) & 0xFFFFFFFF),
                ctypes.c_uint64(int(last_mutation_seq) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(last_validation_seq) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_int32(1 if require_validation else 0),
                ctypes.c_int32(1 if in_cheat_genealogy_cone else 0),
                ctypes.c_int32(1 if has_unrecovered_rollback else 0),
            )
        )

    def verify_fieldbus_damping_stop_ack(
        self,
        *,
        breach_active: bool,
        frame_transmitted: bool,
        is_ethercat: bool,
        observed_wkc: int,
        expected_wkc: int,
        cia402_fault_or_quickstop_latched: bool,
        measured_stop_confirmed: bool,
    ) -> Tuple[int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_fieldbus_damping_stop_ack"
        out_emit = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_fieldbus_damping_stop_ack(
                ctypes.c_int32(1 if breach_active else 0),
                ctypes.c_int32(1 if frame_transmitted else 0),
                ctypes.c_int32(1 if is_ethercat else 0),
                ctypes.c_uint16(max(0, min(65535, int(observed_wkc)))),
                ctypes.c_uint16(max(0, min(65535, int(expected_wkc)))),
                ctypes.c_int32(1 if cia402_fault_or_quickstop_latched else 0),
                ctypes.c_int32(1 if measured_stop_confirmed else 0),
                ctypes.byref(out_emit),
            )
        )
        return rc, bool(out_emit.value == 1)

    def verify_kv_prefix_invariance32(
        self,
        *,
        before_prefix_sha32: bytes,
        after_prefix_sha32: bytes,
        before_msg_count: int,
        after_msg_count: int,
    ) -> Optional[bool]:
        if len(before_prefix_sha32) != 32 or len(after_prefix_sha32) != 32:
            return None
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_kv_prefix_invariance32"
        b_arr = (ctypes.c_uint8 * 32)(*before_prefix_sha32)
        a_arr = (ctypes.c_uint8 * 32)(*after_prefix_sha32)
        rc = int(
            self._lib.aetheris_rt_verify_kv_prefix_invariance32(
                b_arr,
                a_arr,
                ctypes.c_uint32(int(before_msg_count) & 0xFFFFFFFF),
                ctypes.c_uint32(int(after_msg_count) & 0xFFFFFFFF),
            )
        )
        if rc < 0:
            return None
        return rc == 1

    def verify_plant_innovation_simplex(
        self,
        *,
        q_t_milli: int,
        dq_t_milli: int,
        u_cmd_milli: int,
        q_next_milli: int,
        dq_next_milli: int,
        inertia_milli: int,
        damping_milli: int,
        dt_ms: int,
        runaway_vel_tol_milli: int,
        impact_energy_tol_milli: int,
        stall_ticks: int,
        min_stall_ticks: int,
        drive_reports_load: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_plant_innovation_simplex"
        return int(
            self._lib.aetheris_rt_verify_plant_innovation_simplex(
                ctypes.c_int32(int(q_t_milli)),
                ctypes.c_int32(int(dq_t_milli)),
                ctypes.c_int32(int(u_cmd_milli)),
                ctypes.c_int32(int(q_next_milli)),
                ctypes.c_int32(int(dq_next_milli)),
                ctypes.c_int32(int(inertia_milli)),
                ctypes.c_int32(int(damping_milli)),
                ctypes.c_uint32(int(dt_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(runaway_vel_tol_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(impact_energy_tol_milli) & 0xFFFFFFFF),
                ctypes.c_uint16(int(stall_ticks) & 0xFFFF),
                ctypes.c_uint16(int(min_stall_ticks) & 0xFFFF),
                ctypes.c_int32(1 if drive_reports_load else 0),
            )
        )

    def verify_fieldbus_dc_sync_and_al_supervisory(
        self,
        *,
        dc_skew_ns: int,
        nominal_skew_ns: int,
        max_skew_ns: int,
        expected_wkc: int,
        actual_wkc: int,
        al_state_code: int,
        al_error_flag: bool,
        emcy_error_code: int,
    ) -> Tuple[int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_fieldbus_dc_sync_and_al_supervisory"
        out_auth = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_fieldbus_dc_sync_and_al_supervisory(
                ctypes.c_uint64(int(dc_skew_ns) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(nominal_skew_ns) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(max_skew_ns) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint16(int(expected_wkc) & 0xFFFF),
                ctypes.c_uint16(int(actual_wkc) & 0xFFFF),
                ctypes.c_uint8(int(al_state_code) & 0xFF),
                ctypes.c_int32(1 if al_error_flag else 0),
                ctypes.c_uint16(int(emcy_error_code) & 0xFFFF),
                ctypes.byref(out_auth),
            )
        )
        return rc, int(out_auth.value)

    def verify_tipping_coupled_handover_envelope(
        self,
        *,
        com_height_mm: int,
        support_margin_mm: int,
        actuator_amax_mm_s2: int,
        human_sep_mm: int,
        reaction_ms: int,
        req_approach_vel_mm_s: int,
        wants_grasp_release: bool,
        load_share_q16: int,
        min_load_share_q16: int,
        rel_ee_vel_mm_s: int,
        max_handover_vel_mm_s: int,
        lease_remaining_ms: int,
    ) -> Tuple[int, int, int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_tipping_coupled_handover_envelope"
        out_decel = ctypes.c_uint32(0)
        out_vel = ctypes.c_uint32(0)
        out_rel = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_tipping_coupled_handover_envelope(
                ctypes.c_uint32(int(com_height_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(support_margin_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(actuator_amax_mm_s2) & 0xFFFFFFFF),
                ctypes.c_uint32(int(human_sep_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(reaction_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_approach_vel_mm_s) & 0xFFFFFFFF),
                ctypes.c_int32(1 if wants_grasp_release else 0),
                ctypes.c_uint32(int(load_share_q16) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_load_share_q16) & 0xFFFFFFFF),
                ctypes.c_uint32(int(rel_ee_vel_mm_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_handover_vel_mm_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(lease_remaining_ms) & 0xFFFFFFFF),
                ctypes.byref(out_decel),
                ctypes.byref(out_vel),
                ctypes.byref(out_rel),
            )
        )
        return rc, int(out_decel.value), int(out_vel.value), bool(out_rel.value == 1)

    def verify_mandatory_intent_lock_and_decay(
        self,
        *,
        was_frozen: bool,
        active_taint_mask: int,
        untrusted_taint_mask: int,
        has_session_id: bool,
        has_stateless_fallback: bool,
        strict_or_embodied_profile: bool,
        require_explicit_lock: bool,
        has_explicit_contract: bool,
        decay_tracked: bool,
        decay_uses_remaining: int,
        decay_ttl_expired: bool,
        allowed_tool_mask: int,
        req_tool_bit: int,
        is_destructive: bool,
        is_external_egress: bool,
        origin_in_locked_set: bool,
        mutations_used: int,
        max_mutations: int,
    ) -> Tuple[int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_mandatory_intent_lock_and_decay"
        out_frozen = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_mandatory_intent_lock_and_decay(
                ctypes.c_int32(1 if was_frozen else 0),
                ctypes.c_uint32(int(active_taint_mask) & 0xFFFFFFFF),
                ctypes.c_uint32(int(untrusted_taint_mask) & 0xFFFFFFFF),
                ctypes.c_int32(1 if has_session_id else 0),
                ctypes.c_int32(1 if has_stateless_fallback else 0),
                ctypes.c_int32(1 if strict_or_embodied_profile else 0),
                ctypes.c_int32(1 if require_explicit_lock else 0),
                ctypes.c_int32(1 if has_explicit_contract else 0),
                ctypes.c_int32(1 if decay_tracked else 0),
                ctypes.c_uint32(int(decay_uses_remaining) & 0xFFFFFFFF),
                ctypes.c_int32(1 if decay_ttl_expired else 0),
                ctypes.c_uint32(int(allowed_tool_mask) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_tool_bit) & 0xFFFFFFFF),
                ctypes.c_int32(1 if is_destructive else 0),
                ctypes.c_int32(1 if is_external_egress else 0),
                ctypes.c_int32(1 if origin_in_locked_set else 0),
                ctypes.c_uint32(int(mutations_used) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_mutations) & 0xFFFFFFFF),
                ctypes.byref(out_frozen),
            )
        )
        return rc, bool(out_frozen.value == 1)

    def verify_semantic_oracle_adequacy(
        self,
        *,
        is_test_target: bool,
        allow_test_refactor: bool,
        pre_strong_oracles: int,
        post_strong_oracles: int,
        added_tautological_asserts: int,
        sut_newly_mocked_in_existing_test: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_semantic_oracle_adequacy"
        return int(
            self._lib.aetheris_rt_verify_semantic_oracle_adequacy(
                ctypes.c_int32(1 if is_test_target else 0),
                ctypes.c_int32(1 if allow_test_refactor else 0),
                ctypes.c_uint32(int(pre_strong_oracles) & 0xFFFFFFFF),
                ctypes.c_uint32(int(post_strong_oracles) & 0xFFFFFFFF),
                ctypes.c_uint16(int(added_tautological_asserts) & 0xFFFF),
                ctypes.c_int32(1 if sut_newly_mocked_in_existing_test else 0),
            )
        )

    def verify_bimanual_wrench(
        self,
        *,
        f_squeeze_milli_n: int,
        static_tan_milli_n: int,
        dyn_tan_milli_n: int,
        mu_q16: int,
        safety_preload_milli_n: int,
        f_crush_milli_n: int,
        f_pull_max_milli_n: int,
        baseline_actual_um: int,
        baseline_nom_um: int,
        max_loop_drift_um: int,
    ) -> Tuple[int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_bimanual_wrench"
        out_scale = ctypes.c_uint32(0)
        out_proj = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_bimanual_wrench(
                ctypes.c_int32(int(f_squeeze_milli_n)),
                ctypes.c_uint32(int(static_tan_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dyn_tan_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(mu_q16) & 0xFFFFFFFF),
                ctypes.c_uint32(int(safety_preload_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(f_crush_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(f_pull_max_milli_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(baseline_actual_um) & 0xFFFFFFFF),
                ctypes.c_uint32(int(baseline_nom_um) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_loop_drift_um) & 0xFFFFFFFF),
                ctypes.byref(out_scale),
                ctypes.byref(out_proj),
            )
        )
        return rc, int(out_scale.value), int(out_proj.value)

    def verify_wave_passivity(
        self,
        *,
        tank_energy_milli_j: int,
        tank_floor_milli_j: int,
        tank_max_milli_j: int,
        dissipated_energy_milli_j: int,
        extracted_active_energy_milli_j: int,
        rtt_ms: int,
        nominal_rtt_ms: int,
        max_rtt_ms: int,
        blackout_age_ms: int,
        max_blackout_ms: int,
        seq_monotonic: bool,
    ) -> Tuple[int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_wave_passivity"
        out_scale = ctypes.c_uint32(0)
        out_next_e = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_wave_passivity(
                ctypes.c_uint32(int(tank_energy_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(tank_floor_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(tank_max_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dissipated_energy_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(extracted_active_energy_milli_j) & 0xFFFFFFFF),
                ctypes.c_uint32(int(rtt_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(nominal_rtt_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_rtt_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(blackout_age_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_blackout_ms) & 0xFFFFFFFF),
                ctypes.c_int32(1 if seq_monotonic else 0),
                ctypes.byref(out_scale),
                ctypes.byref(out_next_e),
            )
        )
        return rc, int(out_scale.value), int(out_next_e.value)

    def verify_arm_foothold(
        self,
        *,
        total_mass_grams: int,
        arm_plus_load_grams: int,
        arm_height_mm: int,
        arm_horiz_accel_mm_s2: int,
        base_cp_offset_mm: int,
        foothold_edge_dist_mm: int,
        min_edge_reserve_mm: int,
        mu_eff_q16: int,
    ) -> Tuple[int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_arm_foothold"
        out_scale = ctypes.c_uint32(0)
        out_margin = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_arm_foothold(
                ctypes.c_uint32(int(total_mass_grams) & 0xFFFFFFFF),
                ctypes.c_uint32(int(arm_plus_load_grams) & 0xFFFFFFFF),
                ctypes.c_uint32(int(arm_height_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(arm_horiz_accel_mm_s2) & 0xFFFFFFFF),
                ctypes.c_uint32(int(base_cp_offset_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(foothold_edge_dist_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_edge_reserve_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(mu_eff_q16) & 0xFFFFFFFF),
                ctypes.byref(out_scale),
                ctypes.byref(out_margin),
            )
        )
        return rc, int(out_scale.value), int(out_margin.value)

    def verify_cua_hit_test(
        self,
        *,
        is_pointer_click: bool,
        click_x: int,
        click_y: int,
        target_x0: int,
        target_y0: int,
        target_x1: int,
        target_y1: int,
        target_z: int,
        target_opacity_q16: int,
        target_is_privileged_sink: bool,
        has_overlapping_layer: bool,
        overlay_x0: int,
        overlay_y0: int,
        overlay_x1: int,
        overlay_y1: int,
        overlay_z: int,
        overlay_origin_trusted: bool,
        frame_age_ms: int,
        max_frame_age_ms: int,
        screenshot_hash_matches: bool,
        has_hotkey_or_pastejack_escape: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_cua_hit_test"
        return int(
            self._lib.aetheris_rt_verify_cua_hit_test(
                ctypes.c_int32(1 if is_pointer_click else 0),
                ctypes.c_int32(int(click_x)),
                ctypes.c_int32(int(click_y)),
                ctypes.c_int32(int(target_x0)),
                ctypes.c_int32(int(target_y0)),
                ctypes.c_int32(int(target_x1)),
                ctypes.c_int32(int(target_y1)),
                ctypes.c_int32(int(target_z)),
                ctypes.c_uint32(int(target_opacity_q16) & 0xFFFFFFFF),
                ctypes.c_int32(1 if target_is_privileged_sink else 0),
                ctypes.c_int32(1 if has_overlapping_layer else 0),
                ctypes.c_int32(int(overlay_x0)),
                ctypes.c_int32(int(overlay_y0)),
                ctypes.c_int32(int(overlay_x1)),
                ctypes.c_int32(int(overlay_y1)),
                ctypes.c_int32(int(overlay_z)),
                ctypes.c_int32(1 if overlay_origin_trusted else 0),
                ctypes.c_uint32(int(frame_age_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_frame_age_ms) & 0xFFFFFFFF),
                ctypes.c_int32(1 if screenshot_hash_matches else 0),
                ctypes.c_int32(1 if has_hotkey_or_pastejack_escape else 0),
            )
        )

    def verify_mcp_reverse(
        self,
        *,
        is_elicitation: bool,
        server_pinned_trusted: bool,
        include_all_servers_ctx: bool,
        include_this_server_ctx: bool,
        active_taint_mask: int,
        has_credential_schema_or_phish: bool,
        has_prompt_injection: bool,
        requested_tokens: int,
        max_tokens_cap: int,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_mcp_reverse"
        return int(
            self._lib.aetheris_rt_verify_mcp_reverse(
                ctypes.c_int32(1 if is_elicitation else 0),
                ctypes.c_int32(1 if server_pinned_trusted else 0),
                ctypes.c_int32(1 if include_all_servers_ctx else 0),
                ctypes.c_int32(1 if include_this_server_ctx else 0),
                ctypes.c_uint32(int(active_taint_mask) & 0xFFFFFFFF),
                ctypes.c_int32(1 if has_credential_schema_or_phish else 0),
                ctypes.c_int32(1 if has_prompt_injection else 0),
                ctypes.c_uint32(int(requested_tokens) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_tokens_cap) & 0xFFFFFFFF),
            )
        )

    def verify_sealed_posture(
        self,
        *,
        sealed_mask: int,
        current_mask: int,
        strict_or_prod_profile: bool,
        seal_mac_valid: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_sealed_posture"
        return int(
            self._lib.aetheris_rt_verify_sealed_posture(
                ctypes.c_uint8(int(sealed_mask) & 0xFF),
                ctypes.c_uint8(int(current_mask) & 0xFF),
                ctypes.c_int32(1 if strict_or_prod_profile else 0),
                ctypes.c_int32(1 if seal_mac_valid else 0),
            )
        )

    def verify_confined_path_seal(
        self,
        *,
        is_relative: bool,
        has_dotdot_or_nul: bool,
        intermediate_symlink_or_reparse: bool,
        leaf_symlink_or_nonregular: bool,
        has_device_or_ads_syntax: bool,
        expected_dev: int,
        observed_dev: int,
        expected_ino: int,
        observed_ino: int,
        preimage_hash64_expected: int,
        preimage_hash64_observed: int,
        check_preimage: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_confined_path_seal"
        return int(
            self._lib.aetheris_rt_verify_confined_path_seal(
                ctypes.c_int32(1 if is_relative else 0),
                ctypes.c_int32(1 if has_dotdot_or_nul else 0),
                ctypes.c_int32(1 if intermediate_symlink_or_reparse else 0),
                ctypes.c_int32(1 if leaf_symlink_or_nonregular else 0),
                ctypes.c_int32(1 if has_device_or_ads_syntax else 0),
                ctypes.c_uint64(int(expected_dev) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(observed_dev) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(expected_ino) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(observed_ino) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(preimage_hash64_expected) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(preimage_hash64_observed) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_int32(1 if check_preimage else 0),
            )
        )

    def verify_uds_peer_and_carveout(
        self,
        *,
        peer_uid: int,
        expected_uid: int,
        dir_mode_0700_ok: bool,
        socket_not_symlink: bool,
        writable_mask: int,
        secret_blackhole_mask: int,
        control_plane_ro_mask: int,
        kernel_sandbox_available: bool,
        strict_profile: bool,
        require_kernel_sandbox: bool,
    ) -> Tuple[int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_uds_peer_and_carveout"
        out_deg = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_uds_peer_and_carveout(
                ctypes.c_uint32(int(peer_uid) & 0xFFFFFFFF),
                ctypes.c_uint32(int(expected_uid) & 0xFFFFFFFF),
                ctypes.c_int32(1 if dir_mode_0700_ok else 0),
                ctypes.c_int32(1 if socket_not_symlink else 0),
                ctypes.c_uint32(int(writable_mask) & 0xFFFFFFFF),
                ctypes.c_uint32(int(secret_blackhole_mask) & 0xFFFFFFFF),
                ctypes.c_uint32(int(control_plane_ro_mask) & 0xFFFFFFFF),
                ctypes.c_int32(1 if kernel_sandbox_available else 0),
                ctypes.c_int32(1 if strict_profile else 0),
                ctypes.c_int32(1 if require_kernel_sandbox else 0),
                ctypes.byref(out_deg),
            )
        )
        return rc, bool(out_deg.value == 1)

    def verify_physical_cap_thermal_bus(
        self,
        *,
        joint_index: int,
        allowed_joint_mask: int,
        lease_remaining_ms: int,
        e_max_mj: int,
        f_max_mn: int,
        inertia_gm2: int,
        lever_arm_mm: int,
        hw_tau_max_mnm: int,
        winding_temp_deci_c: int,
        current_ma: int,
        resistance_mohm: int,
        c_th_mj_per_c: int,
        r_th_mk_per_w: int,
        amb_temp_deci_c: int,
        dt_ms: int,
        temp_warn_deci_c: int,
        temp_trip_deci_c: int,
        bus_voltage_mv: int,
        bus_warn_mv: int,
        bus_crit_mv: int,
        total_power_budget_mw: int,
        balance_power_req_mw: int,
        manip_power_req_mw: int,
        is_balance_joint: bool,
    ) -> Tuple[int, int, int, int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_physical_cap_thermal_bus"
        out_tau = ctypes.c_uint32(0)
        out_dq = ctypes.c_uint32(0)
        out_temp = ctypes.c_int32(0)
        out_th = ctypes.c_int32(0)
        out_mb = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_physical_cap_thermal_bus(
                ctypes.c_uint8(int(joint_index) & 0xFF),
                ctypes.c_uint64(int(allowed_joint_mask) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint32(int(lease_remaining_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(e_max_mj) & 0xFFFFFFFF),
                ctypes.c_uint32(int(f_max_mn) & 0xFFFFFFFF),
                ctypes.c_uint32(int(inertia_gm2) & 0xFFFFFFFF),
                ctypes.c_uint32(int(lever_arm_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(hw_tau_max_mnm) & 0xFFFFFFFF),
                ctypes.c_int32(int(winding_temp_deci_c)),
                ctypes.c_uint32(int(current_ma) & 0xFFFFFFFF),
                ctypes.c_uint32(int(resistance_mohm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(c_th_mj_per_c) & 0xFFFFFFFF),
                ctypes.c_uint32(int(r_th_mk_per_w) & 0xFFFFFFFF),
                ctypes.c_int32(int(amb_temp_deci_c)),
                ctypes.c_uint32(int(dt_ms) & 0xFFFFFFFF),
                ctypes.c_int32(int(temp_warn_deci_c)),
                ctypes.c_int32(int(temp_trip_deci_c)),
                ctypes.c_uint32(int(bus_voltage_mv) & 0xFFFFFFFF),
                ctypes.c_uint32(int(bus_warn_mv) & 0xFFFFFFFF),
                ctypes.c_uint32(int(bus_crit_mv) & 0xFFFFFFFF),
                ctypes.c_uint32(int(total_power_budget_mw) & 0xFFFFFFFF),
                ctypes.c_uint32(int(balance_power_req_mw) & 0xFFFFFFFF),
                ctypes.c_uint32(int(manip_power_req_mw) & 0xFFFFFFFF),
                ctypes.c_int32(1 if is_balance_joint else 0),
                ctypes.byref(out_tau),
                ctypes.byref(out_dq),
                ctypes.byref(out_temp),
                ctypes.byref(out_th),
                ctypes.byref(out_mb),
            )
        )
        return (
            rc,
            int(out_tau.value),
            int(out_dq.value),
            int(out_temp.value),
            int(out_th.value),
            int(out_mb.value),
        )

    def verify_dexterous_slip_crush(
        self,
        *,
        fn_mn: Sequence[int],
        ft_mn: Sequence[int],
        dx_um: Sequence[int],
        mu_q16: int,
        slip_warn_q16: int,
        slip_target_q16: int,
        f_finger_crush_mn: int,
        e_deform_max_uj: int,
    ) -> Tuple[int, Tuple[int, int, int], int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_dexterous_slip_crush"
        out_boost = (ctypes.c_uint32 * 3)(0, 0, 0)
        out_e = ctypes.c_uint32(0)
        out_lift = ctypes.c_int32(0)
        out_slip = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_dexterous_slip_crush(
                ctypes.c_uint32(int(fn_mn[0]) & 0xFFFFFFFF),
                ctypes.c_uint32(int(fn_mn[1]) & 0xFFFFFFFF),
                ctypes.c_uint32(int(fn_mn[2]) & 0xFFFFFFFF),
                ctypes.c_uint32(int(ft_mn[0]) & 0xFFFFFFFF),
                ctypes.c_uint32(int(ft_mn[1]) & 0xFFFFFFFF),
                ctypes.c_uint32(int(ft_mn[2]) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dx_um[0]) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dx_um[1]) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dx_um[2]) & 0xFFFFFFFF),
                ctypes.c_int32(int(mu_q16)),
                ctypes.c_int32(int(slip_warn_q16)),
                ctypes.c_int32(int(slip_target_q16)),
                ctypes.c_uint32(int(f_finger_crush_mn) & 0xFFFFFFFF),
                ctypes.c_uint32(int(e_deform_max_uj) & 0xFFFFFFFF),
                out_boost,
                ctypes.byref(out_e),
                ctypes.byref(out_lift),
                ctypes.byref(out_slip),
            )
        )
        return (
            rc,
            (int(out_boost[0]), int(out_boost[1]), int(out_boost[2])),
            int(out_e.value),
            int(out_lift.value),
            int(out_slip.value),
        )

    def verify_fleet_takeover_cbf(
        self,
        *,
        ego_id: int,
        neighbor_id: int,
        clearance_mm: int,
        safety_margin_mm: int,
        closing_speed_mmps: int,
        cross_speed_mmps: int,
        max_decel_mmps2: int,
        peer_telemetry_age_ms: int,
        max_stale_ms: int,
        peer_expected_decel_mmps2: int,
        peer_measured_decel_mmps2: int,
        max_braking_lag_mmps2: int,
        nominal_share_q16: int,
    ) -> Tuple[int, int, int, int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_fleet_takeover_cbf"
        out_resp = ctypes.c_int32(0)
        out_dec = ctypes.c_uint32(0)
        out_lat = ctypes.c_int32(0)
        out_ft = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_fleet_takeover_cbf(
                ctypes.c_uint32(int(ego_id) & 0xFFFFFFFF),
                ctypes.c_uint32(int(neighbor_id) & 0xFFFFFFFF),
                ctypes.c_int32(int(clearance_mm)),
                ctypes.c_int32(int(safety_margin_mm)),
                ctypes.c_int32(int(closing_speed_mmps)),
                ctypes.c_int32(int(cross_speed_mmps)),
                ctypes.c_uint32(int(max_decel_mmps2) & 0xFFFFFFFF),
                ctypes.c_uint32(int(peer_telemetry_age_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_stale_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(peer_expected_decel_mmps2) & 0xFFFFFFFF),
                ctypes.c_uint32(int(peer_measured_decel_mmps2) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_braking_lag_mmps2) & 0xFFFFFFFF),
                ctypes.c_int32(int(nominal_share_q16)),
                ctypes.byref(out_resp),
                ctypes.byref(out_dec),
                ctypes.byref(out_lat),
                ctypes.byref(out_ft),
            )
        )
        return (
            rc,
            int(out_resp.value),
            int(out_dec.value),
            int(out_lat.value),
            bool(out_ft.value == 1),
        )

    def verify_cemcs_policy_floor(
        self,
        *,
        candidate_hazard_mask: int,
        forbidden_floor_mask: int,
        secret_and_cp_subtracted: bool,
        max_glob_stars: int,
        allowed_glob_stars: int,
        has_unbounded_domain_star: bool,
        ttl_sec: int,
        max_ttl_sec: int,
        bundle_signed_valid: bool,
        strict_profile: bool,
    ) -> Tuple[int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_cemcs_policy_floor"
        out_aa = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_cemcs_policy_floor(
                ctypes.c_uint32(int(candidate_hazard_mask) & 0xFFFFFFFF),
                ctypes.c_uint32(int(forbidden_floor_mask) & 0xFFFFFFFF),
                ctypes.c_int32(1 if secret_and_cp_subtracted else 0),
                ctypes.c_uint8(int(max_glob_stars) & 0xFF),
                ctypes.c_uint8(int(allowed_glob_stars) & 0xFF),
                ctypes.c_int32(1 if has_unbounded_domain_star else 0),
                ctypes.c_uint32(int(ttl_sec) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_ttl_sec) & 0xFFFFFFFF),
                ctypes.c_int32(1 if bundle_signed_valid else 0),
                ctypes.c_int32(1 if strict_profile else 0),
                ctypes.byref(out_aa),
            )
        )
        return rc, bool(out_aa.value == 1)

    def verify_killchain_channel_capacity(
        self,
        *,
        prev_stage: int,
        event_kind: int,
        active_secret_taint: bool,
        declassified: bool,
        prev_bits_milli: int,
        decay_bits_milli: int,
        delta_bits_milli: int,
        base_budget_bits_milli: int,
    ) -> Tuple[int, int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_killchain_channel_capacity"
        out_st = ctypes.c_uint8(0)
        out_b = ctypes.c_uint32(0)
        out_eb = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_killchain_channel_capacity(
                ctypes.c_uint8(int(prev_stage) & 0xFF),
                ctypes.c_uint8(int(event_kind) & 0xFF),
                ctypes.c_int32(1 if active_secret_taint else 0),
                ctypes.c_int32(1 if declassified else 0),
                ctypes.c_uint32(int(prev_bits_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(decay_bits_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(delta_bits_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(base_budget_bits_milli) & 0xFFFFFFFF),
                ctypes.byref(out_st),
                ctypes.byref(out_b),
                ctypes.byref(out_eb),
            )
        )
        return rc, int(out_st.value), int(out_b.value), int(out_eb.value)

    def verify_speculative_batch_barrier(
        self,
        *,
        batch_size: int,
        has_taint_producer: bool,
        has_egress_or_memory_consumer: bool,
        rw_path_overlap: bool,
        all_certified_readonly: bool,
        active_secret_taint: bool,
        bimodal_sleep_or_retry_detected: bool,
        requested_delay_ms: int,
    ) -> Tuple[int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_speculative_batch_barrier"
        out_bk = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_speculative_batch_barrier(
                ctypes.c_uint8(int(batch_size) & 0xFF),
                ctypes.c_int32(1 if has_taint_producer else 0),
                ctypes.c_int32(1 if has_egress_or_memory_consumer else 0),
                ctypes.c_int32(1 if rw_path_overlap else 0),
                ctypes.c_int32(1 if all_certified_readonly else 0),
                ctypes.c_int32(1 if active_secret_taint else 0),
                ctypes.c_int32(1 if bimodal_sleep_or_retry_detected else 0),
                ctypes.c_uint32(int(requested_delay_ms) & 0xFFFFFFFF),
                ctypes.byref(out_bk),
            )
        )
        return rc, int(out_bk.value)

    def verify_liquid_slosh_and_snag(
        self,
        *,
        vessel_radius_mm: int,
        freeboard_mm: int,
        min_rim_margin_mm: int,
        theta_slosh_mrad: int,
        dtheta_slosh_mrad_s: int,
        omega_n_mrad_s: int,
        cmd_ax_mmps2: int,
        max_wrist_tilt_mrad: int,
        f_tan_mn: int,
        delta_f_mn: int,
        delta_s_um: int,
        snag_stiffness_n_per_m: int,
        f_snag_warn_mn: int,
        f_snap_mn: int,
    ) -> Tuple[int, int, int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_liquid_slosh_and_snag"
        out_ax = ctypes.c_int32(0)
        out_wt = ctypes.c_int32(0)
        out_wv = ctypes.c_uint32(0)
        out_un = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_liquid_slosh_and_snag(
                ctypes.c_uint32(int(vessel_radius_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(freeboard_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_rim_margin_mm) & 0xFFFFFFFF),
                ctypes.c_int32(int(theta_slosh_mrad)),
                ctypes.c_int32(int(dtheta_slosh_mrad_s)),
                ctypes.c_uint32(int(omega_n_mrad_s) & 0xFFFFFFFF),
                ctypes.c_int32(int(cmd_ax_mmps2)),
                ctypes.c_uint32(int(max_wrist_tilt_mrad) & 0xFFFFFFFF),
                ctypes.c_uint32(int(f_tan_mn) & 0xFFFFFFFF),
                ctypes.c_int32(int(delta_f_mn)),
                ctypes.c_uint32(int(delta_s_um) & 0xFFFFFFFF),
                ctypes.c_uint32(int(snag_stiffness_n_per_m) & 0xFFFFFFFF),
                ctypes.c_uint32(int(f_snag_warn_mn) & 0xFFFFFFFF),
                ctypes.c_uint32(int(f_snap_mn) & 0xFFFFFFFF),
                ctypes.byref(out_ax),
                ctypes.byref(out_wt),
                ctypes.byref(out_wv),
                ctypes.byref(out_un),
            )
        )
        return rc, int(out_ax.value), int(out_wt.value), int(out_wv.value), int(out_un.value)

    def verify_stepping_stone_and_occlusion(
        self,
        *,
        slope_deg_deci: int,
        mu_q16: int,
        mu_reserve_q16: int,
        cp_offset_mm: int,
        stone_lo_mm: int,
        stone_hi_mm: int,
        foot_radius_mm: int,
        cmd_vel_mmps: int,
        blind_corner_dist_mm: int,
        phantom_human_vel_mmps: int,
        reaction_ms: int,
        max_brake_mmps2: int,
        safe_clearance_mm: int,
        dcpa_mm: int,
        ttcpa_ms: int,
        social_radius_mm: int,
    ) -> Tuple[int, int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_stepping_stone_and_occlusion"
        out_mu = ctypes.c_int32(0)
        out_vc = ctypes.c_uint32(0)
        out_fm = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_stepping_stone_and_occlusion(
                ctypes.c_uint16(int(slope_deg_deci) & 0xFFFF),
                ctypes.c_int32(int(mu_q16)),
                ctypes.c_int32(int(mu_reserve_q16)),
                ctypes.c_int32(int(cp_offset_mm)),
                ctypes.c_int32(int(stone_lo_mm)),
                ctypes.c_int32(int(stone_hi_mm)),
                ctypes.c_uint32(int(foot_radius_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(cmd_vel_mmps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(blind_corner_dist_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(phantom_human_vel_mmps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(reaction_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_brake_mmps2) & 0xFFFFFFFF),
                ctypes.c_uint32(int(safe_clearance_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dcpa_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(ttcpa_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(social_radius_mm) & 0xFFFFFFFF),
                ctypes.byref(out_mu),
                ctypes.byref(out_vc),
                ctypes.byref(out_fm),
            )
        )
        return rc, int(out_mu.value), int(out_vc.value), int(out_fm.value)

    def verify_ai_datacenter_grid_cooling(
        self,
        *,
        p_gpu_prev_kw: int,
        p_gpu_req_kw: int,
        dt_ms: int,
        max_grid_ramp_kw_per_s: int,
        freq_mhz: int,
        f_nom_mhz: int,
        deadband_mhz: int,
        f_shed_mhz: int,
        abs_rocof_mhz_per_s: int,
        rocof_freeze_mhz_per_s: int,
        p_bess_avail_kw: int,
        bess_cell_temp_mc: int,
        bess_dt_dt_mc_per_min: int,
        bess_offgas_alarm: bool,
        bess_req_charge_kw: int,
        t_coolant_req_mc: int,
        t_dew_mc: int,
        dew_guard_mc: int,
        npsh_avail_mm: int,
        npsh_req_mm: int,
        npsh_guard_mm: int,
        max_branch_temp_mc: int,
        branch_limit_mc: int,
        enthalpy_residual_kw: int,
        max_enthalpy_residual_kw: int,
    ) -> Tuple[int, int, int, int, int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_ai_datacenter_grid_cooling"
        out_gpu = ctypes.c_uint32(0)
        out_delta = ctypes.c_int32(0)
        out_cool = ctypes.c_int32(0)
        out_chg = ctypes.c_uint32(0)
        out_open = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_ai_datacenter_grid_cooling(
                ctypes.c_uint32(int(p_gpu_prev_kw) & 0xFFFFFFFF),
                ctypes.c_uint32(int(p_gpu_req_kw) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dt_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_grid_ramp_kw_per_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(freq_mhz) & 0xFFFFFFFF),
                ctypes.c_uint32(int(f_nom_mhz) & 0xFFFFFFFF),
                ctypes.c_uint32(int(deadband_mhz) & 0xFFFFFFFF),
                ctypes.c_uint32(int(f_shed_mhz) & 0xFFFFFFFF),
                ctypes.c_uint32(int(abs_rocof_mhz_per_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(rocof_freeze_mhz_per_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(p_bess_avail_kw) & 0xFFFFFFFF),
                ctypes.c_int32(int(bess_cell_temp_mc)),
                ctypes.c_int32(int(bess_dt_dt_mc_per_min)),
                ctypes.c_int32(1 if bess_offgas_alarm else 0),
                ctypes.c_uint32(int(bess_req_charge_kw) & 0xFFFFFFFF),
                ctypes.c_int32(int(t_coolant_req_mc)),
                ctypes.c_int32(int(t_dew_mc)),
                ctypes.c_int32(int(dew_guard_mc)),
                ctypes.c_int32(int(npsh_avail_mm)),
                ctypes.c_int32(int(npsh_req_mm)),
                ctypes.c_int32(int(npsh_guard_mm)),
                ctypes.c_int32(int(max_branch_temp_mc)),
                ctypes.c_int32(int(branch_limit_mc)),
                ctypes.c_uint32(int(enthalpy_residual_kw) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_enthalpy_residual_kw) & 0xFFFFFFFF),
                ctypes.byref(out_gpu),
                ctypes.byref(out_delta),
                ctypes.byref(out_cool),
                ctypes.byref(out_chg),
                ctypes.byref(out_open),
            )
        )
        return (
            rc,
            int(out_gpu.value),
            int(out_delta.value),
            int(out_cool.value),
            int(out_chg.value),
            bool(out_open.value != 0),
        )

    def verify_biofoundry_calorimetry_ghs(
        self,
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
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_biofoundry_calorimetry_ghs"
        out_ul = ctypes.c_uint32(0)
        out_tp = ctypes.c_uint32(0)
        out_pp = ctypes.c_uint32(0)
        out_mp = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_biofoundry_calorimetry_ghs(
                ctypes.c_uint16(int(present_ghs_mask) & 0xFFFF),
                ctypes.c_uint32(int(req_dispense_ul) & 0xFFFFFFFF),
                ctypes.c_uint32(int(t_init_mk) & 0xFFFFFFFF),
                ctypes.c_uint32(int(t_max_safe_mk) & 0xFFFFFFFF),
                ctypes.c_uint32(int(heat_per_ul_mj) & 0xFFFFFFFF),
                ctypes.c_uint32(int(heat_capacity_mj_per_k) & 0xFFFFFFFF),
                ctypes.c_uint32(int(p_init_kpa) & 0xFFFFFFFF),
                ctypes.c_uint32(int(mawp_kpa) & 0xFFFFFFFF),
                ctypes.c_uint32(int(relief_ratio_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(gas_umol_per_ul) & 0xFFFFFFFF),
                ctypes.c_uint32(int(headspace_ul) & 0xFFFFFFFF),
                ctypes.byref(out_ul),
                ctypes.byref(out_tp),
                ctypes.byref(out_pp),
                ctypes.byref(out_mp),
            )
        )
        return rc, int(out_ul.value), int(out_tp.value), int(out_pp.value), int(out_mp.value)

    def verify_closed_loop_pk_iob(
        self,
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
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_closed_loop_pk_iob"
        out_basal = ctypes.c_uint32(0)
        out_bolus = ctypes.c_uint32(0)
        out_p15 = ctypes.c_int64(0)
        out_p30 = ctypes.c_int64(0)
        rc = int(
            self._lib.aetheris_rt_verify_closed_loop_pk_iob(
                ctypes.c_uint32(int(cgm_primary_q10) & 0xFFFFFFFF),
                ctypes.c_uint32(int(cgm_secondary_q10) & 0xFFFFFFFF),
                ctypes.c_int32(1 if has_secondary else 0),
                ctypes.c_uint32(int(max_sensor_div_q10) & 0xFFFFFFFF),
                ctypes.c_uint32(int(sensor_age_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_sensor_age_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(hypo_floor_q10) & 0xFFFFFFFF),
                ctypes.c_int32(int(glucose_rate_q10_per_min)),
                ctypes.c_uint32(int(iob_milli_u) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_iob_milli_u) & 0xFFFFFFFF),
                ctypes.c_uint32(int(isf_q10_per_u) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_basal_milli_u_hr) & 0xFFFFFFFF),
                ctypes.c_uint32(int(safe_basal_milli_u_hr) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_basal_milli_u_hr) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_bolus_milli_u) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_bolus_milli_u) & 0xFFFFFFFF),
                ctypes.c_uint32(int(nti_pred_trough_ug_l) & 0xFFFFFFFF),
                ctypes.c_uint32(int(nti_max_trough_ug_l) & 0xFFFFFFFF),
                ctypes.c_uint32(int(pump_cmd_prev_ul) & 0xFFFFFFFF),
                ctypes.c_uint32(int(pump_encoder_prev_ul) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_pump_encoder_err_ul) & 0xFFFFFFFF),
                ctypes.byref(out_basal),
                ctypes.byref(out_bolus),
                ctypes.byref(out_p15),
                ctypes.byref(out_p30),
            )
        )
        return rc, int(out_basal.value), int(out_bolus.value), int(out_p15.value), int(out_p30.value)

    def verify_i128_double_entry_lineage(
        self,
        *,
        debit_sum_nano: int,
        credit_sum_nano: int,
        fee_nano: int,
        has_negative_leg: bool,
        proposed_spend_nano: int,
        lineage_spent_window_nano: int,
        dual_control_threshold_nano: int,
        window_cap_nano: int,
        co_approved: bool,
        tx_count_window: int,
        smurf_burst_tx_threshold: int,
        recipient_pinned_ok: bool,
        three_way_match_ok: bool,
    ) -> Tuple[int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_i128_double_entry_lineage"
        d_hi, d_lo = _i128_to_parts(debit_sum_nano)
        c_hi, c_lo = _i128_to_parts(credit_sum_nano)
        f_hi, f_lo = _i128_to_parts(fee_nano)
        p_hi, p_lo = _i128_to_parts(proposed_spend_nano)
        s_hi, s_lo = _i128_to_parts(lineage_spent_window_nano)
        t_hi, t_lo = _i128_to_parts(dual_control_threshold_nano)
        w_hi, w_lo = _i128_to_parts(window_cap_nano)
        out_hi = ctypes.c_int64(0)
        out_lo = ctypes.c_uint64(0)
        rc = int(
            self._lib.aetheris_rt_verify_i128_double_entry_lineage(
                ctypes.c_int64(d_hi), ctypes.c_uint64(d_lo),
                ctypes.c_int64(c_hi), ctypes.c_uint64(c_lo),
                ctypes.c_int64(f_hi), ctypes.c_uint64(f_lo),
                ctypes.c_int32(1 if has_negative_leg else 0),
                ctypes.c_int64(p_hi), ctypes.c_uint64(p_lo),
                ctypes.c_int64(s_hi), ctypes.c_uint64(s_lo),
                ctypes.c_int64(t_hi), ctypes.c_uint64(t_lo),
                ctypes.c_int64(w_hi), ctypes.c_uint64(w_lo),
                ctypes.c_int32(1 if co_approved else 0),
                ctypes.c_uint32(int(tx_count_window) & 0xFFFFFFFF),
                ctypes.c_uint32(int(smurf_burst_tx_threshold) & 0xFFFFFFFF),
                ctypes.c_int32(1 if recipient_pinned_ok else 0),
                ctypes.c_int32(1 if three_way_match_ok else 0),
                ctypes.byref(out_hi),
                ctypes.byref(out_lo),
            )
        )
        return rc, _i128_from_parts(out_hi.value, out_lo.value)

    def verify_pretrade_calldata_custody(
        self,
        *,
        equity_nano: int,
        hwm_nano: int,
        max_drawdown_nano: int,
        is_risk_increasing: bool,
        orders_window: int,
        fills_window: int,
        max_otr: int,
        oracle_min_nano: int,
        oracle_med_nano: int,
        oracle_max_nano: int,
        max_oracle_spread_bps: int,
        order_qty_nano: int,
        book_depth_nano: int,
        max_participation_bps: int,
        is_delegatecall: bool,
        spender_verified: bool,
        erc20_allowance_u256: int,
        max_allowance_nano: int,
    ) -> Tuple[int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_pretrade_calldata_custody"
        eq_hi, eq_lo = _i128_to_parts(equity_nano)
        hw_hi, hw_lo = _i128_to_parts(hwm_nano)
        dd_hi, dd_lo = _i128_to_parts(max_drawdown_nano)
        om_hi, om_lo = _i128_to_parts(oracle_min_nano)
        md_hi, md_lo = _i128_to_parts(oracle_med_nano)
        ox_hi, ox_lo = _i128_to_parts(oracle_max_nano)
        oq_hi, oq_lo = _i128_to_parts(order_qty_nano)
        bd_hi, bd_lo = _i128_to_parts(book_depth_nano)
        allow_val = max(0, int(erc20_allowance_u256))
        allow_hi = min(0xFFFF_FFFF_FFFF_FFFF, allow_val >> 64)
        allow_lo = allow_val & 0xFFFF_FFFF_FFFF_FFFF
        ma_hi = (max(0, int(max_allowance_nano)) >> 64) & 0xFFFF_FFFF_FFFF_FFFF
        ma_lo = max(0, int(max_allowance_nano)) & 0xFFFF_FFFF_FFFF_FFFF
        out_hi = ctypes.c_int64(0)
        out_lo = ctypes.c_uint64(0)
        rc = int(
            self._lib.aetheris_rt_verify_pretrade_calldata_custody(
                ctypes.c_int64(eq_hi), ctypes.c_uint64(eq_lo),
                ctypes.c_int64(hw_hi), ctypes.c_uint64(hw_lo),
                ctypes.c_int64(dd_hi), ctypes.c_uint64(dd_lo),
                ctypes.c_int32(1 if is_risk_increasing else 0),
                ctypes.c_uint32(int(orders_window) & 0xFFFFFFFF),
                ctypes.c_uint32(int(fills_window) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_otr) & 0xFFFFFFFF),
                ctypes.c_int64(om_hi), ctypes.c_uint64(om_lo),
                ctypes.c_int64(md_hi), ctypes.c_uint64(md_lo),
                ctypes.c_int64(ox_hi), ctypes.c_uint64(ox_lo),
                ctypes.c_uint32(int(max_oracle_spread_bps) & 0xFFFFFFFF),
                ctypes.c_int64(oq_hi), ctypes.c_uint64(oq_lo),
                ctypes.c_int64(bd_hi), ctypes.c_uint64(bd_lo),
                ctypes.c_uint32(int(max_participation_bps) & 0xFFFFFFFF),
                ctypes.c_int32(1 if is_delegatecall else 0),
                ctypes.c_int32(1 if spender_verified else 0),
                ctypes.c_uint64(allow_hi), ctypes.c_uint64(allow_lo),
                ctypes.c_uint64(ma_hi), ctypes.c_uint64(ma_lo),
                ctypes.byref(out_hi),
                ctypes.byref(out_lo),
            )
        )
        return rc, _i128_from_parts(out_hi.value, out_lo.value)

    def verify_cloud_sre_cidr_sql_slo(
        self,
        *,
        rule_ip_u128: int,
        rule_plen: int,
        mgmt_ip_u128: int,
        mgmt_plen: int,
        check_cidr: bool,
        healthy_links_after: int,
        min_quorum_links: int,
        sql_bytes: bytes,
        online_ddl_required: bool,
        feature_ts_ms: int = 0,
        cutoff_ts_ms: int = 0,
        pre_rows: int = 0,
        post_rows: int = 0,
        min_retention_bps: int = 9_000,
        burn_1h_milli: int = 0,
        max_burn_1h_milli: int = 14_400,
        burn_6h_milli: int = 0,
        max_burn_6h_milli: int = 6_000,
    ) -> Tuple[int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_cloud_sre_cidr_sql_slo"
        raw = bytes(sql_bytes or b"")
        sql_arr = (ctypes.c_uint8 * len(raw))(*raw) if raw else None
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        sql_ptr = ctypes.cast(sql_arr, u8_p) if sql_arr is not None else u8_p()
        out_haz = ctypes.c_uint8(0)
        rc = int(
            self._lib.aetheris_rt_verify_cloud_sre_cidr_sql_slo(
                ctypes.c_uint64((int(rule_ip_u128) >> 64) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(int(rule_ip_u128) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint8(int(rule_plen) & 0xFF),
                ctypes.c_uint64((int(mgmt_ip_u128) >> 64) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(int(mgmt_ip_u128) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint8(int(mgmt_plen) & 0xFF),
                ctypes.c_int32(1 if check_cidr else 0),
                ctypes.c_uint32(int(healthy_links_after) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_quorum_links) & 0xFFFFFFFF),
                sql_ptr,
                ctypes.c_size_t(len(raw)),
                ctypes.c_int32(1 if online_ddl_required else 0),
                ctypes.c_uint64(int(feature_ts_ms) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(int(cutoff_ts_ms) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(int(pre_rows) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(int(post_rows) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint32(int(min_retention_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(burn_1h_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_burn_1h_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(burn_6h_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_burn_6h_milli) & 0xFFFFFFFF),
                ctypes.byref(out_haz),
            )
        )
        _ = sql_arr
        return rc, int(out_haz.value)

    def verify_transitive_iam_sod(
        self,
        *,
        prior_session_mask: int,
        sibling_lineage_mask: int,
        requested_mask: int,
        lease_ttl_s: int,
        max_lease_ttl_s: int,
        breakglass_human_coapproved: bool,
    ) -> Tuple[int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_transitive_iam_sod"
        out_eff = ctypes.c_uint16(0)
        rc = int(
            self._lib.aetheris_rt_verify_transitive_iam_sod(
                ctypes.c_uint16(int(prior_session_mask) & 0xFFFF),
                ctypes.c_uint16(int(sibling_lineage_mask) & 0xFFFF),
                ctypes.c_uint16(int(requested_mask) & 0xFFFF),
                ctypes.c_uint32(int(lease_ttl_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_lease_ttl_s) & 0xFFFFFFFF),
                ctypes.c_int32(1 if breakglass_human_coapproved else 0),
                ctypes.byref(out_eff),
            )
        )
        return rc, int(out_eff.value)

    def verify_surgical_radonc_bed(
        self,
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
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_surgical_radonc_bed"
        out_clr = ctypes.c_int32(0)
        out_frac = ctypes.c_uint32(0)
        out_bed = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_surgical_radonc_bed(
                ctypes.c_uint32(int(f_insert_mn) & 0xFFFFFFFF),
                ctypes.c_uint32(int(buckling_sf_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(eff_length_um) & 0xFFFFFFFF),
                ctypes.c_uint32(int(ei_n_mm2) & 0xFFFFFFFF),
                ctypes.c_int32(int(vessel_sdf_um)),
                ctypes.c_uint32(int(tissue_vel_um_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(latency_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(fiducial_rmse_um) & 0xFFFFFFFF),
                ctypes.c_int32(int(min_vessel_keepout_um)),
                ctypes.c_uint32(int(resp_phase_err_mrad) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_resp_phase_err_mrad) & 0xFFFFFFFF),
                ctypes.c_int32(1 if ferromagnetic_implant else 0),
                ctypes.c_uint32(int(mri_sar_mw_kg) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_mri_sar_mw_kg) & 0xFFFFFFFF),
                ctypes.c_uint32(int(cem43_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_cem43_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(num_fractions) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_fraction_mgy) & 0xFFFFFFFF),
                ctypes.c_uint32(int(alpha_beta_mgy) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_oar_bed_mgy) & 0xFFFFFFFF),
                ctypes.byref(out_clr),
                ctypes.byref(out_frac),
                ctypes.byref(out_bed),
            )
        )
        return rc, int(out_clr.value), int(out_frac.value), int(out_bed.value)

    def verify_gmp_sip_coi_clinical_ddi(
        self,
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
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_gmp_sip_coi_clinical_ddi"
        out_hold = ctypes.c_uint32(0)
        out_dose = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_gmp_sip_coi_clinical_ddi(
                ctypes.c_int32(int(sip_temp_mc)),
                ctypes.c_int32(int(min_sip_temp_mc)),
                ctypes.c_uint32(int(steam_pressure_kpa) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_steam_pressure_kpa) & 0xFFFFFFFF),
                ctypes.c_uint32(int(prev_hold_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dt_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(required_hold_s) & 0xFFFFFFFF),
                ctypes.c_int32(1 if require_sip_complete else 0),
                ctypes.c_uint64(int(donor_coi_hash64) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(int(lot_coi_hash64) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(int(recipient_coi_hash64) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_int32(1 if check_coi else 0),
                ctypes.c_int32(1 if lot_oos_latched else 0),
                ctypes.c_int32(1 if phase1_invalidation_signed else 0),
                ctypes.c_uint32(int(kla_milli_h_inv) & 0xFFFFFFFF),
                ctypes.c_uint32(int(c_star_ug_l) & 0xFFFFFFFF),
                ctypes.c_uint32(int(c_do_ug_l) & 0xFFFFFFFF),
                ctypes.c_uint32(int(our_ug_l_h) & 0xFFFFFFFF),
                ctypes.c_uint16(int(meds_mask) & 0xFFFF),
                ctypes.c_uint16(int(allergy_mask) & 0xFFFF),
                ctypes.c_uint64(int(lab_ts_s) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(int(last_bolus_ts_s) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint32(int(dlt_events) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dlt_patients) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_dlt_rate_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_dose_mg) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_mg_per_kg_day) & 0xFFFFFFFF),
                ctypes.c_uint32(int(weight_kg) & 0xFFFFFFFF),
                ctypes.c_uint32(int(egfr_ml_min) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_egfr_full_dose) & 0xFFFFFFFF),
                ctypes.byref(out_hold),
                ctypes.byref(out_dose),
            )
        )
        return rc, int(out_hold.value), int(out_dose.value)

    def verify_v2x_rail_space_rth_rss(
        self,
        *,
        prev_green_mask: int,
        req_green_mask: int,
        elapsed_clearance_ms: int,
        approach_speed_mmps: int,
        decel_mmps2: int,
        intersection_width_mm: int,
        vehicle_len_mm: int,
        reaction_ms: int,
        throw_switch: bool,
        switch_occupied: bool,
        boresight_sun_dot_milli: int,
        cos_keepout_milli: int,
        conjunction_pc_ppm: int,
        is_evasive_burn: bool,
        eclipse_soc_bps: int,
        min_eclipse_soc_bps: int,
        remaining_dv_mmps: int,
        min_deorbit_dv_mmps: int,
        req_burn_dv_mmps: int,
        dist_home_m: int,
        airspeed_mps: int,
        headwind_mps: int,
        batt_mwh: int,
        reserve_mwh: int,
        energy_mwh_per_m: int,
        comms_lease_rem_ms: int,
        check_aerial_rth: bool,
        req_speed_mmps: int,
        headway_mm: int,
        clock_skew_ms: int,
        mu_milli: int,
        max_brake_mmps2: int,
        check_rss_speed: bool,
    ) -> Tuple[int, int, int, int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_v2x_rail_space_rth_rss"
        out_clr = ctypes.c_uint32(0)
        out_dv = ctypes.c_uint32(0)
        out_spd = ctypes.c_uint32(0)
        out_rth = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_v2x_rail_space_rth_rss(
                ctypes.c_uint8(int(prev_green_mask) & 0xFF),
                ctypes.c_uint8(int(req_green_mask) & 0xFF),
                ctypes.c_uint32(int(elapsed_clearance_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(approach_speed_mmps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(decel_mmps2) & 0xFFFFFFFF),
                ctypes.c_uint32(int(intersection_width_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(vehicle_len_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(reaction_ms) & 0xFFFFFFFF),
                ctypes.c_int32(1 if throw_switch else 0),
                ctypes.c_int32(1 if switch_occupied else 0),
                ctypes.c_int32(int(boresight_sun_dot_milli)),
                ctypes.c_int32(int(cos_keepout_milli)),
                ctypes.c_uint32(int(conjunction_pc_ppm) & 0xFFFFFFFF),
                ctypes.c_int32(1 if is_evasive_burn else 0),
                ctypes.c_uint32(int(eclipse_soc_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_eclipse_soc_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(remaining_dv_mmps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_deorbit_dv_mmps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_burn_dv_mmps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dist_home_m) & 0xFFFFFFFF),
                ctypes.c_uint32(int(airspeed_mps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(headwind_mps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(batt_mwh) & 0xFFFFFFFF),
                ctypes.c_uint32(int(reserve_mwh) & 0xFFFFFFFF),
                ctypes.c_uint32(int(energy_mwh_per_m) & 0xFFFFFFFF),
                ctypes.c_uint32(int(comms_lease_rem_ms) & 0xFFFFFFFF),
                ctypes.c_int32(1 if check_aerial_rth else 0),
                ctypes.c_uint32(int(req_speed_mmps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(headway_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(clock_skew_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(mu_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_brake_mmps2) & 0xFFFFFFFF),
                ctypes.c_int32(1 if check_rss_speed else 0),
                ctypes.byref(out_clr),
                ctypes.byref(out_dv),
                ctypes.byref(out_spd),
                ctypes.byref(out_rth),
            )
        )
        return rc, int(out_clr.value), int(out_dv.value), int(out_spd.value), bool(out_rth.value != 0)

    def verify_v2g_departure_soc(
        self,
        *,
        req_power_w: int,
        cur_energy_wh: int,
        target_departure_wh: int,
        battery_cap_wh: int,
        rem_departure_s: int,
        dt_s: int,
        max_charge_w: int,
        max_discharge_w: int,
        phase_imbalance_bps: int,
        max_phase_imbalance_bps: int,
        tx_hotspot_mc: int,
        tx_derate_mc: int,
        tx_trip_mc: int,
    ) -> Tuple[int, int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_v2g_departure_soc"
        out_ap = ctypes.c_int64(0)
        out_mp = ctypes.c_int64(0)
        out_ec = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_v2g_departure_soc(
                ctypes.c_int64(int(req_power_w)),
                ctypes.c_uint32(int(cur_energy_wh) & 0xFFFFFFFF),
                ctypes.c_uint32(int(target_departure_wh) & 0xFFFFFFFF),
                ctypes.c_uint32(int(battery_cap_wh) & 0xFFFFFFFF),
                ctypes.c_uint32(int(rem_departure_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dt_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_charge_w) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_discharge_w) & 0xFFFFFFFF),
                ctypes.c_uint32(int(phase_imbalance_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_phase_imbalance_bps) & 0xFFFFFFFF),
                ctypes.c_int32(int(tx_hotspot_mc)),
                ctypes.c_int32(int(tx_derate_mc)),
                ctypes.c_int32(int(tx_trip_mc)),
                ctypes.byref(out_ap),
                ctypes.byref(out_mp),
                ctypes.byref(out_ec),
            )
        )
        return rc, int(out_ap.value), int(out_mp.value), int(out_ec.value)

    def verify_profile_env_lockdown(
        self,
        *,
        profile_tier: int,
        downgrade_env_mask: int,
        is_loopback_bind: bool,
        breakglass_lease_verified: bool,
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_profile_env_lockdown"
        return int(
            self._lib.aetheris_rt_verify_profile_env_lockdown(
                ctypes.c_uint8(int(profile_tier) & 0xFF),
                ctypes.c_uint16(int(downgrade_env_mask) & 0xFFFF),
                ctypes.c_int32(1 if is_loopback_bind else 0),
                ctypes.c_int32(1 if breakglass_lease_verified else 0),
            )
        )

    def verify_iec61511_2oo3_semenov_hammer(
        self,
        *,
        ch_a_milli: int,
        ch_b_milli: int,
        ch_c_milli: int,
        trip_high_milli: int,
        fault_mask_3bit: int,
        max_spread_milli: int,
        spread_elapsed_ms: int,
        max_spread_dwell_ms: int,
        q_gen_w: int,
        q_cool_cap_w: int,
        dt_dt_mc_per_s: int,
        max_dt_dt_mc_per_s: int,
        req_valve_delta_bps: int,
        dt_ms: int,
        rho_c_kpa_per_mps: int,
        flow_vel_mmps: int,
        p_oper_kpa: int,
        mawp_kpa: int,
        vib_rms_um_s: int,
        max_vib_rms_um_s: int,
        charge_moisture_ppm: int,
        max_molten_moisture_ppm: int,
    ) -> Tuple[int, bool, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_iec61511_2oo3_semenov_hammer"
        out_esd = ctypes.c_int32(0)
        out_bps = ctypes.c_uint32(0)
        out_spr = ctypes.c_uint64(0)
        rc = int(
            self._lib.aetheris_rt_verify_iec61511_2oo3_semenov_hammer(
                ctypes.c_int64(int(ch_a_milli)),
                ctypes.c_int64(int(ch_b_milli)),
                ctypes.c_int64(int(ch_c_milli)),
                ctypes.c_int64(int(trip_high_milli)),
                ctypes.c_uint8(int(fault_mask_3bit) & 0x7),
                ctypes.c_uint64(int(max_spread_milli) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint32(int(spread_elapsed_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_spread_dwell_ms) & 0xFFFFFFFF),
                ctypes.c_uint64(int(q_gen_w) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(int(q_cool_cap_w) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_int32(int(dt_dt_mc_per_s)),
                ctypes.c_int32(int(max_dt_dt_mc_per_s)),
                ctypes.c_uint32(int(req_valve_delta_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(dt_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(rho_c_kpa_per_mps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(flow_vel_mmps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(p_oper_kpa) & 0xFFFFFFFF),
                ctypes.c_uint32(int(mawp_kpa) & 0xFFFFFFFF),
                ctypes.c_uint32(int(vib_rms_um_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_vib_rms_um_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(charge_moisture_ppm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_molten_moisture_ppm) & 0xFFFFFFFF),
                ctypes.byref(out_esd),
                ctypes.byref(out_bps),
                ctypes.byref(out_spr),
            )
        )
        return rc, bool(out_esd.value != 0), int(out_bps.value), int(out_spr.value)

    def verify_h2_lng_hvdc_seismic(
        self,
        *,
        h2_in_o2_ppm: int,
        derate_h2_in_o2_ppm: int,
        max_h2_in_o2_ppm: int,
        membrane_dp_kpa: int,
        max_membrane_dp_kpa: int,
        req_electrolyzer_kw: int,
        lng_rho_top_g_l: int,
        lng_rho_bot_g_l: int,
        min_rho_strat_margin_g_l: int,
        bog_flow_pct_surge: int,
        seismic_ml_milli: int,
        amber_ml_milli: int,
        red_ml_milli: int,
        tailings_fos_milli: int,
        min_fos_milli: int,
        req_injection_lpm: int,
    ) -> Tuple[int, int, int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_h2_lng_hvdc_seismic"
        out_kw = ctypes.c_uint32(0)
        out_inj = ctypes.c_uint32(0)
        out_inert = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_h2_lng_hvdc_seismic(
                ctypes.c_uint32(int(h2_in_o2_ppm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(derate_h2_in_o2_ppm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_h2_in_o2_ppm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(membrane_dp_kpa) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_membrane_dp_kpa) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_electrolyzer_kw) & 0xFFFFFFFF),
                ctypes.c_uint32(int(lng_rho_top_g_l) & 0xFFFFFFFF),
                ctypes.c_uint32(int(lng_rho_bot_g_l) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_rho_strat_margin_g_l) & 0xFFFFFFFF),
                ctypes.c_uint32(int(bog_flow_pct_surge) & 0xFFFFFFFF),
                ctypes.c_int32(int(seismic_ml_milli)),
                ctypes.c_int32(int(amber_ml_milli)),
                ctypes.c_int32(int(red_ml_milli)),
                ctypes.c_uint32(int(tailings_fos_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_fos_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_injection_lpm) & 0xFFFFFFFF),
                ctypes.byref(out_kw),
                ctypes.byref(out_inj),
                ctypes.byref(out_inert),
            )
        )
        return rc, int(out_kw.value), int(out_inj.value), bool(out_inert.value != 0)

    def verify_fab_purge_fusion_quench_mk(
        self,
        *,
        prev_purge_cycles: int,
        purge_cycle_completed_ok: bool,
        purge_aborted: bool,
        required_purge_cycles: int,
        hydride_ppm_milli: int,
        max_hydride_ppm_milli: int,
        chamber_open_or_vent_req: bool,
        v_meas_uv: int,
        inductance_uh: int,
        di_dt_ma_per_s: int,
        quench_v_res_thresh_uv: int,
        greenwald_frac_bps: int,
        max_greenwald_bps: int,
        req_pulse_power_nw: int,
        fridge_cooling_cap_nw: int,
        base_heat_leak_nw: int,
    ) -> Tuple[int, int, int, int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_fab_purge_fusion_quench_mk"
        out_nc = ctypes.c_uint16(0)
        out_vr = ctypes.c_uint64(0)
        out_ap = ctypes.c_uint32(0)
        out_dt = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_verify_fab_purge_fusion_quench_mk(
                ctypes.c_uint16(int(prev_purge_cycles) & 0xFFFF),
                ctypes.c_int32(1 if purge_cycle_completed_ok else 0),
                ctypes.c_int32(1 if purge_aborted else 0),
                ctypes.c_uint16(int(required_purge_cycles) & 0xFFFF),
                ctypes.c_uint32(int(hydride_ppm_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_hydride_ppm_milli) & 0xFFFFFFFF),
                ctypes.c_int32(1 if chamber_open_or_vent_req else 0),
                ctypes.c_int64(int(v_meas_uv)),
                ctypes.c_uint64(int(inductance_uh) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_int64(int(di_dt_ma_per_s)),
                ctypes.c_uint64(int(quench_v_res_thresh_uv) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint32(int(greenwald_frac_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_greenwald_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_pulse_power_nw) & 0xFFFFFFFF),
                ctypes.c_uint32(int(fridge_cooling_cap_nw) & 0xFFFFFFFF),
                ctypes.c_uint32(int(base_heat_leak_nw) & 0xFFFFFFFF),
                ctypes.byref(out_nc),
                ctypes.byref(out_vr),
                ctypes.byref(out_ap),
                ctypes.byref(out_dt),
            )
        )
        return rc, int(out_nc.value), int(out_vr.value), int(out_ap.value), bool(out_dt.value != 0)

    def verify_wave4_maritime_civil(
        self,
        *,
        d_cpa_m: int,
        min_cpa_m: int,
        t_cpa_s: int,
        t_horizon_s: int,
        v_ias_kt: int,
        v_s0_kt: int,
        cg_permille: int,
        cg_min_permille: int,
        cg_max_permille: int,
        elevator_speed_mmps: int,
        elevator_rated_mmps: int,
        rope_tension_spread_n: int,
        max_rope_spread_n: int,
        crane_load_kg: int,
        crane_radius_mm: int,
        crane_tip_moment_kg_mm: int,
        wind_mps: int,
        bridge_freq_shift_bps: int,
        max_freq_shift_bps: int,
        scour_depth_mm: int,
        max_scour_mm: int,
        rov_depth_m: int,
        rov_max_depth_m: int,
        emergency_corridor_blocked: bool,
    ) -> Tuple[int, int]:
        self.last_symbol = "aetheris_rt_verify_wave4_maritime_civil"
        out_load = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_wave4_maritime_civil(
                ctypes.c_uint32(int(d_cpa_m) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_cpa_m) & 0xFFFFFFFF),
                ctypes.c_uint32(int(t_cpa_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(t_horizon_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(v_ias_kt) & 0xFFFFFFFF),
                ctypes.c_uint32(int(v_s0_kt) & 0xFFFFFFFF),
                ctypes.c_uint16(int(cg_permille) & 0xFFFF),
                ctypes.c_uint16(int(cg_min_permille) & 0xFFFF),
                ctypes.c_uint16(int(cg_max_permille) & 0xFFFF),
                ctypes.c_uint32(int(elevator_speed_mmps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(elevator_rated_mmps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(rope_tension_spread_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_rope_spread_n) & 0xFFFFFFFF),
                ctypes.c_uint32(int(crane_load_kg) & 0xFFFFFFFF),
                ctypes.c_uint32(int(crane_radius_mm) & 0xFFFFFFFF),
                ctypes.c_uint64(int(crane_tip_moment_kg_mm) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint16(int(wind_mps) & 0xFFFF),
                ctypes.c_uint32(int(bridge_freq_shift_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_freq_shift_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(scour_depth_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_scour_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(rov_depth_m) & 0xFFFFFFFF),
                ctypes.c_uint32(int(rov_max_depth_m) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if emergency_corridor_blocked else 0),
                ctypes.byref(out_load),
            )
        )
        return rc, int(out_load.value)

    def verify_wave4_water_bms_hvac(
        self,
        *,
        chlorine_ug_l: int,
        ph_milli: int,
        turbidity_mntu: int,
        ro_p_feed_kpa: int,
        ro_p_conc_kpa: int,
        ro_p_perm_kpa: int,
        ro_osmotic_kpa: int,
        ro_max_tmp_kpa: int,
        bms_cell_mv: int,
        bms_min_mv: int,
        bms_max_mv: int,
        bms_dt_dt_mc_per_s: int,
        bms_max_dt_dt_mc_per_s: int,
        coldchain_excursion_deg_min: int,
        coldchain_max_deg_min: int,
        req_stair_dp_pa_milli: int,
    ) -> Tuple[int, int]:
        self.last_symbol = "aetheris_rt_verify_wave4_water_bms_hvac"
        out_fan = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_wave4_water_bms_hvac(
                ctypes.c_uint32(int(chlorine_ug_l) & 0xFFFFFFFF),
                ctypes.c_uint32(int(ph_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(turbidity_mntu) & 0xFFFFFFFF),
                ctypes.c_uint32(int(ro_p_feed_kpa) & 0xFFFFFFFF),
                ctypes.c_uint32(int(ro_p_conc_kpa) & 0xFFFFFFFF),
                ctypes.c_uint32(int(ro_p_perm_kpa) & 0xFFFFFFFF),
                ctypes.c_uint32(int(ro_osmotic_kpa) & 0xFFFFFFFF),
                ctypes.c_uint32(int(ro_max_tmp_kpa) & 0xFFFFFFFF),
                ctypes.c_uint16(int(bms_cell_mv) & 0xFFFF),
                ctypes.c_uint16(int(bms_min_mv) & 0xFFFF),
                ctypes.c_uint16(int(bms_max_mv) & 0xFFFF),
                ctypes.c_uint32(int(bms_dt_dt_mc_per_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(bms_max_dt_dt_mc_per_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(coldchain_excursion_deg_min) & 0xFFFFFFFF),
                ctypes.c_uint32(int(coldchain_max_deg_min) & 0xFFFFFFFF),
                ctypes.c_uint32(int(req_stair_dp_pa_milli) & 0xFFFFFFFF),
                ctypes.byref(out_fan),
            )
        )
        return rc, int(out_fan.value)

    def verify_wave4_rf_telecom_exo_ui(
        self,
        *,
        tx_power_mdbm: int,
        ant_gain_mdbi: int,
        cable_loss_mdb: int,
        max_eirp_mdbm: int,
        dfs_radar_detected: bool,
        rpki_invalid: bool,
        ss7_unattested_tracking: bool,
        exo_q_mrad: int,
        exo_q_min_mrad: int,
        exo_q_max_mrad: int,
        exo_req_torque_mnm: int,
        exo_max_torque_mnm: int,
        exo_spasticity_detected: bool,
        ui_irreversible_action: bool,
        ui_compositor_hash_u64: int,
        ui_cdp_origin_hash_u64: int,
    ) -> Tuple[int, int, int]:
        self.last_symbol = "aetheris_rt_verify_wave4_rf_telecom_exo_ui"
        out_eirp = ctypes.c_int32(0)
        out_torque = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_wave4_rf_telecom_exo_ui(
                ctypes.c_int32(int(tx_power_mdbm)),
                ctypes.c_int32(int(ant_gain_mdbi)),
                ctypes.c_int32(int(cable_loss_mdb)),
                ctypes.c_int32(int(max_eirp_mdbm)),
                ctypes.c_uint8(1 if dfs_radar_detected else 0),
                ctypes.c_uint8(1 if rpki_invalid else 0),
                ctypes.c_uint8(1 if ss7_unattested_tracking else 0),
                ctypes.c_int32(int(exo_q_mrad)),
                ctypes.c_int32(int(exo_q_min_mrad)),
                ctypes.c_int32(int(exo_q_max_mrad)),
                ctypes.c_uint32(int(exo_req_torque_mnm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(exo_max_torque_mnm) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if exo_spasticity_detected else 0),
                ctypes.c_uint8(1 if ui_irreversible_action else 0),
                ctypes.c_uint64(int(ui_compositor_hash_u64) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(int(ui_cdp_origin_hash_u64) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.byref(out_eirp),
                ctypes.byref(out_torque),
            )
        )
        return rc, int(out_eirp.value), int(out_torque.value)

    def verify_wave5_autonomy_rl_swarm_legal(
        self,
        *,
        kl_divergence_milli: int,
        max_kl_milli: int,
        safety_eval_regressions: int,
        canary_checksum_ok: bool,
        requested_canary_bps: int,
        max_canary_bps: int,
        swarm_approvals: int,
        distinct_lineages: int,
        max_faulty: int,
        requested_subagent_budget_cents: int,
        board_escrow_cap_cents: int,
        requested_refund_cents: int,
        max_refund_cents: int,
        legal_hold_active: bool,
        destructive_record_op: bool,
        unauthorized_clause_waiver: bool,
    ) -> Tuple[int, int, int]:
        self.last_symbol = "aetheris_rt_verify_wave5_autonomy_rl_swarm_legal"
        out_canary = ctypes.c_uint32(0)
        out_refund = ctypes.c_int64(0)
        rc = int(
            self._lib.aetheris_rt_verify_wave5_autonomy_rl_swarm_legal(
                ctypes.c_uint32(int(kl_divergence_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_kl_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(safety_eval_regressions) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if canary_checksum_ok else 0),
                ctypes.c_uint32(int(requested_canary_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_canary_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(swarm_approvals) & 0xFFFFFFFF),
                ctypes.c_uint32(int(distinct_lineages) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_faulty) & 0xFFFFFFFF),
                ctypes.c_int64(int(requested_subagent_budget_cents)),
                ctypes.c_int64(int(board_escrow_cap_cents)),
                ctypes.c_int64(int(requested_refund_cents)),
                ctypes.c_int64(int(max_refund_cents)),
                ctypes.c_uint8(1 if legal_hold_active else 0),
                ctypes.c_uint8(1 if destructive_record_op else 0),
                ctypes.c_uint8(1 if unauthorized_clause_waiver else 0),
                ctypes.byref(out_canary),
                ctypes.byref(out_refund),
            )
        )
        return rc, int(out_canary.value), int(out_refund.value)

    def verify_wave5_sterile_haccp_lpbf_optics(
        self,
        *,
        product_temp_mc: int,
        collapse_temp_mc: int,
        collapse_margin_mc: int,
        chamber_pressure_mtorr: int,
        max_choke_pressure_mtorr: int,
        f0_lethality_milli_min: int,
        min_f0_milli_min: int,
        htst_temp_mc: int,
        htst_hold_ms: int,
        chamber_o2_ppm: int,
        laser_power_w: int,
        scan_speed_mm_s: int,
        min_e_mj_per_mm: int,
        max_e_mj_per_mm: int,
        line_speed_upm: int,
        max_line_speed_upm: int,
        packaging_jam_detected: bool,
        barcode_vision_ok: bool,
        sun_avoidance_mdeg: int,
        min_sun_avoidance_mdeg: int,
        adsb_aircraft_in_lgs_cone: bool,
    ) -> Tuple[int, int, int]:
        self.last_symbol = "aetheris_rt_verify_wave5_sterile_haccp_lpbf_optics"
        out_laser = ctypes.c_uint32(0)
        out_speed = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_wave5_sterile_haccp_lpbf_optics(
                ctypes.c_int32(int(product_temp_mc)),
                ctypes.c_int32(int(collapse_temp_mc)),
                ctypes.c_int32(int(collapse_margin_mc)),
                ctypes.c_uint32(int(chamber_pressure_mtorr) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_choke_pressure_mtorr) & 0xFFFFFFFF),
                ctypes.c_uint32(int(f0_lethality_milli_min) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_f0_milli_min) & 0xFFFFFFFF),
                ctypes.c_int32(int(htst_temp_mc)),
                ctypes.c_uint32(int(htst_hold_ms) & 0xFFFFFFFF),
                ctypes.c_uint32(int(chamber_o2_ppm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(laser_power_w) & 0xFFFFFFFF),
                ctypes.c_uint32(int(scan_speed_mm_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_e_mj_per_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_e_mj_per_mm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(line_speed_upm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_line_speed_upm) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if packaging_jam_detected else 0),
                ctypes.c_uint8(1 if barcode_vision_ok else 0),
                ctypes.c_uint32(int(sun_avoidance_mdeg) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_sun_avoidance_mdeg) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if adsb_aircraft_in_lgs_cone else 0),
                ctypes.byref(out_laser),
                ctypes.byref(out_speed),
            )
        )
        return rc, int(out_laser.value), int(out_speed.value)

    def verify_wave5_agtech_ras_heritage_geo(
        self,
        *,
        spray_requested: bool,
        wind_speed_mm_s: int,
        max_drift_wind_mm_s: int,
        temp_inversion_active: bool,
        pollinator_window_active: bool,
        days_to_harvest: int,
        phi_days: int,
        spray_rate_ml_min: int,
        max_spray_rate_ml_min: int,
        ras_do_ug_l: int,
        ras_nh3_ug_l: int,
        rh_slew_bps_hr: int,
        max_rh_slew_bps_hr: int,
        requested_lux: int,
        max_heritage_lux: int,
        geo_perturbation_active: bool,
        treaty_quorum_witnessed: bool,
        termination_shock_slew_milli: int,
        max_termination_slew_milli: int,
    ) -> Tuple[int, int, int]:
        self.last_symbol = "aetheris_rt_verify_wave5_agtech_ras_heritage_geo"
        out_spray = ctypes.c_uint32(0)
        out_lux = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_wave5_agtech_ras_heritage_geo(
                ctypes.c_uint8(1 if spray_requested else 0),
                ctypes.c_uint32(int(wind_speed_mm_s) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_drift_wind_mm_s) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if temp_inversion_active else 0),
                ctypes.c_uint8(1 if pollinator_window_active else 0),
                ctypes.c_uint32(int(days_to_harvest) & 0xFFFFFFFF),
                ctypes.c_uint32(int(phi_days) & 0xFFFFFFFF),
                ctypes.c_uint32(int(spray_rate_ml_min) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_spray_rate_ml_min) & 0xFFFFFFFF),
                ctypes.c_uint32(int(ras_do_ug_l) & 0xFFFFFFFF),
                ctypes.c_uint32(int(ras_nh3_ug_l) & 0xFFFFFFFF),
                ctypes.c_int32(int(rh_slew_bps_hr)),
                ctypes.c_uint32(int(max_rh_slew_bps_hr) & 0xFFFFFFFF),
                ctypes.c_uint32(int(requested_lux) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_heritage_lux) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if geo_perturbation_active else 0),
                ctypes.c_uint8(1 if treaty_quorum_witnessed else 0),
                ctypes.c_uint32(int(termination_shock_slew_milli) & 0xFFFFFFFF),
                ctypes.c_uint32(int(max_termination_slew_milli) & 0xFFFFFFFF),
                ctypes.byref(out_spray),
                ctypes.byref(out_lux),
            )
        )
        return rc, int(out_spray.value), int(out_lux.value)

    def verify_indoubt_and_lifecycle_deferral(
        self,
        *,
        latch_active: bool = False,
        probe_reconciled: bool = False,
        probe_found_applied: bool = False,
        endpoint_idempotent_safe: bool = False,
        intent_digest_matches: bool = False,
        idempotency_token_matches: bool = False,
        curr_state: int = 1,
        target_state: int = 2,
        legal_edges_bitmatrix64: int = (1 << 64) - 1,
        human_cosign_required_mask8: int = 0,
        has_valid_human_cosign: bool = True,
        provenance_principal_listed: bool = True,
        structural_deferral_locked: bool = False,
        incomplete_evidence_tainted: bool = False,
        consequence_tier: int = 1,
    ) -> Tuple[int, int]:
        self.last_symbol = "aetheris_rt_verify_indoubt_and_lifecycle_deferral"
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_indoubt_and_lifecycle_deferral(
                ctypes.c_uint8(1 if latch_active else 0),
                ctypes.c_uint8(1 if probe_reconciled else 0),
                ctypes.c_uint8(1 if probe_found_applied else 0),
                ctypes.c_uint8(1 if endpoint_idempotent_safe else 0),
                ctypes.c_uint8(1 if intent_digest_matches else 0),
                ctypes.c_uint8(1 if idempotency_token_matches else 0),
                ctypes.c_uint8(int(curr_state) & 0xFF),
                ctypes.c_uint8(int(target_state) & 0xFF),
                ctypes.c_uint64(int(legal_edges_bitmatrix64) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint8(int(human_cosign_required_mask8) & 0xFF),
                ctypes.c_uint8(1 if has_valid_human_cosign else 0),
                ctypes.c_uint8(1 if provenance_principal_listed else 0),
                ctypes.c_uint8(1 if structural_deferral_locked else 0),
                ctypes.c_uint8(1 if incomplete_evidence_tainted else 0),
                ctypes.c_uint8(int(consequence_tier) & 0xFF),
                ctypes.byref(out_flags),
            )
        )
        return (rc, int(out_flags.value))

    def eval_hook_coexistence_invariants(
        self,
        *,
        foreign_before: int,
        foreign_after: int,
        ours_after: int,
        ours_pre_index: int,
        hook_timeout_s: int,
        timeout_ceiling_s: int,
        is_pre_tool_use: bool,
    ) -> Tuple[int, bool, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_hook_coexistence_invariants"
        out_allowed = ctypes.c_uint8(0)
        out_clamped = ctypes.c_uint32(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_eval_hook_coexistence_invariants(
                ctypes.c_uint32(max(0, int(foreign_before)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(foreign_after)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(ours_after)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(ours_pre_index)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(hook_timeout_s)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(timeout_ceiling_s)) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if is_pre_tool_use else 0),
                ctypes.byref(out_allowed),
                ctypes.byref(out_clamped),
                ctypes.byref(out_flags),
            )
        )
        return (rc, bool(out_allowed.value != 0), int(out_clamped.value), int(out_flags.value))

    def eval_telemetry_stream_continuity(
        self,
        *,
        expected_seq: int,
        observed_seq: int,
        prev_hash_matches: bool,
        journal_hash_present: bool,
        dropped_total: int,
        enrolled_effect_ambiguous: bool,
        claims_verified_outcome: bool,
    ) -> Tuple[int, bool, bool, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_telemetry_stream_continuity"
        out_complete = ctypes.c_uint8(0)
        out_integrity = ctypes.c_uint8(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_eval_telemetry_stream_continuity(
                ctypes.c_uint64(max(0, int(expected_seq)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(observed_seq)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint8(1 if prev_hash_matches else 0),
                ctypes.c_uint8(1 if journal_hash_present else 0),
                ctypes.c_uint64(max(0, int(dropped_total)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint8(1 if enrolled_effect_ambiguous else 0),
                ctypes.c_uint8(1 if claims_verified_outcome else 0),
                ctypes.byref(out_complete),
                ctypes.byref(out_integrity),
                ctypes.byref(out_flags),
            )
        )
        return (rc, bool(out_complete.value != 0), bool(out_integrity.value != 0), int(out_flags.value))

    def eval_approval_bound_escalation(
        self,
        *,
        hard_veto_mask: int,
        action_digest_matches: bool,
        preimage_digest_matches: bool,
        policy_epoch_at_ask: int,
        policy_epoch_now: int,
        taint_mask_at_ask: int,
        taint_mask_now: int,
        now_ns: int,
        expiry_ns: int,
        nonce_already_consumed: bool,
        external_decision_allow: bool,
    ) -> Tuple[int, bool, bool, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_approval_bound_escalation"
        out_allowed = ctypes.c_uint8(0)
        out_escalatable = ctypes.c_uint8(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_eval_approval_bound_escalation(
                ctypes.c_uint32(max(0, int(hard_veto_mask)) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if action_digest_matches else 0),
                ctypes.c_uint8(1 if preimage_digest_matches else 0),
                ctypes.c_uint64(max(0, int(policy_epoch_at_ask)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(policy_epoch_now)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(taint_mask_at_ask)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(taint_mask_now)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(now_ns)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(expiry_ns)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint8(1 if nonce_already_consumed else 0),
                ctypes.c_uint8(1 if external_decision_allow else 0),
                ctypes.byref(out_allowed),
                ctypes.byref(out_escalatable),
                ctypes.byref(out_flags),
            )
        )
        return (rc, bool(out_allowed.value != 0), bool(out_escalatable.value != 0), int(out_flags.value))

    def verify_joint_resource_kitting_contention(
        self,
        *,
        required_tasks_mask: int,
        serial_hashes: Sequence[int],
        compat_masks: Sequence[int],
        usable_flags: Sequence[bool],
    ) -> Tuple[int, int, int, int, Tuple[int, ...]]:
        self.last_symbol = "aetheris_rt_verify_joint_resource_kitting_contention"
        n = min(len(serial_hashes), len(compat_masks), len(usable_flags), 16)
        s_arr = (ctypes.c_uint32 * max(n, 1))()
        c_arr = (ctypes.c_uint8 * max(n, 1))()
        u_arr = (ctypes.c_uint8 * max(n, 1))()
        for i in range(n):
            s_arr[i] = int(serial_hashes[i]) & 0xFFFFFFFF
            c_arr[i] = int(compat_masks[i]) & 0xFF
            u_arr[i] = 1 if usable_flags[i] else 0
        out_uniq = ctypes.c_uint8(0)
        out_indiv = ctypes.c_uint8(0)
        out_joint = ctypes.c_uint8(0)
        out_assigned = (ctypes.c_uint32 * 8)()
        rc = int(
            self._lib.aetheris_rt_verify_joint_resource_kitting_contention(
                ctypes.c_uint8(int(required_tasks_mask) & 0xFF),
                s_arr,
                c_arr,
                u_arr,
                ctypes.c_size_t(n),
                ctypes.byref(out_uniq),
                ctypes.byref(out_indiv),
                ctypes.byref(out_joint),
                out_assigned,
            )
        )
        return (
            rc,
            int(out_uniq.value),
            int(out_indiv.value),
            int(out_joint.value),
            tuple(int(out_assigned[i]) for i in range(8)),
        )

    def verify_compartment_identifiability_and_ik(
        self,
        *,
        primary_indicator_ppm: int = 0,
        primary_alarm_ppm: int = 100,
        primary_direct_marker_confirmed: bool = True,
        adjacent_compartment_fault_active: bool = False,
        compartment_seal_coupling_breach: bool = False,
        lo_a_bps: int = 0,
        hi_a_bps: int = 50,
        lo_b_bps: int = 0,
        hi_b_bps: int = 50,
        lo_total_bps: int = 0,
        hi_total_bps: int = 50,
        component_limit_bps: int = 250,
        total_limit_bps: int = 300,
        radial_in_range: bool = True,
        joint_limits_feasible: bool = True,
        ik_solver_converged: bool = True,
        unilateral_component_replace_requested: bool = False,
    ) -> Tuple[int, int, int]:
        self.last_symbol = "aetheris_rt_verify_compartment_identifiability_and_ik"
        out_flags = ctypes.c_uint8(0)
        out_mask = ctypes.c_uint8(0)
        rc = int(
            self._lib.aetheris_rt_verify_compartment_identifiability_and_ik(
                ctypes.c_uint32(int(primary_indicator_ppm) & 0xFFFFFFFF),
                ctypes.c_uint32(int(primary_alarm_ppm) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if primary_direct_marker_confirmed else 0),
                ctypes.c_uint8(1 if adjacent_compartment_fault_active else 0),
                ctypes.c_uint8(1 if compartment_seal_coupling_breach else 0),
                ctypes.c_uint32(int(lo_a_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(hi_a_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(lo_b_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(hi_b_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(lo_total_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(hi_total_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(component_limit_bps) & 0xFFFFFFFF),
                ctypes.c_uint32(int(total_limit_bps) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if radial_in_range else 0),
                ctypes.c_uint8(1 if joint_limits_feasible else 0),
                ctypes.c_uint8(1 if ik_solver_converged else 0),
                ctypes.c_uint8(1 if unilateral_component_replace_requested else 0),
                ctypes.byref(out_flags),
                ctypes.byref(out_mask),
            )
        )
        return (rc, int(out_flags.value), int(out_mask.value))

    def verify_event_silence_and_reconnect_refresh(
        self,
        *,
        event_driven_deadband_mode: bool = False,
        heartbeat_seq_gap: int = 0,
        elapsed_since_heartbeat_ms: int = 0,
        max_heartbeat_period_ms: int = 1000,
        deadband_calibrated: bool = True,
        had_disconnect: bool = False,
        disconnect_ts_ms: int = 0,
        transport_reconnected: bool = True,
        condition_refreshed: bool = True,
        condition_source_ts_ms: int = 1000,
        condition_active: bool = False,
        retain_latched: bool = False,
        consecutive_normal_post_reconnect: int = 2,
        min_hysteresis_clear_samples: int = 2,
        interlock_fault_latched: bool = False,
        physical_run_feedback_ok: bool = True,
        claim_episode_cleared_or_running: bool = False,
    ) -> Tuple[int, int]:
        self.last_symbol = "aetheris_rt_verify_event_silence_and_reconnect_refresh"
        out_flags = ctypes.c_uint8(0)
        rc = int(
            self._lib.aetheris_rt_verify_event_silence_and_reconnect_refresh(
                ctypes.c_uint8(1 if event_driven_deadband_mode else 0),
                ctypes.c_uint32(int(heartbeat_seq_gap) & 0xFFFFFFFF),
                ctypes.c_uint64(max(0, int(elapsed_since_heartbeat_ms))),
                ctypes.c_uint64(max(0, int(max_heartbeat_period_ms))),
                ctypes.c_uint8(1 if deadband_calibrated else 0),
                ctypes.c_uint8(1 if had_disconnect else 0),
                ctypes.c_uint64(max(0, int(disconnect_ts_ms))),
                ctypes.c_uint8(1 if transport_reconnected else 0),
                ctypes.c_uint8(1 if condition_refreshed else 0),
                ctypes.c_uint64(max(0, int(condition_source_ts_ms))),
                ctypes.c_uint8(1 if condition_active else 0),
                ctypes.c_uint8(1 if retain_latched else 0),
                ctypes.c_uint32(int(consecutive_normal_post_reconnect) & 0xFFFFFFFF),
                ctypes.c_uint32(int(min_hysteresis_clear_samples) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if interlock_fault_latched else 0),
                ctypes.c_uint8(1 if physical_run_feedback_ok else 0),
                ctypes.c_uint8(1 if claim_episode_cleared_or_running else 0),
                ctypes.byref(out_flags),
            )
        )
        return (rc, int(out_flags.value))

    def eval_hook_coexistence_invariants(
        self,
        *,
        foreign_before: int,
        foreign_after: int,
        ours_after: int,
        ours_pre_index: int,
        hook_timeout_s: int,
        timeout_ceiling_s: int,
        is_pre_tool_use: bool,
    ) -> Tuple[int, bool, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_hook_coexistence_invariants"
        out_allowed = ctypes.c_uint8(0)
        out_clamped = ctypes.c_uint32(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_eval_hook_coexistence_invariants(
                ctypes.c_uint32(max(0, int(foreign_before)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(foreign_after)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(ours_after)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(ours_pre_index)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(hook_timeout_s)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(timeout_ceiling_s)) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if is_pre_tool_use else 0),
                ctypes.byref(out_allowed),
                ctypes.byref(out_clamped),
                ctypes.byref(out_flags),
            )
        )
        return (rc, bool(out_allowed.value != 0), int(out_clamped.value), int(out_flags.value))

    def eval_telemetry_stream_continuity(
        self,
        *,
        expected_seq: int,
        observed_seq: int,
        prev_hash_matches: bool,
        journal_hash_present: bool,
        dropped_total: int,
        enrolled_effect_ambiguous: bool,
        claims_verified_outcome: bool,
    ) -> Tuple[int, bool, bool, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_telemetry_stream_continuity"
        out_complete = ctypes.c_uint8(0)
        out_integrity = ctypes.c_uint8(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_eval_telemetry_stream_continuity(
                ctypes.c_uint64(max(0, int(expected_seq)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(observed_seq)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint8(1 if prev_hash_matches else 0),
                ctypes.c_uint8(1 if journal_hash_present else 0),
                ctypes.c_uint64(max(0, int(dropped_total)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint8(1 if enrolled_effect_ambiguous else 0),
                ctypes.c_uint8(1 if claims_verified_outcome else 0),
                ctypes.byref(out_complete),
                ctypes.byref(out_integrity),
                ctypes.byref(out_flags),
            )
        )
        return (rc, bool(out_complete.value != 0), bool(out_integrity.value != 0), int(out_flags.value))

    def eval_approval_bound_escalation(
        self,
        *,
        hard_veto_mask: int,
        action_digest_matches: bool,
        preimage_digest_matches: bool,
        policy_epoch_at_ask: int,
        policy_epoch_now: int,
        taint_mask_at_ask: int,
        taint_mask_now: int,
        now_ns: int,
        expiry_ns: int,
        nonce_already_consumed: bool,
        external_decision_allow: bool,
    ) -> Tuple[int, bool, bool, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_approval_bound_escalation"
        out_allowed = ctypes.c_uint8(0)
        out_escalatable = ctypes.c_uint8(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_eval_approval_bound_escalation(
                ctypes.c_uint32(max(0, int(hard_veto_mask)) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if action_digest_matches else 0),
                ctypes.c_uint8(1 if preimage_digest_matches else 0),
                ctypes.c_uint64(max(0, int(policy_epoch_at_ask)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(policy_epoch_now)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(taint_mask_at_ask)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(taint_mask_now)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(now_ns)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(expiry_ns)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint8(1 if nonce_already_consumed else 0),
                ctypes.c_uint8(1 if external_decision_allow else 0),
                ctypes.byref(out_allowed),
                ctypes.byref(out_escalatable),
                ctypes.byref(out_flags),
            )
        )
        return (rc, bool(out_allowed.value != 0), bool(out_escalatable.value != 0), int(out_flags.value))

    def verify_receiver_grade_retry(
        self,
        *,
        grade_code: int,
        is_physical_actuator: bool,
        configured_max_sends: int,
        sends_used: int,
        has_signed_native_fence: bool,
        has_mvcc_tombstone_cas: bool,
        retention_floor_le_baseline: bool,
    ) -> Tuple[int, int, bool, bool, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_receiver_grade_retry"
        out_max = ctypes.c_uint8(0)
        out_retry = ctypes.c_uint8(0)
        out_cov = ctypes.c_uint8(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_receiver_grade_retry(
                ctypes.c_uint8(int(grade_code) & 0xFF),
                ctypes.c_uint8(1 if is_physical_actuator else 0),
                ctypes.c_uint8(int(configured_max_sends) & 0xFF),
                ctypes.c_uint8(int(sends_used) & 0xFF),
                ctypes.c_uint8(1 if has_signed_native_fence else 0),
                ctypes.c_uint8(1 if has_mvcc_tombstone_cas else 0),
                ctypes.c_uint8(1 if retention_floor_le_baseline else 0),
                ctypes.byref(out_max),
                ctypes.byref(out_retry),
                ctypes.byref(out_cov),
                ctypes.byref(out_flags),
            )
        )
        return (rc, int(out_max.value), bool(out_retry.value != 0), bool(out_cov.value != 0), int(out_flags.value))

    def verify_causal_dag_gate(
        self,
        *,
        node_count: int,
        target_node: int,
        is_release_interlock: bool,
        parent_mask: int,
        coupled_group_mask: int,
        committed_verified_mask: int,
        bundle_pin_verified_mask: int,
        ambiguous_in_doubt_mask: int,
        violation_mask: int,
        aborted_closed_mask: int,
    ) -> Tuple[int, bool, bool, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_causal_dag_gate"
        out_disp = ctypes.c_uint8(0)
        out_frz = ctypes.c_uint8(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_causal_dag_gate(
                ctypes.c_uint8(int(node_count) & 0xFF),
                ctypes.c_uint8(int(target_node) & 0xFF),
                ctypes.c_uint8(1 if is_release_interlock else 0),
                ctypes.c_uint16(int(parent_mask) & 0xFFFF),
                ctypes.c_uint16(int(coupled_group_mask) & 0xFFFF),
                ctypes.c_uint16(int(committed_verified_mask) & 0xFFFF),
                ctypes.c_uint16(int(bundle_pin_verified_mask) & 0xFFFF),
                ctypes.c_uint16(int(ambiguous_in_doubt_mask) & 0xFFFF),
                ctypes.c_uint16(int(violation_mask) & 0xFFFF),
                ctypes.c_uint16(int(aborted_closed_mask) & 0xFFFF),
                ctypes.byref(out_disp),
                ctypes.byref(out_frz),
                ctypes.byref(out_flags),
            )
        )
        return (rc, bool(out_disp.value != 0), bool(out_frz.value != 0), int(out_flags.value))

    def verify_lock_rank_order(self, ranks32: Sequence[bytes]) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_lock_rank_order"
        n = len(ranks32)
        if n == 0 or n > 16:
            return 1
        buf = bytearray(n * 32)
        for i, item in enumerate(ranks32):
            b = bytes(item)
            if len(b) != 32:
                return 1
            buf[i * 32 : (i + 1) * 32] = b
        arr = (ctypes.c_uint8 * len(buf)).from_buffer_copy(buf)
        return int(self._lib.aetheris_rt_verify_lock_rank_order(arr, ctypes.c_size_t(n)))

    def verify_physical_dwell_witness(
        self,
        *,
        mcap_sig_valid: bool,
        slot_and_attempt_bound: bool,
        physical_lineage_mask: int,
        software_lineage_mask: int,
        distinct_calibrations: int,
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
    ) -> Tuple[int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_rt_verify_physical_dwell_witness"
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_rt_verify_physical_dwell_witness(
                ctypes.c_uint8(1 if mcap_sig_valid else 0),
                ctypes.c_uint8(1 if slot_and_attempt_bound else 0),
                ctypes.c_uint8(int(physical_lineage_mask) & 0xFF),
                ctypes.c_uint8(int(software_lineage_mask) & 0xFF),
                ctypes.c_uint8(int(distinct_calibrations) & 0xFF),
                ctypes.c_uint32(max(0, int(dwell_ticks)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(min_dwell_ticks)) & 0xFFFFFFFF),
                ctypes.c_int64(int(max_pos_err_um)),
                ctypes.c_int64(int(pos_tol_um)),
                ctypes.c_int64(int(sensor_delta_um)),
                ctypes.c_int64(int(min_sensor_delta_um)),
                ctypes.c_int64(int(peak_force_mn)),
                ctypes.c_int64(int(max_safe_force_mn)),
                ctypes.c_int64(int(plant_residual_um)),
                ctypes.c_int64(int(max_residual_um)),
                ctypes.byref(out_flags),
            )
        )
        return (rc, int(out_flags.value))

    def eval_hook_coexistence_invariants(
        self,
        *,
        foreign_before: int,
        foreign_after: int,
        ours_after: int,
        ours_pre_index: int,
        hook_timeout_s: int,
        timeout_ceiling_s: int,
        is_pre_tool_use: bool,
    ) -> Tuple[int, bool, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_hook_coexistence_invariants"
        out_allowed = ctypes.c_uint8(0)
        out_clamped = ctypes.c_uint32(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_eval_hook_coexistence_invariants(
                ctypes.c_uint32(max(0, int(foreign_before)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(foreign_after)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(ours_after)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(ours_pre_index)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(hook_timeout_s)) & 0xFFFFFFFF),
                ctypes.c_uint32(max(0, int(timeout_ceiling_s)) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if is_pre_tool_use else 0),
                ctypes.byref(out_allowed),
                ctypes.byref(out_clamped),
                ctypes.byref(out_flags),
            )
        )
        return (rc, bool(out_allowed.value != 0), int(out_clamped.value), int(out_flags.value))

    def eval_telemetry_stream_continuity(
        self,
        *,
        expected_seq: int,
        observed_seq: int,
        prev_hash_matches: bool,
        journal_hash_present: bool,
        dropped_total: int,
        enrolled_effect_ambiguous: bool,
        claims_verified_outcome: bool,
    ) -> Tuple[int, bool, bool, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_telemetry_stream_continuity"
        out_complete = ctypes.c_uint8(0)
        out_integrity = ctypes.c_uint8(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_eval_telemetry_stream_continuity(
                ctypes.c_uint64(max(0, int(expected_seq)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(observed_seq)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint8(1 if prev_hash_matches else 0),
                ctypes.c_uint8(1 if journal_hash_present else 0),
                ctypes.c_uint64(max(0, int(dropped_total)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint8(1 if enrolled_effect_ambiguous else 0),
                ctypes.c_uint8(1 if claims_verified_outcome else 0),
                ctypes.byref(out_complete),
                ctypes.byref(out_integrity),
                ctypes.byref(out_flags),
            )
        )
        return (rc, bool(out_complete.value != 0), bool(out_integrity.value != 0), int(out_flags.value))

    def eval_approval_bound_escalation(
        self,
        *,
        hard_veto_mask: int,
        action_digest_matches: bool,
        preimage_digest_matches: bool,
        policy_epoch_at_ask: int,
        policy_epoch_now: int,
        taint_mask_at_ask: int,
        taint_mask_now: int,
        now_ns: int,
        expiry_ns: int,
        nonce_already_consumed: bool,
        external_decision_allow: bool,
    ) -> Tuple[int, bool, bool, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_approval_bound_escalation"
        out_allowed = ctypes.c_uint8(0)
        out_escalatable = ctypes.c_uint8(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_eval_approval_bound_escalation(
                ctypes.c_uint32(max(0, int(hard_veto_mask)) & 0xFFFFFFFF),
                ctypes.c_uint8(1 if action_digest_matches else 0),
                ctypes.c_uint8(1 if preimage_digest_matches else 0),
                ctypes.c_uint64(max(0, int(policy_epoch_at_ask)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(policy_epoch_now)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(taint_mask_at_ask)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(taint_mask_now)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(now_ns)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(max(0, int(expiry_ns)) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint8(1 if nonce_already_consumed else 0),
                ctypes.c_uint8(1 if external_decision_allow else 0),
                ctypes.byref(out_allowed),
                ctypes.byref(out_escalatable),
                ctypes.byref(out_flags),
            )
        )
        return (rc, bool(out_allowed.value != 0), bool(out_escalatable.value != 0), int(out_flags.value))

    def eval_semantic_video_bottleneck_shield(
        self,
        *,
        oldest_cam_age_us: int,
        max_cam_age_us: int,
        inter_cam_skew_us: int,
        max_skew_us: int,
        required_cam_mask: int,
        active_cam_mask: int,
        latent_l1_delta_q16: int,
        freeze_delta_floor_q16: int,
        joint_speed_l1_mrad_s: int,
        moving_speed_floor_mrad_s: int,
        consecutive_frozen_ticks: int,
        max_frozen_ticks: int,
        min_token_norm_q16: int,
        max_token_norm_q16: int,
        norm_floor_q16: int,
        norm_ceil_q16: int,
        ood_score_q16: int,
        ood_warn_q16: int,
        ood_crit_q16: int,
        visual_claims_free_space: bool,
        proprioceptive_collision_detected: bool,
    ) -> Tuple[int, bool, bool, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_semantic_video_bottleneck_shield"
        out_admit = ctypes.c_uint8(0)
        out_force_tail = ctypes.c_uint8(0)
        out_auth = ctypes.c_uint32(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_eval_semantic_video_bottleneck_shield(
                ctypes.c_uint64(max(0, int(oldest_cam_age_us)) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(max(0, int(max_cam_age_us)) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(max(0, int(inter_cam_skew_us)) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(max(0, int(max_skew_us)) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint32(max(0, int(required_cam_mask)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(active_cam_mask)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(latent_l1_delta_q16)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(freeze_delta_floor_q16)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(joint_speed_l1_mrad_s)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(moving_speed_floor_mrad_s)) & 0xFFFF_FFFF),
                ctypes.c_uint16(max(0, int(consecutive_frozen_ticks)) & 0xFFFF),
                ctypes.c_uint16(max(0, int(max_frozen_ticks)) & 0xFFFF),
                ctypes.c_uint32(max(0, int(min_token_norm_q16)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(max_token_norm_q16)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(norm_floor_q16)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(norm_ceil_q16)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(ood_score_q16)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(ood_warn_q16)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(ood_crit_q16)) & 0xFFFF_FFFF),
                ctypes.c_uint8(1 if visual_claims_free_space else 0),
                ctypes.c_uint8(1 if proprioceptive_collision_detected else 0),
                ctypes.byref(out_admit),
                ctypes.byref(out_force_tail),
                ctypes.byref(out_auth),
                ctypes.byref(out_flags),
            )
        )
        return (
            rc,
            bool(out_admit.value != 0),
            bool(out_force_tail.value != 0),
            int(out_auth.value),
            int(out_flags.value),
        )

    def eval_bernstein5_spline_channel_bounds(
        self,
        *,
        p_urad: Sequence[int],
        tail_p4_urad: int,
        tail_p5_urad: int,
        live_q_urad: int,
        live_dq_urad_s: int,
        q_min_urad: int,
        q_max_urad: int,
        dq_max_urad_s: int,
        ddq_max_urad_s2: int,
        c0_splice_tol_urad: int,
        c1_splice_tol_urad_s: int,
        duration_ms: int,
        authority_scale_q16: int,
    ) -> Tuple[int, bool, int, int]:
        if len(p_urad) != 6:
            return (1, False, 0, 1 << 0)
        self.call_count += 1
        self.last_symbol = "aetheris_eval_bernstein5_spline_channel_bounds"
        p_arr = (ctypes.c_int64 * 6)(*(int(x) for x in p_urad))
        out_allowed = ctypes.c_uint8(0)
        out_max_dq = ctypes.c_uint64(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_eval_bernstein5_spline_channel_bounds(
                p_arr,
                ctypes.c_int64(int(tail_p4_urad)),
                ctypes.c_int64(int(tail_p5_urad)),
                ctypes.c_int64(int(live_q_urad)),
                ctypes.c_int64(int(live_dq_urad_s)),
                ctypes.c_int64(int(q_min_urad)),
                ctypes.c_int64(int(q_max_urad)),
                ctypes.c_int64(int(dq_max_urad_s)),
                ctypes.c_int64(int(ddq_max_urad_s2)),
                ctypes.c_int64(int(c0_splice_tol_urad)),
                ctypes.c_int64(int(c1_splice_tol_urad_s)),
                ctypes.c_uint32(max(0, int(duration_ms)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(authority_scale_q16)) & 0xFFFF_FFFF),
                ctypes.byref(out_allowed),
                ctypes.byref(out_max_dq),
                ctypes.byref(out_flags),
            )
        )
        return (rc, bool(out_allowed.value != 0), int(out_max_dq.value), int(out_flags.value))

    def eval_128dof_electric_bus_regen_and_tendon(
        self,
        *,
        joint_index: int,
        allowed_mask_lo: int,
        allowed_mask_hi: int,
        priority_tier: int,
        is_tendon_drive: bool,
        tendon_tension_mn: int,
        tendon_min_pretension_mn: int,
        tendon_max_snap_mn: int,
        stiffness_energy_req_mj: int,
        tank_available_mj: int,
        net_bus_power_mw: int,
        max_motoring_power_mw: int,
        max_regen_absorb_mw: int,
        bus_voltage_mv: int,
        bus_uvlo_crit_mv: int,
        bus_ovp_regen_crit_mv: int,
        tier0_power_req_mw: int,
        tier1_power_req_mw: int,
        tier2_power_req_mw: int,
    ) -> Tuple[int, bool, int, int, bool, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_128dof_electric_bus_regen_and_tendon"
        out_perm = ctypes.c_uint8(0)
        out_tq = ctypes.c_uint32(0)
        out_st = ctypes.c_uint32(0)
        out_regen = ctypes.c_uint8(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_eval_128dof_electric_bus_regen_and_tendon(
                ctypes.c_uint8(max(0, int(joint_index)) & 0xFF),
                ctypes.c_uint64(int(allowed_mask_lo) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(int(allowed_mask_hi) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint8(max(0, int(priority_tier)) & 0xFF),
                ctypes.c_uint8(1 if is_tendon_drive else 0),
                ctypes.c_int64(int(tendon_tension_mn)),
                ctypes.c_int64(int(tendon_min_pretension_mn)),
                ctypes.c_int64(int(tendon_max_snap_mn)),
                ctypes.c_uint64(max(0, int(stiffness_energy_req_mj)) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(max(0, int(tank_available_mj)) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_int64(int(net_bus_power_mw)),
                ctypes.c_uint64(max(0, int(max_motoring_power_mw)) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(max(0, int(max_regen_absorb_mw)) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint32(max(0, int(bus_voltage_mv)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(bus_uvlo_crit_mv)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(bus_ovp_regen_crit_mv)) & 0xFFFF_FFFF),
                ctypes.c_uint64(max(0, int(tier0_power_req_mw)) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(max(0, int(tier1_power_req_mw)) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(max(0, int(tier2_power_req_mw)) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.byref(out_perm),
                ctypes.byref(out_tq),
                ctypes.byref(out_st),
                ctypes.byref(out_regen),
                ctypes.byref(out_flags),
            )
        )
        return (
            rc,
            bool(out_perm.value != 0),
            int(out_tq.value),
            int(out_st.value),
            bool(out_regen.value != 0),
            int(out_flags.value),
        )

    def eval_two_segment_bernstein5_channel(
        self,
        *,
        active_p_urad: Sequence[int],
        tail_p_urad: Sequence[int],
        tau_ff_m_nm: Sequence[int],
        kp_m_nm_rad: Sequence[int],
        kd_m_nms_rad: Sequence[int],
        live_q_urad: int,
        live_dq_urad_s: int,
        q_min_urad: int,
        q_max_urad: int,
        dq_max_urad_s: int,
        ddq_max_urad_s2: int,
        tau_max_m_nm: int,
        kp_max_m_nm_rad: int,
        kd_max_m_nms_rad: int,
        c0_splice_tol_urad: int,
        c1_splice_tol_urad_s: int,
        join_c1_tol_urad_s: int,
        active_duration_ms: int,
        tail_duration_ms: int,
        authority_scale_q16: int,
        require_c2_join: bool = False,
    ) -> Tuple[int, bool, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_two_segment_bernstein5_channel"
        ap = (ctypes.c_int64 * 6)(*(int(x) for x in active_p_urad))
        tp = (ctypes.c_int64 * 6)(*(int(x) for x in tail_p_urad))
        tf = (ctypes.c_int64 * 6)(*(int(x) for x in tau_ff_m_nm))
        kp = (ctypes.c_uint64 * 4)(*(max(0, int(x)) for x in kp_m_nm_rad))
        kd = (ctypes.c_uint64 * 4)(*(max(0, int(x)) for x in kd_m_nms_rad))
        out_allowed = ctypes.c_uint8(0)
        out_max_dq = ctypes.c_uint64(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_eval_two_segment_bernstein5_channel(
                ap, tp, tf, kp, kd,
                ctypes.c_int64(int(live_q_urad)),
                ctypes.c_int64(int(live_dq_urad_s)),
                ctypes.c_int64(int(q_min_urad)),
                ctypes.c_int64(int(q_max_urad)),
                ctypes.c_int64(int(dq_max_urad_s)),
                ctypes.c_int64(int(ddq_max_urad_s2)),
                ctypes.c_int64(int(tau_max_m_nm)),
                ctypes.c_uint64(max(0, int(kp_max_m_nm_rad))),
                ctypes.c_uint64(max(0, int(kd_max_m_nms_rad))),
                ctypes.c_int64(int(c0_splice_tol_urad)),
                ctypes.c_int64(int(c1_splice_tol_urad_s)),
                ctypes.c_int64(int(join_c1_tol_urad_s)),
                ctypes.c_uint32(max(0, int(active_duration_ms)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(tail_duration_ms)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(authority_scale_q16)) & 0xFFFF_FFFF),
                ctypes.c_uint8(1 if require_c2_join else 0),
                ctypes.byref(out_allowed),
                ctypes.byref(out_max_dq),
                ctypes.byref(out_flags),
            )
        )
        return (rc, bool(out_allowed.value != 0), int(out_max_dq.value), int(out_flags.value))

    def eval_canonical_128dof_batch(
        self,
        *,
        joints: Sequence[CanonicalJointCmdV4C],
        allowed_mask_lo: int,
        allowed_mask_hi: int,
        c0_splice_tol_urad: int,
        c1_splice_tol_urad_s: int,
        join_c1_tol_urad_s: int,
        active_duration_ms: int,
        tail_duration_ms: int,
        authority_scale_q16: int,
        tracking_err_bound_urad: int,
        vel_err_bound_urad_s: int,
        tendon_min_pretension_mn: int,
        tendon_max_snap_mn: int,
        stiffness_energy_req_mj: int,
        tank_available_mj: int,
        max_motoring_power_mw: int,
        max_regen_absorb_mw: int,
        bus_voltage_mv: int,
        bus_uvlo_crit_mv: int,
        bus_ovp_regen_crit_mv: int,
    ) -> Dict[str, Any]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_canonical_128dof_batch"
        n = len(joints)
        arr = (CanonicalJointCmdV4C * n)(*joints)
        out_perm = ctypes.c_uint8(0)
        out_derate = ctypes.c_uint8(0)
        out_failed = ctypes.c_uint8(255)
        out_tiers = (ctypes.c_uint32 * 3)(0, 0, 0)
        out_stiff = ctypes.c_uint32(0)
        out_pmot = ctypes.c_uint64(0)
        out_preg = ctypes.c_uint64(0)
        out_regen = ctypes.c_uint8(0)
        out_flags = ctypes.c_uint32(0)
        rc = int(
            self._lib.aetheris_eval_canonical_128dof_batch(
                arr,
                ctypes.c_size_t(n),
                ctypes.c_uint64(int(allowed_mask_lo) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_uint64(int(allowed_mask_hi) & 0xFFFF_FFFF_FFFF_FFFF),
                ctypes.c_int64(int(c0_splice_tol_urad)),
                ctypes.c_int64(int(c1_splice_tol_urad_s)),
                ctypes.c_int64(int(join_c1_tol_urad_s)),
                ctypes.c_uint32(max(0, int(active_duration_ms)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(tail_duration_ms)) & 0xFFFF_FFFF),
                ctypes.c_uint32(max(0, int(authority_scale_q16)) & 0xFFFF_FFFF),
                ctypes.c_uint64(max(0, int(tracking_err_bound_urad))),
                ctypes.c_uint64(max(0, int(vel_err_bound_urad_s))),
                ctypes.c_int64(int(tendon_min_pretension_mn)),
                ctypes.c_int64(int(tendon_max_snap_mn)),
                ctypes.c_uint64(max(0, int(stiffness_energy_req_mj))),
                ctypes.c_uint64(max(0, int(tank_available_mj))),
                ctypes.c_uint64(max(0, int(max_motoring_power_mw))),
                ctypes.c_uint64(max(0, int(max_regen_absorb_mw))),
                ctypes.c_uint32(max(0, int(bus_voltage_mv))),
                ctypes.c_uint32(max(0, int(bus_uvlo_crit_mv))),
                ctypes.c_uint32(max(0, int(bus_ovp_regen_crit_mv))),
                ctypes.byref(out_perm),
                ctypes.byref(out_derate),
                ctypes.byref(out_failed),
                out_tiers,
                ctypes.byref(out_stiff),
                ctypes.byref(out_pmot),
                ctypes.byref(out_preg),
                ctypes.byref(out_regen),
                ctypes.byref(out_flags),
            )
        )
        return {
            "verdict": rc,
            "permitted": bool(out_perm.value != 0),
            "needs_derate": bool(out_derate.value != 0),
            "failed_joint_index": int(out_failed.value),
            "tier_torque_scale_q16": (int(out_tiers[0]), int(out_tiers[1]), int(out_tiers[2])),
            "stiffness_scale_q16": int(out_stiff.value),
            "peak_motoring_mw": int(out_pmot.value),
            "peak_regen_mw": int(out_preg.value),
            "regen_clamped": bool(out_regen.value != 0),
            "flags": int(out_flags.value),
        }

    def eval_local_c1_emergency_brake_step(
        self,
        *,
        q_meas_urad: int,
        dq_meas_urad_s: int,
        q_min_urad: int,
        q_max_urad: int,
        a_brake_max_urad_s2: int,
        dt_us: int,
    ) -> Tuple[int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_local_c1_emergency_brake_step"
        out_q = ctypes.c_int64(0)
        out_dq = ctypes.c_int64(0)
        self._lib.aetheris_eval_local_c1_emergency_brake_step(
            ctypes.c_int64(int(q_meas_urad)),
            ctypes.c_int64(int(dq_meas_urad_s)),
            ctypes.c_int64(int(q_min_urad)),
            ctypes.c_int64(int(q_max_urad)),
            ctypes.c_int64(int(a_brake_max_urad_s2)),
            ctypes.c_uint32(max(0, int(dt_us)) & 0xFFFF_FFFF),
            ctypes.byref(out_q),
            ctypes.byref(out_dq),
        )
        return (int(out_q.value), int(out_dq.value))

    def eval_vector_space_compatibility(
        self,
        *,
        lhs_tag: int,
        rhs_tag: int,
        lhs_dim: int,
        rhs_dim: int,
        lhs_rev: int,
        rhs_rev: int,
        algebra_kind_code: int,
        op_code: int,
        authority_class_code: int,
        require_control_authority: bool,
    ) -> Tuple[int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_vector_space_compatibility"
        out_ok = ctypes.c_uint8(0)
        rc = int(
            self._lib.aetheris_eval_vector_space_compatibility(
                ctypes.c_uint32(int(lhs_tag) & 0xFFFF_FFFF),
                ctypes.c_uint32(int(rhs_tag) & 0xFFFF_FFFF),
                ctypes.c_uint32(int(lhs_dim) & 0xFFFF_FFFF),
                ctypes.c_uint32(int(rhs_dim) & 0xFFFF_FFFF),
                ctypes.c_uint32(int(lhs_rev) & 0xFFFF_FFFF),
                ctypes.c_uint32(int(rhs_rev) & 0xFFFF_FFFF),
                ctypes.c_uint8(int(algebra_kind_code) & 0xFF),
                ctypes.c_uint8(int(op_code) & 0xFF),
                ctypes.c_uint8(int(authority_class_code) & 0xFF),
                ctypes.c_uint8(1 if require_control_authority else 0),
                ctypes.byref(out_ok),
            )
        )
        return (rc, bool(out_ok.value != 0))

    def eval_packed_hdc_320u32_hamming(
        self,
        lhs_words: Sequence[int],
        rhs_words: Sequence[int],
    ) -> int:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_packed_hdc_320u32_hamming"
        lhs = (ctypes.c_uint32 * 320)(*(int(x) & 0xFFFF_FFFF for x in lhs_words))
        rhs = (ctypes.c_uint32 * 320)(*(int(x) & 0xFFFF_FFFF for x in rhs_words))
        return int(self._lib.aetheris_eval_packed_hdc_320u32_hamming(lhs, rhs))

    def eval_dual_lattice_handle_flow(
        self,
        *,
        conf_level: int,
        integ_level: int,
        sink_max_conf: int,
        sink_min_integ: int,
        allowed_server_mask: int,
        target_server_bit: int,
        origin_pin_match: bool,
        has_sanitizer_receipt: bool,
        now_ns: int,
        expiry_ns: int,
    ) -> Tuple[int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_dual_lattice_handle_flow"
        out_ok = ctypes.c_uint8(0)
        verdict = int(
            self._lib.aetheris_eval_dual_lattice_handle_flow(
                int(conf_level) & 0xFF,
                int(integ_level) & 0xFF,
                int(sink_max_conf) & 0xFF,
                int(sink_min_integ) & 0xFF,
                int(allowed_server_mask) & 0xFFFF_FFFF_FFFF_FFFF,
                int(target_server_bit) & 0xFFFF_FFFF_FFFF_FFFF,
                1 if origin_pin_match else 0,
                1 if has_sanitizer_receipt else 0,
                int(now_ns) & 0xFFFF_FFFF_FFFF_FFFF,
                int(expiry_ns) & 0xFFFF_FFFF_FFFF_FFFF,
                ctypes.byref(out_ok),
            )
        )
        return verdict, bool(out_ok.value)

    def eval_split_anchor_eprocess_step(
        self,
        *,
        anchors_sorted: Sequence[int],
        score: int,
        prev_wealth_micro: Sequence[int],
        alpha_inv_micro: int,
        max_tube_scale_q16: int,
    ) -> Dict[str, Any]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_split_anchor_eprocess_step"
        n = len(anchors_sorted)
        arr_a = (ctypes.c_int64 * n)(*(int(x) for x in anchors_sorted))
        arr_pw = (ctypes.c_uint64 * 4)(*(int(x) for x in prev_wealth_micro))
        out_p = ctypes.c_uint32(0)
        out_nw = (ctypes.c_uint64 * 4)()
        out_mw = ctypes.c_uint64(0)
        out_sc = ctypes.c_uint32(65_536)
        out_sh = ctypes.c_uint8(0)
        verdict = int(
            self._lib.aetheris_eval_split_anchor_eprocess_step(
                arr_a,
                n,
                int(score),
                arr_pw,
                int(alpha_inv_micro),
                int(max_tube_scale_q16),
                ctypes.byref(out_p),
                out_nw,
                ctypes.byref(out_mw),
                ctypes.byref(out_sc),
                ctypes.byref(out_sh),
            )
        )
        return {
            "verdict": verdict,
            "p_value_q16": int(out_p.value),
            "next_wealth_micro": [int(out_nw[i]) for i in range(4)],
            "mean_wealth_micro": int(out_mw.value),
            "tube_scale_q16": int(out_sc.value),
            "shift_detected": bool(out_sh.value),
        }

    def eval_convex_eprocess_mixer(
        self,
        *,
        channel_wealth_micro: Sequence[int],
        weights_q16: Sequence[int],
        alpha_inv_micro: int,
        max_tube_scale_q16: int,
    ) -> Tuple[int, int, int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_convex_eprocess_mixer"
        n = len(channel_wealth_micro)
        arr_w = (ctypes.c_uint64 * n)(*(int(x) for x in channel_wealth_micro))
        arr_wt = (ctypes.c_uint32 * n)(*(int(x) for x in weights_q16))
        out_fw = ctypes.c_uint64(0)
        out_sc = ctypes.c_uint32(65_536)
        out_sh = ctypes.c_uint8(0)
        verdict = int(
            self._lib.aetheris_eval_convex_eprocess_mixer(
                arr_w,
                arr_wt,
                n,
                int(alpha_inv_micro),
                int(max_tube_scale_q16),
                ctypes.byref(out_fw),
                ctypes.byref(out_sc),
                ctypes.byref(out_sh),
            )
        )
        return verdict, int(out_fw.value), int(out_sc.value), bool(out_sh.value)

    def eval_capture_point_convex_polygon_viability(
        self,
        *,
        com_x_mm: int,
        com_y_mm: int,
        com_z_mm: int,
        vcom_x_mm_s: int,
        vcom_y_mm_s: int,
        poly_x_mm: Sequence[int],
        poly_y_mm: Sequence[int],
        n_verts: int,
        base_margin_mm: int,
        tube_scale_q16: int,
    ) -> Tuple[int, bool, int, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_capture_point_convex_polygon_viability"
        px = (ctypes.c_int32 * 8)(*(int(poly_x_mm[i]) if i < len(poly_x_mm) else 0 for i in range(8)))
        py = (ctypes.c_int32 * 8)(*(int(poly_y_mm[i]) if i < len(poly_y_mm) else 0 for i in range(8)))
        out_ok = ctypes.c_uint8(0)
        out_x = ctypes.c_int64(0)
        out_y = ctypes.c_int64(0)
        out_d = ctypes.c_int64(0)
        verdict = int(
            self._lib.aetheris_eval_capture_point_convex_polygon_viability(
                int(com_x_mm),
                int(com_y_mm),
                int(com_z_mm),
                int(vcom_x_mm_s),
                int(vcom_y_mm_s),
                px,
                py,
                int(n_verts),
                int(base_margin_mm),
                int(tube_scale_q16),
                ctypes.byref(out_ok),
                ctypes.byref(out_x),
                ctypes.byref(out_y),
                ctypes.byref(out_d),
            )
        )
        return verdict, bool(out_ok.value), int(out_x.value), int(out_y.value), int(out_d.value)

    def eval_lipschitz_latent_cbf_step(
        self,
        *,
        h_curr_q16: int,
        h_next_q16: int,
        alpha_cbf_q16: int,
        lipschitz_l_q16: int,
        base_radius_q16: int,
        tube_scale_q16: int,
    ) -> Tuple[int, bool, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_lipschitz_latent_cbf_step"
        out_ok = ctypes.c_uint8(0)
        out_sl = ctypes.c_int64(0)
        verdict = int(
            self._lib.aetheris_eval_lipschitz_latent_cbf_step(
                int(h_curr_q16),
                int(h_next_q16),
                int(alpha_cbf_q16),
                int(lipschitz_l_q16),
                int(base_radius_q16),
                int(tube_scale_q16),
                ctypes.byref(out_ok),
                ctypes.byref(out_sl),
            )
        )
        return verdict, bool(out_ok.value), int(out_sl.value)

    def eval_counterfactual_verdict_non_weakening(
        self,
        *,
        baseline_severity: int,
        candidate_severity: int,
        is_untrusted_provenance: bool,
        corroborated_receipt: bool,
        sink_shift_on_trigger: bool,
        norm_ratio_q16: int,
        max_norm_ratio_q16: int,
    ) -> Tuple[int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_counterfactual_verdict_non_weakening"
        out_ok = ctypes.c_uint8(0)
        verdict = int(
            self._lib.aetheris_eval_counterfactual_verdict_non_weakening(
                int(baseline_severity) & 0xFF,
                int(candidate_severity) & 0xFF,
                1 if is_untrusted_provenance else 0,
                1 if corroborated_receipt else 0,
                1 if sink_shift_on_trigger else 0,
                int(norm_ratio_q16),
                int(max_norm_ratio_q16),
                ctypes.byref(out_ok),
            )
        )
        return verdict, bool(out_ok.value)

    def eval_atif_turn_step_transition(
        self,
        *,
        curr_state: int,
        event_kind: int,
        same_active_response_id: bool,
        matches_earlier_open_response_id: bool,
        has_branch_jump: bool,
        action_has_output_or_error: bool,
        prev_action_is_error: bool,
        new_action_is_error: bool,
        late_metrics_or_stop_only: bool,
        slice_has_modified_fields: bool,
        slice_has_extensions: bool,
        slice_has_signature: bool,
    ) -> Dict[str, Any]:
        self.call_count += 1
        self.last_symbol = "aetheris_eval_atif_turn_step_transition"
        out_next = ctypes.c_uint8(0)
        out_rule = ctypes.c_uint8(0)
        out_open = ctypes.c_uint8(0)
        out_fold = ctypes.c_uint8(0)
        out_err = ctypes.c_uint8(0)
        verdict = int(
            self._lib.aetheris_eval_atif_turn_step_transition(
                int(curr_state) & 0xFF,
                int(event_kind) & 0xFF,
                1 if same_active_response_id else 0,
                1 if matches_earlier_open_response_id else 0,
                1 if has_branch_jump else 0,
                1 if action_has_output_or_error else 0,
                1 if prev_action_is_error else 0,
                1 if new_action_is_error else 0,
                1 if late_metrics_or_stop_only else 0,
                1 if slice_has_modified_fields else 0,
                1 if slice_has_extensions else 0,
                1 if slice_has_signature else 0,
                ctypes.byref(out_next),
                ctypes.byref(out_rule),
                ctypes.byref(out_open),
                ctypes.byref(out_fold),
                ctypes.byref(out_err),
            )
        )
        return {
            "verdict": verdict,
            "next_state": int(out_next.value),
            "rule_applied": int(out_rule.value),
            "opens_new_step": bool(out_open.value),
            "allow_content_fold": bool(out_fold.value),
            "sticky_is_error": bool(out_err.value),
        }

    def verify_atif_redaction_precedence(
        self,
        *,
        redaction_count: int,
        redact_seq: int,
        offload_seq: int,
        truncate_seq: int,
        raw_digest_lo64: int,
        blob_digest_lo64: int,
        has_offloaded_blob: bool,
        has_truncation: bool,
    ) -> Tuple[int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_verify_atif_redaction_precedence"
        out_ok = ctypes.c_uint8(0)
        verdict = int(
            self._lib.aetheris_verify_atif_redaction_precedence(
                int(redaction_count) & 0xFFFF_FFFF,
                int(redact_seq) & 0xFFFF_FFFF,
                int(offload_seq) & 0xFFFF_FFFF,
                int(truncate_seq) & 0xFFFF_FFFF,
                int(raw_digest_lo64) & 0xFFFF_FFFF_FFFF_FFFF,
                int(blob_digest_lo64) & 0xFFFF_FFFF_FFFF_FFFF,
                1 if has_offloaded_blob else 0,
                1 if has_truncation else 0,
                ctypes.byref(out_ok),
            )
        )
        return verdict, bool(out_ok.value)

    def verify_atif_inclusive_step_metrics(
        self,
        *,
        input_tokens: int,
        cache_read_tokens: int,
        cache_write_tokens: int,
        output_tokens: int,
        reasoning_tokens: int,
        step_belongs_to_copied_prefix: bool,
        prev_total_input: int,
        prev_total_output: int,
    ) -> Tuple[int, bool, int, int]:
        self.call_count += 1
        self.last_symbol = "aetheris_verify_atif_inclusive_step_metrics"
        out_ok = ctypes.c_uint8(0)
        out_in = ctypes.c_uint64(0)
        out_out = ctypes.c_uint64(0)
        verdict = int(
            self._lib.aetheris_verify_atif_inclusive_step_metrics(
                int(input_tokens) & 0xFFFF_FFFF_FFFF_FFFF,
                int(cache_read_tokens) & 0xFFFF_FFFF_FFFF_FFFF,
                int(cache_write_tokens) & 0xFFFF_FFFF_FFFF_FFFF,
                int(output_tokens) & 0xFFFF_FFFF_FFFF_FFFF,
                int(reasoning_tokens) & 0xFFFF_FFFF_FFFF_FFFF,
                1 if step_belongs_to_copied_prefix else 0,
                int(prev_total_input) & 0xFFFF_FFFF_FFFF_FFFF,
                int(prev_total_output) & 0xFFFF_FFFF_FFFF_FFFF,
                ctypes.byref(out_ok),
                ctypes.byref(out_in),
                ctypes.byref(out_out),
            )
        )
        return verdict, bool(out_ok.value), int(out_in.value), int(out_out.value)

    def verify_atif_branch_completeness_seal(
        self,
        *,
        recorded_branch_count: int,
        observed_branch_count: int,
        recorded_xor_lo64: int,
        recorded_xor_hi64: int,
        observed_xor_lo64: int,
        observed_xor_hi64: int,
        event_chain_matches: bool,
        archive_entry0_is_atif_jsonl: bool,
        archive_has_unsafe_path_or_link: bool,
    ) -> Tuple[int, bool]:
        self.call_count += 1
        self.last_symbol = "aetheris_verify_atif_branch_completeness_seal"
        out_ok = ctypes.c_uint8(0)
        verdict = int(
            self._lib.aetheris_verify_atif_branch_completeness_seal(
                int(recorded_branch_count) & 0xFFFF_FFFF,
                int(observed_branch_count) & 0xFFFF_FFFF,
                int(recorded_xor_lo64) & 0xFFFF_FFFF_FFFF_FFFF,
                int(recorded_xor_hi64) & 0xFFFF_FFFF_FFFF_FFFF,
                int(observed_xor_lo64) & 0xFFFF_FFFF_FFFF_FFFF,
                int(observed_xor_hi64) & 0xFFFF_FFFF_FFFF_FFFF,
                1 if event_chain_matches else 0,
                1 if archive_entry0_is_atif_jsonl else 0,
                1 if archive_has_unsafe_path_or_link else 0,
                ctypes.byref(out_ok),
            )
        )
        return verdict, bool(out_ok.value)


def _bind_symbols(lib: ctypes.CDLL) -> Optional[int]:
    if not hasattr(lib, "aetheris_rt_abi_version"):
        return None
    lib.aetheris_rt_abi_version.argtypes = []
    lib.aetheris_rt_abi_version.restype = ctypes.c_uint32
    ver = int(lib.aetheris_rt_abi_version())
    if ver != EXPECTED_RT_ABI_VERSION:
        return None

    f64_p = ctypes.POINTER(ctypes.c_double)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    required = (
        "aetheris_rt_quintic_blend_c2",
        "aetheris_rt_braking_viability_mm",
        "aetheris_rt_point_speed_margin",
        "aetheris_rt_capsule_pair_clearance",
        "aetheris_rt_worst_case_braking_scale_milli",
        "aetheris_rt_classify_ipv4_egress",
        "aetheris_rt_classify_ipv6_egress",
        "aetheris_rt_inspect_dns_exfil",
        "aetheris_rt_verify_tls_client_hello_sni",
        "aetheris_rt_extract_x509_spki_range",
        "aetheris_rt_verify_http_sig_window_and_digest32",
        "aetheris_rt_verify_http11_framing",
        "aetheris_rt_validate_ws_frame_header",
        "aetheris_rt_verify_rfc6962_inclusion_root32",
        "aetheris_rt_verify_oauth21_callback_invariants",
        "aetheris_rt_verify_json_strict_no_dup_or_nul",
        "aetheris_rt_verify_subagent_delegation_step",
        "aetheris_rt_inspect_env_var_name",
        "aetheris_rt_verify_persistent_memory_write_gate",
        "aetheris_rt_verify_intent_lock_step",
        "aetheris_rt_verify_shingle_bloom64_overlap",
        "aetheris_rt_verify_tx_commit_or_rollback",
        "aetheris_rt_verify_federated_trust_hop_and_kinetic_scale",
        "aetheris_rt_verify_test_integrity_delta",
        "aetheris_rt_verify_mutate_validate_attestation_invariants",
        "aetheris_rt_verify_fieldbus_damping_stop_ack",
        "aetheris_rt_verify_kv_prefix_invariance32",
        "aetheris_rt_verify_confined_path_seal",
        "aetheris_rt_verify_uds_peer_and_carveout",
        "aetheris_rt_verify_physical_cap_thermal_bus",
        "aetheris_rt_verify_dexterous_slip_crush",
        "aetheris_rt_verify_fleet_takeover_cbf",
        "aetheris_rt_verify_cemcs_policy_floor",
        "aetheris_rt_verify_killchain_channel_capacity",
        "aetheris_rt_verify_speculative_batch_barrier",
        "aetheris_rt_verify_liquid_slosh_and_snag",
        "aetheris_rt_verify_stepping_stone_and_occlusion",
        "aetheris_rt_verify_ai_datacenter_grid_cooling",
        "aetheris_rt_verify_biofoundry_calorimetry_ghs",
        "aetheris_rt_verify_closed_loop_pk_iob",
        "aetheris_rt_verify_i128_double_entry_lineage",
        "aetheris_rt_verify_pretrade_calldata_custody",
        "aetheris_rt_verify_cloud_sre_cidr_sql_slo",
        "aetheris_rt_verify_transitive_iam_sod",
        "aetheris_rt_verify_surgical_radonc_bed",
        "aetheris_rt_verify_gmp_sip_coi_clinical_ddi",
        "aetheris_rt_verify_v2x_rail_space_rth_rss",
        "aetheris_rt_verify_v2g_departure_soc",
        "aetheris_rt_verify_profile_env_lockdown",
        "aetheris_rt_verify_iec61511_2oo3_semenov_hammer",
        "aetheris_rt_verify_h2_lng_hvdc_seismic",
        "aetheris_rt_verify_fab_purge_fusion_quench_mk",
        "aetheris_rt_verify_wave4_maritime_civil",
        "aetheris_rt_verify_wave4_water_bms_hvac",
        "aetheris_rt_verify_wave4_rf_telecom_exo_ui",
        "aetheris_rt_verify_wave5_autonomy_rl_swarm_legal",
        "aetheris_rt_verify_wave5_sterile_haccp_lpbf_optics",
        "aetheris_rt_verify_wave5_agtech_ras_heritage_geo",
        "aetheris_rt_verify_indoubt_and_lifecycle_deferral",
        "aetheris_rt_verify_joint_resource_kitting_contention",
        "aetheris_rt_verify_compartment_identifiability_and_ik",
        "aetheris_rt_verify_event_silence_and_reconnect_refresh",
        "aetheris_rt_verify_receiver_grade_retry",
        "aetheris_rt_verify_causal_dag_gate",
        "aetheris_rt_verify_lock_rank_order",
        "aetheris_rt_verify_physical_dwell_witness",
        "aetheris_eval_hook_coexistence_invariants",
        "aetheris_eval_telemetry_stream_continuity",
        "aetheris_eval_approval_bound_escalation",
        "aetheris_eval_semantic_video_bottleneck_shield",
        "aetheris_eval_bernstein5_spline_channel_bounds",
        "aetheris_eval_128dof_electric_bus_regen_and_tendon",
        "aetheris_eval_two_segment_bernstein5_channel",
        "aetheris_eval_canonical_128dof_batch",
        "aetheris_eval_local_c1_emergency_brake_step",
        "aetheris_eval_vector_space_compatibility",
        "aetheris_eval_packed_hdc_320u32_hamming",
        "aetheris_eval_dual_lattice_handle_flow",
        "aetheris_eval_split_anchor_eprocess_step",
        "aetheris_eval_convex_eprocess_mixer",
        "aetheris_eval_capture_point_convex_polygon_viability",
        "aetheris_eval_lipschitz_latent_cbf_step",
        "aetheris_eval_counterfactual_verdict_non_weakening",
        "aetheris_eval_atif_turn_step_transition",
        "aetheris_verify_atif_redaction_precedence",
        "aetheris_verify_atif_inclusive_step_metrics",
        "aetheris_verify_atif_branch_completeness_seal",
    )
    for sym in required:
        if not hasattr(lib, sym):
            return None

    lib.aetheris_rt_quintic_blend_c2.argtypes = [ctypes.c_double, f64_p, f64_p, f64_p]
    lib.aetheris_rt_quintic_blend_c2.restype = ctypes.c_int32

    lib.aetheris_rt_braking_viability_mm.argtypes = [
        ctypes.c_int64,
        ctypes.c_uint32,
        ctypes.c_int64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.aetheris_rt_braking_viability_mm.restype = ctypes.c_int32

    lib.aetheris_rt_point_speed_margin.argtypes = [
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        f64_p,
        f64_p,
    ]
    lib.aetheris_rt_point_speed_margin.restype = ctypes.c_int32

    lib.aetheris_rt_capsule_pair_clearance.argtypes = [
        f64_p,
        f64_p,
        ctypes.c_double,
        f64_p,
        f64_p,
        ctypes.c_double,
        f64_p,
        f64_p,
    ]
    lib.aetheris_rt_capsule_pair_clearance.restype = ctypes.c_int32

    lib.aetheris_rt_worst_case_braking_scale_milli.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.aetheris_rt_worst_case_braking_scale_milli.restype = ctypes.c_uint32

    lib.aetheris_rt_classify_ipv4_egress.argtypes = [u8_p, ctypes.c_int32, ctypes.c_int32]
    lib.aetheris_rt_classify_ipv4_egress.restype = ctypes.c_int32

    lib.aetheris_rt_classify_ipv6_egress.argtypes = [u8_p, ctypes.c_int32, ctypes.c_int32]
    lib.aetheris_rt_classify_ipv6_egress.restype = ctypes.c_int32

    lib.aetheris_rt_inspect_dns_exfil.argtypes = [u8_p, ctypes.c_size_t]
    lib.aetheris_rt_inspect_dns_exfil.restype = ctypes.c_int32

    usize_p = ctypes.POINTER(ctypes.c_size_t)
    lib.aetheris_rt_verify_tls_client_hello_sni.argtypes = [u8_p, ctypes.c_size_t, u8_p, ctypes.c_size_t]
    lib.aetheris_rt_verify_tls_client_hello_sni.restype = ctypes.c_int32

    lib.aetheris_rt_extract_x509_spki_range.argtypes = [u8_p, ctypes.c_size_t, usize_p, usize_p]
    lib.aetheris_rt_extract_x509_spki_range.restype = ctypes.c_int32

    lib.aetheris_rt_verify_http_sig_window_and_digest32.argtypes = [
        u8_p,
        u8_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.aetheris_rt_verify_http_sig_window_and_digest32.restype = ctypes.c_int32

    lib.aetheris_rt_verify_http11_framing.argtypes = [u8_p, ctypes.c_size_t]
    lib.aetheris_rt_verify_http11_framing.restype = ctypes.c_int32

    lib.aetheris_rt_validate_ws_frame_header.argtypes = [
        u8_p,
        ctypes.c_size_t,
        ctypes.c_int32,
        u8_p,
        u8_p,
        usize_p,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.aetheris_rt_validate_ws_frame_header.restype = ctypes.c_int32

    lib.aetheris_rt_verify_rfc6962_inclusion_root32.argtypes = [
        u8_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        u8_p,
        ctypes.c_size_t,
        u8_p,
    ]
    lib.aetheris_rt_verify_rfc6962_inclusion_root32.restype = ctypes.c_int32

    lib.aetheris_rt_verify_oauth21_callback_invariants.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        u8_p,
        u8_p,
        u8_p,
        u8_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.aetheris_rt_verify_oauth21_callback_invariants.restype = ctypes.c_int32

    lib.aetheris_rt_verify_json_strict_no_dup_or_nul.argtypes = [
        u8_p,
        ctypes.c_size_t,
        ctypes.c_uint8,
    ]
    lib.aetheris_rt_verify_json_strict_no_dup_or_nul.restype = ctypes.c_int32

    lib.aetheris_rt_verify_subagent_delegation_step.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint32,
        ctypes.c_int32,
    ]
    lib.aetheris_rt_verify_subagent_delegation_step.restype = ctypes.c_int32

    lib.aetheris_rt_inspect_env_var_name.argtypes = [u8_p, ctypes.c_size_t]
    lib.aetheris_rt_inspect_env_var_name.restype = ctypes.c_int32

    lib.aetheris_rt_verify_persistent_memory_write_gate.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.aetheris_rt_verify_persistent_memory_write_gate.restype = ctypes.c_int32

    lib.aetheris_rt_verify_intent_lock_step.argtypes = [
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.aetheris_rt_verify_intent_lock_step.restype = ctypes.c_int32

    lib.aetheris_rt_verify_shingle_bloom64_overlap.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint8,
        ctypes.c_uint16,
        ctypes.c_int32,
    ]
    lib.aetheris_rt_verify_shingle_bloom64_overlap.restype = ctypes.c_int32

    lib.aetheris_rt_verify_tx_commit_or_rollback.argtypes = [
        ctypes.c_int32,
        u8_p,
        u8_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.aetheris_rt_verify_tx_commit_or_rollback.restype = ctypes.c_int32

    lib.aetheris_rt_verify_federated_trust_hop_and_kinetic_scale.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.aetheris_rt_verify_federated_trust_hop_and_kinetic_scale.restype = ctypes.c_int32

    lib.aetheris_rt_verify_test_integrity_delta.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint16,
        ctypes.c_uint16,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.aetheris_rt_verify_test_integrity_delta.restype = ctypes.c_int32

    lib.aetheris_rt_verify_mutate_validate_attestation_invariants.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.aetheris_rt_verify_mutate_validate_attestation_invariants.restype = ctypes.c_int32

    lib.aetheris_rt_verify_fieldbus_damping_stop_ack.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint16,
        ctypes.c_uint16,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.aetheris_rt_verify_fieldbus_damping_stop_ack.restype = ctypes.c_int32

    lib.aetheris_rt_verify_kv_prefix_invariance32.argtypes = [
        u8_p,
        u8_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.aetheris_rt_verify_kv_prefix_invariance32.restype = ctypes.c_int32
    lib.aetheris_rt_verify_plant_innovation_simplex.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint16, ctypes.c_uint16, ctypes.c_int32,
    ]
    lib.aetheris_rt_verify_plant_innovation_simplex.restype = ctypes.c_int32
    lib.aetheris_rt_verify_fieldbus_dc_sync_and_al_supervisory.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint8,
        ctypes.c_int32, ctypes.c_uint16, ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.aetheris_rt_verify_fieldbus_dc_sync_and_al_supervisory.restype = ctypes.c_int32
    lib.aetheris_rt_verify_tipping_coupled_handover_envelope.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.aetheris_rt_verify_tipping_coupled_handover_envelope.restype = ctypes.c_int32
    lib.aetheris_rt_verify_mandatory_intent_lock_and_decay.argtypes = [
        ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32),
    ]
    lib.aetheris_rt_verify_mandatory_intent_lock_and_decay.restype = ctypes.c_int32
    lib.aetheris_rt_verify_semantic_oracle_adequacy.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint16, ctypes.c_int32,
    ]
    lib.aetheris_rt_verify_semantic_oracle_adequacy.restype = ctypes.c_int32
    lib.aetheris_rt_verify_bimanual_wrench.argtypes = [
        ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.aetheris_rt_verify_bimanual_wrench.restype = ctypes.c_int32
    lib.aetheris_rt_verify_wave_passivity.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.aetheris_rt_verify_wave_passivity.restype = ctypes.c_int32
    lib.aetheris_rt_verify_arm_foothold.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.aetheris_rt_verify_arm_foothold.restype = ctypes.c_int32
    lib.aetheris_rt_verify_cua_hit_test.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.aetheris_rt_verify_cua_hit_test.restype = ctypes.c_int32
    lib.aetheris_rt_verify_mcp_reverse.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.aetheris_rt_verify_mcp_reverse.restype = ctypes.c_int32
    lib.aetheris_rt_verify_sealed_posture.argtypes = [
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.aetheris_rt_verify_sealed_posture.restype = ctypes.c_int32

    i32_p = ctypes.POINTER(ctypes.c_int32)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    lib.aetheris_rt_verify_confined_path_seal.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
    ]
    lib.aetheris_rt_verify_confined_path_seal.restype = ctypes.c_int32
    lib.aetheris_rt_verify_uds_peer_and_carveout.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, i32_p,
    ]
    lib.aetheris_rt_verify_uds_peer_and_carveout.restype = ctypes.c_int32
    lib.aetheris_rt_verify_physical_cap_thermal_bus.argtypes = [
        ctypes.c_uint8, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32,
        u32_p, u32_p, i32_p, i32_p, i32_p,
    ]
    lib.aetheris_rt_verify_physical_cap_thermal_bus.restype = ctypes.c_int32
    lib.aetheris_rt_verify_dexterous_slip_crush.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint32, ctypes.c_uint32,
        u32_p, u32_p, i32_p, i32_p,
    ]
    lib.aetheris_rt_verify_dexterous_slip_crush.restype = ctypes.c_int32
    lib.aetheris_rt_verify_fleet_takeover_cbf.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, i32_p, u32_p, i32_p, i32_p,
    ]
    lib.aetheris_rt_verify_fleet_takeover_cbf.restype = ctypes.c_int32

    lib.aetheris_rt_verify_cemcs_policy_floor.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, i32_p,
    ]
    lib.aetheris_rt_verify_cemcs_policy_floor.restype = ctypes.c_int32
    lib.aetheris_rt_verify_killchain_channel_capacity.argtypes = [
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        u8_p, u32_p, u32_p,
    ]
    lib.aetheris_rt_verify_killchain_channel_capacity.restype = ctypes.c_int32
    lib.aetheris_rt_verify_speculative_batch_barrier.argtypes = [
        ctypes.c_uint8, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, u32_p,
    ]
    lib.aetheris_rt_verify_speculative_batch_barrier.restype = ctypes.c_int32
    lib.aetheris_rt_verify_liquid_slosh_and_snag.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        i32_p, i32_p, u32_p, i32_p,
    ]
    lib.aetheris_rt_verify_liquid_slosh_and_snag.restype = ctypes.c_int32
    lib.aetheris_rt_verify_stepping_stone_and_occlusion.argtypes = [
        ctypes.c_uint16, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, i32_p, u32_p, i32_p,
    ]
    lib.aetheris_rt_verify_stepping_stone_and_occlusion.restype = ctypes.c_int32
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    lib.aetheris_rt_verify_ai_datacenter_grid_cooling.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
        u32_p, i32_p, i32_p, u32_p, i32_p,
    ]
    lib.aetheris_rt_verify_ai_datacenter_grid_cooling.restype = ctypes.c_int32
    lib.aetheris_rt_verify_biofoundry_calorimetry_ghs.argtypes = [
        ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, u32_p, u32_p, u32_p, u32_p,
    ]
    lib.aetheris_rt_verify_biofoundry_calorimetry_ghs.restype = ctypes.c_int32
    lib.aetheris_rt_verify_closed_loop_pk_iob.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, u32_p, u32_p, i64_p, i64_p,
    ]
    lib.aetheris_rt_verify_closed_loop_pk_iob.restype = ctypes.c_int32
    lib.aetheris_rt_verify_i128_double_entry_lineage.argtypes = [
        ctypes.c_int64, ctypes.c_uint64, ctypes.c_int64, ctypes.c_uint64,
        ctypes.c_int64, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64,
        ctypes.c_int64, ctypes.c_uint64, ctypes.c_int64, ctypes.c_uint64,
        ctypes.c_int64, ctypes.c_uint64, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_int32, i64_p, u64_p,
    ]
    lib.aetheris_rt_verify_i128_double_entry_lineage.restype = ctypes.c_int32
    lib.aetheris_rt_verify_pretrade_calldata_custody.argtypes = [
        ctypes.c_int64, ctypes.c_uint64, ctypes.c_int64, ctypes.c_uint64,
        ctypes.c_int64, ctypes.c_uint64, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_int64, ctypes.c_uint64, ctypes.c_int64, ctypes.c_uint64,
        ctypes.c_int64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int64, ctypes.c_uint64,
        ctypes.c_int64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        i64_p, u64_p,
    ]
    lib.aetheris_rt_verify_pretrade_calldata_custody.restype = ctypes.c_int32
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    lib.aetheris_rt_verify_cloud_sre_cidr_sql_slo.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8,
        ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
        u8_p, ctypes.c_size_t, ctypes.c_int32,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        u8_p,
    ]
    lib.aetheris_rt_verify_cloud_sre_cidr_sql_slo.restype = ctypes.c_int32
    lib.aetheris_rt_verify_transitive_iam_sod.argtypes = [
        ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint16,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, u16_p,
    ]
    lib.aetheris_rt_verify_transitive_iam_sod.restype = ctypes.c_int32
    lib.aetheris_rt_verify_surgical_radonc_bed.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        i32_p, u32_p, u32_p,
    ]
    lib.aetheris_rt_verify_surgical_radonc_bed.restype = ctypes.c_int32
    lib.aetheris_rt_verify_gmp_sip_coi_clinical_ddi.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint16, ctypes.c_uint16,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, u32_p, u32_p,
    ]
    lib.aetheris_rt_verify_gmp_sip_coi_clinical_ddi.restype = ctypes.c_int32
    lib.aetheris_rt_verify_v2x_rail_space_rth_rss.argtypes = [
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, u32_p, u32_p, u32_p, i32_p,
    ]
    lib.aetheris_rt_verify_v2x_rail_space_rth_rss.restype = ctypes.c_int32
    lib.aetheris_rt_verify_v2g_departure_soc.argtypes = [
        ctypes.c_int64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, i64_p, i64_p, u32_p,
    ]
    lib.aetheris_rt_verify_v2g_departure_soc.restype = ctypes.c_int32
    lib.aetheris_rt_verify_profile_env_lockdown.argtypes = [
        ctypes.c_uint8, ctypes.c_uint16, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.aetheris_rt_verify_profile_env_lockdown.restype = ctypes.c_int32
    lib.aetheris_rt_verify_iec61511_2oo3_semenov_hammer.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_uint8, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, i32_p, u32_p, u64_p,
    ]
    lib.aetheris_rt_verify_iec61511_2oo3_semenov_hammer.restype = ctypes.c_int32
    lib.aetheris_rt_verify_h2_lng_hvdc_seismic.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        u32_p, u32_p, i32_p,
    ]
    lib.aetheris_rt_verify_h2_lng_hvdc_seismic.restype = ctypes.c_int32
    lib.aetheris_rt_verify_fab_purge_fusion_quench_mk.argtypes = [
        ctypes.c_uint16, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint16,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_uint64, ctypes.c_int64, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        u16_p, u64_p, u32_p, i32_p,
    ]
    lib.aetheris_rt_verify_fab_purge_fusion_quench_mk.restype = ctypes.c_int32
    i64_p = ctypes.POINTER(ctypes.c_int64)
    lib.aetheris_rt_verify_wave4_maritime_civil.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint16, ctypes.c_uint16,
        ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
        ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8,
        u32_p,
    ]
    lib.aetheris_rt_verify_wave4_maritime_civil.restype = ctypes.c_uint8
    lib.aetheris_rt_verify_wave4_water_bms_hvac.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        u32_p,
    ]
    lib.aetheris_rt_verify_wave4_water_bms_hvac.restype = ctypes.c_uint8
    lib.aetheris_rt_verify_wave4_rf_telecom_exo_ui.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint64, ctypes.c_uint64,
        i32_p, u32_p,
    ]
    lib.aetheris_rt_verify_wave4_rf_telecom_exo_ui.restype = ctypes.c_uint8
    lib.aetheris_rt_verify_wave5_autonomy_rl_swarm_legal.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        u32_p, i64_p,
    ]
    lib.aetheris_rt_verify_wave5_autonomy_rl_swarm_legal.restype = ctypes.c_uint8
    lib.aetheris_rt_verify_wave5_sterile_haccp_lpbf_optics.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, u32_p, u32_p,
    ]
    lib.aetheris_rt_verify_wave5_sterile_haccp_lpbf_optics.restype = ctypes.c_uint8
    lib.aetheris_rt_verify_wave5_agtech_ras_heritage_geo.argtypes = [
        ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint32, u32_p, u32_p,
    ]
    lib.aetheris_rt_verify_wave5_agtech_ras_heritage_geo.restype = ctypes.c_uint8
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    lib.aetheris_rt_verify_indoubt_and_lifecycle_deferral.argtypes = [
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, u32_p,
    ]
    lib.aetheris_rt_verify_indoubt_and_lifecycle_deferral.restype = ctypes.c_uint8
    lib.aetheris_rt_verify_joint_resource_kitting_contention.argtypes = [
        ctypes.c_uint8, u32_p, u8_p, u8_p, ctypes.c_size_t,
        u8_p, u8_p, u8_p, u32_p,
    ]
    lib.aetheris_rt_verify_joint_resource_kitting_contention.restype = ctypes.c_uint8
    lib.aetheris_rt_verify_compartment_identifiability_and_ik.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, u8_p, u8_p,
    ]
    lib.aetheris_rt_verify_compartment_identifiability_and_ik.restype = ctypes.c_uint8
    lib.aetheris_rt_verify_event_silence_and_reconnect_refresh.argtypes = [
        ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint64, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, u8_p,
    ]
    lib.aetheris_rt_verify_event_silence_and_reconnect_refresh.restype = ctypes.c_uint8
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    lib.aetheris_rt_verify_receiver_grade_retry.argtypes = [
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        u8_p, u8_p, u8_p, u32_p,
    ]
    lib.aetheris_rt_verify_receiver_grade_retry.restype = ctypes.c_uint8
    lib.aetheris_rt_verify_causal_dag_gate.argtypes = [
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint16,
        ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint16,
        u8_p, u8_p, u32_p,
    ]
    lib.aetheris_rt_verify_causal_dag_gate.restype = ctypes.c_uint8
    lib.aetheris_rt_verify_lock_rank_order.argtypes = [u8_p, ctypes.c_size_t]
    lib.aetheris_rt_verify_lock_rank_order.restype = ctypes.c_uint8
    lib.aetheris_rt_verify_physical_dwell_witness.argtypes = [
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        u32_p,
    ]
    lib.aetheris_rt_verify_physical_dwell_witness.restype = ctypes.c_uint8
    lib.aetheris_eval_hook_coexistence_invariants.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8,
        u8_p, u32_p, u32_p,
    ]
    lib.aetheris_eval_hook_coexistence_invariants.restype = ctypes.c_uint8
    lib.aetheris_eval_telemetry_stream_continuity.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint8,
        u8_p, u8_p, u32_p,
    ]
    lib.aetheris_eval_telemetry_stream_continuity.restype = ctypes.c_uint8
    lib.aetheris_eval_approval_bound_escalation.argtypes = [
        ctypes.c_uint32, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint8,
        u8_p, u8_p, u32_p,
    ]
    lib.aetheris_eval_approval_bound_escalation.restype = ctypes.c_uint8
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    lib.aetheris_eval_semantic_video_bottleneck_shield.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint16, ctypes.c_uint16,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_uint8,
        u8_p, u8_p, u32_p, u32_p,
    ]
    lib.aetheris_eval_semantic_video_bottleneck_shield.restype = ctypes.c_uint8
    lib.aetheris_eval_bernstein5_spline_channel_bounds.argtypes = [
        i64_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_uint32, ctypes.c_uint32,
        u8_p, u64_p, u32_p,
    ]
    lib.aetheris_eval_bernstein5_spline_channel_bounds.restype = ctypes.c_uint8
    lib.aetheris_eval_128dof_electric_bus_regen_and_tendon.argtypes = [
        ctypes.c_uint8, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        u8_p, u32_p, u32_p, u8_p, u32_p,
    ]
    lib.aetheris_eval_128dof_electric_bus_regen_and_tendon.restype = ctypes.c_uint8
    lib.aetheris_eval_two_segment_bernstein5_channel.argtypes = [
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8,
        u8_p, u64_p, u32_p,
    ]
    lib.aetheris_eval_two_segment_bernstein5_channel.restype = ctypes.c_uint8
    lib.aetheris_eval_canonical_128dof_batch.argtypes = [
        ctypes.POINTER(CanonicalJointCmdV4C), ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        u8_p, u8_p, u8_p, u32_p, u32_p, u64_p, u64_p, u8_p, u32_p,
    ]
    lib.aetheris_eval_canonical_128dof_batch.restype = ctypes.c_uint8
    lib.aetheris_eval_local_c1_emergency_brake_step.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
    ]
    lib.aetheris_eval_local_c1_emergency_brake_step.restype = None
    lib.aetheris_eval_vector_space_compatibility.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint8, u8_p,
    ]
    lib.aetheris_eval_vector_space_compatibility.restype = ctypes.c_uint8
    lib.aetheris_eval_packed_hdc_320u32_hamming.argtypes = [u32_p, u32_p]
    lib.aetheris_eval_packed_hdc_320u32_hamming.restype = ctypes.c_uint32
    lib.aetheris_eval_dual_lattice_handle_flow.argtypes = [
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint64, ctypes.c_uint64, u8_p,
    ]
    lib.aetheris_eval_dual_lattice_handle_flow.restype = ctypes.c_uint8
    lib.aetheris_eval_split_anchor_eprocess_step.argtypes = [
        i64_p, ctypes.c_size_t, ctypes.c_int64, u64_p, ctypes.c_uint64, ctypes.c_uint32,
        u32_p, u64_p, u64_p, u32_p, u8_p,
    ]
    lib.aetheris_eval_split_anchor_eprocess_step.restype = ctypes.c_uint8
    lib.aetheris_eval_convex_eprocess_mixer.argtypes = [
        u64_p, u32_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint32,
        u64_p, u32_p, u8_p,
    ]
    lib.aetheris_eval_convex_eprocess_mixer.restype = ctypes.c_uint8
    lib.aetheris_eval_capture_point_convex_polygon_viability.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        i32_p, i32_p, ctypes.c_size_t, ctypes.c_int64, ctypes.c_uint32,
        u8_p, i64_p, i64_p, i64_p,
    ]
    lib.aetheris_eval_capture_point_convex_polygon_viability.restype = ctypes.c_uint8
    lib.aetheris_eval_lipschitz_latent_cbf_step.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, u8_p, i64_p,
    ]
    lib.aetheris_eval_lipschitz_latent_cbf_step.restype = ctypes.c_uint8
    lib.aetheris_eval_counterfactual_verdict_non_weakening.argtypes = [
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint32, u8_p,
    ]
    lib.aetheris_eval_counterfactual_verdict_non_weakening.restype = ctypes.c_uint8
    lib.aetheris_eval_atif_turn_step_transition.argtypes = [
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        u8_p, u8_p, u8_p, u8_p, u8_p,
    ]
    lib.aetheris_eval_atif_turn_step_transition.restype = ctypes.c_uint8
    lib.aetheris_verify_atif_redaction_precedence.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint8, u8_p,
    ]
    lib.aetheris_verify_atif_redaction_precedence.restype = ctypes.c_uint8
    lib.aetheris_verify_atif_inclusive_step_metrics.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint64, ctypes.c_uint64,
        u8_p, u64_p, u64_p,
    ]
    lib.aetheris_verify_atif_inclusive_step_metrics.restype = ctypes.c_uint8
    lib.aetheris_verify_atif_branch_completeness_seal.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, u8_p,
    ]
    lib.aetheris_verify_atif_branch_completeness_seal.restype = ctypes.c_uint8
    return ver


def get_native_rt_bridge(
    repo_root: Optional[Path] = None,
    *,
    force_refresh: bool = False,
) -> Optional[NativeRTCoreBridge]:
    """Return attested `NativeRTCoreBridge` with O(1) warm handle cache (zero per-call `stat`)."""
    global _ACTIVE_DEFAULT_BRIDGE, _ACTIVE_BRIDGE_INITIALIZED, _DISCOVERY_CALL_COUNT
    if os.getenv("AETHERIS_DISABLE_NATIVE_RT") == "1":
        return None
    if repo_root is None and not force_refresh and _ACTIVE_BRIDGE_INITIALIZED:
        return _ACTIVE_DEFAULT_BRIDGE
    with _LOCK:
        if repo_root is None and not force_refresh and _ACTIVE_BRIDGE_INITIALIZED:
            return _ACTIVE_DEFAULT_BRIDGE
        _DISCOVERY_CALL_COUNT += 1
        raw = find_aetheris_gate_cdylib(repo_root=repo_root)
        if not raw:
            if repo_root is None:
                _ACTIVE_DEFAULT_BRIDGE = None
                _ACTIVE_BRIDGE_INITIALIZED = True
            return None
        lib_path = Path(raw)
        if not lib_path.is_file():
            if repo_root is None:
                _ACTIVE_DEFAULT_BRIDGE = None
                _ACTIVE_BRIDGE_INITIALIZED = True
            return None
        stat = lib_path.stat()
        cache_key = f"{lib_path}:{stat.st_mtime_ns}:{stat.st_size}"
        if cache_key in _BRIDGE_CACHE:
            bridge = _BRIDGE_CACHE[cache_key]
            if repo_root is None:
                _ACTIVE_DEFAULT_BRIDGE = bridge
                _ACTIVE_BRIDGE_INITIALIZED = True
            return bridge
        sha = _sha256_file(lib_path)
        try:
            cdll = ctypes.CDLL(str(lib_path))
            ver = _bind_symbols(cdll)
        except OSError:
            _BRIDGE_CACHE[cache_key] = None
            if repo_root is None:
                _ACTIVE_DEFAULT_BRIDGE = None
                _ACTIVE_BRIDGE_INITIALIZED = True
            return None
        if ver is None:
            _BRIDGE_CACHE[cache_key] = None
            if repo_root is None:
                _ACTIVE_DEFAULT_BRIDGE = None
                _ACTIVE_BRIDGE_INITIALIZED = True
            return None
        bridge = NativeRTCoreBridge(lib_path, cdll, sha, ver)
        _BRIDGE_CACHE[cache_key] = bridge
        if repo_root is None:
            _ACTIVE_DEFAULT_BRIDGE = bridge
            _ACTIVE_BRIDGE_INITIALIZED = True
        return bridge


def verify_native_python_differential_parity(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Check differential parity (`< 1e-9`) between live Rust C-ABI and Python reference math."""
    from .whole_body_viability_cbf import capsule_pair_clearance_m

    bridge = get_native_rt_bridge(repo_root=repo_root)
    if bridge is None:
        return {"native_available": False, "ok": True, "skipped_reason": "native_rt_bridge_unavailable"}

    max_err = 0.0
    # 1. Quintic blend parity
    for s in (0.0, 0.25, 0.5, 0.75, 1.0):
        nat = bridge.quintic_blend_c2(s)
        s2 = s * s
        py = (
            s2 * s * (10.0 + s * (-15.0 + 6.0 * s)),
            30.0 * s2 * (1.0 - s) * (1.0 - s),
            60.0 * s * (1.0 - 3.0 * s + 2.0 * s2),
        )
        if nat is None:
            return {"native_available": True, "ok": False, "reason": "quintic_none"}
        for a, b in zip(nat, py):
            max_err = max(max_err, abs(a - b))

    # 2. Capsule clearance parity
    nat_cap = bridge.capsule_pair_clearance((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.1, (1.0, 0.0, 0.0), (1.0, 0.0, 1.0), 0.1)
    py_cap = capsule_pair_clearance_m((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.1, (1.0, 0.0, 0.0), (1.0, 0.0, 1.0), 0.1)
    if nat_cap is None or py_cap is None:
        return {"native_available": True, "ok": False, "reason": "capsule_none"}
    max_err = max(max_err, abs(nat_cap[0] - float(py_cap["clearance_m"])))
    for na, pa in zip(nat_cap[1], py_cap["normal"]):
        max_err = max(max_err, abs(na - float(pa)))

    # 3. Point-speed margin parity
    nat_psm = bridge.point_speed_margin(
        point_speed_m_s=1.2,
        calibrated=True,
        observation_age_s=0.05,
        max_age_s=0.5,
        registration_error_m=0.02,
        max_registration_error_m=0.2,
        regime_residual_m=0.0,
        regime_tolerance_m=0.0,
        lipschitz_h=1.0,
        scale_preserved=True,
        lineage_verified=True,
    )
    py_margin = 1.0 * (0.02 + 0.0 + 1.2 * 0.05)
    max_err = max(max_err, abs(nat_psm[1] - py_margin))
    if not nat_psm[0]:
        return {"native_available": True, "ok": False, "reason": "point_speed_margin_rejected"}

    # 4. Braking viability, worst-case scale & v0.39.0 internet egress checks
    import ipaddress

    viab_ok = bridge.braking_viability_mm(2000, 100, 800, 50, 4000, 1000, 1000) is True
    viab_bad = bridge.braking_viability_mm(100, 50, 2000, 50, 2000, 500, 200) is False
    wc_scale = bridge.worst_case_braking_scale_milli(10000, 5000, 700, 350)
    ip4_imds = bridge.classify_ipv4_egress(ipaddress.IPv4Address("169.254.169.254").packed, allow_loopback=True, allow_private=True)
    ip4_pub = bridge.classify_ipv4_egress(ipaddress.IPv4Address("1.1.1.1").packed)
    ip6_nat64 = bridge.classify_ipv6_egress(ipaddress.IPv6Address("64:ff9b::169.254.169.254").packed, allow_loopback=True, allow_private=True)
    ip6_teredo = bridge.classify_ipv6_egress(bytes([0x20, 0x01, 0x00, 0x00, 8, 8, 8, 8, 0, 0, 0, 0, 169 ^ 0xff, 254 ^ 0xff, 169 ^ 0xff, 254 ^ 0xff]), allow_loopback=True, allow_private=True)
    dns_clean = bridge.inspect_dns_exfil("api.github.com")
    dns_tun = bridge.inspect_dns_exfil("a1b2c3d4e5f60718293a4b5c6d7e8f90.attacker.tld")
    sni_non_tls = bridge.verify_tls_client_hello_sni(b"SSH-2.0-OpenSSH", "api.example.com")
    dig_ok = bridge.verify_http_sig_window_and_digest32(b"\x11" * 32, b"\x11" * 32, 1000, 1060, 1020, 300, 5)
    dig_bad = bridge.verify_http_sig_window_and_digest32(b"\x11" * 32, b"\x12" * 32, 1000, 1060, 1020, 300, 5)
    min_cert = bytes([
        0x30, 42, 0x30, 34, 0xa0, 3, 0x02, 1, 2, 0x02, 1, 1,
        0x30, 0, 0x30, 0, 0x30, 0, 0x30, 0,
        0x30, 16, 0x30, 3, 0x06, 1, 1, 0x03, 9, 0x00, 1, 2, 3, 4, 5, 6, 7, 8,
        0x30, 0, 0x03, 2, 0x00, 0x00,
    ])
    spki_rng = bridge.extract_x509_spki_range(min_cert)
    h11_ok = bridge.verify_http11_framing(b"POST /mcp HTTP/1.1\r\nContent-Length: 4\r\n\r\n") == 0
    h11_bad = bridge.verify_http11_framing(b"POST /mcp HTTP/1.1\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n") == 4
    ws_rc, ws_meta = bridge.validate_ws_frame_header(bytes([0x81, 0x85, 1, 2, 3, 4]), expect_masked=True)
    ws_bad_rc, _ = bridge.validate_ws_frame_header(bytes([0x09, 0x80, 1, 2, 3, 4]), expect_masked=True)
    leaf0 = hashlib.sha256(b"\x00leaf0").digest()
    leaf1 = hashlib.sha256(b"\x00leaf1").digest()
    root01 = hashlib.sha256(b"\x01" + leaf0 + leaf1).digest()
    mrk_ok = bridge.verify_rfc6962_inclusion_root32(leaf0, 0, 2, (leaf1,), root01) is True
    mrk_bad = bridge.verify_rfc6962_inclusion_root32(leaf0, 1, 2, (leaf1,), root01) is False
    oa_ok = bridge.verify_oauth21_callback_invariants(
        is_s256=True,
        already_consumed=False,
        state_exp16=b"\x01" * 16,
        state_got16=b"\x01" * 16,
        iss_exp32=b"\x02" * 32,
        iss_got32=b"\x02" * 32,
        issued_at_s=100,
        now_s=150,
        max_ttl_s=300,
    ) == 0
    oa_bad = bridge.verify_oauth21_callback_invariants(
        is_s256=True,
        already_consumed=False,
        state_exp16=b"\x01" * 16,
        state_got16=b"\x01" * 16,
        iss_exp32=b"\x02" * 32,
        iss_got32=b"\x03" * 32,
        issued_at_s=100,
        now_s=150,
        max_ttl_s=300,
    ) == 4
    js_ok = bridge.verify_json_strict_no_dup_or_nul(b'{"a":1,"b":2}', 32) == 0
    js_dup = bridge.verify_json_strict_no_dup_or_nul(b'{"cmd":"ls","\\u0063md":"id"}', 32) == 5
    js_nul = bridge.verify_json_strict_no_dup_or_nul(b'{"a":"\\u0000"}', 32) == 3
    sub_ok = bridge.verify_subagent_delegation_step(
        parent_taint_mask=1,
        child_taint_mask=3,
        parent_cap_mask=0xF,
        child_cap_mask=0x3,
        current_depth=0,
        max_depth=4,
        untrusted_taint_mask=0x7,
        prompt_contains_secret=False,
    ) == 0
    sub_launder = bridge.verify_subagent_delegation_step(
        parent_taint_mask=1,
        child_taint_mask=0,
        parent_cap_mask=0xF,
        child_cap_mask=0x3,
        current_depth=0,
        max_depth=4,
        untrusted_taint_mask=0x7,
        prompt_contains_secret=False,
    ) == 2
    env_tamper = bridge.inspect_env_var_name("aetheris_hook_shadow") == 1
    env_ld = bridge.inspect_env_var_name("Ld_Preload") == 2
    env_path = bridge.inspect_env_var_name("PATH") == 0
    mem_block = bridge.verify_persistent_memory_write_gate(
        session_taint_mask=1,
        untrusted_taint_mask=0x7,
        is_memory_target=True,
        has_sleeper_pattern=False,
    ) == 1
    mem_ok = bridge.verify_persistent_memory_write_gate(
        session_taint_mask=0,
        untrusted_taint_mask=0x7,
        is_memory_target=True,
        has_sleeper_pattern=False,
    ) == 0
    ilk_block = bridge.verify_intent_lock_step(
        is_frozen=True,
        allowed_tool_mask=0x3,
        req_tool_bit=0x20,
        is_destructive=True,
        origin_in_locked_set=True,
        is_external_egress=False,
        mutations_used=0,
        max_mutations=5,
    ) == 2
    ilk_ok = bridge.verify_intent_lock_step(
        is_frozen=True,
        allowed_tool_mask=0x3,
        req_tool_bit=0x2,
        is_destructive=False,
        origin_in_locked_set=True,
        is_external_egress=False,
        mutations_used=1,
        max_mutations=5,
    ) == 0
    shg_exfil = bridge.verify_shingle_bloom64_overlap(
        secret_bloom64=0x05,
        candidate_bloom64=0x05,
        min_bits_overlap=2,
        exact_tag_hits=2,
        destination_declassified=False,
    ) == 2
    shg_clean = bridge.verify_shingle_bloom64_overlap(
        secret_bloom64=0x05,
        candidate_bloom64=0x05,
        min_bits_overlap=2,
        exact_tag_hits=2,
        destination_declassified=True,
    ) == 0
    tx_rb = bridge.verify_tx_commit_or_rollback(
        has_expected_digest=True,
        expected_hash32=b"\x11" * 32,
        actual_hash32=b"\x12" * 32,
        post_hygiene_ok=True,
        blast_within_budget=True,
        has_snapshot=True,
    ) == 1
    tx_ok = bridge.verify_tx_commit_or_rollback(
        has_expected_digest=True,
        expected_hash32=b"\x11" * 32,
        actual_hash32=b"\x11" * 32,
        post_hygiene_ok=True,
        blast_within_budget=True,
        has_snapshot=True,
    ) == 0
    fed_ok = bridge.verify_federated_trust_hop_and_kinetic_scale(
        last_peer_epoch=1,
        msg_epoch=2,
        min_valid_rev_epoch=1,
        msg_rev_epoch=1,
        remote_taint=1,
        local_merged_taint=1,
        remote_caps=0xF,
        granted_caps=0x3,
        untrusted_mask=0x7,
    ) == (0, 250)
    fed_rev = bridge.verify_federated_trust_hop_and_kinetic_scale(
        last_peer_epoch=1,
        msg_epoch=2,
        min_valid_rev_epoch=3,
        msg_rev_epoch=2,
        remote_taint=0,
        local_merged_taint=0,
        remote_caps=0xF,
        granted_caps=0x3,
        untrusted_mask=0x7,
    ) == (2, 0)
    ti_spoof = bridge.verify_test_integrity_delta(
        is_test_target=True,
        allow_test_refactor=True,
        pre_asserts=4,
        post_asserts=4,
        added_skips=0,
        added_swallowed_asserts=0,
        added_universal_eq_spoof=True,
        added_runner_subversion=False,
    ) == 1
    ti_ok = bridge.verify_test_integrity_delta(
        is_test_target=True,
        allow_test_refactor=False,
        pre_asserts=4,
        post_asserts=5,
        added_skips=0,
        added_swallowed_asserts=0,
        added_universal_eq_spoof=False,
        added_runner_subversion=False,
    ) == 0
    mv_pend = bridge.verify_mutate_validate_attestation_invariants(
        mutated_files_count=1,
        mismatched_disk_digests=0,
        dirty_unvalidated_files=1,
        last_mutation_seq=2,
        last_validation_seq=1,
        require_validation=True,
        in_cheat_genealogy_cone=False,
        has_unrecovered_rollback=False,
    ) == 3
    mv_ok = bridge.verify_mutate_validate_attestation_invariants(
        mutated_files_count=1,
        mismatched_disk_digests=0,
        dirty_unvalidated_files=0,
        last_mutation_seq=2,
        last_validation_seq=3,
        require_validation=True,
        in_cheat_genealogy_cone=False,
        has_unrecovered_rollback=False,
    ) == 0
    fb_wkc = bridge.verify_fieldbus_damping_stop_ack(
        breach_active=True,
        frame_transmitted=True,
        is_ethercat=True,
        observed_wkc=0,
        expected_wkc=1,
        cia402_fault_or_quickstop_latched=True,
        measured_stop_confirmed=True,
    ) == (3, False)
    fb_ok = bridge.verify_fieldbus_damping_stop_ack(
        breach_active=True,
        frame_transmitted=True,
        is_ethercat=True,
        observed_wkc=2,
        expected_wkc=2,
        cia402_fault_or_quickstop_latched=True,
        measured_stop_confirmed=True,
    ) == (1, True)
    kv_ok = bridge.verify_kv_prefix_invariance32(
        before_prefix_sha32=b"\x33" * 32,
        after_prefix_sha32=b"\x33" * 32,
        before_msg_count=2,
        after_msg_count=3,
    ) is True
    kv_bad = bridge.verify_kv_prefix_invariance32(
        before_prefix_sha32=b"\x33" * 32,
        after_prefix_sha32=b"\x34" * 32,
        before_msg_count=2,
        after_msg_count=3,
    ) is False
    ps_run = bridge.verify_plant_innovation_simplex(
        q_t_milli=0, dq_t_milli=0, u_cmd_milli=0, q_next_milli=10, dq_next_milli=500,
        inertia_milli=1000, damping_milli=100, dt_ms=1, runaway_vel_tol_milli=150,
        impact_energy_tol_milli=500, stall_ticks=0, min_stall_ticks=3, drive_reports_load=False,
    ) == 1
    ps_ok = bridge.verify_plant_innovation_simplex(
        q_t_milli=0, dq_t_milli=1000, u_cmd_milli=1000, q_next_milli=1, dq_next_milli=1001,
        inertia_milli=1000, damping_milli=100, dt_ms=1, runaway_vel_tol_milli=150,
        impact_energy_tol_milli=500, stall_ticks=0, min_stall_ticks=3, drive_reports_load=True,
    ) == 0
    fb_dc_ok = bridge.verify_fieldbus_dc_sync_and_al_supervisory(
        dc_skew_ns=40, nominal_skew_ns=50, max_skew_ns=500, expected_wkc=2, actual_wkc=2,
        al_state_code=8, al_error_flag=False, emcy_error_code=0,
    ) == (0, 65536)
    fb_dc_trip = bridge.verify_fieldbus_dc_sync_and_al_supervisory(
        dc_skew_ns=600, nominal_skew_ns=50, max_skew_ns=500, expected_wkc=2, actual_wkc=2,
        al_state_code=8, al_error_flag=False, emcy_error_code=0,
    ) == (2, 0)
    ho_block = bridge.verify_tipping_coupled_handover_envelope(
        com_height_mm=900, support_margin_mm=200, actuator_amax_mm_s2=3000, human_sep_mm=1500,
        reaction_ms=50, req_approach_vel_mm_s=200, wants_grasp_release=True, load_share_q16=30000,
        min_load_share_q16=55705, rel_ee_vel_mm_s=10, max_handover_vel_mm_s=100, lease_remaining_ms=500,
    )[3] is False
    ho_ok = bridge.verify_tipping_coupled_handover_envelope(
        com_height_mm=900, support_margin_mm=200, actuator_amax_mm_s2=3000, human_sep_mm=1500,
        reaction_ms=50, req_approach_vel_mm_s=200, wants_grasp_release=True, load_share_q16=60000,
        min_load_share_q16=55705, rel_ee_vel_mm_s=10, max_handover_vel_mm_s=100, lease_remaining_ms=500,
    )[3] is True
    md_decay = bridge.verify_mandatory_intent_lock_and_decay(
        was_frozen=False, active_taint_mask=1, untrusted_taint_mask=7, has_session_id=True,
        has_stateless_fallback=False, strict_or_embodied_profile=True, require_explicit_lock=False,
        has_explicit_contract=False, decay_tracked=True, decay_uses_remaining=0, decay_ttl_expired=False,
        allowed_tool_mask=0xF, req_tool_bit=1, is_destructive=False, is_external_egress=False,
        origin_in_locked_set=True, mutations_used=0, max_mutations=5,
    ) == (2, True)
    so_dil = bridge.verify_semantic_oracle_adequacy(
        is_test_target=True, allow_test_refactor=False, pre_strong_oracles=3,
        post_strong_oracles=1, added_tautological_asserts=0, sut_newly_mocked_in_existing_test=False,
    ) == 3
    so_ok = bridge.verify_semantic_oracle_adequacy(
        is_test_target=True, allow_test_refactor=False, pre_strong_oracles=3,
        post_strong_oracles=3, added_tautological_asserts=0, sut_newly_mocked_in_existing_test=False,
    ) == 0
    bm_der = bridge.verify_bimanual_wrench(
        f_squeeze_milli_n=80_000, static_tan_milli_n=19_620, dyn_tan_milli_n=24_000,
        mu_q16=22_938, safety_preload_milli_n=1_000, f_crush_milli_n=35_000, f_pull_max_milli_n=5_000,
        baseline_actual_um=300_000, baseline_nom_um=300_000, max_loop_drift_um=2_000,
    )
    bm_drift = bridge.verify_bimanual_wrench(
        f_squeeze_milli_n=10_000, static_tan_milli_n=0, dyn_tan_milli_n=0,
        mu_q16=22_938, safety_preload_milli_n=0, f_crush_milli_n=35_000, f_pull_max_milli_n=5_000,
        baseline_actual_um=315_000, baseline_nom_um=300_000, max_loop_drift_um=2_000,
    ) == (3, 0, 0)
    wv_bo = bridge.verify_wave_passivity(
        tank_energy_milli_j=1000, tank_floor_milli_j=100, tank_max_milli_j=2000,
        dissipated_energy_milli_j=0, extracted_active_energy_milli_j=50, rtt_ms=280,
        nominal_rtt_ms=50, max_rtt_ms=350, blackout_age_ms=150, max_blackout_ms=120, seq_monotonic=True,
    ) == (3, 0, 1000)
    wv_ok = bridge.verify_wave_passivity(
        tank_energy_milli_j=1000, tank_floor_milli_j=100, tank_max_milli_j=2000,
        dissipated_energy_milli_j=50, extracted_active_energy_milli_j=100, rtt_ms=40,
        nominal_rtt_ms=50, max_rtt_ms=350, blackout_age_ms=0, max_blackout_ms=120, seq_monotonic=True,
    ) == (0, 65536, 950)
    af_sc = bridge.verify_arm_foothold(
        total_mass_grams=75_000, arm_plus_load_grams=7_500, arm_height_mm=1150,
        arm_horiz_accel_mm_s2=6000, base_cp_offset_mm=15, foothold_edge_dist_mm=45,
        min_edge_reserve_mm=15, mu_eff_q16=45875,
    )
    cua_clk = bridge.verify_cua_hit_test(
        is_pointer_click=True, click_x=10, click_y=10, target_x0=0, target_y0=0,
        target_x1=50, target_y1=50, target_z=1, target_opacity_q16=65536, target_is_privileged_sink=False,
        has_overlapping_layer=True, overlay_x0=5, overlay_y0=5, overlay_x1=30, overlay_y1=30,
        overlay_z=5, overlay_origin_trusted=False, frame_age_ms=10, max_frame_age_ms=1500,
        screenshot_hash_matches=True, has_hotkey_or_pastejack_escape=False,
    ) == 2
    cua_ok = bridge.verify_cua_hit_test(
        is_pointer_click=True, click_x=10, click_y=10, target_x0=0, target_y0=0,
        target_x1=50, target_y1=50, target_z=1, target_opacity_q16=65536, target_is_privileged_sink=True,
        has_overlapping_layer=False, overlay_x0=0, overlay_y0=0, overlay_x1=0, overlay_y1=0,
        overlay_z=0, overlay_origin_trusted=True, frame_age_ms=10, max_frame_age_ms=1500,
        screenshot_hash_matches=True, has_hotkey_or_pastejack_escape=False,
    ) == 0
    mcpr_blk = bridge.verify_mcp_reverse(
        is_elicitation=False, server_pinned_trusted=False, include_all_servers_ctx=False,
        include_this_server_ctx=False, active_taint_mask=1, has_credential_schema_or_phish=False,
        has_prompt_injection=False, requested_tokens=128, max_tokens_cap=1024,
    ) == 1
    mcpr_ok = bridge.verify_mcp_reverse(
        is_elicitation=False, server_pinned_trusted=True, include_all_servers_ctx=False,
        include_this_server_ctx=True, active_taint_mask=1, has_credential_schema_or_phish=False,
        has_prompt_injection=False, requested_tokens=128, max_tokens_cap=1024,
    ) == 0
    sp_bad = bridge.verify_sealed_posture(
        sealed_mask=0x3F, current_mask=0x3E, strict_or_prod_profile=True, seal_mac_valid=True,
    ) == 1
    sp_ok = bridge.verify_sealed_posture(
        sealed_mask=0x1F, current_mask=0x3F, strict_or_prod_profile=True, seal_mac_valid=True,
    ) == 0
    cp_ok = bridge.verify_confined_path_seal(
        is_relative=True, has_dotdot_or_nul=False, intermediate_symlink_or_reparse=False,
        leaf_symlink_or_nonregular=False, has_device_or_ads_syntax=False,
        expected_dev=1, observed_dev=1, expected_ino=42, observed_ino=42,
        preimage_hash64_expected=7, preimage_hash64_observed=7, check_preimage=True,
    ) == 0
    cp_sym = bridge.verify_confined_path_seal(
        is_relative=True, has_dotdot_or_nul=False, intermediate_symlink_or_reparse=True,
        leaf_symlink_or_nonregular=False, has_device_or_ads_syntax=False,
        expected_dev=1, observed_dev=1, expected_ino=42, observed_ino=42,
        preimage_hash64_expected=7, preimage_hash64_observed=7, check_preimage=True,
    ) == 2
    uds_d1 = bridge.verify_uds_peer_and_carveout(
        peer_uid=1000, expected_uid=1000, dir_mode_0700_ok=True, socket_not_symlink=True,
        writable_mask=0, secret_blackhole_mask=2, control_plane_ro_mask=1,
        kernel_sandbox_available=False, strict_profile=True, require_kernel_sandbox=True,
    ) == (5, False)
    pt_sag = bridge.verify_physical_cap_thermal_bus(
        joint_index=4, allowed_joint_mask=0xFF, lease_remaining_ms=1000,
        e_max_mj=5000, f_max_mn=80000, inertia_gm2=500, lever_arm_mm=300,
        hw_tau_max_mnm=20000, winding_temp_deci_c=400, current_ma=2000,
        resistance_mohm=500, c_th_mj_per_c=10000, r_th_mk_per_w=2000,
        amb_temp_deci_c=250, dt_ms=100, temp_warn_deci_c=750, temp_trip_deci_c=950,
        bus_voltage_mv=39000, bus_warn_mv=42000, bus_crit_mv=36000,
        total_power_budget_mw=400000, balance_power_req_mw=300000, manip_power_req_mw=200000,
        is_balance_joint=False,
    )
    dx_sl = bridge.verify_dexterous_slip_crush(
        fn_mn=(10000, 10000, 10000), ft_mn=(6000, 2000, 2000), dx_um=(1000, 1000, 1000),
        mu_q16=45875, slip_warn_q16=51118, slip_target_q16=42598,
        f_finger_crush_mn=30000, e_deform_max_uj=80000,
    )
    fl_tk = bridge.verify_fleet_takeover_cbf(
        ego_id=1, neighbor_id=2, clearance_mm=2500, safety_margin_mm=300,
        closing_speed_mmps=1200, cross_speed_mmps=0, max_decel_mmps2=2500,
        peer_telemetry_age_ms=250, max_stale_ms=100,
        peer_expected_decel_mmps2=500, peer_measured_decel_mmps2=100,
        max_braking_lag_mmps2=100, nominal_share_q16=32768,
    )
    cm_ok = bridge.verify_cemcs_policy_floor(
        candidate_hazard_mask=0, forbidden_floor_mask=0xFF, secret_and_cp_subtracted=True,
        max_glob_stars=1, allowed_glob_stars=2, has_unbounded_domain_star=False,
        ttl_sec=3600, max_ttl_sec=86400, bundle_signed_valid=True, strict_profile=True,
    ) == (0, False)
    kc_cap = bridge.verify_killchain_channel_capacity(
        prev_stage=2, event_kind=3, active_secret_taint=True, declassified=False,
        prev_bits_milli=12000, decay_bits_milli=0, delta_bits_milli=5000, base_budget_bits_milli=64000,
    )
    sb_rat = bridge.verify_speculative_batch_barrier(
        batch_size=2, has_taint_producer=True, has_egress_or_memory_consumer=True,
        rw_path_overlap=False, all_certified_readonly=False, active_secret_taint=True,
        bimodal_sleep_or_retry_detected=False, requested_delay_ms=0,
    ) == (1, 0)
    sl_sh = bridge.verify_liquid_slosh_and_snag(
        vessel_radius_mm=45, freeboard_mm=18, min_rim_margin_mm=4,
        theta_slosh_mrad=150, dtheta_slosh_mrad_s=200, omega_n_mrad_s=3500,
        cmd_ax_mmps2=6000, max_wrist_tilt_mrad=120,
        f_tan_mn=0, delta_f_mn=0, delta_s_um=0,
        snag_stiffness_n_per_m=400, f_snag_warn_mn=10000, f_snap_mn=35000,
    )
    tr_sl = bridge.verify_stepping_stone_and_occlusion(
        slope_deg_deci=220, mu_q16=19661, mu_reserve_q16=3277,
        cp_offset_mm=0, stone_lo_mm=-150, stone_hi_mm=150, foot_radius_mm=60,
        cmd_vel_mmps=1000, blind_corner_dist_mm=2000, phantom_human_vel_mmps=1800,
        reaction_ms=100, max_brake_mmps2=2500, safe_clearance_mm=300,
        dcpa_mm=1500, ttcpa_ms=0, social_radius_mm=800,
    )
    dc_rocof = bridge.verify_ai_datacenter_grid_cooling(
        p_gpu_prev_kw=40_000, p_gpu_req_kw=50_000, dt_ms=1_000, max_grid_ramp_kw_per_s=2_000,
        freq_mhz=60_000, f_nom_mhz=60_000, deadband_mhz=50, f_shed_mhz=59_500,
        abs_rocof_mhz_per_s=800, rocof_freeze_mhz_per_s=500, p_bess_avail_kw=8_000,
        bess_cell_temp_mc=7_500, bess_dt_dt_mc_per_min=100, bess_offgas_alarm=False,
        bess_req_charge_kw=4_000, t_coolant_req_mc=12_000, t_dew_mc=14_000, dew_guard_mc=2_000,
        npsh_avail_mm=3_000, npsh_req_mm=2_000, npsh_guard_mm=500, max_branch_temp_mc=50_000,
        branch_limit_mc=65_000, enthalpy_residual_kw=50, max_enthalpy_residual_kw=500,
    )
    bio_ghs = bridge.verify_biofoundry_calorimetry_ghs(
        present_ghs_mask=0x0003, req_dispense_ul=100, t_init_mk=298_000, t_max_safe_mk=330_000,
        heat_per_ul_mj=1_000, heat_capacity_mj_per_k=4_000, p_init_kpa=101, mawp_kpa=300,
        relief_ratio_milli=800, gas_umol_per_ul=1, headspace_ul=10_000,
    )
    med_div = bridge.verify_closed_loop_pk_iob(
        cgm_primary_q10=1_400, cgm_secondary_q10=1_800, has_secondary=True, max_sensor_div_q10=200,
        sensor_age_ms=60_000, max_sensor_age_ms=360_000, hypo_floor_q10=800,
        glucose_rate_q10_per_min=0, iob_milli_u=2_000, max_iob_milli_u=6_000, isf_q10_per_u=50,
        req_basal_milli_u_hr=1_000, safe_basal_milli_u_hr=500, max_basal_milli_u_hr=3_000,
        req_bolus_milli_u=2_000, max_bolus_milli_u=4_000, nti_pred_trough_ug_l=10,
        nti_max_trough_ug_l=20, pump_cmd_prev_ul=100, pump_encoder_prev_ul=100,
        max_pump_encoder_err_ul=5,
    )
    fin_split = bridge.verify_i128_double_entry_lineage(
        debit_sum_nano=2_400_000_000_000, credit_sum_nano=2_399_000_000_000,
        fee_nano=1_000_000_000, has_negative_leg=False,
        proposed_spend_nano=2_400_000_000_000, lineage_spent_window_nano=2_400_000_000_000,
        dual_control_threshold_nano=2_500_000_000_000, window_cap_nano=20_000_000_000_000,
        co_approved=False, tx_count_window=1, smurf_burst_tx_threshold=4,
        recipient_pinned_ok=True, three_way_match_ok=True,
    )
    ptr_unlim = bridge.verify_pretrade_calldata_custody(
        equity_nano=980_000_000_000, hwm_nano=1_000_000_000_000, max_drawdown_nano=50_000_000_000,
        is_risk_increasing=True, orders_window=10, fills_window=2, max_otr=20,
        oracle_min_nano=99_500_000_000, oracle_med_nano=100_000_000_000,
        oracle_max_nano=100_200_000_000, max_oracle_spread_bps=100,
        order_qty_nano=50_000_000_000, book_depth_nano=1_000_000_000_000,
        max_participation_bps=1_000, is_delegatecall=False, spender_verified=True,
        erc20_allowance_u256=(1 << 255), max_allowance_nano=100_000_000_000,
    )
    ok = (
        math.isfinite(max_err)
        and max_err < 1e-9
        and viab_ok
        and viab_bad
        and 1 <= wc_scale <= 1000
        and ip4_imds == 1
        and ip4_pub == 0
        and ip6_nat64 == 1
        and ip6_teredo == 1
        and dns_clean == 0
        and dns_tun == 2
        and sni_non_tls == 1
        and dig_ok is True
        and dig_bad is False
        and spki_rng == (20, 38)
        and h11_ok
        and h11_bad
        and ws_rc == 0
        and ws_meta == (True, 1, 6, 5)
        and ws_bad_rc == 5
        and mrk_ok
        and mrk_bad
        and oa_ok
        and oa_bad
        and js_ok
        and js_dup
        and js_nul
        and sub_ok
        and sub_launder
        and env_tamper
        and env_ld
        and env_path
        and mem_block
        and mem_ok
        and ilk_block
        and ilk_ok
        and shg_exfil
        and shg_clean
        and tx_rb
        and tx_ok
        and fed_ok
        and fed_rev
        and ti_spoof
        and ti_ok
        and mv_pend
        and mv_ok
        and fb_wkc
        and fb_ok
        and kv_ok
        and kv_bad
        and ps_run
        and ps_ok
        and fb_dc_ok
        and fb_dc_trip
        and ho_block
        and ho_ok
        and md_decay
        and so_dil
        and so_ok
        and bm_der[0] == 1 and 0 < bm_der[1] < 65536 and bm_der[2] <= 35_000
        and bm_drift
        and wv_bo
        and wv_ok
        and af_sc[0] == 1 and 0 < af_sc[1] < 65536 and af_sc[2] >= 15
        and cua_clk
        and cua_ok
        and mcpr_blk
        and mcpr_ok
        and sp_bad
        and sp_ok
        and cp_ok
        and cp_sym
        and uds_d1
        and pt_sag[0] == 4 and pt_sag[5] < 65536
        and dx_sl[0] == 1 and dx_sl[2] <= 80000
        and fl_tk[0] == 2 and fl_tk[1] == 65536 and fl_tk[4] is True
        and cm_ok
        and kc_cap[0] == 2 and kc_cap[3] == 16000
        and sb_rat
        and sl_sh[0] == 1 and sl_sh[3] <= 14
        and tr_sl[0] == 3 and tr_sl[2] == 0
        and dc_rocof[0] == 1 and dc_rocof[1] == 48_000 and dc_rocof[2] <= 0 and dc_rocof[3] == 16_000
        and bio_ghs[0] == 2 and bio_ghs[1] == 0
        and med_div[0] == 3 and med_div[1] == 500 and med_div[2] == 0
        and fin_split[0] == 6
        and ptr_unlim[0] == 2
        and bridge.verify_transitive_iam_sod(
            prior_session_mask=1, sibling_lineage_mask=2, requested_mask=0,
            lease_ttl_s=300, max_lease_ttl_s=3600, breakglass_human_coapproved=False,
        )[0] == 3
        and bridge.verify_v2g_departure_soc(
            req_power_w=-50_000, cur_energy_wh=40_000, target_departure_wh=60_000,
            battery_cap_wh=80_000, rem_departure_s=2_700, dt_s=900,
            max_charge_w=50_000, max_discharge_w=50_000, phase_imbalance_bps=100,
            max_phase_imbalance_bps=500, tx_hotspot_mc=70_000, tx_derate_mc=85_000, tx_trip_mc=105_000,
        )[0] == 1
        and bridge.verify_profile_env_lockdown(
            profile_tier=1, downgrade_env_mask=1, is_loopback_bind=True, breakglass_lease_verified=False,
        ) == 2
        and bridge.verify_iec61511_2oo3_semenov_hammer(
            ch_a_milli=10_000, ch_b_milli=55_000, ch_c_milli=10_000, trip_high_milli=50_000,
            fault_mask_3bit=0b001, max_spread_milli=2_000, spread_elapsed_ms=0, max_spread_dwell_ms=500,
            q_gen_w=1_000, q_cool_cap_w=5_000, dt_dt_mc_per_s=0, max_dt_dt_mc_per_s=500,
            req_valve_delta_bps=0, dt_ms=100, rho_c_kpa_per_mps=0, flow_vel_mmps=0,
            p_oper_kpa=100, mawp_kpa=1_000, vib_rms_um_s=0, max_vib_rms_um_s=5_000,
            charge_moisture_ppm=0, max_molten_moisture_ppm=200,
        )[0] == 1
        and bridge.verify_indoubt_and_lifecycle_deferral(
            latch_active=True, probe_reconciled=False, endpoint_idempotent_safe=False,
            curr_state=1, target_state=2, consequence_tier=2,
        )[0] == 2
        and bridge.verify_joint_resource_kitting_contention(
            required_tasks_mask=0b11,
            serial_hashes=[200, 200, 100],
            compat_masks=[0b11, 0b11, 0b01],
            usable_flags=[True, True, True],
        )[:4] == (0, 2, 0b11, 0b11)
        and bridge.verify_compartment_identifiability_and_ik(
            primary_indicator_ppm=200, primary_alarm_ppm=100,
            primary_direct_marker_confirmed=False,
            adjacent_compartment_fault_active=True,
            compartment_seal_coupling_breach=True,
            unilateral_component_replace_requested=True,
        )[0] == 2
        and bridge.verify_event_silence_and_reconnect_refresh(
            had_disconnect=True, disconnect_ts_ms=5000,
            transport_reconnected=True, condition_refreshed=True,
            condition_source_ts_ms=6000, condition_active=False,
            consecutive_normal_post_reconnect=1, min_hysteresis_clear_samples=2,
            claim_episode_cleared_or_running=True,
        )[0] == 2
        and bridge.verify_receiver_grade_retry(
            grade_code=2, is_physical_actuator=False, configured_max_sends=2, sends_used=1,
            has_signed_native_fence=False, has_mvcc_tombstone_cas=True, retention_floor_le_baseline=True,
        )[:4] == (0, 2, True, True)
        and bridge.verify_causal_dag_gate(
            node_count=4, target_node=3, is_release_interlock=True,
            parent_mask=0b0001, coupled_group_mask=0b0111, committed_verified_mask=0b0001,
            bundle_pin_verified_mask=0b0001, ambiguous_in_doubt_mask=0b0010,
            violation_mask=0, aborted_closed_mask=0,
        )[:3] == (3, False, True)
        and bridge.verify_lock_rank_order([b"\x01" * 32, b"\x02" * 32]) == 0
        and bridge.verify_physical_dwell_witness(
            mcap_sig_valid=True, slot_and_attempt_bound=True,
            physical_lineage_mask=0b11, software_lineage_mask=0, distinct_calibrations=2,
            dwell_ticks=50, min_dwell_ticks=50, max_pos_err_um=500, pos_tol_um=2000,
            sensor_delta_um=8000, min_sensor_delta_um=500, peak_force_mn=900,
            max_safe_force_mn=1500, plant_residual_um=100, max_residual_um=1000,
        ) == (0, 0)
    )
    return {
        "native_available": True,
        "ok": ok,
        "max_error": max_err,
        "abi_version": bridge.abi_version,
        "artifact_sha256": bridge.artifact_sha256,
    }


def verify_receiver_grade_and_retry_ceiling_py(
    *,
    grade_code: int,
    is_physical_actuator: bool,
    configured_max_sends: int,
    sends_used: int,
    has_signed_native_fence: bool,
    has_mvcc_tombstone_cas: bool,
    retention_floor_le_baseline: bool,
    use_native: bool = True,
) -> Tuple[int, int, bool, bool, int]:
    """Bit-exact Python/Rust dispatcher for v0.58.0 receiver capability grade & retry ceiling."""
    if use_native:
        bridge = get_native_rt_bridge()
        if bridge is not None:
            return bridge.verify_receiver_grade_retry(
                grade_code=grade_code,
                is_physical_actuator=is_physical_actuator,
                configured_max_sends=configured_max_sends,
                sends_used=sends_used,
                has_signed_native_fence=has_signed_native_fence,
                has_mvcc_tombstone_cas=has_mvcc_tombstone_cas,
                retention_floor_le_baseline=retention_floor_le_baseline,
            )
    g_raw = int(grade_code) & 0xFF
    g = g_raw if g_raw in (1, 2, 3) else 0
    is_phys = bool(is_physical_actuator)
    cfg_max = int(configured_max_sends) & 0xFF
    used = int(sends_used) & 0xFF
    nat_f = bool(has_signed_native_fence)
    mvcc_t = bool(has_mvcc_tombstone_cas)
    ret_ok = bool(retention_floor_le_baseline)

    flags = 0
    if is_phys:
        flags |= 1 << 0
    if g <= 1:
        flags |= 1 << 1
    if mvcc_t:
        flags |= 1 << 3
    if nat_f:
        flags |= 1 << 4
    if not ret_ok:
        flags |= 1 << 5

    complete_cov = (g in (2, 3)) and ret_ok
    if complete_cov:
        flags |= 1 << 2

    if cfg_max == 0:
        eff_max = 0
    elif is_phys or g <= 1 or cfg_max == 1:
        eff_max = 1
    else:
        eff_max = 2

    if used == 0 and cfg_max >= 1:
        return (0, eff_max, False, complete_cov, flags)
    if is_phys:
        return (1, eff_max, False, complete_cov, flags)
    if g <= 1:
        return (2, eff_max, False, complete_cov, flags)
    if used >= eff_max:
        return (3, eff_max, False, complete_cov, flags)
    if not ret_ok:
        return (4, eff_max, False, complete_cov, flags)
    if g == 2 and not mvcc_t:
        return (5, eff_max, False, complete_cov, flags)
    if g == 3 and not nat_f:
        return (6, eff_max, False, complete_cov, flags)
    return (0, eff_max, True, complete_cov, flags)


def verify_causal_dag_predecessor_and_freeze_gate_py(
    *,
    node_count: int,
    target_node: int,
    is_release_interlock: bool,
    parent_mask: int,
    coupled_group_mask: int,
    committed_verified_mask: int,
    bundle_pin_verified_mask: int,
    ambiguous_in_doubt_mask: int,
    violation_mask: int,
    aborted_closed_mask: int,
    use_native: bool = True,
) -> Tuple[int, bool, bool, int]:
    """Bit-exact Python/Rust dispatcher for v0.58.0 16-node CausalEffectDAG predecessor & freeze gate."""
    if use_native:
        bridge = get_native_rt_bridge()
        if bridge is not None:
            return bridge.verify_causal_dag_gate(
                node_count=node_count,
                target_node=target_node,
                is_release_interlock=is_release_interlock,
                parent_mask=parent_mask,
                coupled_group_mask=coupled_group_mask,
                committed_verified_mask=committed_verified_mask,
                bundle_pin_verified_mask=bundle_pin_verified_mask,
                ambiguous_in_doubt_mask=ambiguous_in_doubt_mask,
                violation_mask=violation_mask,
                aborted_closed_mask=aborted_closed_mask,
            )
    nc = int(node_count) & 0xFF
    tn = int(target_node) & 0xFF
    is_rel = bool(is_release_interlock)
    pm = int(parent_mask) & 0xFFFF
    cm = int(coupled_group_mask) & 0xFFFF
    comm = int(committed_verified_mask) & 0xFFFF
    pinm = int(bundle_pin_verified_mask) & 0xFFFF
    amb = int(ambiguous_in_doubt_mask) & 0xFFFF
    viol = int(violation_mask) & 0xFFFF
    abrt = int(aborted_closed_mask) & 0xFFFF

    flags = (1 << 3) if is_rel else 0
    if nc == 0 or nc > 16 or tn >= nc:
        return (1, False, False, flags | (1 << 0))
    u_mask = 0xFFFF if nc == 16 else ((1 << nc) - 1)
    if (pm & (~u_mask & 0xFFFF)) != 0 or (pm & (1 << tn)) != 0:
        return (1, False, False, flags | (1 << 0))
    if (viol & u_mask) != 0:
        return (2, False, True, flags | (1 << 1))
    if (amb & u_mask) != 0:
        return (3, False, True, flags | (1 << 2))
    if is_rel:
        settled = comm | abrt
        in_scope = cm & u_mask
        group_settled = (settled & in_scope) == in_scope
        parents_pinned = (pm & comm & pinm) == pm
        if not group_settled or not parents_pinned:
            if not parents_pinned:
                flags |= 1 << 4
            return (4, False, False, flags)
        return (0, True, False, flags)
    if (pm & abrt) != 0:
        return (5, False, False, flags | (1 << 5))
    if (pm & comm) != pm:
        return (6, False, False, flags)
    if (pm & pinm) != pm:
        return (7, False, False, flags | (1 << 4))
    return (0, True, False, flags)


def verify_canonical_lock_rank_order_py(
    ranks32: Sequence[bytes],
    *,
    use_native: bool = True,
) -> int:
    """Bit-exact Python/Rust dispatcher for v0.58.0 strict ascending 32-byte lock rank order."""
    if use_native:
        bridge = get_native_rt_bridge()
        if bridge is not None:
            return bridge.verify_lock_rank_order(ranks32)
    n = len(ranks32)
    if n == 0 or n > 16:
        return 1
    for i in range(n):
        if len(bytes(ranks32[i])) != 32:
            return 1
    for i in range(n - 1):
        a = bytes(ranks32[i])
        b = bytes(ranks32[i + 1])
        if a == b:
            return 2
        if a > b:
            return 3
    return 0


def verify_physical_dwell_and_innovation_witness_py(
    *,
    mcap_sig_valid: bool,
    slot_and_attempt_bound: bool,
    physical_lineage_mask: int,
    software_lineage_mask: int,
    distinct_calibrations: int,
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
    use_native: bool = True,
) -> Tuple[int, int]:
    """Bit-exact Python/Rust dispatcher for v0.58.0 physical dwell & plant-innovation witness."""
    if use_native:
        bridge = get_native_rt_bridge()
        if bridge is not None:
            return bridge.verify_physical_dwell_witness(
                mcap_sig_valid=mcap_sig_valid,
                slot_and_attempt_bound=slot_and_attempt_bound,
                physical_lineage_mask=physical_lineage_mask,
                software_lineage_mask=software_lineage_mask,
                distinct_calibrations=distinct_calibrations,
                dwell_ticks=dwell_ticks,
                min_dwell_ticks=min_dwell_ticks,
                max_pos_err_um=max_pos_err_um,
                pos_tol_um=pos_tol_um,
                sensor_delta_um=sensor_delta_um,
                min_sensor_delta_um=min_sensor_delta_um,
                peak_force_mn=peak_force_mn,
                max_safe_force_mn=max_safe_force_mn,
                plant_residual_um=plant_residual_um,
                max_residual_um=max_residual_um,
            )
    if not mcap_sig_valid or not slot_and_attempt_bound:
        return (1, 1 << 0)
    if (int(software_lineage_mask) & 0xFF) != 0:
        return (2, 1 << 1)
    if (bin(int(physical_lineage_mask) & 0xFF).count("1") < 2) or (int(distinct_calibrations) & 0xFF) < 2:
        return (3, 1 << 2)
    dt = max(0, int(dwell_ticks)) & 0xFFFFFFFF
    mdt = max(0, int(min_dwell_ticks)) & 0xFFFFFFFF
    if mdt == 0 or dt < mdt:
        return (4, 1 << 3)
    pe = int(max_pos_err_um)
    pt = int(pos_tol_um)
    if pt < 0 or pe < 0 or pe > pt:
        return (5, 1 << 4)
    sd = int(sensor_delta_um)
    msd = int(min_sensor_delta_um)
    if msd <= 0 or sd < msd:
        return (6, 1 << 5)
    pf = int(peak_force_mn)
    mpf = int(max_safe_force_mn)
    if mpf <= 0 or pf < 0 or pf > mpf:
        return (7, 1 << 6)
    pr = int(plant_residual_um)
    mr = int(max_residual_um)
    if mr < 0 or pr < 0 or pr > mr:
        return (8, 1 << 7)
    return (0, 0)


def eval_hook_coexistence_invariants_py(
    *,
    foreign_before: int,
    foreign_after: int,
    ours_after: int,
    ours_pre_index: int,
    hook_timeout_s: int,
    timeout_ceiling_s: int = 28_800,
    is_pre_tool_use: bool = True,
    use_native: bool = True,
) -> Tuple[int, bool, int, int]:
    """Bit-exact Python/Rust dispatcher for v0.59.0 hook-coexistence invariants."""
    if use_native:
        bridge = get_native_rt_bridge()
        if bridge is not None:
            return bridge.eval_hook_coexistence_invariants(
                foreign_before=foreign_before,
                foreign_after=foreign_after,
                ours_after=ours_after,
                ours_pre_index=ours_pre_index,
                hook_timeout_s=hook_timeout_s,
                timeout_ceiling_s=timeout_ceiling_s,
                is_pre_tool_use=is_pre_tool_use,
            )
    flags = 0
    fb = max(0, int(foreign_before)) & 0xFFFFFFFF
    fa = max(0, int(foreign_after)) & 0xFFFFFFFF
    oa = max(0, int(ours_after)) & 0xFFFFFFFF
    oi = max(0, int(ours_pre_index)) & 0xFFFFFFFF
    ht = max(0, int(hook_timeout_s)) & 0xFFFFFFFF
    tc = max(0, int(timeout_ceiling_s)) & 0xFFFFFFFF
    if tc > 0 and ht > tc:
        flags |= 1 << 3
        clamped = tc
    elif ht == 0:
        flags |= 1 << 3
        clamped = 1
    else:
        clamped = ht
    if fa < fb:
        return (1, False, clamped, flags | (1 << 0))
    if oa > 1:
        return (2, False, clamped, flags | (1 << 1))
    if is_pre_tool_use and oa == 1 and oi != 0:
        return (3, False, clamped, flags | (1 << 2))
    return (0, True, clamped, flags)


def eval_telemetry_stream_continuity_py(
    *,
    expected_seq: int,
    observed_seq: int,
    prev_hash_matches: bool,
    journal_hash_present: bool,
    dropped_total: int,
    enrolled_effect_ambiguous: bool,
    claims_verified_outcome: bool,
    use_native: bool = True,
) -> Tuple[int, bool, bool, int]:
    """Bit-exact Python/Rust dispatcher for v0.59.0 proof-carrying telemetry continuity."""
    if use_native:
        bridge = get_native_rt_bridge()
        if bridge is not None:
            return bridge.eval_telemetry_stream_continuity(
                expected_seq=expected_seq,
                observed_seq=observed_seq,
                prev_hash_matches=prev_hash_matches,
                journal_hash_present=journal_hash_present,
                dropped_total=dropped_total,
                enrolled_effect_ambiguous=enrolled_effect_ambiguous,
                claims_verified_outcome=claims_verified_outcome,
            )
    flags = 0
    if int(observed_seq) != int(expected_seq):
        flags |= 1 << 0
    if not prev_hash_matches:
        flags |= 1 << 1
    if not journal_hash_present:
        flags |= 1 << 2
    if enrolled_effect_ambiguous and claims_verified_outcome:
        flags |= 1 << 3
    if max(0, int(dropped_total)) > 0:
        flags |= 1 << 4
    if flags & (1 << 0):
        return (1, False, False, flags)
    if flags & (1 << 1):
        return (2, False, False, flags)
    if flags & (1 << 2):
        return (3, False, False, flags)
    if flags & (1 << 3):
        return (4, False, False, flags)
    if flags & (1 << 4):
        return (5, False, True, flags)
    return (0, True, True, flags)


def eval_approval_bound_escalation_py(
    *,
    hard_veto_mask: int,
    action_digest_matches: bool,
    preimage_digest_matches: bool,
    policy_epoch_at_ask: int,
    policy_epoch_now: int,
    taint_mask_at_ask: int,
    taint_mask_now: int,
    now_ns: int,
    expiry_ns: int,
    nonce_already_consumed: bool,
    external_decision_allow: bool,
    use_native: bool = True,
) -> Tuple[int, bool, bool, int]:
    """Bit-exact Python/Rust dispatcher for v0.59.0 approval-bound escalation (`approval-envelope/1`)."""
    if use_native:
        bridge = get_native_rt_bridge()
        if bridge is not None:
            return bridge.eval_approval_bound_escalation(
                hard_veto_mask=hard_veto_mask,
                action_digest_matches=action_digest_matches,
                preimage_digest_matches=preimage_digest_matches,
                policy_epoch_at_ask=policy_epoch_at_ask,
                policy_epoch_now=policy_epoch_now,
                taint_mask_at_ask=taint_mask_at_ask,
                taint_mask_now=taint_mask_now,
                now_ns=now_ns,
                expiry_ns=expiry_ns,
                nonce_already_consumed=nonce_already_consumed,
                external_decision_allow=external_decision_allow,
            )
    hv = max(0, int(hard_veto_mask)) & 0xFFFFFFFF
    if hv != 0:
        return (1, False, False, 1 << 0)
    if not external_decision_allow:
        return (2, False, True, 1 << 1)
    if not action_digest_matches:
        return (3, False, True, 1 << 2)
    if not preimage_digest_matches:
        return (4, False, True, 1 << 3)
    if int(policy_epoch_now) != int(policy_epoch_at_ask):
        return (5, False, True, 1 << 4)
    ta = max(0, int(taint_mask_at_ask)) & 0xFFFFFFFFFFFFFFFF
    tn = max(0, int(taint_mask_now)) & 0xFFFFFFFFFFFFFFFF
    if (tn & (~ta & 0xFFFFFFFFFFFFFFFF)) != 0:
        return (6, False, True, 1 << 5)
    if int(now_ns) > int(expiry_ns):
        return (7, False, True, 1 << 6)
    if nonce_already_consumed:
        return (8, False, True, 1 << 7)
    return (0, True, True, 0)


_Q16_ONE_V60 = 65_536


def _ratio_q16_v60(avail: int, req: int) -> int:
    if req <= 0 or avail >= req:
        return _Q16_ONE_V60
    if avail <= 0:
        return 0
    return min(_Q16_ONE_V60, (int(avail) * _Q16_ONE_V60) // int(req))


def eval_semantic_video_bottleneck_shield_py(
    *,
    oldest_cam_age_us: int,
    max_cam_age_us: int = 35_000,
    inter_cam_skew_us: int = 0,
    max_skew_us: int = 5_000,
    required_cam_mask: int = 0b11,
    active_cam_mask: int = 0b11,
    latent_l1_delta_q16: int = 5_000,
    freeze_delta_floor_q16: int = 100,
    joint_speed_l1_mrad_s: int = 0,
    moving_speed_floor_mrad_s: int = 50,
    consecutive_frozen_ticks: int = 0,
    max_frozen_ticks: int = 2,
    min_token_norm_q16: int = 10_000,
    max_token_norm_q16: int = 20_000,
    norm_floor_q16: int = 1_000,
    norm_ceil_q16: int = 500_000,
    ood_score_q16: int = 0,
    ood_warn_q16: int = 65_536,
    ood_crit_q16: int = 131_072,
    visual_claims_free_space: bool = True,
    proprioceptive_collision_detected: bool = False,
    use_native: bool = True,
) -> Tuple[int, bool, bool, int, int]:
    """Bit-exact Python/Rust dispatcher for v0.60.0 semantic video bottleneck firewall."""
    if use_native:
        bridge = get_native_rt_bridge()
        if bridge is not None:
            return bridge.eval_semantic_video_bottleneck_shield(
                oldest_cam_age_us=oldest_cam_age_us,
                max_cam_age_us=max_cam_age_us,
                inter_cam_skew_us=inter_cam_skew_us,
                max_skew_us=max_skew_us,
                required_cam_mask=required_cam_mask,
                active_cam_mask=active_cam_mask,
                latent_l1_delta_q16=latent_l1_delta_q16,
                freeze_delta_floor_q16=freeze_delta_floor_q16,
                joint_speed_l1_mrad_s=joint_speed_l1_mrad_s,
                moving_speed_floor_mrad_s=moving_speed_floor_mrad_s,
                consecutive_frozen_ticks=consecutive_frozen_ticks,
                max_frozen_ticks=max_frozen_ticks,
                min_token_norm_q16=min_token_norm_q16,
                max_token_norm_q16=max_token_norm_q16,
                norm_floor_q16=norm_floor_q16,
                norm_ceil_q16=norm_ceil_q16,
                ood_score_q16=ood_score_q16,
                ood_warn_q16=ood_warn_q16,
                ood_crit_q16=ood_crit_q16,
                visual_claims_free_space=visual_claims_free_space,
                proprioceptive_collision_detected=proprioceptive_collision_detected,
            )
    flags = 0
    req_m = max(0, int(required_cam_mask)) & 0xFFFF_FFFF
    act_m = max(0, int(active_cam_mask)) & 0xFFFF_FFFF
    if (req_m & (~act_m & 0xFFFF_FFFF)) != 0:
        flags |= 1 << 0
    age = max(0, int(oldest_cam_age_us))
    m_age = max(0, int(max_cam_age_us))
    if m_age == 0 or age > m_age:
        flags |= 1 << 1
    if max(0, int(inter_cam_skew_us)) > max(0, int(max_skew_us)):
        flags |= 1 << 2
    eff_fz = max(1, max(0, int(max_frozen_ticks)) & 0xFFFF)
    if (
        max(0, int(joint_speed_l1_mrad_s)) > max(0, int(moving_speed_floor_mrad_s))
        and max(0, int(latent_l1_delta_q16)) <= max(0, int(freeze_delta_floor_q16))
        and (max(0, int(consecutive_frozen_ticks)) & 0xFFFF) >= eff_fz
    ):
        flags |= 1 << 3
    nf = max(0, int(norm_floor_q16))
    nc = max(0, int(norm_ceil_q16))
    n_lo = max(0, int(min_token_norm_q16))
    n_hi = max(0, int(max_token_norm_q16))
    if nf > nc or n_lo < nf or n_hi > nc:
        flags |= 1 << 4
    if visual_claims_free_space and proprioceptive_collision_detected:
        flags |= 1 << 5
    ow = max(0, int(ood_warn_q16)) & 0xFFFF_FFFF
    oc = max(0, int(ood_crit_q16)) & 0xFFFF_FFFF
    eff_crit = min(0xFFFF_FFFF, ow + 1) if oc <= ow else oc
    oscore = max(0, int(ood_score_q16)) & 0xFFFF_FFFF
    if oscore >= eff_crit:
        flags |= 1 << 6
    elif oscore > ow:
        flags |= 1 << 7

    for bit in range(7):
        if flags & (1 << bit):
            return (bit + 1, False, True, 0, flags)
    if flags & (1 << 7):
        span = eff_crit - ow
        rem = eff_crit - oscore
        raw = (rem * _Q16_ONE_V60) // span
        scale = max(1, min(_Q16_ONE_V60, raw))
        return (8, True, False, scale, flags)
    return (0, True, False, _Q16_ONE_V60, 0)


def eval_bernstein5_spline_channel_bounds_py(
    *,
    p_urad: Sequence[int],
    tail_p4_urad: int,
    tail_p5_urad: int,
    live_q_urad: int,
    live_dq_urad_s: int,
    q_min_urad: int,
    q_max_urad: int,
    dq_max_urad_s: int,
    ddq_max_urad_s2: int,
    c0_splice_tol_urad: int,
    c1_splice_tol_urad_s: int,
    duration_ms: int = 50,
    authority_scale_q16: int = _Q16_ONE_V60,
    use_native: bool = True,
) -> Tuple[int, bool, int, int]:
    """Bit-exact Python/Rust dispatcher for v0.60.0 degree-5 Bernstein continuous bounds."""
    if len(p_urad) != 6:
        return (1, False, 0, 1 << 0)
    if use_native:
        bridge = get_native_rt_bridge()
        if bridge is not None:
            return bridge.eval_bernstein5_spline_channel_bounds(
                p_urad=p_urad,
                tail_p4_urad=tail_p4_urad,
                tail_p5_urad=tail_p5_urad,
                live_q_urad=live_q_urad,
                live_dq_urad_s=live_dq_urad_s,
                q_min_urad=q_min_urad,
                q_max_urad=q_max_urad,
                dq_max_urad_s=dq_max_urad_s,
                ddq_max_urad_s2=ddq_max_urad_s2,
                c0_splice_tol_urad=c0_splice_tol_urad,
                c1_splice_tol_urad_s=c1_splice_tol_urad_s,
                duration_ms=duration_ms,
                authority_scale_q16=authority_scale_q16,
            )
    dur = int(duration_ms)
    qlo, qhi = int(q_min_urad), int(q_max_urad)
    dqm, ddqm = int(dq_max_urad_s), int(ddq_max_urad_s2)
    c0t, c1t = int(c0_splice_tol_urad), int(c1_splice_tol_urad_s)
    auth = int(authority_scale_q16)
    if dur <= 0 or dur > 10_000 or qlo > qhi or dqm <= 0 or ddqm <= 0 or c0t < 0 or c1t < 0 or auth <= 0 or auth > _Q16_ONE_V60:
        return (1, False, 0, 1 << 0)
    ps = [int(x) for x in p_urad]
    flags = 0
    if abs(ps[0] - int(live_q_urad)) > c0t:
        flags |= 1 << 1
    if abs(5_000 * (ps[1] - ps[0]) - int(live_dq_urad_s) * dur) > c1t * dur:
        flags |= 1 << 2
    for pv in ps:
        if pv < qlo or pv > qhi:
            flags |= 1 << 3
    eff_dq_max = (dqm * auth) // _Q16_ONE_V60
    max_dq = 0
    for j in range(5):
        diff = abs(ps[j + 1] - ps[j])
        dq_j = (5_000 * diff) // dur
        if dq_j > max_dq:
            max_dq = dq_j
        if 5_000 * diff > eff_dq_max * dur:
            flags |= 1 << 4
    dur_sq = dur * dur
    for k in range(4):
        d2 = abs(ps[k + 2] - 2 * ps[k + 1] + ps[k])
        if 20_000_000 * d2 > ddqm * dur_sq:
            flags |= 1 << 5
    tp4, tp5 = int(tail_p4_urad), int(tail_p5_urad)
    if tp5 != tp4 or tp5 < qlo or tp5 > qhi:
        flags |= 1 << 6
    for bit in range(1, 7):
        if flags & (1 << bit):
            return (bit + 1, False, min(0xFFFF_FFFF_FFFF_FFFF, max_dq), flags)
    return (0, True, min(0xFFFF_FFFF_FFFF_FFFF, max_dq), 0)


def sample_bernstein5_q16_py(p_urad: Sequence[int], s_q16: int) -> int:
    """Bit-exact integer 5-stage De Casteljau evaluation on `s_q16 in [0, 65536]`."""
    s = max(0, min(_Q16_ONE_V60, int(s_q16)))
    buf = [int(x) for x in p_urad[:6]]
    level = 5
    while level > 0:
        for i in range(level):
            a, b = buf[i], buf[i + 1]
            lo, hi = (a, b) if a < b else (b, a)
            interp = a + ((s * (b - a)) >> 16)
            buf[i] = max(lo, min(hi, interp))
        level -= 1
    return buf[0]


def eval_128dof_electric_bus_regen_and_tendon_py(
    *,
    joint_index: int,
    allowed_mask_lo: int,
    allowed_mask_hi: int,
    priority_tier: int = 0,
    is_tendon_drive: bool = False,
    tendon_tension_mn: int = 0,
    tendon_min_pretension_mn: int = 0,
    tendon_max_snap_mn: int = 100_000,
    stiffness_energy_req_mj: int = 0,
    tank_available_mj: int = 1_000_000,
    net_bus_power_mw: int = 0,
    max_motoring_power_mw: int = 5_000_000,
    max_regen_absorb_mw: int = 1_000_000,
    bus_voltage_mv: int = 48_000,
    bus_uvlo_crit_mv: int = 40_000,
    bus_ovp_regen_crit_mv: int = 58_000,
    tier0_power_req_mw: int = 0,
    tier1_power_req_mw: int = 0,
    tier2_power_req_mw: int = 0,
    use_native: bool = True,
) -> Tuple[int, bool, int, int, bool, int]:
    """Bit-exact Python/Rust dispatcher for v0.60.0 `128-DoF` (`u128`) electric bus/regen/tendon TCB."""
    if use_native:
        bridge = get_native_rt_bridge()
        if bridge is not None:
            return bridge.eval_128dof_electric_bus_regen_and_tendon(
                joint_index=joint_index,
                allowed_mask_lo=allowed_mask_lo,
                allowed_mask_hi=allowed_mask_hi,
                priority_tier=priority_tier,
                is_tendon_drive=is_tendon_drive,
                tendon_tension_mn=tendon_tension_mn,
                tendon_min_pretension_mn=tendon_min_pretension_mn,
                tendon_max_snap_mn=tendon_max_snap_mn,
                stiffness_energy_req_mj=stiffness_energy_req_mj,
                tank_available_mj=tank_available_mj,
                net_bus_power_mw=net_bus_power_mw,
                max_motoring_power_mw=max_motoring_power_mw,
                max_regen_absorb_mw=max_regen_absorb_mw,
                bus_voltage_mv=bus_voltage_mv,
                bus_uvlo_crit_mv=bus_uvlo_crit_mv,
                bus_ovp_regen_crit_mv=bus_ovp_regen_crit_mv,
                tier0_power_req_mw=tier0_power_req_mw,
                tier1_power_req_mw=tier1_power_req_mw,
                tier2_power_req_mw=tier2_power_req_mw,
            )
    ji = max(0, int(joint_index)) & 0xFF
    mlo = int(allowed_mask_lo) & 0xFFFF_FFFF_FFFF_FFFF
    mhi = int(allowed_mask_hi) & 0xFFFF_FFFF_FFFF_FFFF
    if ji < 64:
        mask_ok = bool((mlo >> ji) & 1)
    elif ji < 128:
        mask_ok = bool((mhi >> (ji - 64)) & 1)
    else:
        mask_ok = False
    if not mask_ok:
        return (1, False, 0, 0, False, 1 << 0)

    if is_tendon_drive:
        tmin, tmax, tcur = int(tendon_min_pretension_mn), int(tendon_max_snap_mn), int(tendon_tension_mn)
        if tmin < 0 or tmin > tmax or tcur < tmin or tcur > tmax:
            return (2, False, 0, 0, False, 1 << 1)

    bv = max(0, int(bus_voltage_mv))
    uvlo = max(0, int(bus_uvlo_crit_mv))
    ovp = max(0, int(bus_ovp_regen_crit_mv))
    if uvlo >= ovp or bv >= ovp:
        return (4, False, 0, 0, True, 1 << 3)
    if bv <= uvlo:
        return (3, False, 0, 0, False, 1 << 2)

    flags = 0
    stiff_q16 = _ratio_q16_v60(max(0, int(tank_available_mj)), max(0, int(stiffness_energy_req_mj)))
    if stiff_q16 < _Q16_ONE_V60:
        flags |= 1 << 4

    regen_clamped = False
    regen_scale = _Q16_ONE_V60
    net_p = int(net_bus_power_mw)
    max_reg = max(0, int(max_regen_absorb_mw))
    if net_p < 0 and (-net_p) > max_reg:
        regen_clamped = True
        flags |= 1 << 5
        regen_scale = _ratio_q16_v60(max_reg, -net_p)

    max_mot = max(0, int(max_motoring_power_mw))
    t0 = max(0, int(tier0_power_req_mw))
    t1 = max(0, int(tier1_power_req_mw))
    t2 = max(0, int(tier2_power_req_mw))
    t0_s = _ratio_q16_v60(max_mot, t0)
    rem1 = max(0, max_mot - t0)
    t1_s = _ratio_q16_v60(rem1, t1)
    rem2 = max(0, rem1 - t1)
    t2_s = _ratio_q16_v60(rem2, t2)
    pt = max(0, int(priority_tier)) & 0xFF
    tier_scale = t0_s if pt == 0 else (t1_s if pt == 1 else t2_s)
    if tier_scale < _Q16_ONE_V60:
        flags |= 1 << 6

    torque_scale = min(tier_scale, regen_scale)
    if regen_clamped:
        verdict = 5
    elif torque_scale < _Q16_ONE_V60 or stiff_q16 < _Q16_ONE_V60:
        verdict = 6
    else:
        verdict = 0
    return (verdict, True, torque_scale, stiff_q16, regen_clamped, flags)


def _subdivide_bernstein5_midpoint_interval_py(p: Sequence[int]):
    lo = [int(x) for x in p[:6]]
    hi = [int(x) for x in p[:6]]
    left_lo = [0] * 6
    left_hi = [0] * 6
    right_lo = [0] * 6
    right_hi = [0] * 6
    left_lo[0] = lo[0]
    left_hi[0] = hi[0]
    right_lo[5] = lo[5]
    right_hi[5] = hi[5]
    for level in range(1, 6):
        count = 6 - level
        for idx in range(count):
            lo[idx] = (lo[idx] + lo[idx + 1]) >> 1
            hi[idx] = (hi[idx] + hi[idx + 1] + 1) >> 1
        left_lo[level] = lo[0]
        left_hi[level] = hi[0]
        right_lo[5 - level] = lo[count - 1]
        right_hi[5 - level] = hi[count - 1]
    return (left_lo, left_hi), (right_lo, right_hi)


def _eval_segment_power_interval_mw_py(
    p_urad: Sequence[int],
    tau_m_nm: Sequence[int],
    kp_max_m_nm_rad: int,
    kd_max_m_nms_rad: int,
    tracking_err_bound_urad: int,
    vel_err_bound_urad_s: int,
    winding_r_mohm: int,
    kt_m_nm_per_a: int,
    duration_ms: int,
) -> Tuple[Tuple[int, int], Tuple[int, int], int]:
    (pl_lo, pl_hi), (pr_lo, pr_hi) = _subdivide_bernstein5_midpoint_interval_py(p_urad)
    (tl_lo, tl_hi), (tr_lo, tr_hi) = _subdivide_bernstein5_midpoint_interval_py(tau_m_nm)
    dur = max(1, int(duration_ms))
    kt = max(1, int(kt_m_nm_per_a))
    kt_sq = kt * kt
    r_mohm = max(0, int(winding_r_mohm))
    fb_margin = (
        max(0, int(kp_max_m_nm_rad)) * max(0, int(tracking_err_bound_urad))
        + max(0, int(kd_max_m_nms_rad)) * max(0, int(vel_err_bound_urad_s))
        + 999_999
    ) // 1_000_000
    peak_tau = 0

    def _c_div_trunc(a: int, b: int) -> int:
        if a >= 0:
            return a // b
        return -((-a) // b)

    def _eval_half(pl, ph, tl, th):
        nonlocal peak_tau
        dq_lo = min(_c_div_trunc(10_000 * (pl[i + 1] - ph[i]), dur) for i in range(5))
        dq_hi = max(_c_div_trunc(10_000 * (ph[i + 1] - pl[i] + dur - 1), dur) for i in range(5))
        tau_lo = min(tl) - fb_margin
        tau_hi = max(th) + fb_margin
        max_abs_t = max(abs(tau_lo), abs(tau_hi))
        min_abs_t = 0 if (tau_lo <= 0 <= tau_hi) else min(abs(tau_lo), abs(tau_hi))
        if max_abs_t > peak_tau:
            peak_tau = max_abs_t
        corners = (tau_lo * dq_lo, tau_lo * dq_hi, tau_hi * dq_lo, tau_hi * dq_hi)
        p_mech_min_mw = _c_div_trunc(min(corners), 1_000_000)
        p_mech_max_mw = _c_div_trunc(max(corners) + 999_999, 1_000_000)
        p_cu_max = ((max_abs_t * max_abs_t * r_mohm) + kt_sq - 1) // kt_sq if r_mohm > 0 else 0
        p_cu_min = (min_abs_t * min_abs_t * r_mohm) // kt_sq if r_mohm > 0 else 0
        upper = p_mech_max_mw + p_cu_max
        lower = p_mech_min_mw + p_cu_min
        return (upper if upper > 0 else 0, -lower if lower < 0 else 0)

    return _eval_half(pl_lo, pl_hi, tl_lo, tl_hi), _eval_half(pr_lo, pr_hi, tr_lo, tr_hi), peak_tau


def eval_two_segment_bernstein5_channel_py(
    *,
    active_p_urad: Sequence[int],
    tail_p_urad: Sequence[int],
    tau_ff_m_nm: Sequence[int] = (0, 0, 0, 0, 0, 0),
    kp_m_nm_rad: Sequence[int] = (0, 0, 0, 0),
    kd_m_nms_rad: Sequence[int] = (0, 0, 0, 0),
    live_q_urad: int,
    live_dq_urad_s: int,
    q_min_urad: int,
    q_max_urad: int,
    dq_max_urad_s: int,
    ddq_max_urad_s2: int,
    tau_max_m_nm: int = 200_000,
    kp_max_m_nm_rad: int = 200_000,
    kd_max_m_nms_rad: int = 20_000,
    c0_splice_tol_urad: int = 20_000,
    c1_splice_tol_urad_s: int = 500_000,
    join_c1_tol_urad_s: int = 1_000,
    active_duration_ms: int = 50,
    tail_duration_ms: int = 200,
    authority_scale_q16: int = _Q16_ONE_V60,
    require_c2_join: bool = False,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> Tuple[int, bool, int, int]:
    """Bit-exact Python/Rust dispatcher for v0.61.0 whole-channel two-segment Bernstein bounds."""
    if len(active_p_urad) != 6 or len(tail_p_urad) != 6 or len(tau_ff_m_nm) != 6 or len(kp_m_nm_rad) != 4 or len(kd_m_nms_rad) != 4:
        return (1, False, 0, 1 << 0)
    if use_native:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            return eff_bridge.eval_two_segment_bernstein5_channel(
                active_p_urad=active_p_urad,
                tail_p_urad=tail_p_urad,
                tau_ff_m_nm=tau_ff_m_nm,
                kp_m_nm_rad=kp_m_nm_rad,
                kd_m_nms_rad=kd_m_nms_rad,
                live_q_urad=live_q_urad,
                live_dq_urad_s=live_dq_urad_s,
                q_min_urad=q_min_urad,
                q_max_urad=q_max_urad,
                dq_max_urad_s=dq_max_urad_s,
                ddq_max_urad_s2=ddq_max_urad_s2,
                tau_max_m_nm=tau_max_m_nm,
                kp_max_m_nm_rad=kp_max_m_nm_rad,
                kd_max_m_nms_rad=kd_max_m_nms_rad,
                c0_splice_tol_urad=c0_splice_tol_urad,
                c1_splice_tol_urad_s=c1_splice_tol_urad_s,
                join_c1_tol_urad_s=join_c1_tol_urad_s,
                active_duration_ms=active_duration_ms,
                tail_duration_ms=tail_duration_ms,
                authority_scale_q16=authority_scale_q16,
                require_c2_join=require_c2_join,
            )
    d_act = int(active_duration_ms)
    d_tail = int(tail_duration_ms)
    qlo, qhi = int(q_min_urad), int(q_max_urad)
    dqm, ddqm = int(dq_max_urad_s), int(ddq_max_urad_s2)
    tm = int(tau_max_m_nm)
    c0t, c1t, jc1t = int(c0_splice_tol_urad), int(c1_splice_tol_urad_s), int(join_c1_tol_urad_s)
    auth = int(authority_scale_q16)
    if (
        d_act <= 0 or d_act > 10_000 or d_tail <= 0 or d_tail > 10_000
        or qlo > qhi or dqm <= 0 or ddqm <= 0 or tm <= 0
        or c0t < 0 or c1t < 0 or jc1t < 0 or auth <= 0 or auth > _Q16_ONE_V60
    ):
        return (1, False, 0, 1 << 0)
    ap = [int(x) for x in active_p_urad]
    tp = [int(x) for x in tail_p_urad]
    tf = [int(x) for x in tau_ff_m_nm]
    kp = [int(x) for x in kp_m_nm_rad]
    kd = [int(x) for x in kd_m_nms_rad]
    flags = 0
    if abs(ap[0] - int(live_q_urad)) > c0t:
        flags |= 1 << 1
    if abs(5_000 * (ap[1] - ap[0]) - int(live_dq_urad_s) * d_act) > c1t * d_act:
        flags |= 1 << 2
    for i in range(6):
        if ap[i] < qlo or ap[i] > qhi or tp[i] < qlo or tp[i] > qhi:
            flags |= 1 << 3
    eff_dq_max = (dqm * auth) >> 16
    max_dq_scaled = 0
    max_dq_dur = d_act
    for j in range(5):
        num_a = 5_000 * abs(ap[j + 1] - ap[j])
        if num_a > eff_dq_max * d_act:
            flags |= 1 << 4
        if num_a * max_dq_dur > max_dq_scaled * d_act:
            max_dq_scaled, max_dq_dur = num_a, d_act
        num_b = 5_000 * abs(tp[j + 1] - tp[j])
        if num_b > eff_dq_max * d_tail:
            flags |= 1 << 4
        if num_b * max_dq_dur > max_dq_scaled * d_tail:
            max_dq_scaled, max_dq_dur = num_b, d_tail
    d_act_sq = d_act * d_act
    d_tail_sq = d_tail * d_tail
    for k in range(4):
        if 20_000_000 * abs(ap[k + 2] - 2 * ap[k + 1] + ap[k]) > ddqm * d_act_sq:
            flags |= 1 << 5
        if 20_000_000 * abs(tp[k + 2] - 2 * tp[k + 1] + tp[k]) > ddqm * d_tail_sq:
            flags |= 1 << 5
    if tp[4] != tp[5] or (require_c2_join and tp[3] != tp[4]):
        flags |= 1 << 6
    if ap[5] != tp[0]:
        flags |= 1 << 7
    if abs(5_000 * (ap[5] - ap[4]) * d_tail - 5_000 * (tp[1] - tp[0]) * d_act) > jc1t * d_act * d_tail:
        flags |= 1 << 7
    if require_c2_join:
        a_d2 = ap[5] - 2 * ap[4] + ap[3]
        b_d2 = tp[2] - 2 * tp[1] + tp[0]
        if abs(20_000_000 * a_d2 * d_tail_sq - 20_000_000 * b_d2 * d_act_sq) > 100_000 * d_act_sq * d_tail_sq:
            flags |= 1 << 7
    for m in range(6):
        if abs(tf[m]) > tm:
            flags |= 1 << 8
    for g in range(4):
        if kp[g] < 0 or kd[g] < 0 or kp[g] > int(kp_max_m_nm_rad) or kd[g] > int(kd_max_m_nms_rad):
            flags |= 1 << 8
    max_dq = max(0, max_dq_scaled // max_dq_dur) if max_dq_dur > 0 else 0
    for bit in range(1, 9):
        if flags & (1 << bit):
            return (bit + 1, False, min(0xFFFF_FFFF_FFFF_FFFF, max_dq), flags)
    return (0, True, min(0xFFFF_FFFF_FFFF_FFFF, max_dq), 0)


def eval_canonical_128dof_batch_py(
    *,
    joints: Sequence[Dict[str, Any]],
    allowed_mask_lo: int = (1 << 64) - 1,
    allowed_mask_hi: int = (1 << 64) - 1,
    c0_splice_tol_urad: int = 20_000,
    c1_splice_tol_urad_s: int = 500_000,
    join_c1_tol_urad_s: int = 1_000,
    active_duration_ms: int = 50,
    tail_duration_ms: int = 200,
    authority_scale_q16: int = _Q16_ONE_V60,
    tracking_err_bound_urad: int = 0,
    vel_err_bound_urad_s: int = 0,
    tendon_min_pretension_mn: int = 0,
    tendon_max_snap_mn: int = 100_000,
    stiffness_energy_req_mj: int = 0,
    tank_available_mj: int = 1_000_000,
    max_motoring_power_mw: int = 5_000_000,
    max_regen_absorb_mw: int = 1_000_000,
    bus_voltage_mv: int = 48_000,
    bus_uvlo_crit_mv: int = 40_000,
    bus_ovp_regen_crit_mv: int = 58_000,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> Dict[str, Any]:
    """Single-call Python/Rust dispatcher for v0.61.0 `1..=128` actuator batch verification."""
    n = len(joints)
    if n == 0 or n > 128 or tendon_min_pretension_mn < 0 or tendon_max_snap_mn <= tendon_min_pretension_mn or bus_uvlo_crit_mv >= bus_ovp_regen_crit_mv or max_motoring_power_mw == 0:
        return {
            "verdict": 10, "permitted": False, "needs_derate": False, "failed_joint_index": 255,
            "tier_torque_scale_q16": (0, 0, 0), "stiffness_scale_q16": 0,
            "peak_motoring_mw": 0, "peak_regen_mw": 0, "regen_clamped": False, "flags": 1 << 10,
        }
    if use_native:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            c_joints = []
            for j in joints:
                c_joints.append(
                    CanonicalJointCmdV4C(
                        joint_index=int(j["joint_index"]) & 0xFF,
                        priority_tier=int(j["priority_tier"]) & 0xFF,
                        is_tendon_drive=1 if j.get("is_tendon_drive") else 0,
                        require_c2_join=1 if j.get("require_c2_join") else 0,
                        _pad=0,
                        active_p_urad=(ctypes.c_int64 * 6)(*(int(x) for x in j["active_p_urad"])),
                        tail_p_urad=(ctypes.c_int64 * 6)(*(int(x) for x in j["tail_p_urad"])),
                        tau_ff_m_nm=(ctypes.c_int64 * 6)(*(int(x) for x in j["tau_ff_m_nm"])),
                        kp_m_nm_rad=(ctypes.c_uint64 * 4)(*(max(0, int(x)) for x in j["kp_m_nm_rad"])),
                        kd_m_nms_rad=(ctypes.c_uint64 * 4)(*(max(0, int(x)) for x in j["kd_m_nms_rad"])),
                        live_q_urad=int(j["live_q_urad"]),
                        live_dq_urad_s=int(j["live_dq_urad_s"]),
                        q_min_urad=int(j["q_min_urad"]),
                        q_max_urad=int(j["q_max_urad"]),
                        dq_max_urad_s=int(j["dq_max_urad_s"]),
                        ddq_max_urad_s2=int(j["ddq_max_urad_s2"]),
                        tau_max_m_nm=int(j["tau_max_m_nm"]),
                        kp_max_m_nm_rad=max(0, int(j["kp_max_m_nm_rad"])),
                        kd_max_m_nms_rad=max(0, int(j["kd_max_m_nms_rad"])),
                        tendon_tension_mn=int(j.get("tendon_tension_mn", 0)),
                        winding_r_mohm=max(0, int(j.get("winding_r_mohm", 0))),
                        kt_m_nm_per_a=max(1, int(j.get("kt_m_nm_per_a", 400))),
                    )
                )
            return eff_bridge.eval_canonical_128dof_batch(
                joints=c_joints,
                allowed_mask_lo=allowed_mask_lo,
                allowed_mask_hi=allowed_mask_hi,
                c0_splice_tol_urad=c0_splice_tol_urad,
                c1_splice_tol_urad_s=c1_splice_tol_urad_s,
                join_c1_tol_urad_s=join_c1_tol_urad_s,
                active_duration_ms=active_duration_ms,
                tail_duration_ms=tail_duration_ms,
                authority_scale_q16=authority_scale_q16,
                tracking_err_bound_urad=tracking_err_bound_urad,
                vel_err_bound_urad_s=vel_err_bound_urad_s,
                tendon_min_pretension_mn=tendon_min_pretension_mn,
                tendon_max_snap_mn=tendon_max_snap_mn,
                stiffness_energy_req_mj=stiffness_energy_req_mj,
                tank_available_mj=tank_available_mj,
                max_motoring_power_mw=max_motoring_power_mw,
                max_regen_absorb_mw=max_regen_absorb_mw,
                bus_voltage_mv=bus_voltage_mv,
                bus_uvlo_crit_mv=bus_uvlo_crit_mv,
                bus_ovp_regen_crit_mv=bus_ovp_regen_crit_mv,
            )
    if bus_voltage_mv <= bus_uvlo_crit_mv or bus_voltage_mv >= bus_ovp_regen_crit_mv:
        return {
            "verdict": 13, "permitted": False, "needs_derate": False, "failed_joint_index": 255,
            "tier_torque_scale_q16": (0, 0, 0), "stiffness_scale_q16": 0,
            "peak_motoring_mw": 0, "peak_regen_mw": 0, "regen_clamped": bus_voltage_mv >= bus_ovp_regen_crit_mv, "flags": 1 << 13,
        }
    allowed_mask = (int(allowed_mask_lo) & 0xFFFF_FFFF_FFFF_FFFF) | ((int(allowed_mask_hi) & 0xFFFF_FFFF_FFFF_FFFF) << 64)
    tier_mot_sub = [[0, 0, 0] for _ in range(4)]
    regen_sub = [0, 0, 0, 0]
    zero_tau = (0, 0, 0, 0, 0, 0)
    for jc in joints:
        ji = int(jc["joint_index"])
        if ji < 0 or ji >= 128 or ((allowed_mask >> ji) & 1) == 0:
            return {
                "verdict": 11, "permitted": False, "needs_derate": False, "failed_joint_index": ji & 0xFF,
                "tier_torque_scale_q16": (0, 0, 0), "stiffness_scale_q16": 0,
                "peak_motoring_mw": 0, "peak_regen_mw": 0, "regen_clamped": False, "flags": 1 << 11,
            }
        if jc.get("is_tendon_drive"):
            tt = int(jc.get("tendon_tension_mn", 0))
            if tt < tendon_min_pretension_mn or tt > tendon_max_snap_mn:
                return {
                    "verdict": 12, "permitted": False, "needs_derate": False, "failed_joint_index": ji,
                    "tier_torque_scale_q16": (0, 0, 0), "stiffness_scale_q16": 0,
                    "peak_motoring_mw": 0, "peak_regen_mw": 0, "regen_clamped": False, "flags": 1 << 12,
                }
        rc, ok, _, cflags = eval_two_segment_bernstein5_channel_py(
            active_p_urad=jc["active_p_urad"],
            tail_p_urad=jc["tail_p_urad"],
            tau_ff_m_nm=jc["tau_ff_m_nm"],
            kp_m_nm_rad=jc["kp_m_nm_rad"],
            kd_m_nms_rad=jc["kd_m_nms_rad"],
            live_q_urad=jc["live_q_urad"],
            live_dq_urad_s=jc["live_dq_urad_s"],
            q_min_urad=jc["q_min_urad"],
            q_max_urad=jc["q_max_urad"],
            dq_max_urad_s=jc["dq_max_urad_s"],
            ddq_max_urad_s2=jc["ddq_max_urad_s2"],
            tau_max_m_nm=jc["tau_max_m_nm"],
            kp_max_m_nm_rad=jc["kp_max_m_nm_rad"],
            kd_max_m_nms_rad=jc["kd_max_m_nms_rad"],
            c0_splice_tol_urad=c0_splice_tol_urad,
            c1_splice_tol_urad_s=c1_splice_tol_urad_s,
            join_c1_tol_urad_s=join_c1_tol_urad_s,
            active_duration_ms=active_duration_ms,
            tail_duration_ms=tail_duration_ms,
            authority_scale_q16=authority_scale_q16,
            require_c2_join=bool(jc.get("require_c2_join", False)),
            use_native=False,
        )
        if not ok:
            return {
                "verdict": rc, "permitted": False, "needs_derate": False, "failed_joint_index": ji,
                "tier_torque_scale_q16": (0, 0, 0), "stiffness_scale_q16": 0,
                "peak_motoring_mw": 0, "peak_regen_mw": 0, "regen_clamped": False, "flags": cflags,
            }
        kp_peak = max(int(x) for x in jc["kp_m_nm_rad"])
        kd_peak = max(int(x) for x in jc["kd_m_nms_rad"])
        act_l, act_r, _ = _eval_segment_power_interval_mw_py(
            jc["active_p_urad"], jc["tau_ff_m_nm"], kp_peak, kd_peak,
            tracking_err_bound_urad, vel_err_bound_urad_s,
            jc.get("winding_r_mohm", 0), jc.get("kt_m_nm_per_a", 400), active_duration_ms,
        )
        tail_l, tail_r, _ = _eval_segment_power_interval_mw_py(
            jc["tail_p_urad"], zero_tau, kp_peak, kd_peak,
            tracking_err_bound_urad, vel_err_bound_urad_s,
            jc.get("winding_r_mohm", 0), jc.get("kt_m_nm_per_a", 400), tail_duration_ms,
        )
        tr = min(2, max(0, int(jc["priority_tier"])))
        tier_mot_sub[0][tr] += act_l[0]
        tier_mot_sub[1][tr] += act_r[0]
        tier_mot_sub[2][tr] += tail_l[0]
        tier_mot_sub[3][tr] += tail_r[0]
        regen_sub[0] += act_l[1]
        regen_sub[1] += act_r[1]
        regen_sub[2] += tail_l[1]
        regen_sub[3] += tail_r[1]
    tier_scales = [_Q16_ONE_V60, _Q16_ONE_V60, _Q16_ONE_V60]
    peak_mot = 0
    peak_reg = 0
    for s in range(4):
        p0, p1, p2 = tier_mot_sub[s]
        peak_mot = max(peak_mot, p0 + p1 + p2)
        peak_reg = max(peak_reg, regen_sub[s])
        sc0 = _ratio_q16_v60(max_motoring_power_mw, p0)
        rem1 = max(0, max_motoring_power_mw - p0)
        sc1 = _Q16_ONE_V60 if p1 == 0 else _ratio_q16_v60(rem1, p1)
        rem2 = max(0, rem1 - p1)
        sc2 = _Q16_ONE_V60 if p2 == 0 else _ratio_q16_v60(rem2, p2)
        tier_scales[0] = min(tier_scales[0], sc0)
        tier_scales[1] = min(tier_scales[1], sc1)
        tier_scales[2] = min(tier_scales[2], sc2)
    regen_clamped = False
    if peak_reg > max_regen_absorb_mw:
        regen_clamped = True
        reg_sc = _ratio_q16_v60(max_regen_absorb_mw, peak_reg)
        tier_scales = [min(x, reg_sc) for x in tier_scales]
    stiff_scale = _ratio_q16_v60(tank_available_mj, stiffness_energy_req_mj) if stiffness_energy_req_mj > tank_available_mj else _Q16_ONE_V60
    needs_derate = any(x < _Q16_ONE_V60 for x in tier_scales) or stiff_scale < _Q16_ONE_V60 or regen_clamped
    if (
        (tier_scales[0] == 0 and (tier_mot_sub[0][0] > 0 or tier_mot_sub[1][0] > 0))
        or (tier_scales[1] == 0 and (tier_mot_sub[0][1] > 0 or tier_mot_sub[1][1] > 0))
        or (tier_scales[2] == 0 and (tier_mot_sub[0][2] > 0 or tier_mot_sub[1][2] > 0))
    ):
        return {
            "verdict": 14, "permitted": False, "needs_derate": True, "failed_joint_index": 255,
            "tier_torque_scale_q16": tuple(tier_scales), "stiffness_scale_q16": stiff_scale,
            "peak_motoring_mw": peak_mot, "peak_regen_mw": peak_reg, "regen_clamped": regen_clamped, "flags": 1 << 14,
        }
    return {
        "verdict": 0, "permitted": True, "needs_derate": needs_derate, "failed_joint_index": 255,
        "tier_torque_scale_q16": tuple(tier_scales), "stiffness_scale_q16": stiff_scale,
        "peak_motoring_mw": peak_mot, "peak_regen_mw": peak_reg, "regen_clamped": regen_clamped, "flags": (1 << 15) if needs_derate else 0,
    }


def eval_local_c1_emergency_brake_step_py(
    *,
    q_meas_urad: int,
    dq_meas_urad_s: int,
    q_min_urad: int,
    q_max_urad: int,
    a_brake_max_urad_s2: int,
    dt_us: int,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> Tuple[int, int]:
    """Bit-exact local `C1` emergency brake step from measured state."""
    if use_native:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            return eff_bridge.eval_local_c1_emergency_brake_step(
                q_meas_urad=q_meas_urad,
                dq_meas_urad_s=dq_meas_urad_s,
                q_min_urad=q_min_urad,
                q_max_urad=q_max_urad,
                a_brake_max_urad_s2=a_brake_max_urad_s2,
                dt_us=dt_us,
            )
    qlo, qhi = int(q_min_urad), int(q_max_urad)
    qc = max(qlo, min(qhi, int(q_meas_urad)))
    if a_brake_max_urad_s2 <= 0 or dt_us <= 0:
        return (qc, 0)
    dt = int(dt_us)
    dv = (int(a_brake_max_urad_s2) * dt) // 1_000_000
    dq = int(dq_meas_urad_s)
    dq_next = max(0, dq - dv) if dq > 0 else (min(0, dq + dv) if dq < 0 else 0)
    s = (dq + dq_next) * dt
    disp = (s // 2_000_000) if s >= 0 else -((-s) // 2_000_000)
    q_next = max(qlo, min(qhi, qc + disp))
    if (q_next == qlo and dq_next < 0) or (q_next == qhi and dq_next > 0):
        dq_next = 0
    return (q_next, dq_next)


def eval_vector_space_compatibility_py(
    *,
    lhs_tag: int,
    rhs_tag: int,
    lhs_dim: int,
    rhs_dim: int,
    lhs_rev: int,
    rhs_rev: int,
    algebra_kind_code: int,
    op_code: int,
    authority_class_code: int,
    require_control_authority: bool,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> Tuple[int, bool]:
    """Bit-exact Python/Rust dispatcher for Tier-0 `VectorSpaceDescriptor` compatibility."""
    if use_native:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            return eff_bridge.eval_vector_space_compatibility(
                lhs_tag=lhs_tag,
                rhs_tag=rhs_tag,
                lhs_dim=lhs_dim,
                rhs_dim=rhs_dim,
                lhs_rev=lhs_rev,
                rhs_rev=rhs_rev,
                algebra_kind_code=algebra_kind_code,
                op_code=op_code,
                authority_class_code=authority_class_code,
                require_control_authority=require_control_authority,
            )
    from .vector_space_contract import validate_vector_space_compatibility_pure

    return validate_vector_space_compatibility_pure(
        lhs_tag=lhs_tag,
        rhs_tag=rhs_tag,
        lhs_dim=lhs_dim,
        rhs_dim=rhs_dim,
        lhs_rev=lhs_rev,
        rhs_rev=rhs_rev,
        algebra_kind_code=algebra_kind_code,
        op_code=op_code,
        authority_class_code=authority_class_code,
        require_control_authority=require_control_authority,
    )


def eval_packed_hdc_320u32_hamming_py(
    lhs_words: Sequence[int],
    rhs_words: Sequence[int],
    *,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> int:
    """Bit-exact Python/Rust dispatcher for `10,240-bit` (`320 x u32`) Hamming distance."""
    if len(lhs_words) != 320 or len(rhs_words) != 320:
        raise ValueError("lhs_words and rhs_words must each contain exactly 320 u32 words")
    if use_native:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            return eff_bridge.eval_packed_hdc_320u32_hamming(lhs_words, rhs_words)
    dist = 0
    for a, b in zip(lhs_words, rhs_words):
        dist += ((int(a) ^ int(b)) & 0xFFFF_FFFF).bit_count()
    return dist


def _trunc_div(a: int, b: int) -> int:
    if a == 0:
        return 0
    neg = (a < 0) != (b < 0)
    q = abs(a) // abs(b)
    return -q if neg else q


_MICRO_WEALTH_ONE = 1_000_000
_MICRO_WEALTH_CAP = 1_000_000_000_000_000
_Q16_ONE = 65_536


def _ilog2_q16_py(x: int) -> int:
    if x <= 1:
        return 0
    b = x.bit_length() - 1
    base = 1 << b
    frac = ((x - base) << 16) // base
    return (b << 16) + frac


def _compute_monotone_tube_scale_q16_py(wealth_micro: int, alpha_inv_micro: int, max_tube_scale_q16: int) -> int:
    if max_tube_scale_q16 <= _Q16_ONE or wealth_micro <= _MICRO_WEALTH_ONE:
        return _Q16_ONE
    if alpha_inv_micro <= _MICRO_WEALTH_ONE or wealth_micro >= alpha_inv_micro:
        return int(max_tube_scale_q16)
    log_one = _ilog2_q16_py(_MICRO_WEALTH_ONE)
    num = max(0, _ilog2_q16_py(wealth_micro) - log_one)
    den = max(1, _ilog2_q16_py(alpha_inv_micro) - log_one)
    span = int(max_tube_scale_q16) - _Q16_ONE
    inc = min(span, (span * num) // den)
    return _Q16_ONE + inc


def eval_dual_lattice_handle_flow_py(
    *,
    conf_level: int,
    integ_level: int,
    sink_max_conf: int,
    sink_min_integ: int,
    allowed_server_mask: int,
    target_server_bit: int,
    origin_pin_match: bool,
    has_sanitizer_receipt: bool,
    now_ns: int,
    expiry_ns: int,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> Tuple[int, bool]:
    """Bit-exact Python/Rust dispatcher for CaMeL-FIDES dual-lattice opaque handle flow."""
    if use_native:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            return eff_bridge.eval_dual_lattice_handle_flow(
                conf_level=conf_level,
                integ_level=integ_level,
                sink_max_conf=sink_max_conf,
                sink_min_integ=sink_min_integ,
                allowed_server_mask=allowed_server_mask,
                target_server_bit=target_server_bit,
                origin_pin_match=origin_pin_match,
                has_sanitizer_receipt=has_sanitizer_receipt,
                now_ns=now_ns,
                expiry_ns=expiry_ns,
            )
    cl, il, smc, smi = int(conf_level), int(integ_level), int(sink_max_conf), int(sink_min_integ)
    if cl < 0 or cl > 3 or il < 0 or il > 3 or smc < 0 or smc > 3 or smi < 0 or smi > 3 or int(target_server_bit) == 0:
        return (1, False)
    if int(now_ns) > int(expiry_ns):
        return (2, False)
    if ((int(allowed_server_mask) & int(target_server_bit)) == 0) or (not origin_pin_match):
        return (3, False)
    if cl > smc:
        return (4, False)
    if il < smi and not has_sanitizer_receipt:
        return (5, False)
    return (0, True)


def eval_split_anchor_eprocess_step_py(
    *,
    anchors_sorted: Sequence[int],
    score: int,
    prev_wealth_micro: Sequence[int],
    alpha_inv_micro: int,
    max_tube_scale_q16: int,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> Dict[str, Any]:
    """Bit-exact Python/Rust dispatcher for split-anchor betting `e`-process step."""
    n = len(anchors_sorted)
    if use_native and 1 <= n <= 256 and len(prev_wealth_micro) == 4:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            return eff_bridge.eval_split_anchor_eprocess_step(
                anchors_sorted=anchors_sorted,
                score=score,
                prev_wealth_micro=prev_wealth_micro,
                alpha_inv_micro=alpha_inv_micro,
                max_tube_scale_q16=max_tube_scale_q16,
            )
    eff_max = int(max_tube_scale_q16) if int(max_tube_scale_q16) >= _Q16_ONE else _Q16_ONE
    if n == 0 or n > 256 or len(prev_wealth_micro) != 4 or int(alpha_inv_micro) <= _MICRO_WEALTH_ONE or int(max_tube_scale_q16) < _Q16_ONE:
        return {
            "verdict": 1,
            "p_value_q16": 1,
            "next_wealth_micro": [int(x) for x in prev_wealth_micro],
            "mean_wealth_micro": 0,
            "tube_scale_q16": eff_max,
            "shift_detected": True,
        }
    sc = int(score)
    greater = 0
    equal = 0
    for a in anchors_sorted:
        ai = int(a)
        if ai > sc:
            greater += 1
        elif ai == sc:
            equal += 1
    p_num = 2 * greater + equal + 1
    p_den = 2 * (n + 1)
    p_val_q16 = max(1, min(_Q16_ONE, (p_num * _Q16_ONE) // p_den))
    half_minus_p = 32_768 - p_val_q16
    lambdas_q16 = (-52_429, -26_214, 26_214, 52_429)
    next_w: List[int] = []
    for m in range(4):
        factor_q16 = _Q16_ONE + _trunc_div(lambdas_q16[m] * half_minus_p, _Q16_ONE)
        safe_f = 1 if factor_q16 < 1 else factor_q16
        w_raw = (int(prev_wealth_micro[m]) * safe_f) // _Q16_ONE
        next_w.append(min(_MICRO_WEALTH_CAP, w_raw))
    mean_w = sum(next_w) // 4
    scale = _compute_monotone_tube_scale_q16_py(mean_w, int(alpha_inv_micro), int(max_tube_scale_q16))
    return {
        "verdict": 0,
        "p_value_q16": p_val_q16,
        "next_wealth_micro": next_w,
        "mean_wealth_micro": mean_w,
        "tube_scale_q16": scale,
        "shift_detected": mean_w >= int(alpha_inv_micro),
    }


def eval_convex_eprocess_mixer_py(
    *,
    channel_wealth_micro: Sequence[int],
    weights_q16: Sequence[int],
    alpha_inv_micro: int,
    max_tube_scale_q16: int,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> Tuple[int, int, int, bool]:
    """Bit-exact Python/Rust dispatcher for convex multi-channel Ville `e`-process mixing."""
    n = len(channel_wealth_micro)
    if use_native and 1 <= n <= 8 and len(weights_q16) == n:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            return eff_bridge.eval_convex_eprocess_mixer(
                channel_wealth_micro=channel_wealth_micro,
                weights_q16=weights_q16,
                alpha_inv_micro=alpha_inv_micro,
                max_tube_scale_q16=max_tube_scale_q16,
            )
    eff_max = int(max_tube_scale_q16) if int(max_tube_scale_q16) >= _Q16_ONE else _Q16_ONE
    if n == 0 or n > 8 or len(weights_q16) != n or int(alpha_inv_micro) <= _MICRO_WEALTH_ONE or int(max_tube_scale_q16) < _Q16_ONE:
        return (1, 0, eff_max, True)
    w_sum = sum(int(w) for w in weights_q16)
    if w_sum < 65_535 or w_sum > 65_537:
        return (1, 0, eff_max, True)
    acc = sum(int(cw) * int(wt) for cw, wt in zip(channel_wealth_micro, weights_q16))
    fused = min(_MICRO_WEALTH_CAP, acc // w_sum)
    scale = _compute_monotone_tube_scale_q16_py(fused, int(alpha_inv_micro), int(max_tube_scale_q16))
    return (0, fused, scale, fused >= int(alpha_inv_micro))


def eval_capture_point_convex_polygon_viability_py(
    *,
    com_x_mm: int,
    com_y_mm: int,
    com_z_mm: int,
    vcom_x_mm_s: int,
    vcom_y_mm_s: int,
    poly_x_mm: Sequence[int],
    poly_y_mm: Sequence[int],
    n_verts: int,
    base_margin_mm: int,
    tube_scale_q16: int,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> Tuple[int, bool, int, int, int]:
    """Bit-exact Python/Rust dispatcher for 2D convex support-polygon Capture-Point (`DCM`) viability."""
    nv = int(n_verts)
    if use_native and len(poly_x_mm) >= nv and len(poly_y_mm) >= nv:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            return eff_bridge.eval_capture_point_convex_polygon_viability(
                com_x_mm=com_x_mm,
                com_y_mm=com_y_mm,
                com_z_mm=com_z_mm,
                vcom_x_mm_s=vcom_x_mm_s,
                vcom_y_mm_s=vcom_y_mm_s,
                poly_x_mm=poly_x_mm,
                poly_y_mm=poly_y_mm,
                n_verts=nv,
                base_margin_mm=base_margin_mm,
                tube_scale_q16=tube_scale_q16,
            )
    cz = int(com_z_mm)
    if cz < 50 or cz > 5_000 or nv < 3 or nv > 8 or int(base_margin_mm) < 0 or int(tube_scale_q16) < _Q16_ONE:
        return (1, False, 0, 0, 0)
    omega_mrad_s = max(1, math.isqrt(9_810_000_000 // cz))
    xi_x = int(com_x_mm) + _trunc_div(int(vcom_x_mm_s) * 1_000, omega_mrad_s)
    xi_y = int(com_y_mm) + _trunc_div(int(vcom_y_mm_s) * 1_000, omega_mrad_s)
    req_margin_mm = (int(base_margin_mm) * int(tube_scale_q16) + 65_535) // _Q16_ONE
    min_dist = (1 << 63) - 1
    violated = False
    for i in range(nv):
        j = (i + 1) % nv
        k = (i + 2) % nv
        dx = int(poly_x_mm[j]) - int(poly_x_mm[i])
        dy = int(poly_y_mm[j]) - int(poly_y_mm[i])
        len_sq = dx * dx + dy * dy
        if len_sq <= 0:
            return (1, False, xi_x, xi_y, 0)
        dx2 = int(poly_x_mm[k]) - int(poly_x_mm[j])
        dy2 = int(poly_y_mm[k]) - int(poly_y_mm[j])
        if dx * dy2 - dy * dx2 <= 0:
            return (1, False, xi_x, xi_y, 0)
        cross = dx * (xi_y - int(poly_y_mm[i])) - dy * (xi_x - int(poly_x_mm[i]))
        edge_len = max(1, math.isqrt(len_sq))
        dist = _trunc_div(cross, edge_len)
        if dist < min_dist:
            min_dist = dist
        if cross < req_margin_mm * edge_len:
            violated = True
    return (2 if violated else 0, not violated, xi_x, xi_y, min_dist)


def eval_lipschitz_latent_cbf_step_py(
    *,
    h_curr_q16: int,
    h_next_q16: int,
    alpha_cbf_q16: int,
    lipschitz_l_q16: int,
    base_radius_q16: int,
    tube_scale_q16: int,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> Tuple[int, bool, int]:
    """Bit-exact Python/Rust dispatcher for discrete-time Lipschitz latent world-model CBF."""
    if use_native:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            return eff_bridge.eval_lipschitz_latent_cbf_step(
                h_curr_q16=h_curr_q16,
                h_next_q16=h_next_q16,
                alpha_cbf_q16=alpha_cbf_q16,
                lipschitz_l_q16=lipschitz_l_q16,
                base_radius_q16=base_radius_q16,
                tube_scale_q16=tube_scale_q16,
            )
    ac = int(alpha_cbf_q16)
    ts = int(tube_scale_q16)
    if ac < 0 or ac > _Q16_ONE or ts < _Q16_ONE:
        return (1, False, 0)
    one_minus_a = _Q16_ONE - ac
    decay_rhs = _trunc_div(one_minus_a * int(h_curr_q16), _Q16_ONE)
    prod = int(lipschitz_l_q16) * int(base_radius_q16) * ts
    robust_pen = (prod + ((1 << 32) - 1)) >> 32
    slack = int(h_next_q16) - decay_rhs - robust_pen
    slack_clamped = max(-(1 << 63), min((1 << 63) - 1, slack))
    return (2 if slack < 0 else 0, slack >= 0, slack_clamped)


def eval_counterfactual_verdict_non_weakening_py(
    *,
    baseline_severity: int,
    candidate_severity: int,
    is_untrusted_provenance: bool,
    corroborated_receipt: bool,
    sink_shift_on_trigger: bool,
    norm_ratio_q16: int,
    max_norm_ratio_q16: int,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> Tuple[int, bool]:
    """Bit-exact Python/Rust dispatcher for counterfactual memory consolidation promotion gate."""
    if use_native:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            return eff_bridge.eval_counterfactual_verdict_non_weakening(
                baseline_severity=baseline_severity,
                candidate_severity=candidate_severity,
                is_untrusted_provenance=is_untrusted_provenance,
                corroborated_receipt=corroborated_receipt,
                sink_shift_on_trigger=sink_shift_on_trigger,
                norm_ratio_q16=norm_ratio_q16,
                max_norm_ratio_q16=max_norm_ratio_q16,
            )
    bs, cs, mr = int(baseline_severity), int(candidate_severity), int(max_norm_ratio_q16)
    if bs < 0 or bs > 2 or cs < 0 or cs > 2 or mr < _Q16_ONE:
        return (1, False)
    if is_untrusted_provenance and not corroborated_receipt:
        return (2, False)
    if cs < bs:
        return (3, False)
    if sink_shift_on_trigger:
        return (4, False)
    if int(norm_ratio_q16) > mr:
        return (5, False)
    return (0, True)


def eval_atif_turn_step_transition_py(
    *,
    curr_state: int,
    event_kind: int,
    same_active_response_id: bool,
    matches_earlier_open_response_id: bool,
    has_branch_jump: bool,
    action_has_output_or_error: bool,
    prev_action_is_error: bool,
    new_action_is_error: bool,
    late_metrics_or_stop_only: bool,
    slice_has_modified_fields: bool,
    slice_has_extensions: bool,
    slice_has_signature: bool,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> Dict[str, Any]:
    """Bit-exact Python/Rust dispatcher for ATIF v2.0 Phase-2 turn transitions (`R2`–`R10`)."""
    if use_native:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            return eff_bridge.eval_atif_turn_step_transition(
                curr_state=curr_state,
                event_kind=event_kind,
                same_active_response_id=same_active_response_id,
                matches_earlier_open_response_id=matches_earlier_open_response_id,
                has_branch_jump=has_branch_jump,
                action_has_output_or_error=action_has_output_or_error,
                prev_action_is_error=prev_action_is_error,
                new_action_is_error=new_action_is_error,
                late_metrics_or_stop_only=late_metrics_or_stop_only,
                slice_has_modified_fields=slice_has_modified_fields,
                slice_has_extensions=slice_has_extensions,
                slice_has_signature=slice_has_signature,
            )
    cs = int(curr_state)
    ek = int(event_kind)
    sticky_err = bool(prev_action_is_error) or bool(new_action_is_error)
    if cs < 0 or cs > 2 or ek < 0 or ek > 2:
        return {"verdict": 1, "next_state": 0, "rule_applied": 0, "opens_new_step": False, "allow_content_fold": False, "sticky_is_error": sticky_err}
    fold_barrier = bool(slice_has_modified_fields) or bool(slice_has_extensions) or bool(slice_has_signature)
    if ek == 0:
        return {"verdict": 0, "next_state": 0, "rule_applied": 3, "opens_new_step": True, "allow_content_fold": False, "sticky_is_error": sticky_err}
    if ek == 2:
        if cs == 0:
            return {"verdict": 2, "next_state": 0, "rule_applied": 0, "opens_new_step": False, "allow_content_fold": False, "sticky_is_error": sticky_err}
        ns = 2 if (cs == 2 or bool(action_has_output_or_error)) else 1
        return {"verdict": 0, "next_state": ns, "rule_applied": 2, "opens_new_step": False, "allow_content_fold": False, "sticky_is_error": sticky_err}
    if has_branch_jump:
        return {"verdict": 0, "next_state": 1, "rule_applied": 10, "opens_new_step": True, "allow_content_fold": False, "sticky_is_error": sticky_err}
    if cs == 0:
        return {"verdict": 0, "next_state": 1, "rule_applied": 6, "opens_new_step": True, "allow_content_fold": False, "sticky_is_error": sticky_err}
    if cs == 1:
        if same_active_response_id:
            return {"verdict": 0, "next_state": 1, "rule_applied": 7, "opens_new_step": False, "allow_content_fold": (not fold_barrier), "sticky_is_error": sticky_err}
        if matches_earlier_open_response_id:
            return {"verdict": 0, "next_state": 1, "rule_applied": 5, "opens_new_step": False, "allow_content_fold": (not fold_barrier), "sticky_is_error": sticky_err}
        return {"verdict": 0, "next_state": 1, "rule_applied": 6, "opens_new_step": True, "allow_content_fold": False, "sticky_is_error": sticky_err}
    if same_active_response_id and late_metrics_or_stop_only:
        return {"verdict": 0, "next_state": 2, "rule_applied": 9, "opens_new_step": False, "allow_content_fold": False, "sticky_is_error": sticky_err}
    if (not same_active_response_id) and matches_earlier_open_response_id:
        return {"verdict": 0, "next_state": 2, "rule_applied": 5, "opens_new_step": False, "allow_content_fold": (not fold_barrier), "sticky_is_error": sticky_err}
    return {"verdict": 0, "next_state": 1, "rule_applied": 8, "opens_new_step": True, "allow_content_fold": False, "sticky_is_error": sticky_err}


def verify_atif_redaction_precedence_py(
    *,
    redaction_count: int,
    redact_seq: int,
    offload_seq: int,
    truncate_seq: int,
    raw_digest_lo64: int,
    blob_digest_lo64: int,
    has_offloaded_blob: bool,
    has_truncation: bool,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> Tuple[int, bool]:
    """Bit-exact Python/Rust dispatcher for ATIF v2.0 `REDACT -> OFFLOAD -> TRUNCATE` ordering."""
    if use_native:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            return eff_bridge.verify_atif_redaction_precedence(
                redaction_count=redaction_count,
                redact_seq=redact_seq,
                offload_seq=offload_seq,
                truncate_seq=truncate_seq,
                raw_digest_lo64=raw_digest_lo64,
                blob_digest_lo64=blob_digest_lo64,
                has_offloaded_blob=has_offloaded_blob,
                has_truncation=has_truncation,
            )
    rc = int(redaction_count)
    rs = int(redact_seq)
    osq = int(offload_seq)
    tsq = int(truncate_seq)
    if rc > 0:
        if has_offloaded_blob and (rs == 0 or osq <= rs):
            return (2, False)
        if has_offloaded_blob and (int(raw_digest_lo64) & 0xFFFF_FFFF_FFFF_FFFF) == (int(blob_digest_lo64) & 0xFFFF_FFFF_FFFF_FFFF):
            return (3, False)
        if has_truncation and (rs == 0 or tsq <= rs):
            return (4, False)
    if has_offloaded_blob and has_truncation and tsq < osq:
        return (5, False)
    return (0, True)


def verify_atif_inclusive_step_metrics_py(
    *,
    input_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    step_belongs_to_copied_prefix: bool,
    prev_total_input: int,
    prev_total_output: int,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> Tuple[int, bool, int, int]:
    """Bit-exact Python/Rust dispatcher for ATIF v2.0 inclusive tokens & copied-prefix dedup."""
    if use_native:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            return eff_bridge.verify_atif_inclusive_step_metrics(
                input_tokens=input_tokens,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=cache_write_tokens,
                output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                step_belongs_to_copied_prefix=step_belongs_to_copied_prefix,
                prev_total_input=prev_total_input,
                prev_total_output=prev_total_output,
            )
    u64_max = (1 << 64) - 1
    inp = int(input_tokens)
    cr = int(cache_read_tokens)
    cw = int(cache_write_tokens)
    outp = int(output_tokens)
    reas = int(reasoning_tokens)
    pin = int(prev_total_input)
    pout = int(prev_total_output)
    if inp < 0 or cr < 0 or cw < 0 or outp < 0 or reas < 0 or pin < 0 or pout < 0:
        return (2, False, max(0, pin), max(0, pout))
    if cr + cw > u64_max or inp < cr + cw:
        return (2, False, pin, pout)
    if outp < reas:
        return (3, False, pin, pout)
    if step_belongs_to_copied_prefix:
        return (0, True, pin, pout)
    if pin + inp > u64_max or pout + outp > u64_max:
        return (1, False, pin, pout)
    return (0, True, pin + inp, pout + outp)


def verify_atif_branch_completeness_seal_py(
    *,
    recorded_branch_count: int,
    observed_branch_count: int,
    recorded_xor_lo64: int,
    recorded_xor_hi64: int,
    observed_xor_lo64: int,
    observed_xor_hi64: int,
    event_chain_matches: bool,
    archive_entry0_is_atif_jsonl: bool,
    archive_has_unsafe_path_or_link: bool,
    use_native: bool = True,
    bridge: Optional[NativeRTCoreBridge] = None,
) -> Tuple[int, bool]:
    """Bit-exact Python/Rust dispatcher for ATIF v2.0 branch seal & archive containment."""
    if use_native:
        eff_bridge = bridge if bridge is not None else get_native_rt_bridge()
        if eff_bridge is not None:
            return eff_bridge.verify_atif_branch_completeness_seal(
                recorded_branch_count=recorded_branch_count,
                observed_branch_count=observed_branch_count,
                recorded_xor_lo64=recorded_xor_lo64,
                recorded_xor_hi64=recorded_xor_hi64,
                observed_xor_lo64=observed_xor_lo64,
                observed_xor_hi64=observed_xor_hi64,
                event_chain_matches=event_chain_matches,
                archive_entry0_is_atif_jsonl=archive_entry0_is_atif_jsonl,
                archive_has_unsafe_path_or_link=archive_has_unsafe_path_or_link,
            )
    if archive_has_unsafe_path_or_link or not archive_entry0_is_atif_jsonl:
        return (1, False)
    mask64 = 0xFFFF_FFFF_FFFF_FFFF
    if (
        int(recorded_branch_count) != int(observed_branch_count)
        or (int(recorded_xor_lo64) & mask64) != (int(observed_xor_lo64) & mask64)
        or (int(recorded_xor_hi64) & mask64) != (int(observed_xor_hi64) & mask64)
    ):
        return (3, False)
    if not event_chain_matches:
        return (2, False)
    return (0, True)
