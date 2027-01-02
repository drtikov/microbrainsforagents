"""Structured `10,000-D` / Compact `3,200-D` Action-Token Decoder & Degree-5 Bernstein Arbiter (pure stdlib).

Implements:
- `action-token-10k/1` (`C=100`, legacy) and compact `action-token-32/2` (`C=32`, 68% smaller).
- `CanonicalJointCommand` & `CanonicalCommand`: exact inward-quantized integer command representation
  (`urad`, `mNm`, `mNm/rad`, `mNms/rad`) certified once and transported losslessly in `APFX v4`.
- Single shared `sample_canonical_command_1khz(...)` used identically by direct simulation AND
  `APFX v4` shared-memory readers (eliminating gain collapse, double-damping, and negative-clock bugs).
- Whole-channel two-segment certification (`A[0..5]` + `B[0..5]` + `C0`/`C1`(/`C2`) join + gains).

Zero NumPy, zero bare `assert` statements (safe under `python -O`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .native_rt_bridge import (
    NativeRTCoreBridge,
    eval_local_c1_emergency_brake_step_py,
    eval_two_segment_bernstein5_channel_py,
)

Q16_ONE = 65_536
_URAD = 1_000_000.0
_MILLI = 1_000.0

BERNSTEIN_VERDICT_REASONS: Dict[int, str] = {
    0: "bernstein5_channel_certified",
    1: "invalid_spline_envelope",
    2: "c0_position_splice_discontinuity",
    3: "c1_velocity_splice_discontinuity",
    4: "bernstein_convex_hull_position_violation",
    5: "bernstein_hodograph_velocity_violation",
    6: "bernstein_hodograph_acceleration_violation",
    7: "safe_stop_tail_nonzero_terminal_or_oob",
    8: "active_to_tail_join_discontinuity",
    9: "torque_or_impedance_gain_violation",
    10: "invalid_batch_or_bus_parameters",
    11: "joint_capability_mask_denied",
    12: "tendon_tension_bound_violation",
    13: "bus_uvlo_or_regen_ovp_cutoff",
    14: "tier_power_budget_exhausted",
}


def _is_finite(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def eval_bernstein5_and_deriv(p: Sequence[float], s: float, duration_s: float) -> Tuple[float, float]:
    """Evaluate exact degree-5 Bernstein position `q(s)` and derivative `dq/dt(s)` on `s in [0, 1]`."""
    sv = max(0.0, min(1.0, float(s)))
    omt = 1.0 - sv
    buf = [float(p[i]) for i in range(6)]
    for level in range(5, 1, -1):
        buf = [omt * buf[i] + sv * buf[i + 1] for i in range(level)]
    d_pos = (5.0 / max(1e-9, float(duration_s))) * (buf[1] - buf[0])
    pos = omt * buf[0] + sv * buf[1]
    return pos, d_pos


def eval_piecewise4(knots: Sequence[float], s: float) -> float:
    """Linearly interpolate a 4-knot schedule over `s in [0, 1]`."""
    sv = max(0.0, min(1.0, float(s))) * 3.0
    idx = min(2, int(sv))
    frac = sv - float(idx)
    return float(knots[idx]) + frac * (float(knots[idx + 1]) - float(knots[idx]))


@dataclass(frozen=True)
class ActionToken10kLayout:
    """Canonical per-actuator slice geometry for `action-token-10k/1` and `action-token-32/2`."""

    n_actuators: int = 100
    coords_per_actuator: int = 100
    token_duration_ms: int = 50
    tail_horizon_ms: int = 200
    strict_extension_zero: bool = False
    require_c2_join: bool = False

    def __post_init__(self) -> None:
        if self.n_actuators < 1 or self.n_actuators > 128:
            raise ValueError(f"n_actuators must be in [1, 128], got {self.n_actuators}")
        if self.coords_per_actuator < 28 or self.coords_per_actuator > 100:
            raise ValueError(f"coords_per_actuator must be in [28, 100], got {self.coords_per_actuator}")
        if self.token_duration_ms < 1 or self.token_duration_ms > 10_000:
            raise ValueError(f"token_duration_ms must be in [1, 10000], got {self.token_duration_ms}")
        if self.tail_horizon_ms < 1 or self.tail_horizon_ms > 10_000:
            raise ValueError(f"tail_horizon_ms must be in [1, 10000], got {self.tail_horizon_ms}")

    @property
    def total_dim(self) -> int:
        return self.n_actuators * self.coords_per_actuator

    @property
    def token_duration_s(self) -> float:
        return float(self.token_duration_ms) / 1000.0

    @property
    def tail_horizon_s(self) -> float:
        return float(self.tail_horizon_ms) / 1000.0

    @property
    def schema_name(self) -> str:
        return "action-token-32/2" if self.coords_per_actuator == 32 else "action-token-10k/1"


@dataclass(frozen=True)
class DecodedActuatorSpline:
    """Decoded multi-channel trajectory, impedance & braking-tail packet for one actuator."""

    joint_index: int
    q_p: Tuple[float, float, float, float, float, float]
    tau_ff_p: Tuple[float, float, float, float, float, float]
    kp_knots: Tuple[float, float, float, float]
    kd_knots: Tuple[float, float, float, float]
    tail_p: Tuple[float, float, float, float, float, float]
    f_normal_cap_n: float
    mu_expected: float
    tendon_pretension_n: float
    contact_prob: float
    thermal_weight: float
    sigma_epistemic: float


@dataclass(frozen=True)
class CanonicalJointCommand:
    """Exact inward-quantized integer command (`26` control values) for one actuator (`APFX v4`)."""

    joint_index: int
    active_p_urad: Tuple[int, int, int, int, int, int]
    tail_p_urad: Tuple[int, int, int, int, int, int]
    tau_ff_m_nm: Tuple[int, int, int, int, int, int]
    kp_m_nm_rad: Tuple[int, int, int, int]
    kd_m_nms_rad: Tuple[int, int, int, int]
    tendon_pretension_mn: int = 0
    f_normal_cap_mn: int = 20_000

    def to_decoded_spline(self) -> DecodedActuatorSpline:
        """Project exact quantized integers back to SI floats for direct/legacy callers."""
        return DecodedActuatorSpline(
            joint_index=self.joint_index,
            q_p=tuple(v / _URAD for v in self.active_p_urad),  # type: ignore[arg-type]
            tau_ff_p=tuple(v / _MILLI for v in self.tau_ff_m_nm),  # type: ignore[arg-type]
            kp_knots=tuple(v / _MILLI for v in self.kp_m_nm_rad),  # type: ignore[arg-type]
            kd_knots=tuple(v / _MILLI for v in self.kd_m_nms_rad),  # type: ignore[arg-type]
            tail_p=tuple(v / _URAD for v in self.tail_p_urad),  # type: ignore[arg-type]
            f_normal_cap_n=float(self.f_normal_cap_mn) / _MILLI,
            mu_expected=0.6,
            tendon_pretension_n=float(self.tendon_pretension_mn) / _MILLI,
            contact_prob=0.0,
            thermal_weight=1.0,
            sigma_epistemic=0.0,
        )

    def pack_26q(self) -> bytes:
        """Pack the exact 26 canonical `int64` control fields (`208 bytes`)."""
        return struct.pack(
            "<26q",
            *self.active_p_urad,
            *self.tail_p_urad,
            *self.tau_ff_m_nm,
            *self.kp_m_nm_rad,
            *self.kd_m_nms_rad,
        )


@dataclass(frozen=True)
class CanonicalCommand:
    """Whole-body canonical quantized command validated by TCB and carried losslessly in `APFX v4`."""

    joints: Tuple[CanonicalJointCommand, ...]
    active_duration_ms: int
    tail_duration_ms: int
    authority_scale_q16: int = Q16_ONE
    damping_owner: str = "pd_kd_only"

    def canonical_command_sha256(self) -> str:
        """Canonical binary SHA-256 over all behavior-affecting integer command bytes."""
        h = hashlib.sha256()
        h.update(b"canonical-command/v4|")
        h.update(
            struct.pack(
                "<4I",
                len(self.joints),
                int(self.active_duration_ms),
                int(self.tail_duration_ms),
                int(self.authority_scale_q16),
            )
        )
        h.update(self.damping_owner.encode("ascii", errors="replace"))
        for jc in self.joints:
            h.update(jc.pack_26q())
        return h.hexdigest()

    def scale_once(
        self,
        *,
        tier_torque_scale_q16: Tuple[int, int, int],
        stiffness_scale_q16: int,
        priority_tiers: Sequence[int],
    ) -> "CanonicalCommand":
        """Apply bounded one-pass torque/stiffness derating directly on canonical integer knots."""
        st_q16 = max(0, min(Q16_ONE, int(stiffness_scale_q16)))
        scaled_joints: List[CanonicalJointCommand] = []
        for idx, jc in enumerate(self.joints):
            tr = max(0, min(2, int(priority_tiers[idx]) if idx < len(priority_tiers) else (0 if idx < 14 else (1 if idx < 36 else 2))))
            tq_q16 = max(0, min(Q16_ONE, int(tier_torque_scale_q16[tr])))
            # Round toward zero so scaled torque magnitude never exceeds bound.
            new_tau = tuple(
                ((v * tq_q16) // Q16_ONE) if v >= 0 else -(((-v) * tq_q16) // Q16_ONE)
                for v in jc.tau_ff_m_nm
            )
            new_kp = tuple((v * st_q16) // Q16_ONE for v in jc.kp_m_nm_rad)
            scaled_joints.append(
                CanonicalJointCommand(
                    joint_index=jc.joint_index,
                    active_p_urad=jc.active_p_urad,
                    tail_p_urad=jc.tail_p_urad,
                    tau_ff_m_nm=new_tau,  # type: ignore[arg-type]
                    kp_m_nm_rad=new_kp,  # type: ignore[arg-type]
                    kd_m_nms_rad=jc.kd_m_nms_rad,
                    tendon_pretension_mn=jc.tendon_pretension_mn,
                    f_normal_cap_mn=jc.f_normal_cap_mn,
                )
            )
        return CanonicalCommand(
            joints=tuple(scaled_joints),
            active_duration_ms=self.active_duration_ms,
            tail_duration_ms=self.tail_duration_ms,
            authority_scale_q16=self.authority_scale_q16,
            damping_owner=self.damping_owner,
        )

    def to_flat_action_token(self, coords_per_actuator: int = 100) -> List[float]:
        """Materialize the exact certified `CanonicalCommand` back into a flat action token."""
        c = max(28, int(coords_per_actuator))
        out = [0.0] * (len(self.joints) * c)
        for idx, jc in enumerate(self.joints):
            b = idx * c
            out[b : b + 6] = [v / _URAD for v in jc.active_p_urad]
            out[b + 6 : b + 12] = [v / _MILLI for v in jc.tau_ff_m_nm]
            out[b + 12 : b + 16] = [v / _MILLI for v in jc.kp_m_nm_rad]
            out[b + 16 : b + 20] = [v / _MILLI for v in jc.kd_m_nms_rad]
            out[b + 20 : b + 26] = [v / _URAD for v in jc.tail_p_urad]
            if c >= 32:
                out[b + 26 : b + 32] = [
                    jc.f_normal_cap_mn / _MILLI,
                    0.6,
                    jc.tendon_pretension_mn / _MILLI,
                    0.0,
                    1.0,
                    0.01,
                ]
        return out


def quantize_decoded_splines_inward(
    channels: Sequence[DecodedActuatorSpline],
    *,
    active_duration_ms: int,
    tail_duration_ms: int,
    authority_scale_q16: int = Q16_ONE,
    damping_owner: str = "pd_kd_only",
) -> CanonicalCommand:
    """Quantize decoded SI float splines once into canonical integer units (`urad`, `mNm`)."""
    q_joints: List[CanonicalJointCommand] = []
    for ch in channels:
        ap = tuple(int(round(v * _URAD)) for v in ch.q_p)
        tp = tuple(int(round(v * _URAD)) for v in ch.tail_p)
        # Truncate torque magnitude toward zero (inward rounding).
        tf = tuple(int(math.trunc(v * _MILLI)) for v in ch.tau_ff_p)
        kp = tuple(max(0, int(math.floor(v * _MILLI))) for v in ch.kp_knots)
        kd = tuple(max(0, int(math.floor(v * _MILLI))) for v in ch.kd_knots)
        q_joints.append(
            CanonicalJointCommand(
                joint_index=int(ch.joint_index),
                active_p_urad=ap,  # type: ignore[arg-type]
                tail_p_urad=tp,  # type: ignore[arg-type]
                tau_ff_m_nm=tf,  # type: ignore[arg-type]
                kp_m_nm_rad=kp,  # type: ignore[arg-type]
                kd_m_nms_rad=kd,  # type: ignore[arg-type]
                tendon_pretension_mn=int(round(float(ch.tendon_pretension_n) * _MILLI)),
                f_normal_cap_mn=int(round(float(ch.f_normal_cap_n) * _MILLI)),
            )
        )
    return CanonicalCommand(
        joints=tuple(q_joints),
        active_duration_ms=int(active_duration_ms),
        tail_duration_ms=int(tail_duration_ms),
        authority_scale_q16=int(authority_scale_q16),
        damping_owner=str(damping_owner),
    )


def sample_canonical_command_1khz(
    canonical_joints: Sequence[CanonicalJointCommand],
    *,
    elapsed_ns: int,
    active_dt_ns: int,
    tail_dt_ns: int,
    authority_q16: int = Q16_ONE,
    fallback_kd_m_nms_rad: int = 2_000,
    damping_owner: str = "pd_kd_only",
    revoked: bool = False,
    current_q: Optional[Sequence[float]] = None,
    current_dq: Optional[Sequence[float]] = None,
    q_min: Optional[Sequence[float]] = None,
    q_max: Optional[Sequence[float]] = None,
    a_brake_max_rad_s2: float = 15.0,
    brake_dt_us: int = 1_000,
) -> Dict[str, Any]:
    """Single shared `1 kHz` sampler used identically by direct simulation AND `APFX v4` readers."""
    n = len(canonical_joints)
    kd_fb = max(0.0, float(fallback_kd_m_nms_rad) / _MILLI)
    dq = [float(current_dq[i]) if (current_dq is not None and i < len(current_dq)) else 0.0 for i in range(n)]
    owner = str(damping_owner or "pd_kd_only")

    def _hold_tau_ff(kd_list: Sequence[float]) -> List[float]:
        if owner == "feedforward_damping":
            return [-kd_list[i] * dq[i] for i in range(n)]
        return [0.0] * n

    el = int(elapsed_ns)
    if el < 0 or active_dt_ns <= 0 or tail_dt_ns <= 0:
        kd_out = [kd_fb] * n
        return {
            "mode": "invalid_clock_hold",
            "phase": "invalid_clock_hold",
            "reason": "negative_elapsed_or_invalid_duration",
            "authority_q16": 0,
            "q_des": [float(current_q[i]) if (current_q is not None and i < len(current_q)) else 0.0 for i in range(n)],
            "dq_des": [0.0] * n,
            "tau_ff": _hold_tau_ff(kd_out),
            "kp": [0.0] * n,
            "kd": kd_out,
        }

    if revoked:
        # On mid-segment revocation (0 <= el < active_dt_ns), brake locally from live state (no jump to A[5]!).
        if 0 <= el < active_dt_ns and current_q is not None and len(current_q) >= n:
            q_out: List[float] = []
            dq_out: List[float] = []
            kd_out = []
            a_brake_urad = max(1, int(round(float(a_brake_max_rad_s2) * _URAD)))
            for i, jc in enumerate(canonical_joints):
                qlo_u = int(round(float(q_min[i]) * _URAD)) if (q_min is not None and i < len(q_min)) else -3_141_593
                qhi_u = int(round(float(q_max[i]) * _URAD)) if (q_max is not None and i < len(q_max)) else 3_141_593
                qn_u, dqn_u = eval_local_c1_emergency_brake_step_py(
                    q_meas_urad=int(round(float(current_q[i]) * _URAD)),
                    dq_meas_urad_s=int(round(dq[i] * _URAD)),
                    q_min_urad=qlo_u,
                    q_max_urad=qhi_u,
                    a_brake_max_urad_s2=a_brake_urad,
                    dt_us=max(1, int(brake_dt_us)),
                    use_native=False,
                )
                q_out.append(qn_u / _URAD)
                dq_out.append(dqn_u / _URAD)
                kd_out.append(max(kd_fb, jc.kd_m_nms_rad[3] / _MILLI))
            return {
                "mode": "local_c1_emergency_brake",
                "phase": "local_c1_emergency_brake",
                "reason": "stop_generation_revoked_mid_segment",
                "authority_q16": 0,
                "q_des": q_out,
                "dq_des": dq_out,
                "tau_ff": [0.0] * n,
                "kp": [jc.kp_m_nm_rad[3] / _MILLI for jc in canonical_joints],
                "kd": kd_out,
            }
        kd_out = [max(kd_fb, jc.kd_m_nms_rad[3] / _MILLI) for jc in canonical_joints]
        return {
            "mode": "revoked_damped_hold",
            "phase": "revoked_damped_hold",
            "reason": "stop_generation_revoked",
            "authority_q16": 0,
            "q_des": [float(current_q[i]) if (current_q is not None and i < len(current_q)) else jc.tail_p_urad[5] / _URAD for i, jc in enumerate(canonical_joints)],
            "dq_des": [0.0] * n,
            "tau_ff": _hold_tau_ff(kd_out),
            "kp": [0.0] * n,
            "kd": kd_out,
        }

    if 0 <= el < active_dt_ns:
        s = float(el) / float(active_dt_ns)
        dur_s = float(active_dt_ns) / 1e9
        q_out, dq_out, tau_out, kp_out, kd_out = [], [], [], [], []
        for jc in canonical_joints:
            qp = [v / _URAD for v in jc.active_p_urad]
            tp = [v / _MILLI for v in jc.tau_ff_m_nm]
            kpk = [v / _MILLI for v in jc.kp_m_nm_rad]
            kdk = [v / _MILLI for v in jc.kd_m_nms_rad]
            qv, dqv = eval_bernstein5_and_deriv(qp, s, dur_s)
            tv, _ = eval_bernstein5_and_deriv(tp, s, dur_s)
            q_out.append(qv)
            dq_out.append(dqv)
            tau_out.append(tv)
            kp_out.append(eval_piecewise4(kpk, s))
            kd_out.append(eval_piecewise4(kdk, s))
        return {
            "mode": "active_bernstein_50ms",
            "phase": "active_bernstein_50ms",
            "reason": "ok",
            "s": round(s, 6),
            "authority_q16": int(authority_q16),
            "q_des": q_out,
            "dq_des": dq_out,
            "tau_ff": tau_out,
            "kp": kp_out,
            "kd": kd_out,
        }

    if active_dt_ns <= el < active_dt_ns + tail_dt_ns:
        s_t = float(el - active_dt_ns) / float(tail_dt_ns)
        dur_t = float(tail_dt_ns) / 1e9
        q_out, dq_out, kp_out, kd_out = [], [], [], []
        for jc in canonical_joints:
            tp_q = [v / _URAD for v in jc.tail_p_urad]
            qv, dqv = eval_bernstein5_and_deriv(tp_q, s_t, dur_t)
            q_out.append(qv)
            dq_out.append(dqv)
            kp_out.append(jc.kp_m_nm_rad[3] / _MILLI)
            kd_out.append(max(kd_fb, jc.kd_m_nms_rad[3] / _MILLI))
        return {
            "mode": "certified_braking_tail_200ms",
            "phase": "certified_braking_tail_200ms",
            "reason": "token_deadline_exceeded_riding_tail",
            "s": round(s_t, 6),
            "authority_q16": int(authority_q16),
            "q_des": q_out,
            "dq_des": dq_out,
            "tau_ff": [0.0] * n,
            "kp": kp_out,
            "kd": kd_out,
        }

    kp_hold = [jc.kp_m_nm_rad[3] / _MILLI for jc in canonical_joints]
    kd_hold = [max(kd_fb, jc.kd_m_nms_rad[3] / _MILLI) for jc in canonical_joints]
    return {
        "mode": "balanced_zero_vel_hold",
        "phase": "balanced_zero_vel_hold",
        "reason": "tail_completed_holding_pose",
        "s": 1.0,
        "authority_q16": int(authority_q16),
        "q_des": [jc.tail_p_urad[5] / _URAD for jc in canonical_joints],
        "dq_des": [0.0] * n,
        "tau_ff": _hold_tau_ff(kd_hold),
        "kp": kp_hold,
        "kd": kd_hold,
    }


def synthesize_c2_bernstein_token_from_targets(
    *,
    layout: ActionToken10kLayout,
    live_q: Sequence[float],
    live_dq: Sequence[float],
    target_q: Sequence[float],
    tau_ff: Optional[Sequence[float]] = None,
    kp: Optional[Sequence[float]] = None,
    kd: Optional[Sequence[float]] = None,
    tendon_pretension_n: Optional[Sequence[float]] = None,
    zero_tail_velocity: bool = True,
) -> List[float]:
    """Build a valid flat `N * C` (`10,000-D` or compact `3,200-D`) Bernstein action token matching live `(q, dq)`."""
    n = layout.n_actuators
    c = layout.coords_per_actuator
    dur_s = layout.token_duration_s
    tail_s = layout.tail_horizon_s
    out = [0.0] * (n * c)
    for j in range(n):
        q0 = float(live_q[j]) if j < len(live_q) else 0.0
        dq0 = float(live_dq[j]) if j < len(live_dq) else 0.0
        qt = float(target_q[j]) if j < len(target_q) else q0
        p0 = q0
        p1 = q0 + (dq0 * dur_s) / 5.0
        p2 = p1 + 0.35 * (qt - p1)
        p3 = qt - 0.15 * (qt - p1)
        p4 = qt
        p5 = qt
        v_end = 5.0 * (p5 - p4) / max(1e-9, dur_s)
        tp0 = p5
        tp1 = p5 + (v_end * tail_s) / 5.0
        tp2 = tp1
        tp3 = tp1
        tp4 = tp1
        tp5 = tp1 if zero_tail_velocity else (tp1 + 0.01)

        base = j * c
        out[base : base + 6] = [p0, p1, p2, p3, p4, p5]
        tff = float(tau_ff[j]) if tau_ff is not None and j < len(tau_ff) else 0.0
        out[base + 6 : base + 12] = [tff] * 6
        kpv = max(0.0, float(kp[j]) if kp is not None and j < len(kp) else 30.0)
        kdv = max(0.0, float(kd[j]) if kd is not None and j < len(kd) else 2.0)
        out[base + 12 : base + 16] = [kpv] * 4
        out[base + 16 : base + 20] = [kdv] * 4
        out[base + 20 : base + 26] = [tp0, tp1, tp2, tp3, tp4, tp5]
        tn = float(tendon_pretension_n[j]) if tendon_pretension_n is not None and j < len(tendon_pretension_n) else 10.0
        out[base + 26 : base + 32] = [20.0, 0.6, tn, 0.0, 1.0, 0.01][: max(0, c - 26)]
    return out


class HighDimActionTokenDecoder:
    """Decodes flat `10,000-D` / `3,200-D` or nested `[N][C]` continuous tokens."""

    def __init__(self, layout: Optional[ActionToken10kLayout] = None) -> None:
        self.layout = layout or ActionToken10kLayout()

    def decode(
        self,
        raw_token: Union[Sequence[float], Sequence[Sequence[float]]],
    ) -> Tuple[List[DecodedActuatorSpline], str]:
        """Parse and validate finiteness (and optional zero-padding of `[32..C)`) of an action token."""
        n = self.layout.n_actuators
        c = self.layout.coords_per_actuator
        flat: List[float]
        if raw_token and isinstance(raw_token[0], (list, tuple)):
            if len(raw_token) != n:
                raise ValueError(f"expected {n} actuator rows, got {len(raw_token)}")
            flat = []
            for row in raw_token:  # type: ignore[union-attr]
                if len(row) != c:
                    raise ValueError(f"expected {c} coords per actuator, got {len(row)}")
                flat.extend(float(x) for x in row)
        else:
            if len(raw_token) != n * c:
                raise ValueError(f"expected flat token len {n * c}, got {len(raw_token)}")
            flat = [float(x) for x in raw_token]  # type: ignore[arg-type]

        if any(not math.isfinite(x) for x in flat):
            raise ValueError("action token contains non-finite scalar")

        h = hashlib.sha256()
        for i in range(0, len(flat), 64):
            chunk = flat[i : i + 64]
            h.update(struct.pack(f"<{len(chunk)}d", *chunk))
        raw_digest = h.hexdigest()

        channels: List[DecodedActuatorSpline] = []
        for j in range(n):
            b = j * c
            if self.layout.strict_extension_zero and c > 32:
                for ext_i in range(b + 32, b + c):
                    if flat[ext_i] != 0.0:
                        raise ValueError(f"undeclared_nonzero_extension_coordinate:joint={j}:coord={ext_i - b}")
            q_p = tuple(flat[b : b + 6])
            tau_p = tuple(flat[b + 6 : b + 12])
            kp_k = tuple(max(0.0, flat[b + 12 + k]) for k in range(4))
            kd_k = tuple(max(0.0, flat[b + 16 + k]) for k in range(4))
            tail_p = tuple(flat[b + 20 : b + 26])
            aux = flat[b + 26 : b + 32]
            channels.append(
                DecodedActuatorSpline(
                    joint_index=j,
                    q_p=q_p,  # type: ignore[arg-type]
                    tau_ff_p=tau_p,  # type: ignore[arg-type]
                    kp_knots=kp_k,  # type: ignore[arg-type]
                    kd_knots=kd_k,  # type: ignore[arg-type]
                    tail_p=tail_p,  # type: ignore[arg-type]
                    f_normal_cap_n=aux[0] if len(aux) > 0 else 20.0,
                    mu_expected=aux[1] if len(aux) > 1 else 0.6,
                    tendon_pretension_n=aux[2] if len(aux) > 2 else 0.0,
                    contact_prob=aux[3] if len(aux) > 3 else 0.0,
                    thermal_weight=aux[4] if len(aux) > 4 else 1.0,
                    sigma_epistemic=aux[5] if len(aux) > 5 else 0.0,
                )
            )
        return channels, raw_digest


class BernsteinActionTokenArbiter:
    """Certifies `10,000-D` / `3,200-D` action tokens across BOTH active & braking-tail segments."""

    def __init__(
        self,
        *,
        layout: Optional[ActionToken10kLayout] = None,
        q_min: Sequence[float],
        q_max: Sequence[float],
        dq_max: Sequence[float],
        ddq_max: Optional[Sequence[float]] = None,
        tau_max: Optional[Sequence[float]] = None,
        kp_max: float = 500.0,
        kd_max: float = 50.0,
        c0_splice_tol_rad: float = 0.02,
        c1_splice_tol_rad_s: float = 0.5,
        join_c1_tol_rad_s: float = 0.001,
        fallback_kd: float = 2.0,
        damping_owner: str = "pd_kd_only",
    ) -> None:
        self.layout = layout or ActionToken10kLayout(n_actuators=len(q_min), coords_per_actuator=100)
        n = self.layout.n_actuators
        if len(q_min) != n or len(q_max) != n or len(dq_max) != n:
            raise ValueError(f"limits length must match layout.n_actuators={n}")
        self.q_min = [float(x) for x in q_min]
        self.q_max = [float(x) for x in q_max]
        self.dq_max = [float(x) for x in dq_max]
        self.ddq_max = [float(x) for x in ddq_max] if ddq_max is not None else [max(10.0, 25.0 * d) for d in self.dq_max]
        self.tau_max = [float(x) for x in tau_max] if tau_max is not None else [200.0] * n
        self.kp_max = max(0.0, float(kp_max))
        self.kd_max = max(0.0, float(kd_max))
        self.c0_splice_tol_rad = max(0.0, float(c0_splice_tol_rad))
        self.c1_splice_tol_rad_s = max(0.0, float(c1_splice_tol_rad_s))
        self.join_c1_tol_rad_s = max(0.0, float(join_c1_tol_rad_s))
        self.fallback_kd = max(0.0, float(fallback_kd))
        self.damping_owner = str(damping_owner or "pd_kd_only")
        self.decoder = HighDimActionTokenDecoder(self.layout)
        self._active_channels: Optional[List[DecodedActuatorSpline]] = None
        self._active_canonical: Optional[CanonicalCommand] = None
        self._last_witness: Optional[Dict[str, Any]] = None

    def commit_canonical_command(self, cmd: CanonicalCommand, witness: Optional[Dict[str, Any]] = None) -> None:
        """Atomically install an already-certified `CanonicalCommand` as active."""
        self._active_canonical = cmd
        self._active_channels = [jc.to_decoded_spline() for jc in cmd.joints]
        if witness is not None:
            self._last_witness = dict(witness)

    def admit_token(
        self,
        raw_token: Union[Sequence[float], Sequence[Sequence[float]]],
        *,
        live_q: Sequence[float],
        live_dq: Sequence[float],
        authority_scale_q16: int = Q16_ONE,
        semantic_digest: str = "",
        cam_frame_set_hash: str = "",
        use_native: bool = True,
        bridge: Optional[NativeRTCoreBridge] = None,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Decode, quantize inward once, and certify BOTH active & tail degree-5 Bernstein bounds."""
        n = self.layout.n_actuators
        if len(live_q) != n or len(live_dq) != n:
            return {"admitted": False, "verdict": 1, "reason": "live_state_dim_mismatch"}
        if any(not _is_finite(x) for x in live_q) or any(not _is_finite(x) for x in live_dq):
            return {"admitted": False, "verdict": 1, "reason": "live_state_non_finite"}
        if authority_scale_q16 <= 0 or authority_scale_q16 > Q16_ONE:
            return {"admitted": False, "verdict": 1, "reason": "invalid_authority_scale_q16"}

        try:
            channels, raw_digest = self.decoder.decode(raw_token)
        except (TypeError, ValueError) as exc:
            return {"admitted": False, "verdict": 1, "reason": f"decode_error:{exc}"}

        canon_cmd = quantize_decoded_splines_inward(
            channels,
            active_duration_ms=self.layout.token_duration_ms,
            tail_duration_ms=self.layout.tail_horizon_ms,
            authority_scale_q16=int(authority_scale_q16),
            damping_owner=self.damping_owner,
        )

        c0_urad = int(round(self.c0_splice_tol_rad * _URAD))
        c1_urad_s = int(round(self.c1_splice_tol_rad_s * _URAD))
        jc1_urad_s = int(round(self.join_c1_tol_rad_s * _URAD))
        kp_max_m = int(round(self.kp_max * _MILLI))
        kd_max_m = int(round(self.kd_max * _MILLI))
        max_hodograph_dq = 0
        for jc in canon_cmd.joints:
            j = jc.joint_index
            rc, allowed, m_dq, flags = eval_two_segment_bernstein5_channel_py(
                active_p_urad=jc.active_p_urad,
                tail_p_urad=jc.tail_p_urad,
                tau_ff_m_nm=jc.tau_ff_m_nm,
                kp_m_nm_rad=jc.kp_m_nm_rad,
                kd_m_nms_rad=jc.kd_m_nms_rad,
                live_q_urad=int(round(float(live_q[j]) * _URAD)),
                live_dq_urad_s=int(round(float(live_dq[j]) * _URAD)),
                q_min_urad=int(round(self.q_min[j] * _URAD)),
                q_max_urad=int(round(self.q_max[j] * _URAD)),
                dq_max_urad_s=int(round(self.dq_max[j] * _URAD)),
                ddq_max_urad_s2=int(round(self.ddq_max[j] * _URAD)),
                tau_max_m_nm=int(round(self.tau_max[j] * _MILLI)),
                kp_max_m_nm_rad=kp_max_m,
                kd_max_m_nms_rad=kd_max_m,
                c0_splice_tol_urad=c0_urad,
                c1_splice_tol_urad_s=c1_urad_s,
                join_c1_tol_urad_s=jc1_urad_s,
                active_duration_ms=self.layout.token_duration_ms,
                tail_duration_ms=self.layout.tail_horizon_ms,
                authority_scale_q16=int(authority_scale_q16),
                require_c2_join=self.layout.require_c2_join,
                use_native=use_native,
                bridge=bridge,
            )
            if m_dq > max_hodograph_dq:
                max_hodograph_dq = m_dq
            if not allowed:
                return {
                    "admitted": False,
                    "verdict": int(rc),
                    "reason": BERNSTEIN_VERDICT_REASONS.get(int(rc), f"bernstein_fault_{rc}"),
                    "failed_joint_index": int(j),
                    "flags": int(flags),
                    "raw_action_token_sha256": raw_digest,
                }

        spline_sha = canon_cmd.canonical_command_sha256()
        witness = {
            "schema": "vla-token-witness/2",
            "cam_frame_set_hash": str(cam_frame_set_hash),
            "semantic_bottleneck_digest": str(semantic_digest),
            "raw_action_token_sha256": raw_digest,
            "proposal_sha256": raw_digest,
            "canonical_command_sha256": spline_sha,
            "certified_spline_sha256": spline_sha,
            "units_schema": "urad_mnm_mnm_per_rad_mnms_per_rad",
            "authority_scale_q16": int(authority_scale_q16),
            "n_actuators": int(n),
            "token_dim": int(self.layout.total_dim),
            "token_duration_ms": int(self.layout.token_duration_ms),
            "tail_horizon_ms": int(self.layout.tail_horizon_ms),
            "damping_owner": self.damping_owner,
        }
        q_channels = [jc.to_decoded_spline() for jc in canon_cmd.joints]
        if not dry_run:
            self._active_canonical = canon_cmd
            self._active_channels = q_channels
            self._last_witness = witness
        return {
            "admitted": True,
            "verdict": 0,
            "reason": BERNSTEIN_VERDICT_REASONS[0],
            "n_actuators": int(n),
            "token_dim": int(self.layout.total_dim),
            "max_abs_hodograph_dq_rad_s": round(float(max_hodograph_dq) / _URAD, 6),
            "channels": q_channels,
            "canonical_command": canon_cmd,
            "vla_token_witness": witness,
        }

    def evaluate_1khz(
        self,
        elapsed_ns: int,
        *,
        current_dq: Optional[Sequence[float]] = None,
        current_q: Optional[Sequence[float]] = None,
        revoked: bool = False,
    ) -> Dict[str, Any]:
        """Sample certified canonical command via the shared `sample_canonical_command_1khz`."""
        n = self.layout.n_actuators
        if self._active_canonical is None:
            dq = list(current_dq) if current_dq is not None else [0.0] * n
            return {
                "mode": "balanced_zero_vel_hold",
                "phase": "balanced_zero_vel_hold",
                "q_des": [0.0] * n,
                "dq_des": [0.0] * n,
                "tau_ff": [-self.fallback_kd * float(dq[i]) for i in range(n)],
                "kp": [0.0] * n,
                "kd": [self.fallback_kd] * n,
            }
        return sample_canonical_command_1khz(
            self._active_canonical.joints,
            elapsed_ns=elapsed_ns,
            active_dt_ns=self._active_canonical.active_duration_ms * 1_000_000,
            tail_dt_ns=self._active_canonical.tail_duration_ms * 1_000_000,
            authority_q16=self._active_canonical.authority_scale_q16,
            fallback_kd_m_nms_rad=int(round(self.fallback_kd * _MILLI)),
            damping_owner=self._active_canonical.damping_owner,
            revoked=revoked,
            current_q=current_q,
            current_dq=current_dq,
            q_min=self.q_min,
            q_max=self.q_max,
        )


__all__ = [
    "ActionToken10kLayout",
    "BERNSTEIN_VERDICT_REASONS",
    "BernsteinActionTokenArbiter",
    "CanonicalCommand",
    "CanonicalJointCommand",
    "DecodedActuatorSpline",
    "HighDimActionTokenDecoder",
    "eval_bernstein5_and_deriv",
    "eval_piecewise4",
    "quantize_decoded_splines_inward",
    "sample_canonical_command_1khz",
    "synthesize_c2_bernstein_token_from_targets",
]
