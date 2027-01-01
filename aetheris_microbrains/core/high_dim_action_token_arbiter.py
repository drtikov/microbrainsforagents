"""Structured `10,000-D` Action-Token Decoder & Degree-5 Bernstein Convex-Hull Arbiter (pure stdlib).

Implements `action-token-10k/1` mapping `20 Hz` (`50 ms`) high-dimensional continuous action
vectors (`N <= 128` electric actuators x `C <= 100` coords/actuator, default `100 x 100 = 10,000`)
into certified continuous-time `[0, 50 ms]` degree-5 Bernstein splines plus committed
`[50 ms, 250 ms]` zero-terminal-velocity braking tails for `1 kHz` servo execution.

Zero NumPy, zero bare `assert` statements (safe under `python -O`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .native_rt_bridge import eval_bernstein5_spline_channel_bounds_py

Q16_ONE = 65_536
_URAD = 1_000_000.0

BERNSTEIN_VERDICT_REASONS: Dict[int, str] = {
    0: "bernstein5_channel_certified",
    1: "invalid_spline_envelope",
    2: "c0_position_splice_discontinuity",
    3: "c1_velocity_splice_discontinuity",
    4: "bernstein_convex_hull_position_violation",
    5: "bernstein_hodograph_velocity_violation",
    6: "bernstein_hodograph_acceleration_violation",
    7: "safe_stop_tail_nonzero_terminal_or_oob",
}


def _is_finite(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def eval_bernstein5_and_deriv(p: Sequence[float], s: float, duration_s: float) -> Tuple[float, float]:
    """Evaluate exact degree-5 Bernstein position `q(s)` and derivative `dq/dt(s)` on `s in [0, 1]`."""
    sv = max(0.0, min(1.0, float(s)))
    omt = 1.0 - sv
    # De Casteljau on degree-5 yields both q(s) and hodograph derivative at level 1.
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
    """Canonical per-actuator slice geometry for `action-token-10k/1`."""

    n_actuators: int = 100
    coords_per_actuator: int = 100
    token_duration_ms: int = 50
    tail_horizon_ms: int = 200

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
    """Build a valid flat `N * C` (default `10,000-D`) Bernstein action token matching live `(q, dq)`."""
    n = layout.n_actuators
    c = layout.coords_per_actuator
    dur_s = layout.token_duration_s
    tail_s = layout.tail_horizon_s
    out = [0.0] * (n * c)
    for j in range(n):
        q0 = float(live_q[j]) if j < len(live_q) else 0.0
        dq0 = float(live_dq[j]) if j < len(live_dq) else 0.0
        qt = float(target_q[j]) if j < len(target_q) else q0
        # Match C1 onset velocity: dq(0) = 5 * (P1 - P0) / dur_s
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
    """Decodes flat `10,000-D` or nested `[N][C]` continuous tokens into `DecodedActuatorSpline`s."""

    def __init__(self, layout: Optional[ActionToken10kLayout] = None) -> None:
        self.layout = layout or ActionToken10kLayout()

    def decode(
        self,
        raw_token: Union[Sequence[float], Sequence[Sequence[float]]],
    ) -> Tuple[List[DecodedActuatorSpline], str]:
        """Parse and validate finiteness of an `action-token-10k/1` payload."""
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
    """Certifies `10,000-D` continuous action tokens and samples them smoothly at `1 kHz`."""

    def __init__(
        self,
        *,
        layout: Optional[ActionToken10kLayout] = None,
        q_min: Sequence[float],
        q_max: Sequence[float],
        dq_max: Sequence[float],
        ddq_max: Optional[Sequence[float]] = None,
        c0_splice_tol_rad: float = 0.02,
        c1_splice_tol_rad_s: float = 0.5,
        fallback_kd: float = 2.0,
    ) -> None:
        self.layout = layout or ActionToken10kLayout(n_actuators=len(q_min), coords_per_actuator=100)
        n = self.layout.n_actuators
        if len(q_min) != n or len(q_max) != n or len(dq_max) != n:
            raise ValueError(f"limits length must match layout.n_actuators={n}")
        self.q_min = [float(x) for x in q_min]
        self.q_max = [float(x) for x in q_max]
        self.dq_max = [float(x) for x in dq_max]
        self.ddq_max = [float(x) for x in ddq_max] if ddq_max is not None else [max(10.0, 25.0 * d) for d in self.dq_max]
        self.c0_splice_tol_rad = max(0.0, float(c0_splice_tol_rad))
        self.c1_splice_tol_rad_s = max(0.0, float(c1_splice_tol_rad_s))
        self.fallback_kd = max(0.0, float(fallback_kd))
        self.decoder = HighDimActionTokenDecoder(self.layout)
        self._active_channels: Optional[List[DecodedActuatorSpline]] = None
        self._last_witness: Optional[Dict[str, Any]] = None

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
    ) -> Dict[str, Any]:
        """Decode and formally certify every actuator channel's `[0, 50 ms]` Bernstein bounds."""
        n = self.layout.n_actuators
        if len(live_q) != n or len(live_dq) != n:
            return {"admitted": False, "verdict": 1, "reason": "live_state_dim_mismatch"}
        if authority_scale_q16 <= 0 or authority_scale_q16 > Q16_ONE:
            return {"admitted": False, "verdict": 1, "reason": "invalid_authority_scale_q16"}

        try:
            channels, raw_digest = self.decoder.decode(raw_token)
        except (TypeError, ValueError) as exc:
            return {"admitted": False, "verdict": 1, "reason": f"decode_error:{exc}"}

        c0_urad = int(round(self.c0_splice_tol_rad * _URAD))
        c1_urad_s = int(round(self.c1_splice_tol_rad_s * _URAD))
        max_hodograph_dq = 0
        for ch in channels:
            j = ch.joint_index
            p_urad = [int(round(v * _URAD)) for v in ch.q_p]
            tp4_urad = int(round(ch.tail_p[4] * _URAD))
            tp5_urad = int(round(ch.tail_p[5] * _URAD))
            rc, allowed, m_dq, flags = eval_bernstein5_spline_channel_bounds_py(
                p_urad=p_urad,
                tail_p4_urad=tp4_urad,
                tail_p5_urad=tp5_urad,
                live_q_urad=int(round(float(live_q[j]) * _URAD)),
                live_dq_urad_s=int(round(float(live_dq[j]) * _URAD)),
                q_min_urad=int(round(self.q_min[j] * _URAD)),
                q_max_urad=int(round(self.q_max[j] * _URAD)),
                dq_max_urad_s=int(round(self.dq_max[j] * _URAD)),
                ddq_max_urad_s2=int(round(self.ddq_max[j] * _URAD)),
                c0_splice_tol_urad=c0_urad,
                c1_splice_tol_urad_s=c1_urad_s,
                duration_ms=self.layout.token_duration_ms,
                authority_scale_q16=int(authority_scale_q16),
                use_native=use_native,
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

        self._active_channels = channels
        spline_sha = hashlib.sha256(
            json.dumps(
                [[round(x, 6) for x in ch.q_p + ch.tail_p] for ch in channels],
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        witness = {
            "schema": "vla-token-witness/1",
            "cam_frame_set_hash": str(cam_frame_set_hash),
            "semantic_bottleneck_digest": str(semantic_digest),
            "raw_action_token_sha256": raw_digest,
            "certified_spline_sha256": spline_sha,
            "authority_scale_q16": int(authority_scale_q16),
            "n_actuators": int(n),
            "token_dim": int(self.layout.total_dim),
            "token_duration_ms": int(self.layout.token_duration_ms),
            "tail_horizon_ms": int(self.layout.tail_horizon_ms),
        }
        self._last_witness = witness
        return {
            "admitted": True,
            "verdict": 0,
            "reason": BERNSTEIN_VERDICT_REASONS[0],
            "n_actuators": int(n),
            "token_dim": int(self.layout.total_dim),
            "max_abs_hodograph_dq_rad_s": round(float(max_hodograph_dq) / _URAD, 6),
            "channels": channels,
            "vla_token_witness": witness,
        }

    def evaluate_1khz(
        self,
        elapsed_ns: int,
        *,
        current_dq: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Sample certified degree-5 Bernstein splines or committed braking tail at `1 kHz`."""
        n = self.layout.n_actuators
        if self._active_channels is None:
            dq = list(current_dq) if current_dq is not None else [0.0] * n
            return {
                "phase": "balanced_zero_vel_hold",
                "q_des": [0.0] * n,
                "dq_des": [0.0] * n,
                "tau_ff": [-self.fallback_kd * float(dq[i]) for i in range(n)],
                "kp": [0.0] * n,
                "kd": [self.fallback_kd] * n,
            }
        active_ns = self.layout.token_duration_ms * 1_000_000
        tail_ns = self.layout.tail_horizon_ms * 1_000_000
        el = int(elapsed_ns)
        if 0 <= el < active_ns:
            s = float(el) / float(active_ns)
            q_out: List[float] = []
            dq_out: List[float] = []
            tau_out: List[float] = []
            kp_out: List[float] = []
            kd_out: List[float] = []
            for ch in self._active_channels:
                qv, dqv = eval_bernstein5_and_deriv(ch.q_p, s, self.layout.token_duration_s)
                tv, _ = eval_bernstein5_and_deriv(ch.tau_ff_p, s, self.layout.token_duration_s)
                q_out.append(qv)
                dq_out.append(dqv)
                tau_out.append(tv)
                kp_out.append(eval_piecewise4(ch.kp_knots, s))
                kd_out.append(eval_piecewise4(ch.kd_knots, s))
            return {
                "phase": "active_bernstein_50ms",
                "s": round(s, 6),
                "q_des": q_out,
                "dq_des": dq_out,
                "tau_ff": tau_out,
                "kp": kp_out,
                "kd": kd_out,
            }
        if active_ns <= el < active_ns + tail_ns:
            s_t = float(el - active_ns) / float(tail_ns)
            q_out = []
            dq_out = []
            for ch in self._active_channels:
                qv, dqv = eval_bernstein5_and_deriv(ch.tail_p, s_t, self.layout.tail_horizon_s)
                q_out.append(qv)
                dq_out.append(dqv)
            return {
                "phase": "certified_braking_tail_200ms",
                "s": round(s_t, 6),
                "q_des": q_out,
                "dq_des": dq_out,
                "tau_ff": [0.0] * n,
                "kp": [ch.kp_knots[3] for ch in self._active_channels],
                "kd": [max(self.fallback_kd, ch.kd_knots[3]) for ch in self._active_channels],
            }
        return {
            "phase": "balanced_zero_vel_hold",
            "s": 1.0,
            "q_des": [ch.tail_p[5] for ch in self._active_channels],
            "dq_des": [0.0] * n,
            "tau_ff": [0.0] * n,
            "kp": [ch.kp_knots[3] for ch in self._active_channels],
            "kd": [max(self.fallback_kd, ch.kd_knots[3]) for ch in self._active_channels],
        }


__all__ = [
    "ActionToken10kLayout",
    "BERNSTEIN_VERDICT_REASONS",
    "BernsteinActionTokenArbiter",
    "DecodedActuatorSpline",
    "HighDimActionTokenDecoder",
    "eval_bernstein5_and_deriv",
    "eval_piecewise4",
    "synthesize_c2_bernstein_token_from_targets",
]
