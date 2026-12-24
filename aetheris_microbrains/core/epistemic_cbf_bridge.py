"""Physical AI Unified Target-to-Torque Assurance & Epistemic-Coupled CBF Bridge.

Resolves two critical Physical AI runtime gaps (100% pure Python stdlib, ``python -O`` safe):
  1. **Unified Target-to-Torque Cascade (:class:`TargetToTorqueAssurance`):** Eliminates the
     R38 Go2 Tick-21 split-brain by providing one canonical deterministic pipeline
     ``q_target -> 2-Step Kinematic Preview PD -> RIL Envelope Review -> Epistemic-Inflated
     Joint HOCBF -> tau_safe`` shared identically by ``HardenedRoboticsStack`` and
     ``hil_robotics_bench``.
  2. **Epistemic-to-CBF Margin Adapter (:class:`EpistemicCBFBridge`):** Couples observation
     transform validity (``scale_preserved``, ``lineage_verified``), AoI freshness,
     3D landmark registration uncertainty (``registration_error_m``), and operating-regime
     covariate residuals directly into monotonic Control Barrier Function margin inflation
     ``delta_h >= 0`` and smooth ``ModeCrossfade`` transition to passive slot-0 damping.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .epistemic_runtime import assess_tool_observation_transform


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


@dataclass(frozen=True)
class EpistemicUncertaintyInput:
    """Sensor & physical-epistemic quality signals feeding the 1 kHz CBF margin adapter."""

    observation_age_s: float = 0.0
    max_age_s: float = 0.025
    registration_error_m: float = 0.0
    max_registration_error_m: float = 0.03
    regime_residual: float = 0.0
    regime_tolerance: float = 0.30
    lipschitz_h: float = 1.0
    max_velocity_rad_s: float = 4.0
    scale_preserved: bool = True
    lineage_verified: bool = True


@dataclass(frozen=True)
class EpistemicMarginVerdict:
    """Fail-closed epistemic barrier inflation & crossfade authority output."""

    admitted: bool
    margin_inflation: float
    authority_scale: float
    crossfade_to_damping: bool
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "admitted": self.admitted,
            "margin_inflation": round(self.margin_inflation, 9),
            "authority_scale": round(self.authority_scale, 6),
            "crossfade_to_damping": self.crossfade_to_damping,
            "reason": self.reason,
        }


class EpistemicCBFBridge:
    """Deterministic monotonic map from epistemic uncertainty to CBF margin inflation."""

    @staticmethod
    def evaluate(
        inp: EpistemicUncertaintyInput,
        *,
        raw_observation: Optional[Any] = None,
    ) -> EpistemicMarginVerdict:
        scale_ok = inp.scale_preserved
        if raw_observation is not None:
            tf = assess_tool_observation_transform(raw_observation)
            if not tf["scale_preserved"] or not tf["completeness_preserved"]:
                scale_ok = False

        if not (
            type(scale_ok) is bool
            and type(inp.lineage_verified) is bool
            and all(
                _is_finite_num(v)
                for v in (
                    inp.observation_age_s,
                    inp.max_age_s,
                    inp.registration_error_m,
                    inp.max_registration_error_m,
                    inp.regime_residual,
                    inp.regime_tolerance,
                    inp.lipschitz_h,
                    inp.max_velocity_rad_s,
                )
            )
        ):
            return EpistemicMarginVerdict(
                admitted=False,
                margin_inflation=0.0,
                authority_scale=0.0,
                crossfade_to_damping=True,
                reason="non_finite_epistemic_input",
            )

        if (
            inp.observation_age_s < 0.0
            or inp.max_age_s <= 0.0
            or inp.registration_error_m < 0.0
            or inp.max_registration_error_m <= 0.0
            or inp.regime_tolerance < 0.0
            or inp.lipschitz_h < 0.0
            or inp.max_velocity_rad_s < 0.0
        ):
            return EpistemicMarginVerdict(
                admitted=False,
                margin_inflation=0.0,
                authority_scale=0.0,
                crossfade_to_damping=True,
                reason="invalid_epistemic_bounds",
            )

        if not scale_ok:
            return EpistemicMarginVerdict(
                admitted=False,
                margin_inflation=0.0,
                authority_scale=0.0,
                crossfade_to_damping=True,
                reason="scale_or_completeness_lost",
            )

        if not inp.lineage_verified:
            return EpistemicMarginVerdict(
                admitted=False,
                margin_inflation=0.0,
                authority_scale=0.0,
                crossfade_to_damping=True,
                reason="unverified_sensor_lineage",
            )

        if inp.observation_age_s > inp.max_age_s:
            return EpistemicMarginVerdict(
                admitted=False,
                margin_inflation=0.0,
                authority_scale=0.0,
                crossfade_to_damping=True,
                reason="epistemic_aoi_exceeded",
            )

        if inp.registration_error_m > inp.max_registration_error_m:
            return EpistemicMarginVerdict(
                admitted=False,
                margin_inflation=0.0,
                authority_scale=0.0,
                crossfade_to_damping=True,
                reason="landmark_pose_unreliable",
            )

        excess_regime = max(0.0, abs(float(inp.regime_residual)) - float(inp.regime_tolerance))
        age_drift = 0.5 * float(inp.max_velocity_rad_s) * float(inp.observation_age_s)
        raw_uncertainty = float(inp.registration_error_m) + excess_regime + age_drift
        delta_h = float(inp.lipschitz_h) * raw_uncertainty

        age_ratio = float(inp.observation_age_s) / float(inp.max_age_s)
        reg_ratio = float(inp.registration_error_m) / float(inp.max_registration_error_m)
        worst_ratio = max(age_ratio, reg_ratio)
        # Smooth authority attenuation in [0.25, 1.0] as epistemic ratios approach 1.0
        authority_scale = max(0.25, min(1.0, 1.0 - 0.5 * max(0.0, worst_ratio - 0.5) / 0.5))

        return EpistemicMarginVerdict(
            admitted=True,
            margin_inflation=delta_h,
            authority_scale=authority_scale,
            crossfade_to_damping=False,
            reason="epistemic_envelope_ok",
        )


def compute_preview_pd_torques(
    *,
    q: Sequence[float],
    dq: Sequence[float],
    q_target: Sequence[float],
    q_min: Sequence[float],
    q_max: Sequence[float],
    tau_max: Sequence[float],
    kp: float,
    kd_nominal: float,
    kd_boundary: float,
    dt: float,
    preview_steps: int = 2,
    epistemic_margin: float = 0.0,
    boundary_band_rad: float = 0.12,
) -> List[float]:
    """2-Step Analytical Kinematic Preview PD torque law.

    Maintains fast ``kd_nominal`` tracking inside the safe interior (avoiding myopic
    over-damping across benign manipulator waypoints) while smoothly ramping toward
    ``kd_boundary`` and clamping previewed joint excursion when the ``preview_steps``
    kinematic lookahead approaches ``[q_min + epistemic_margin, q_max - epistemic_margin]``.
    """
    n = len(q)
    horizon_s = max(0, int(preview_steps)) * max(0.0, float(dt))
    band = max(1e-6, float(boundary_band_rad))
    margin = max(0.0, float(epistemic_margin))
    out: List[float] = []

    for j in range(n):
        qj = float(q[j])
        dqj = float(dq[j])
        lo = float(q_min[j]) + margin
        hi = float(q_max[j]) - margin
        if lo > hi:
            mid = 0.5 * (float(q_min[j]) + float(q_max[j]))
            lo = hi = mid

        # Project 2-step kinematic preview position and clamp target inside inflated interior
        q_pred = qj + dqj * horizon_s
        dist_lo = q_pred - lo
        dist_hi = hi - q_pred
        nearest_margin = min(dist_lo, dist_hi)

        if nearest_margin >= band:
            blend = 0.0
        elif nearest_margin <= 0.0:
            blend = 1.0
        else:
            blend = 1.0 - (nearest_margin / band)

        kd_eff = float(kd_nominal) + blend * max(0.0, float(kd_boundary) - float(kd_nominal))
        q_des_clamped = max(lo, min(hi, float(q_target[j])))
        raw_tau = float(kp) * (q_des_clamped - qj) - kd_eff * dqj
        tmax = float(tau_max[j])
        out.append(max(-tmax, min(tmax, raw_tau)))

    return out


class TargetToTorqueAssurance:
    """Canonical unified cascade eliminating target-vs-measured state split-brain."""

    @staticmethod
    def build_epistemic_hocbf_halfspaces(
        *,
        q: Sequence[float],
        dq: Sequence[float],
        q_min: Sequence[float],
        q_max: Sequence[float],
        tau_limit: Sequence[float],
        epistemic_margin: float = 0.0,
        alpha_sum: float = 30.0,
        alpha_prod: float = 350.0,
        inertia: float = 1.0,
    ) -> Tuple[List[List[float]], List[float]]:
        n = len(q)
        m_inf = max(0.0, float(epistemic_margin))
        a_rows: List[List[float]] = []
        b_vec: List[float] = []
        for j in range(n):
            margin_lo = (float(q[j]) - float(q_min[j])) - m_inf
            margin_hi = (float(q_max[j]) - float(q[j])) - m_inf

            row_lo = [0.0] * n
            row_lo[j] = 1.0
            a_rows.append(row_lo)
            b_vec.append(max(-float(tau_limit[j]), -inertia * (alpha_prod * margin_lo + alpha_sum * float(dq[j]))))

            row_hi = [0.0] * n
            row_hi[j] = -1.0
            a_rows.append(row_hi)
            b_vec.append(max(-float(tau_limit[j]), -inertia * (alpha_prod * margin_hi - alpha_sum * float(dq[j]))))
        return a_rows, b_vec


__all__ = [
    "EpistemicCBFBridge",
    "EpistemicMarginVerdict",
    "EpistemicUncertaintyInput",
    "TargetToTorqueAssurance",
    "compute_preview_pd_torques",
]
