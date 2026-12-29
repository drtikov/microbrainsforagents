"""Generalized Momentum Observer (GMO), upstream link-impact detector, and 6-state
Hybrid Contact-Mode Reflex Automaton (pure stdlib).

Mirrors `rust/aetheris-rt-core/src/momentum_contact_reflex.rs` with zero bare `assert`s.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence


class ContactReflexMode:
    FREE_SPACE = "free_space"
    GUARDED_APPROACH = "guarded_approach"
    COMPLIANT_CONTACT = "compliant_contact"
    SEATED_DWELL = "seated_dwell"
    JAM_RETRACTION = "jam_retraction"
    IMPACT_SAFE_HOLD = "impact_safe_hold"


class GeneralizedMomentumObserver:
    """Multi-DoF discrete De Luca Generalized Momentum Observer without acceleration differentiation."""

    def __init__(self, n_dof: int, *, gain_per_s: float = 20.0) -> None:
        if isinstance(n_dof, bool) or not isinstance(n_dof, int) or n_dof < 1:
            raise ValueError("n_dof must be a positive integer")
        if isinstance(gain_per_s, bool) or not math.isfinite(float(gain_per_s)) or float(gain_per_s) <= 0.0:
            raise ValueError("gain_per_s must be positive and finite")
        self.n_dof = n_dof
        self.gain_per_s = float(gain_per_s)
        self._initialized = False
        self._p0: List[float] = [0.0] * n_dof
        self._integral: List[float] = [0.0] * n_dof
        self._residual: List[float] = [0.0] * n_dof

    def step(
        self,
        *,
        momentum: Sequence[float],
        tau_motor: Sequence[float],
        dynamic_bias: Sequence[float],
        dt_s: float,
    ) -> List[float]:
        if len(momentum) != self.n_dof or len(tau_motor) != self.n_dof or len(dynamic_bias) != self.n_dof:
            raise ValueError("GMO input vector length mismatch")
        if isinstance(dt_s, bool) or not math.isfinite(float(dt_s)) or float(dt_s) <= 0.0:
            raise ValueError("dt_s must be positive and finite")
        vals = [*momentum, *tau_motor, *dynamic_bias]
        if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in vals):
            raise ValueError("non-finite GMO input")

        if not self._initialized:
            self._initialized = True
            self._p0 = [float(x) for x in momentum]
            self._integral = [0.0] * self.n_dof
            self._residual = [0.0] * self.n_dof
            return list(self._residual)

        dt = float(dt_s)
        k_o = self.gain_per_s
        for j in range(self.n_dof):
            integrand = float(tau_motor[j]) + float(dynamic_bias[j]) + self._residual[j]
            self._integral[j] += integrand * dt
            self._residual[j] = k_o * (float(momentum[j]) - self._p0[j] - self._integral[j])
        return list(self._residual)


def detect_upstream_link_impact(
    *,
    gmo_residual_nm: float,
    wrist_ft_projected_nm: float = 0.0,
    has_wrist_ft: bool = True,
    impact_threshold_nm: float = 5.0,
) -> Dict[str, Any]:
    """Catch link-body collisions upstream of a wrist F/T sensor (or sensorless when absent)."""
    if (
        any(isinstance(v, bool) or not math.isfinite(float(v)) for v in (gmo_residual_nm, wrist_ft_projected_nm, impact_threshold_nm))
        or float(impact_threshold_nm) <= 0.0
    ):
        return {"impact_detected": True, "discrepancy_nm": math.inf, "reason": "invalid_impact_input"}
    disc = float(gmo_residual_nm) - float(wrist_ft_projected_nm) if has_wrist_ft else float(gmo_residual_nm)
    hit = abs(disc) >= float(impact_threshold_nm)
    return {
        "impact_detected": hit,
        "discrepancy_nm": round(abs(disc), 6),
        "reason": "upstream_link_impact" if hit else "ok",
    }


class HybridContactModeAutomaton:
    """6-state contact-mode reflex automaton with <5ms jam retraction and passivity gating."""

    def __init__(
        self,
        *,
        unexpected_force_n: float = 2.0,
        contact_onset_n: float = 0.5,
        jam_force_n: float = 5.0,
        max_contact_force_n: float = 12.0,
        settled_force_n: float = 1.5,
        stall_progress_m: float = 0.0005,
        max_wedge_nm: float = 3.0,
        target_tol_m: float = 0.001,
        required_dwell_ticks: int = 3,
        passivity_energy_j: float = 5.0,
    ) -> None:
        self.unexpected_force_n = float(unexpected_force_n)
        self.contact_onset_n = float(contact_onset_n)
        self.jam_force_n = float(jam_force_n)
        self.max_contact_force_n = float(max_contact_force_n)
        self.settled_force_n = float(settled_force_n)
        self.stall_progress_m = float(stall_progress_m)
        self.max_wedge_nm = float(max_wedge_nm)
        self.target_tol_m = float(target_tol_m)
        self.required_dwell_ticks = max(1, int(required_dwell_ticks))
        self.passivity_energy_j = float(passivity_energy_j)

        self.mode = ContactReflexMode.FREE_SPACE
        self.dwell_ticks = 0
        self.retract_ticks = 0

    def reset_authenticated(self, auth_ok: bool) -> bool:
        if auth_ok is not True:
            return False
        self.mode = ContactReflexMode.FREE_SPACE
        self.dwell_ticks = 0
        self.retract_ticks = 0
        return True

    def step(
        self,
        *,
        normal_force_n: float,
        lateral_wedge_nm: float = 0.0,
        progress_m: float = 0.001,
        depth_error_m: float = 0.01,
        contact_intent_authorized: bool = True,
        passivity_draw_j: float = 0.0,
        gmo_residual_nm: float = 0.0,
        wrist_ft_projected_nm: float = 0.0,
        has_wrist_ft: bool = True,
        upstream_impact_threshold_nm: float = 5.0,
        allow_retry: bool = False,
        macaroon_max_force_n: Optional[float] = None,
    ) -> Dict[str, Any]:
        if self.mode == ContactReflexMode.IMPACT_SAFE_HOLD:
            return {"mode": self.mode, "authority_scale": 0.0, "reason": "latched_safe_hold"}

        eff_max_force = self.max_contact_force_n
        if macaroon_max_force_n is not None:
            eff_max_force = min(eff_max_force, float(macaroon_max_force_n))

        self.passivity_energy_j = max(0.0, self.passivity_energy_j - max(0.0, float(passivity_draw_j)))
        passivity_ok = self.passivity_energy_j > 0.0

        impact = detect_upstream_link_impact(
            gmo_residual_nm=gmo_residual_nm,
            wrist_ft_projected_nm=wrist_ft_projected_nm,
            has_wrist_ft=has_wrist_ft,
            impact_threshold_nm=upstream_impact_threshold_nm,
        )
        if impact["impact_detected"]:
            self.mode = ContactReflexMode.IMPACT_SAFE_HOLD
            self.dwell_ticks = 0
            return {"mode": self.mode, "authority_scale": 0.0, "reason": impact["reason"]}

        fn = float(normal_force_n)
        if self.mode == ContactReflexMode.FREE_SPACE:
            if fn > self.unexpected_force_n:
                self.mode = ContactReflexMode.IMPACT_SAFE_HOLD
                return {"mode": self.mode, "authority_scale": 0.0, "reason": "unexpected_free_space_contact"}
            if contact_intent_authorized:
                self.mode = ContactReflexMode.GUARDED_APPROACH
                return {"mode": self.mode, "authority_scale": 0.3, "reason": "contact_intent_authorized"}
            return {"mode": self.mode, "authority_scale": 1.0, "reason": "ok"}

        if self.mode == ContactReflexMode.GUARDED_APPROACH:
            if fn > eff_max_force:
                self.mode = ContactReflexMode.IMPACT_SAFE_HOLD
                return {"mode": self.mode, "authority_scale": 0.0, "reason": "approach_over_force"}
            if fn >= self.contact_onset_n:
                self.mode = ContactReflexMode.COMPLIANT_CONTACT
                return {"mode": self.mode, "authority_scale": 1.0, "reason": "contact_onset"}
            return {"mode": self.mode, "authority_scale": 0.3, "reason": "approaching"}

        if self.mode == ContactReflexMode.COMPLIANT_CONTACT:
            if not passivity_ok or fn > eff_max_force:
                self.mode = ContactReflexMode.IMPACT_SAFE_HOLD
                self.dwell_ticks = 0
                return {
                    "mode": self.mode,
                    "authority_scale": 0.0,
                    "reason": "passivity_depleted" if not passivity_ok else "contact_force_cap_breach",
                }
            axial_jam = fn >= self.jam_force_n and abs(float(progress_m)) <= self.stall_progress_m
            wedge_jam = abs(float(lateral_wedge_nm)) >= self.max_wedge_nm
            if axial_jam or wedge_jam:
                self.mode = ContactReflexMode.JAM_RETRACTION
                self.retract_ticks = 1
                self.dwell_ticks = 0
                return {
                    "mode": self.mode,
                    "authority_scale": -0.5,
                    "reason": "axial_jam_retraction" if axial_jam else "lateral_wedge_retraction",
                }
            if abs(float(depth_error_m)) <= self.target_tol_m and fn <= self.settled_force_n:
                self.dwell_ticks += 1
                if self.dwell_ticks >= self.required_dwell_ticks:
                    self.mode = ContactReflexMode.SEATED_DWELL
                    return {"mode": self.mode, "authority_scale": 0.0, "reason": "seated_dwell_verified"}
            else:
                self.dwell_ticks = 0
            return {"mode": self.mode, "authority_scale": 1.0, "reason": "compliant_tracking"}

        if self.mode == ContactReflexMode.JAM_RETRACTION:
            self.retract_ticks += 1
            if fn > self.contact_onset_n:
                return {"mode": self.mode, "authority_scale": -0.5, "reason": "relieving_jam_force"}
            if allow_retry:
                self.mode = ContactReflexMode.GUARDED_APPROACH
                return {"mode": self.mode, "authority_scale": 0.3, "reason": "retry_guarded_approach"}
            self.mode = ContactReflexMode.IMPACT_SAFE_HOLD
            return {"mode": self.mode, "authority_scale": 0.0, "reason": "jam_retracted_to_safe_hold"}

        return {"mode": self.mode, "authority_scale": 0.0, "reason": "terminal_hold"}
