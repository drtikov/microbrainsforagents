"""Tier-0 Numerical PDE Stability (CFL / Von Neumann / Peclet), Roache GCI & Symplectic Drift Auditor.

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe
under ``python -O``). Prevents AI scientists from mistaking numerical solver
blowup, dispersion, under-resolved meshes, or secular integrator drift for
physical discoveries.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

_EXPLICIT_SCHEMES: frozenset[str] = frozenset({
    "explicit_euler",
    "ftcs",
    "leapfrog",
    "lax_friedrichs",
    "lax_wendroff",
    "rk4",
    "upwind_explicit",
})

_DEFAULT_CFL_LIMITS: Dict[str, float] = {
    "explicit_euler": 1.0,
    "ftcs": 1.0,
    "leapfrog": 1.0,
    "lax_friedrichs": 1.0,
    "lax_wendroff": 1.0,
    "rk4": 1.0,
    "upwind_explicit": 1.0,
}


def _is_finite(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _req_finite(val: Any, label: str) -> float:
    if not _is_finite(val):
        raise ValueError(f"{label} must be a finite number")
    return float(val)


def _req_pos(val: Any, label: str) -> float:
    f = _req_finite(val, label)
    if f <= 0.0:
        raise ValueError(f"{label} must be > 0")
    return f


def _req_nonneg(val: Any, label: str) -> float:
    f = _req_finite(val, label)
    if f < 0.0:
        raise ValueError(f"{label} must be >= 0")
    return f


class DiscretizationStabilityAuditor:
    """Audits explicit/implicit PDE discretizations for CFL, Von Neumann, and Peclet artifacts."""

    @staticmethod
    def audit_pde_discretization(
        *,
        scheme: str,
        dt: float,
        grid_spacings: Sequence[float],
        advection_velocities: Sequence[float] = (),
        diffusivity: float = 0.0,
        wave_speed: float = 0.0,
        cfl_limit: Optional[float] = None,
        advection_discretization: str = "upwind",
    ) -> Dict[str, Any]:
        sch = str(scheme or "").strip().lower()
        adv_disc = str(advection_discretization or "upwind").strip().lower()
        try:
            dt_f = _req_pos(dt, "dt")
            nu = _req_nonneg(diffusivity, "diffusivity")
            c_w = _req_nonneg(wave_speed, "wave_speed")
            if not isinstance(grid_spacings, Sequence) or isinstance(grid_spacings, (str, bytes)) or not grid_spacings:
                raise ValueError("grid_spacings must be a non-empty sequence")
            dxs = [_req_pos(dx, f"grid_spacings[{i}]") for i, dx in enumerate(grid_spacings)]
            if advection_velocities:
                if len(advection_velocities) != len(dxs):
                    raise ValueError("advection_velocities length must match grid_spacings length")
                vels = [abs(_req_finite(v, f"advection_velocities[{i}]")) for i, v in enumerate(advection_velocities)]
            else:
                vels = [0.0] * len(dxs)
            c_max = _req_pos(cfl_limit, "cfl_limit") if cfl_limit is not None else _DEFAULT_CFL_LIMITS.get(sch, 1.0)
        except ValueError as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_pde_param:{exc}"}

        courant = dt_f * sum((v + c_w) / dx for v, dx in zip(vels, dxs))
        fourier = nu * dt_f * sum(1.0 / (dx * dx) for dx in dxs) if nu > 0.0 else 0.0
        peclet = max((v * dx) / nu for v, dx in zip(vels, dxs)) if nu > 0.0 else (math.inf if any(v > 0.0 for v in vels) else 0.0)

        is_explicit = sch in _EXPLICIT_SCHEMES or "explicit" in sch
        if is_explicit and courant > c_max:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "cfl_advection_instability_artifact",
                "courant": round(courant, 6),
                "cfl_limit": round(c_max, 6),
                "fourier": round(fourier, 6),
            }

        if is_explicit and fourier > 0.5:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "von_neumann_diffusion_instability_artifact",
                "courant": round(courant, 6),
                "fourier": round(fourier, 6),
                "fourier_limit": 0.5,
            }

        if adv_disc == "central" and nu > 0.0 and peclet > 2.0:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "cell_peclet_spurious_oscillation_risk",
                "cell_peclet": round(peclet, 6),
                "peclet_limit": 2.0,
                "recommended_discretization": "upwind_or_weno",
            }

        return {
            "ok": True,
            "decision": "allow",
            "reason": "pde_discretization_stable",
            "courant": round(courant, 6),
            "fourier": round(fourier, 6),
            "cell_peclet": round(peclet, 6) if math.isfinite(peclet) else None,
        }


class GridConvergenceGCIAndInvariantAuditor:
    """Roache 3-grid Richardson GCI convergence gate & symplectic invariant drift firewall."""

    @staticmethod
    def audit_grid_convergence(
        *,
        f_coarse: float,
        f_medium: float,
        f_fine: float,
        refinement_ratio: float,
        formal_order: float = 2.0,
        claimed_effect_delta: Optional[float] = None,
        safety_factor: float = 1.25,
        claim_tier: str = "publication",
    ) -> Dict[str, Any]:
        try:
            f3 = _req_finite(f_coarse, "f_coarse")
            f2 = _req_finite(f_medium, "f_medium")
            f1 = _req_finite(f_fine, "f_fine")
            r = _req_pos(refinement_ratio, "refinement_ratio")
            p_formal = _req_pos(formal_order, "formal_order")
            fs = _req_pos(safety_factor, "safety_factor")
            delta_claim = abs(_req_finite(claimed_effect_delta, "claimed_effect_delta")) if claimed_effect_delta is not None else None
        except ValueError as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_gci_param:{exc}"}

        if r <= 1.0:
            return {"ok": False, "decision": "deny", "reason": "invalid_gci_param:refinement_ratio<=1"}

        e32 = f3 - f2
        e21 = f2 - f1

        # Exact flat convergence (zero change across all three grids)
        if abs(e32) <= 1e-15 and abs(e21) <= 1e-15:
            return {
                "ok": True,
                "decision": "allow",
                "reason": "grid_converged_exact",
                "observed_order": p_formal,
                "gci_fine": 0.0,
                "richardson_extrapolate": f1,
                "oscillatory": False,
            }

        if abs(e21) >= abs(e32):
            return {
                "ok": False,
                "decision": "deny",
                "reason": "mesh_refinement_divergent",
                "e32": round(e32, 9),
                "e21": round(e21, 9),
            }

        oscillatory = (e32 * e21) < 0.0
        if abs(e21) <= 1e-15:
            p_obs = p_formal
        else:
            p_obs = math.log(abs(e32 / e21)) / math.log(r)
        p_eff = max(0.5, min(p_obs, p_formal * 2.0))
        denom = (r ** p_eff) - 1.0
        f_ext = f1 + (f1 - f2) / denom
        scale = max(abs(f1), 1e-12)
        gci_fine = (fs * abs(e21)) / (scale * denom)
        gci_abs = gci_fine * scale

        if delta_claim is not None and delta_claim <= gci_abs:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "effect_buried_in_discretization_gci",
                "observed_order": round(p_obs, 4),
                "gci_fine": round(gci_fine, 6),
                "gci_abs": round(gci_abs, 9),
                "claimed_effect_delta": round(delta_claim, 9),
                "oscillatory": oscillatory,
            }

        return {
            "ok": True,
            "decision": "allow",
            "reason": "grid_convergence_verified",
            "observed_order": round(p_obs, 4),
            "gci_fine": round(gci_fine, 6),
            "gci_abs": round(gci_abs, 9),
            "richardson_extrapolate": round(f_ext, 9),
            "oscillatory": oscillatory,
            "claim_tier": str(claim_tier or "publication"),
        }

    @staticmethod
    def audit_invariant_drift(
        *,
        series: Sequence[float],
        abs_tol: float = 1e-6,
        rel_tol: float = 1e-3,
        invariant_name: str = "hamiltonian",
    ) -> Dict[str, Any]:
        try:
            a_tol = _req_nonneg(abs_tol, "abs_tol")
            r_tol = _req_nonneg(rel_tol, "rel_tol")
            if not isinstance(series, Sequence) or isinstance(series, (str, bytes)) or len(series) < 2:
                raise ValueError("series must contain at least 2 finite samples")
            vals = [_req_finite(v, f"series[{i}]") for i, v in enumerate(series)]
        except ValueError as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_invariant_param:{exc}"}

        i0 = vals[0]
        max_drift = max(abs(v - i0) for v in vals[1:])
        allowed = a_tol + r_tol * abs(i0)
        if max_drift > allowed:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "secular_conservation_drift_violation",
                "invariant_name": str(invariant_name),
                "max_drift": round(max_drift, 10),
                "allowed_drift": round(allowed, 10),
            }

        return {
            "ok": True,
            "decision": "allow",
            "reason": "conservation_invariant_preserved",
            "invariant_name": str(invariant_name),
            "max_drift": round(max_drift, 10),
            "allowed_drift": round(allowed, 10),
        }
