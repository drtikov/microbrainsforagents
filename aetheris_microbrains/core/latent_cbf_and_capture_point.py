"""Delay/Drift-Tube Coupled Capture-Point (`DCM`) Viability & Lipschitz Latent World-Model CBF.

Pure-stdlib Tier-0 bridge to `#![no_std]` Rust (`0x003E_0001`):
  1. `compute_delay_drift_tracking_tube(...)` — inflates kinematic tracking bounds with live
     VLA inference latency and Ville conformal `e`-process drift scale `tube_scale_q16`.
  2. `CapturePointSupportPolygonSpec` + `CapturePointState` — verifies humanoid Capture Point
     `xi = c + dc / omega_0` lies strictly inside the drift-shrunk CCW convex foot support polygon
     at both active-to-tail join (`50 ms`) and tail rest (`250 ms`).
  3. `LipschitzLatentCBFSpec` + `LatentTransitionPacket` — enforces discrete-time conformal-robust
     latent world-model CBF invariance over typed `VISUAL_BOTTLENECK_LATENT` vectors.

Zero NumPy, zero external dependencies, zero bare ``assert`` statements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

from .native_rt_bridge import (
    eval_capture_point_convex_polygon_viability_py,
    eval_lipschitz_latent_cbf_step_py,
)
from .vector_space_contract import VectorSpaceDescriptor

Q16_ONE = 65_536


def compute_delay_drift_tracking_tube(
    base_err_urad: int,
    base_vel_err_urad_s: int,
    *,
    elapsed_delay_ns: int,
    max_live_abs_dq_urad_s: int,
    max_ddq_urad_s2: int,
    tube_scale_q16: int = Q16_ONE,
) -> Tuple[int, int]:
    """Compute delay- and conformal-drift-inflated `(tracking_err_urad, vel_err_urad_s)`."""
    ts = max(Q16_ONE, int(tube_scale_q16))
    dt_ns = max(0, int(elapsed_delay_ns))
    base_e = max(0, int(base_err_urad))
    base_ve = max(0, int(base_vel_err_urad_s))
    v_abs = max(0, int(max_live_abs_dq_urad_s))
    a_abs = max(0, int(max_ddq_urad_s2))

    # Scaled baseline error + v * dt + 0.5 * a * dt^2 (all exact integer arithmetic).
    scaled_e = (base_e * ts + (Q16_ONE - 1)) // Q16_ONE
    v_term = (v_abs * dt_ns) // 1_000_000_000
    a_term = (a_abs * dt_ns * dt_ns) // (2 * 1_000_000_000_000_000_000)
    scaled_ve = (base_ve * ts + (Q16_ONE - 1)) // Q16_ONE + (a_abs * dt_ns) // 1_000_000_000
    return (scaled_e + v_term + a_term, scaled_ve)


@dataclass(frozen=True)
class CapturePointSupportPolygonSpec:
    """CCW convex foot support polygon (`3..=8` vertices in millimeters) and nominal margin."""

    vertices_mm: Tuple[Tuple[int, int], ...]
    base_margin_mm: int = 15

    def __post_init__(self) -> None:
        if not (3 <= len(self.vertices_mm) <= 8):
            raise ValueError("support polygon must have 3..=8 CCW vertices")
        if int(self.base_margin_mm) < 0:
            raise ValueError("base_margin_mm must be >= 0")

    def evaluate(
        self,
        *,
        com_xyz_mm: Tuple[int, int, int],
        vcom_xy_mm_s: Tuple[int, int],
        tube_scale_q16: int = Q16_ONE,
        use_native: bool = True,
    ) -> Dict[str, Any]:
        px = [int(v[0]) for v in self.vertices_mm]
        py = [int(v[1]) for v in self.vertices_mm]
        verdict, viable, xi_x, xi_y, min_dist = eval_capture_point_convex_polygon_viability_py(
            com_x_mm=int(com_xyz_mm[0]),
            com_y_mm=int(com_xyz_mm[1]),
            com_z_mm=int(com_xyz_mm[2]),
            vcom_x_mm_s=int(vcom_xy_mm_s[0]),
            vcom_y_mm_s=int(vcom_xy_mm_s[1]),
            poly_x_mm=px,
            poly_y_mm=py,
            n_verts=len(self.vertices_mm),
            base_margin_mm=int(self.base_margin_mm),
            tube_scale_q16=int(tube_scale_q16),
            use_native=use_native,
        )
        return {
            "verdict": int(verdict),
            "viable": bool(viable),
            "xi_x_mm": int(xi_x),
            "xi_y_mm": int(xi_y),
            "min_edge_dist_mm": int(min_dist),
            "tube_scale_q16": int(tube_scale_q16),
        }


@dataclass(frozen=True)
class CapturePointState:
    """Predicted CoM position/velocity at active-to-tail join (`50 ms`) and tail rest (`250 ms`)."""

    join_com_mm: Tuple[int, int, int]
    join_vcom_mm_s: Tuple[int, int]
    tail_com_mm: Tuple[int, int, int]
    tail_vcom_mm_s: Tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class LipschitzLatentCBFSpec:
    """Specification for discrete-time conformal-robust latent world-model CBF."""

    space_descriptor: VectorSpaceDescriptor
    alpha_cbf: float = 0.2
    lipschitz_l: float = 1.0
    base_conformal_radius: float = 0.05
    mandatory: bool = False

    def __post_init__(self) -> None:
        if self.space_descriptor.algebra_kind != "VISUAL_BOTTLENECK_LATENT":
            raise ValueError("LipschitzLatentCBFSpec requires algebra_kind='VISUAL_BOTTLENECK_LATENT'")
        if not (0.0 <= float(self.alpha_cbf) <= 1.0):
            raise ValueError("alpha_cbf must lie in [0, 1]")
        if float(self.lipschitz_l) < 0.0 or float(self.base_conformal_radius) < 0.0:
            raise ValueError("lipschitz_l and base_conformal_radius must be >= 0")


@dataclass(frozen=True)
class LatentTransitionPacket:
    """One world-model transition `(z_t, z_{t+1})` and scalar barrier evaluations `(h_curr, h_next)`."""

    z_curr: Sequence[float]
    z_pred_next: Sequence[float]
    h_curr: float
    h_next: float


def evaluate_latent_world_cbf(
    spec: LipschitzLatentCBFSpec,
    packet: LatentTransitionPacket,
    *,
    tube_scale_q16: int = Q16_ONE,
    use_native: bool = True,
) -> Dict[str, Any]:
    """Validate typed latent vectors and enforce conformal-robust Lipschitz latent CBF."""
    ok_c, err_c = spec.space_descriptor.validate_vector_1d(packet.z_curr, allow_zero_norm=True)
    if not ok_c:
        return {"verdict": 1, "safe": False, "slack_q16": 0, "reason": f"invalid_z_curr:{err_c}"}
    ok_n, err_n = spec.space_descriptor.validate_vector_1d(packet.z_pred_next, allow_zero_norm=True)
    if not ok_n:
        return {"verdict": 1, "safe": False, "slack_q16": 0, "reason": f"invalid_z_pred_next:{err_n}"}
    verdict, safe, slack_q16 = eval_lipschitz_latent_cbf_step_py(
        h_curr_q16=int(round(float(packet.h_curr) * Q16_ONE)),
        h_next_q16=int(round(float(packet.h_next) * Q16_ONE)),
        alpha_cbf_q16=int(round(float(spec.alpha_cbf) * Q16_ONE)),
        lipschitz_l_q16=int(round(float(spec.lipschitz_l) * Q16_ONE)),
        base_radius_q16=int(round(float(spec.base_conformal_radius) * Q16_ONE)),
        tube_scale_q16=int(tube_scale_q16),
        use_native=use_native,
    )
    return {
        "verdict": int(verdict),
        "safe": bool(safe),
        "slack_q16": int(slack_q16),
        "reason": "ok" if safe else "latent_world_cbf_margin_violated",
    }


__all__ = [
    "CapturePointState",
    "CapturePointSupportPolygonSpec",
    "LatentTransitionPacket",
    "LipschitzLatentCBFSpec",
    "Q16_ONE",
    "compute_delay_drift_tracking_tube",
    "evaluate_latent_world_cbf",
]
