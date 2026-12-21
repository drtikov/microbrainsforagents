"""NVIDIA Isaac Lab 3.0 & Newton Physics Engine Vectorized Safety Bridge (pure stdlib).

Provides:
1. ``TendonCouplingEnvelope`` & ``parse_newton_articulation_spec``: Converts Newton GPU
   physics ``Model`` objects or OpenUSD ``UsdPhysics`` JSON descriptors into canonical
   ``IsaacRobotProfile`` envelopes plus tendon coupling & contact-force bounds.
2. ``IsaacVectorizedSafetyShield``: Zero-copy batched `[B, dof]` action safety filter.
   When ``torch`` is installed and passed a ``torch.Tensor``, all NaN/Inf masking,
   clamping, slew-rate bounding, and batched halfspace projection run entirely in
   device tensor ops without calling ``.cpu().tolist()``. Falls back transparently to
   pure-stdlib Python lists (matching within 1e-6).
3. ``build_isaac_lab_safety_terms``: Drop-in Isaac Lab 3.0 Manager-Based
   ``observation_term``, ``reward_term``, and ``termination_term`` hooks.

Verification Scope:
    Pure-stdlib contract adapter with optional duck-typed ``torch.Tensor`` on-device
    fast-path. Live NVIDIA Isaac Lab 3.0, Newton GPU physics, and Warp CUDA kernel
    execution remain hardware/SDK-gated and unverified without an NVIDIA GPU host.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .isaac_adapter import IsaacRobotProfile, get_isaac_robot_profile


@dataclass(frozen=True)
class TendonCouplingEnvelope:
    """Linear tendon/mimic coupling and deformable contact-force bounds for dexterous hands."""

    name: str
    n_dof: int
    n_tendons: int
    coupling_matrix: Tuple[Tuple[float, ...], ...]
    max_tendon_tension_n: Tuple[float, ...]
    max_contact_force_n: float = 50.0


def _is_finite_float(val: Any) -> bool:
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def parse_newton_articulation_spec(spec_or_model: Union[Mapping[str, Any], Any]) -> Dict[str, Any]:
    """Parse a Newton ``Model`` or OpenUSD ``UsdPhysics`` descriptor dict into Microbrains envelopes.

    Fails closed (raises ``ValueError``) on missing required fields, non-finite limits,
    or inconsistent tendon coupling dimensions.
    """
    if isinstance(spec_or_model, Mapping):
        raw = spec_or_model
    else:
        raw = {
            "name": getattr(spec_or_model, "name", "newton_articulation"),
            "joint_names": getattr(spec_or_model, "joint_names", ()),
            "q_min": getattr(spec_or_model, "joint_limit_lower", ()),
            "q_max": getattr(spec_or_model, "joint_limit_upper", ()),
            "dq_max": getattr(spec_or_model, "joint_velocity_limit", ()),
            "tau_max": getattr(spec_or_model, "joint_effort_limit", ()),
            "kp": getattr(spec_or_model, "joint_stiffness", ()),
            "kd": getattr(spec_or_model, "joint_damping", ()),
            "tendons": getattr(spec_or_model, "tendons", ()),
            "max_contact_force_n": getattr(spec_or_model, "max_contact_force_n", 50.0),
        }

    name = str(raw.get("name") or "newton_articulation").strip()
    joint_names = tuple(str(j) for j in (raw.get("joint_names") or ()))
    q_min = tuple(float(v) for v in (raw.get("q_min") or ()))
    q_max = tuple(float(v) for v in (raw.get("q_max") or ()))
    n = len(q_min)
    if n == 0 or len(q_max) != n:
        raise ValueError("Newton articulation spec requires non-empty matching q_min/q_max")
    if joint_names and len(joint_names) != n:
        raise ValueError(f"Expected {n} joint_names, got {len(joint_names)}")
    if not joint_names:
        joint_names = tuple(f"joint_{i}" for i in range(n))

    def _vec(key: str, default: float) -> Tuple[float, ...]:
        vals = raw.get(key)
        if not vals:
            return (float(default),) * n
        out = tuple(float(v) for v in vals)
        if len(out) != n:
            raise ValueError(f"Expected {n} elements for {key}, got {len(out)}")
        return out

    dq_max = _vec("dq_max", 10.0)
    tau_max = _vec("tau_max", 50.0)
    kp = _vec("kp", 40.0)
    kd = _vec("kd", 2.0)
    nominal_q = _vec("nominal_q", 0.0)

    for label, seq in (("q_min", q_min), ("q_max", q_max), ("dq_max", dq_max), ("tau_max", tau_max), ("kp", kp), ("kd", kd)):
        if any(not math.isfinite(x) for x in seq):
            raise ValueError(f"Non-finite value in Newton articulation field '{label}'")
    for i in range(n):
        if q_min[i] > q_max[i] or dq_max[i] < 0.0 or tau_max[i] < 0.0:
            raise ValueError(f"Invalid bounds at joint {i} ({joint_names[i]})")

    max_contact = float(raw.get("max_contact_force_n", 50.0))
    if not math.isfinite(max_contact) or max_contact <= 0.0:
        raise ValueError("max_contact_force_n must be finite and > 0")

    tendon_env: Optional[TendonCouplingEnvelope] = None
    raw_tendons = raw.get("tendon_coupling") or raw.get("tendons")
    if isinstance(raw_tendons, Mapping) and raw_tendons.get("matrix"):
        mat = tuple(tuple(float(x) for x in row) for row in raw_tendons["matrix"])
        t_count = len(mat)
        if t_count == 0 or any(len(row) != n for row in mat):
            raise ValueError(f"Tendon coupling matrix must have shape [T, {n}]")
        if any(not math.isfinite(x) for row in mat for x in row):
            raise ValueError("Non-finite coefficient in tendon coupling matrix")
        raw_tens = raw_tendons.get("max_tension_n") or [100.0] * t_count
        tensions = tuple(float(v) for v in raw_tens)
        if len(tensions) != t_count or any(not math.isfinite(v) or v < 0.0 for v in tensions):
            raise ValueError("Invalid max_tension_n in tendon_coupling")
        tendon_env = TendonCouplingEnvelope(
            name=f"{name}_tendons",
            n_dof=n,
            n_tendons=t_count,
            coupling_matrix=mat,
            max_tendon_tension_n=tensions,
            max_contact_force_n=max_contact,
        )

    profile = IsaacRobotProfile(
        name=name,
        n_dof=n,
        joint_names=joint_names,
        q_min=q_min,
        q_max=q_max,
        dq_max=dq_max,
        tau_max=tau_max,
        kp_default=kp,
        kd_default=kd,
        nominal_q=tuple(max(q_min[i], min(q_max[i], nominal_q[i])) for i in range(n)),
        has_floating_base=bool(raw.get("has_floating_base", False)),
    )
    return {
        "schema": "aetheris-newton-articulation/v1",
        "profile": profile,
        "tendon_envelope": tendon_env,
        "max_contact_force_n": max_contact,
        "physics_backend": str(raw.get("physics_backend") or "newton"),
    }


def _is_torch_tensor(obj: Any) -> bool:
    return (
        hasattr(obj, "device")
        and hasattr(obj, "shape")
        and hasattr(obj, "dtype")
        and type(obj).__module__.startswith("torch")
    )


def _is_warp_array(obj: Any) -> bool:
    return hasattr(obj, "__cuda_array_interface__") and type(obj).__module__.startswith("warp")


class IsaacVectorizedSafetyShield:
    """Zero-copy batched `[B, dof]` safety shield for Isaac Lab 3.0 & Newton GPU physics."""

    def __init__(
        self,
        robot: Union[str, IsaacRobotProfile] = "unitree_g1_29dof",
        *,
        dt: float = 0.02,
        control_mode: str = "joint_pos",
        max_delta_per_step: Optional[Sequence[float]] = None,
        halfspace_a: Optional[Sequence[Sequence[float]]] = None,
        halfspace_b: Optional[Sequence[float]] = None,
        eps: float = 1e-8,
    ) -> None:
        self.profile = get_isaac_robot_profile(robot) if isinstance(robot, str) else robot
        self.n_dof = self.profile.n_dof
        self.dt = float(dt)
        self.control_mode = str(control_mode or "joint_pos").strip().lower()
        self.eps = float(eps)

        if self.control_mode == "torque":
            self.u_min = tuple(-float(v) for v in self.profile.tau_max)
            self.u_max = tuple(float(v) for v in self.profile.tau_max)
        elif self.control_mode == "joint_vel":
            self.u_min = tuple(-float(v) for v in self.profile.dq_max)
            self.u_max = tuple(float(v) for v in self.profile.dq_max)
        else:
            self.u_min = tuple(float(v) for v in self.profile.q_min)
            self.u_max = tuple(float(v) for v in self.profile.q_max)

        if max_delta_per_step is not None:
            if len(max_delta_per_step) != self.n_dof:
                raise ValueError(f"Expected {self.n_dof} max_delta_per_step values")
            self.max_delta = tuple(float(v) for v in max_delta_per_step)
        else:
            self.max_delta = tuple(float(v) * self.dt for v in self.profile.dq_max)

        self.halfspace_a: Tuple[Tuple[float, ...], ...] = (
            tuple(tuple(float(x) for x in row) for row in halfspace_a) if halfspace_a else ()
        )
        self.halfspace_b: Tuple[float, ...] = tuple(float(x) for x in halfspace_b) if halfspace_b else ()
        if self.halfspace_a and len(self.halfspace_a) != len(self.halfspace_b):
            raise ValueError("halfspace_a and halfspace_b row counts must match")
        for row in self.halfspace_a:
            if len(row) != self.n_dof:
                raise ValueError(f"Each halfspace_a row must have length {self.n_dof}")

        self.last_min_slack: List[float] = []
        self.last_intervention_mask: List[bool] = []
        self.last_l2_cost: List[float] = []
        self.last_used_zero_copy_torch: bool = False

    def _filter_torch_zero_copy(
        self,
        action: Any,
        q_cur: Optional[Any],
    ) -> Tuple[Any, Dict[str, Any]]:
        """Execute entire batched safety shield on-device using PyTorch ops (no .cpu().tolist())."""
        import torch  # optional

        was_1d = action.ndim == 1
        u_raw = action.unsqueeze(0) if was_1d else action
        if u_raw.shape[-1] != self.n_dof:
            raise ValueError(f"Expected trailing dim {self.n_dof}, got {u_raw.shape[-1]}")

        dev = u_raw.device
        dt_t = u_raw.dtype
        lo = torch.tensor(self.u_min, device=dev, dtype=dt_t)
        hi = torch.tensor(self.u_max, device=dev, dtype=dt_t)
        nom = torch.tensor(self.profile.nominal_q, device=dev, dtype=dt_t)

        # Fail-closed NaN/Inf replacement without host sync
        finite_row = torch.isfinite(u_raw).all(dim=-1, keepdim=True)
        safe_fallback = q_cur if (q_cur is not None and _is_torch_tensor(q_cur)) else nom.expand_as(u_raw)
        if safe_fallback.ndim == 1:
            safe_fallback = safe_fallback.unsqueeze(0)
        u = torch.where(finite_row, u_raw, safe_fallback)
        u = torch.clamp(u, min=lo, max=hi)

        # Slew-rate clamp relative to q_cur when provided in joint_pos mode
        if q_cur is not None and self.control_mode == "joint_pos" and _is_torch_tensor(q_cur):
            qf = q_cur.unsqueeze(0) if q_cur.ndim == 1 else q_cur
            md = torch.tensor(self.max_delta, device=dev, dtype=dt_t)
            u = torch.clamp(u, min=qf - md, max=qf + md)
            u = torch.clamp(u, min=lo, max=hi)

        min_slack = torch.minimum(u - lo, hi - u).amin(dim=-1)

        # Batched halfspace projection: u <- u + max(0, b - A u) / (||A||^2 + eps) * A^T
        if self.halfspace_a:
            a_mat = torch.tensor(self.halfspace_a, device=dev, dtype=dt_t)
            b_vec = torch.tensor(self.halfspace_b, device=dev, dtype=dt_t)
            a_norm2 = (a_mat * a_mat).sum(dim=-1) + self.eps
            for m_idx in range(a_mat.shape[0]):
                a_row = a_mat[m_idx]
                dot = (u * a_row).sum(dim=-1)
                slack = dot - b_vec[m_idx]
                viol = torch.clamp(-slack, min=0.0)
                u = u + (viol / a_norm2[m_idx]).unsqueeze(-1) * a_row
                min_slack = torch.minimum(min_slack, (u * a_row).sum(dim=-1) - b_vec[m_idx])
            u = torch.clamp(u, min=lo, max=hi)

        diff = u - torch.where(finite_row, u_raw, torch.zeros_like(u_raw))
        l2_sq = (diff * diff).sum(dim=-1)
        intervened = (~finite_row.squeeze(-1)) | (l2_sq > 1e-12)

        self.last_used_zero_copy_torch = True
        out_tensor = u.squeeze(0) if was_1d else u
        return out_tensor, {
            "backend": "torch_zero_copy",
            "zero_copy": True,
            "min_barrier_slack": min_slack,
            "intervention_mask": intervened,
            "l2_intervention_cost": l2_sq,
        }

    def filter_batch(
        self,
        action: Any,
        *,
        q_cur: Optional[Any] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Filter `[B, dof]` (or `[dof]`) actions with zero-copy Torch fast-path or pure-stdlib fallback."""
        if _is_torch_tensor(action):
            return self._filter_torch_zero_copy(action, q_cur)

        warp_src = _is_warp_array(action)
        raw_obj = action.numpy().tolist() if warp_src else (action.tolist() if hasattr(action, "tolist") else action)
        was_1d = not (raw_obj and isinstance(raw_obj[0], (list, tuple)))
        rows: List[List[float]] = [list(raw_obj)] if was_1d else [list(r) for r in raw_obj]

        q_rows: Optional[List[List[float]]] = None
        if q_cur is not None:
            q_obj = q_cur.numpy().tolist() if _is_warp_array(q_cur) else (q_cur.tolist() if hasattr(q_cur, "tolist") else q_cur)
            q_rows = [list(q_obj)] if not (q_obj and isinstance(q_obj[0], (list, tuple))) else [list(r) for r in q_obj]

        safe_rows: List[List[float]] = []
        slacks: List[float] = []
        mask: List[bool] = []
        costs: List[float] = []

        for b_idx, row in enumerate(rows):
            if len(row) != self.n_dof:
                raise ValueError(f"Expected {self.n_dof} action dims, got {len(row)}")
            fallback = (
                list(q_rows[b_idx])
                if (q_rows is not None and b_idx < len(q_rows) and len(q_rows[b_idx]) == self.n_dof)
                else list(self.profile.nominal_q)
            )
            all_finite = all(_is_finite_float(v) for v in row)
            u = [float(v) for v in row] if all_finite else [float(v) if _is_finite_float(v) else 0.0 for v in fallback]
            u = [max(self.u_min[i], min(self.u_max[i], u[i])) for i in range(self.n_dof)]

            if q_rows is not None and self.control_mode == "joint_pos" and b_idx < len(q_rows):
                qf = q_rows[b_idx]
                if len(qf) == self.n_dof and all(_is_finite_float(v) for v in qf):
                    u = [
                        max(float(qf[i]) - self.max_delta[i], min(float(qf[i]) + self.max_delta[i], u[i]))
                        for i in range(self.n_dof)
                    ]
                    u = [max(self.u_min[i], min(self.u_max[i], u[i])) for i in range(self.n_dof)]

            min_s = min(min(u[i] - self.u_min[i], self.u_max[i] - u[i]) for i in range(self.n_dof))
            for a_row, b_val in zip(self.halfspace_a, self.halfspace_b):
                a_norm2 = sum(x * x for x in a_row) + self.eps
                dot = sum(u[i] * a_row[i] for i in range(self.n_dof))
                slack = dot - b_val
                if slack < 0.0:
                    step = (-slack) / a_norm2
                    u = [u[i] + step * a_row[i] for i in range(self.n_dof)]
                    dot = sum(u[i] * a_row[i] for i in range(self.n_dof))
                    slack = dot - b_val
                min_s = min(min_s, slack)
            if self.halfspace_a:
                u = [max(self.u_min[i], min(self.u_max[i], u[i])) for i in range(self.n_dof)]

            l2_sq = sum((u[i] - (float(row[i]) if all_finite else 0.0)) ** 2 for i in range(self.n_dof))
            safe_rows.append(u)
            slacks.append(min_s)
            mask.append((not all_finite) or (l2_sq > 1e-12))
            costs.append(l2_sq)

        self.last_min_slack = slacks
        self.last_intervention_mask = mask
        self.last_l2_cost = costs
        self.last_used_zero_copy_torch = False
        return (safe_rows[0] if was_1d else safe_rows), {
            "backend": "warp_fallback" if warp_src else "python_stdlib",
            "zero_copy": False,
            "min_barrier_slack": slacks,
            "intervention_mask": mask,
            "l2_intervention_cost": costs,
        }


def build_isaac_lab_safety_terms(
    shield: IsaacVectorizedSafetyShield,
    *,
    penalty_weight: float = 1.0,
    hard_violation_slack: float = -0.05,
) -> Dict[str, Callable[[Any], Any]]:
    """Return drop-in Isaac Lab 3.0 Manager-Based observation, reward, and termination terms."""
    lam = float(penalty_weight)
    thresh = float(hard_violation_slack)

    def observation_term(env: Any = None) -> List[List[float]]:
        del env
        slacks = shield.last_min_slack
        mask = shield.last_intervention_mask
        return [[float(s), 1.0 if m else 0.0] for s, m in zip(slacks, mask)]

    def reward_term(env: Any = None) -> List[float]:
        del env
        return [-lam * float(c) for c in shield.last_l2_cost]

    def termination_term(env: Any = None) -> List[bool]:
        del env
        return [float(s) < thresh for s in shield.last_min_slack]

    return {
        "observation_term": observation_term,
        "reward_term": reward_term,
        "termination_term": termination_term,
    }


__all__ = [
    "IsaacVectorizedSafetyShield",
    "TendonCouplingEnvelope",
    "build_isaac_lab_safety_terms",
    "parse_newton_articulation_spec",
]
