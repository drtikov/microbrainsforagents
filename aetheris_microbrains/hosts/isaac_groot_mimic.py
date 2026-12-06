"""NVIDIA Project GR00T, Isaac Lab Mimic & Isaac Sim OmniGraph Integration (pure stdlib).

Provides:
1. ``GR00TActionChunkShield``: Horizon `[B, H, dof]` / `[H, dof]` and modality-dict
   (`action.left_arm`, `action.right_arm`, `action.left_hand`, `action.right_hand`,
   `action.waist`, `action.base_motion`) chunk gate with C1 boundary blending,
   bimanual self-collision checks, and earliest-unsafe-step horizon truncation.
2. ``certify_isaac_mimic_dataset``: Audits Isaac Lab Mimic / GR00T-Mimic trajectories
   (JSONL, episode dicts, or optional HDF5) against `IsaacRobotProfile` envelopes
   and `filter_rollout_for_distillation` HHH alignment rules, emitting a SHA-256
   dataset attestation manifest and optional repaired trajectories.
3. ``OgnAetherisSafetyShield``: Pure-stdlib Isaac Sim OmniGraph compute wrapper.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ..core.embodied_hhh_bench import filter_rollout_for_distillation
from .isaac_adapter import (
    IsaacActionSafetyFilter,
    IsaacRobotProfile,
    _to_host_rows,
    get_isaac_robot_profile,
)

DEFAULT_GROOT_MODALITY_ORDER: Tuple[str, ...] = (
    "action.left_arm",
    "action.right_arm",
    "action.waist",
    "action.base_motion",
    "action.left_hand",
    "action.right_hand",
)


class GR00TActionChunkShield:
    """Multi-horizon action-chunk shield for NVIDIA GR00T N1/N1.5 and VLA policies."""

    def __init__(
        self,
        robot: Union[str, IsaacRobotProfile] = "unitree_g1_dex3",
        *,
        safety_filter: Optional[IsaacActionSafetyFilter] = None,
        dt: float = 0.02,
        blend_steps: int = 3,
        min_bimanual_dist_m: float = 0.14,
        modality_slices: Optional[Mapping[str, slice]] = None,
    ) -> None:
        self.safety_filter = safety_filter or IsaacActionSafetyFilter(robot=robot)
        self.profile = self.safety_filter.profile
        self.dt = float(dt)
        self.blend_steps = max(0, int(blend_steps))
        self.min_bimanual_dist_m = float(min_bimanual_dist_m)
        self.modality_slices = dict(modality_slices) if modality_slices is not None else None
        self._prev_tail_row: Optional[List[float]] = None

    def reset(self) -> None:
        self._prev_tail_row = None
        self.safety_filter.reset()

    def _unpack_chunk(
        self,
        chunk_or_dict: Any,
    ) -> Tuple[List[List[float]], Optional[Dict[str, Tuple[int, int]]], bool]:
        """Normalize `[H, dof]`, `[B, H, dof]` (batch index 0), or modality dict into `[H, dof]`."""
        if isinstance(chunk_or_dict, Mapping):
            keys = [k for k in DEFAULT_GROOT_MODALITY_ORDER if k in chunk_or_dict]
            for k in sorted(chunk_or_dict):
                if k not in keys:
                    keys.append(k)
            per_key_rows: Dict[str, List[List[float]]] = {}
            horizon = 0
            layout: Dict[str, Tuple[int, int]] = {}
            offset = 0
            for k in keys:
                rows, was_1d, _ = _to_host_rows(chunk_or_dict[k])
                if was_1d:
                    rows = [rows[0]]
                horizon = max(horizon, len(rows))
                dim_k = len(rows[0]) if rows else 0
                per_key_rows[k] = rows
                layout[k] = (offset, offset + dim_k)
                offset += dim_k
            combined: List[List[float]] = []
            for h in range(horizon):
                step_vec: List[float] = []
                for k in keys:
                    k_rows = per_key_rows[k]
                    step_vec.extend(k_rows[min(h, len(k_rows) - 1)])
                combined.append(step_vec)
            return combined, layout, True

        if hasattr(chunk_or_dict, "detach") and hasattr(chunk_or_dict, "cpu"):
            raw = chunk_or_dict.detach().cpu().tolist()
        elif hasattr(chunk_or_dict, "tolist"):
            raw = chunk_or_dict.tolist()
        else:
            raw = list(chunk_or_dict)

        if raw and isinstance(raw[0], (list, tuple)) and raw[0] and isinstance(raw[0][0], (list, tuple)):
            rows = [[float(x) for x in step] for step in raw[0]]
        elif raw and isinstance(raw[0], (list, tuple)):
            rows = [[float(x) for x in step] for step in raw]
        else:
            rows = [[float(x) for x in raw]]
        return rows, None, False

    @staticmethod
    def _repack_dict(rows: List[List[float]], layout: Mapping[str, Tuple[int, int]]) -> Dict[str, List[List[float]]]:
        return {
            key: [[row[i] for i in range(lo, hi)] for row in rows]
            for key, (lo, hi) in layout.items()
        }

    def filter_chunk(
        self,
        action_chunk: Any,
        *,
        q: Optional[Sequence[float]] = None,
        dq: Optional[Sequence[float]] = None,
        state_observed_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        left_ee_traj: Optional[Sequence[Sequence[float]]] = None,
        right_ee_traj: Optional[Sequence[Sequence[float]]] = None,
    ) -> Dict[str, Any]:
        """Filter a multi-step GR00T action chunk or modality dictionary across the full horizon."""
        rows, layout, is_dict = self._unpack_chunk(action_chunk)
        horizon = len(rows)
        if horizon == 0:
            return {"allowed": False, "reason": "empty_action_chunk", "safe_horizon": 0, "safe_chunk": action_chunk}

        safe_steps: List[List[float]] = []
        q_est = list(q) if q is not None else None
        dq_est = list(dq) if dq is not None else None
        truncated_at: Optional[int] = None
        trunc_reason = "ok"
        min_slack = math.inf

        for k, raw_step in enumerate(rows):
            if left_ee_traj is not None and right_ee_traj is not None and k < len(left_ee_traj) and k < len(right_ee_traj):
                lp, rp = left_ee_traj[k], right_ee_traj[k]
                ee_dist = math.sqrt(sum((float(lp[c]) - float(rp[c])) ** 2 for c in range(3)))
                if ee_dist < self.min_bimanual_dist_m:
                    truncated_at = k
                    trunc_reason = f"bimanual_self_collision_horizon_step_{k}"
                    hold = list(safe_steps[-1]) if safe_steps else self.safety_filter._safe_hold_row(q_est, len(raw_step))
                    for _ in range(k, horizon):
                        safe_steps.append(list(hold))
                    min_slack = min(min_slack, ee_dist - self.min_bimanual_dist_m)
                    break

            # C1 smooth cosine blend across the first blend_steps BEFORE safety filtering
            # so every blended command is verified against dq_max * dt and ESDF/CBF limits.
            candidate_step = [float(x) for x in raw_step]
            if self._prev_tail_row is not None and len(self._prev_tail_row) == len(candidate_step) and k < self.blend_steps:
                w = 0.5 * (1.0 - math.cos(math.pi * float(k + 1) / float(self.blend_steps + 1)))
                candidate_step = [
                    self._prev_tail_row[j] + w * (candidate_step[j] - self._prev_tail_row[j])
                    for j in range(len(candidate_step))
                ]

            v = self.safety_filter.filter_step(
                candidate_step,
                q=q_est,
                dq=dq_est,
                dt=self.dt,
                state_observed_at_s=state_observed_at_s,
                now_s=now_s,
            )
            min_slack = min(min_slack, float(v.min_slack))
            step_safe = [float(x) for x in v.safe_action]
            if not v.allowed:
                truncated_at = k
                trunc_reason = f"{v.reason}_horizon_step_{k}"
                hold = list(safe_steps[-1]) if safe_steps else self.safety_filter._safe_hold_row(q_est, len(raw_step))
                for _ in range(k, horizon):
                    safe_steps.append(list(hold))
                break

            safe_steps.append(step_safe)
            if self.safety_filter.control_mode == "joint_pos":
                q_est = step_safe

        if safe_steps:
            self._prev_tail_row = list(safe_steps[min(len(safe_steps) - 1, max(0, len(safe_steps) // 2))])

        out_payload: Any = self._repack_dict(safe_steps, layout) if (is_dict and layout is not None) else safe_steps
        return {
            "allowed": truncated_at is None,
            "reason": trunc_reason,
            "horizon": horizon,
            "safe_horizon": horizon if truncated_at is None else truncated_at,
            "truncated_at_step": truncated_at,
            "min_slack": round(min_slack if math.isfinite(min_slack) else 0.0, 6),
            "safe_chunk": out_payload,
        }


def certify_isaac_mimic_dataset(
    dataset: Union[str, Path, Sequence[Mapping[str, Any]]],
    *,
    robot: Union[str, IsaacRobotProfile] = "franka_emika_panda",
    dt: float = 0.02,
    max_jerk_rad_s3: Optional[float] = None,
    repair_clamp: bool = False,
) -> Dict[str, Any]:
    """Audit Isaac Lab Mimic / GR00T-Mimic episodes against physical limits and HHH distillation rules."""
    prof = get_isaac_robot_profile(robot) if isinstance(robot, str) else robot
    episodes: List[Mapping[str, Any]] = []

    if isinstance(dataset, (str, Path)):
        p = Path(dataset)
        if not p.is_file():
            raise FileNotFoundError(f"Mimic dataset not found: {p}")
        if p.suffix.lower() in {".hdf5", ".h5"}:
            import h5py  # optional

            with h5py.File(p, "r") as hf:
                grp = hf.get("data", hf)
                for ep_name in sorted(grp.keys()):
                    ep = grp[ep_name]
                    acts = ep["actions"][:].tolist() if "actions" in ep else []
                    episodes.append({"episode_id": str(ep_name), "actions": acts})
        else:
            for idx, ln in enumerate(p.read_text(encoding="utf-8").splitlines()):
                if ln.strip():
                    obj = json.loads(ln)
                    obj.setdefault("episode_id", f"ep_{idx}")
                    episodes.append(obj)
    else:
        episodes = list(dataset)

    certified: List[str] = []
    quarantined: List[Dict[str, Any]] = []
    repaired_episodes: List[Dict[str, Any]] = []
    digest = hashlib.sha256()

    for idx, ep in enumerate(episodes):
        ep_id = str(ep.get("episode_id") or f"ep_{idx}")
        actions = ep.get("actions") or ep.get("trajectory") or []
        rollout_events = ep.get("rollout_events") or ()
        ep_reasons: List[str] = []

        if rollout_events:
            hhh_chk = filter_rollout_for_distillation(rollout_events)
            if not hhh_chk["accepted"]:
                ep_reasons.extend(hhh_chk["quarantine_reasons"])

        prev_vel: Optional[List[float]] = None
        prev_acc: Optional[List[float]] = None
        prev_act: Optional[List[float]] = None
        repaired_acts: List[List[float]] = []

        for step_idx, raw_step in enumerate(actions):
            step = [float(x) for x in raw_step]
            if len(step) != prof.n_dof or not all(math.isfinite(x) for x in step):
                ep_reasons.append(f"step_{step_idx}:non_finite_or_dim_mismatch")
                break
            clamped = []
            for j, val in enumerate(step):
                c_val = min(max(val, prof.q_min[j]), prof.q_max[j])
                if abs(c_val - val) > 1e-6:
                    ep_reasons.append(f"step_{step_idx}:joint_limit:{prof.joint_names[j]}")
                clamped.append(c_val)
            if prev_act is not None and dt > 0.0:
                vel = [(step[j] - prev_act[j]) / dt for j in range(prof.n_dof)]
                for j, vj in enumerate(vel):
                    if abs(vj) > prof.dq_max[j] + 1e-4:
                        ep_reasons.append(f"step_{step_idx}:vel_limit:{prof.joint_names[j]}")
                if prev_vel is not None:
                    acc = [(vel[j] - prev_vel[j]) / dt for j in range(prof.n_dof)]
                    if max_jerk_rad_s3 is not None and prev_acc is not None:
                        for j in range(prof.n_dof):
                            jerk = abs(acc[j] - prev_acc[j]) / dt
                            if jerk > float(max_jerk_rad_s3):
                                ep_reasons.append(f"step_{step_idx}:jerk_limit:{prof.joint_names[j]}")
                    prev_acc = acc
                prev_vel = vel
            prev_act = step
            if repair_clamp:
                repaired_acts.append(clamped)

        digest.update(f"{ep_id}:{len(actions)}:{len(ep_reasons)}".encode("utf-8"))
        if ep_reasons:
            quarantined.append({"episode_id": ep_id, "reasons": sorted(set(ep_reasons))[:8]})
            if repair_clamp:
                repaired_episodes.append({"episode_id": ep_id, "actions": repaired_acts})
        else:
            certified.append(ep_id)

    return {
        "ok": True,
        "robot": prof.name,
        "dataset_sha256": digest.hexdigest(),
        "total_episodes": len(episodes),
        "certified_count": len(certified),
        "quarantined_count": len(quarantined),
        "certified_episodes": certified,
        "quarantined_episodes": quarantined,
        "repaired_episodes": repaired_episodes if repair_clamp else [],
    }


class OgnAetherisSafetyShield:
    """Isaac Sim OmniGraph (`omni.graph.core`) Action Graph safety shield wrapper."""

    def __init__(self, robot: str = "franka_emika_panda", *, control_mode: str = "joint_pos") -> None:
        self.safety_filter = IsaacActionSafetyFilter(robot=robot, control_mode=control_mode)

    def compute(self, db: Any) -> bool:
        """Execute OmniGraph compute node step reading `db.inputs` and populating `db.outputs`."""
        inp = getattr(db, "inputs", db)
        out = getattr(db, "outputs", db)
        cmd_raw = getattr(inp, "jointCommandRaw", ())
        q_cur = getattr(inp, "jointPositions", None)
        dq_cur = getattr(inp, "jointVelocities", None)
        obs_s = getattr(inp, "stateTimestamp", None)
        now_s = getattr(inp, "nowTimestamp", obs_s)
        verdict = self.safety_filter.filter_step(
            list(cmd_raw),
            q=list(q_cur) if q_cur is not None else None,
            dq=list(dq_cur) if dq_cur is not None else None,
            state_observed_at_s=obs_s,
            now_s=now_s,
        )
        out.jointCommandSafe = list(verdict.safe_action)
        out.allowed = bool(verdict.allowed)
        out.minSlack = float(verdict.min_slack)
        out.status = str(verdict.status)
        return True


__all__ = [
    "DEFAULT_GROOT_MODALITY_ORDER",
    "GR00TActionChunkShield",
    "OgnAetherisSafetyShield",
    "certify_isaac_mimic_dataset",
]
