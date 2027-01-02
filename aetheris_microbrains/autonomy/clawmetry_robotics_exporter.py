"""Physical AI (`clawmetry.robotics.v1` / `/asimov`) & `TaskGate` Bridge (`v0.59.0`).

Projects Aetheris Microbrains' robotics safety proofs (`physical-witness/2`,
Ed25519-signed MCAP v0 digests, CBF/Simplex barrier slack, and `PHYSICAL_ACTUATOR`
`max_sends = 1` ceilings) into ClawMetry's `/asimov` journal format
(`~/.clawmetry/robotics/journal/<uuid32>.jsonl` + `.status.json`) and wraps
ClawMetry's `clawmetry.physical_ai.governance.TaskGate` contract with authoritative
physical verification.

Format parity with `clawmetry/asimov/journal.py`:
- `schema`: `"clawmetry.robotics.v1"`
- `run_id`: 32-char lowercase hex UUID
- `MAX_EVENT_BYTES = 65536`, `DEFAULT_RUN_BYTES = 16 MiB`, `DEFAULT_DIRECTORY_BYTES = 256 MiB`
- `0o700` dir / `0o600` files, never silently rotates away un-ingested runs
- Missing measurements stay `null` (never coerced to `0.0`)
- Separate source firmware/edge clock vs. collector receipt clock (`wall_time_ns`, `monotonic_ns`)
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROBOTICS_SCHEMA = "clawmetry.robotics.v1"
MAX_EVENT_BYTES = 64 * 1024
DEFAULT_RUN_BYTES = 16 * 1024 * 1024
DEFAULT_DIRECTORY_BYTES = 256 * 1024 * 1024


def resolve_clawmetry_robotics_dir(directory: Optional[Path | str] = None) -> Path:
    """Resolve `CLAWMETRY_ROBOTICS_DIR` or default `~/.clawmetry/robotics/journal`."""
    raw = str(directory or os.getenv("CLAWMETRY_ROBOTICS_DIR") or "~/.clawmetry/robotics/journal")
    return Path(raw).expanduser()


def _finite_or_none(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if math.isfinite(num) else None


def normalize_robotics_state_sample(
    *,
    joints: Sequence[Dict[str, Any]],
    mode: Any = None,
    quat_wxyz: Optional[Sequence[float]] = None,
    gyro_rad_s: Optional[Sequence[float]] = None,
    gravity_body: Optional[Sequence[float]] = None,
    battery: Optional[Dict[str, Any]] = None,
    alerts: Optional[Sequence[Dict[str, Any]]] = None,
    fw_timestamp_us: Optional[int] = None,
    edge_timestamp_us: Optional[int] = None,
    source_sequence: Optional[int] = None,
    cbf_min_slack: Optional[float] = None,
    simplex_active: Optional[bool] = None,
    mcap_digest: Optional[str] = None,
) -> Dict[str, Any]:
    """Normalize robot state preserving `null` for missing measurements and separate clock domains."""
    norm_joints: List[Dict[str, Any]] = []
    for idx, j in enumerate(list(joints)[:256]):
        if not isinstance(j, dict):
            continue
        norm_joints.append(
            {
                "name": str(j.get("name") or f"joint_{idx}"),
                "position_rad": _finite_or_none(j.get("position_rad", j.get("pos"))),
                "velocity_rad_s": _finite_or_none(j.get("velocity_rad_s", j.get("vel"))),
                "current_amp": _finite_or_none(j.get("current_amp", j.get("current"))),
                "temperature_c": _finite_or_none(j.get("temperature_c", j.get("temp"))),
            }
        )
    norm_battery = None
    if isinstance(battery, dict):
        norm_battery = {
            "voltage_v": _finite_or_none(battery.get("voltage_v")),
            "current_amp": _finite_or_none(battery.get("current_amp", battery.get("current_a"))),
            "soc_percent": _finite_or_none(battery.get("soc_percent")),
            "max_cell_temperature_c": _finite_or_none(
                battery.get("max_cell_temperature_c", battery.get("max_cell_temp_c"))
            ),
            "protection_flags": battery.get("protection_flags", battery.get("protection")),
        }
    return {
        "mode": mode,
        "joints": norm_joints,
        "observation": {f"{j['name']}.pos": j["position_rad"] for j in norm_joints},
        "base": {
            "quaternion_wxyz": [_finite_or_none(x) for x in quat_wxyz] if quat_wxyz is not None else None,
            "angular_velocity_rad_s": [_finite_or_none(x) for x in gyro_rad_s] if gyro_rad_s is not None else None,
            "gravity_body": [_finite_or_none(x) for x in gravity_body] if gravity_body is not None else None,
        },
        "battery": norm_battery,
        "alerts": list(alerts or []),
        "source_sequence": source_sequence,
        "fw_timestamp_us": fw_timestamp_us,
        "edge_timestamp_us": edge_timestamp_us,
        "source_clock": "firmware_and_edge_separate_from_collector",
        "aetheris_cbf_min_slack": _finite_or_none(cbf_min_slack),
        "aetheris_simplex_active": bool(simplex_active) if simplex_active is not None else None,
        "aetheris_mcap_digest": str(mcap_digest) if mcap_digest else None,
    }


class ClawMetryRoboticsJournalExporter:
    """Bounded `clawmetry.robotics.v1` JSONL + `.status.json` writer compatible with `/asimov`."""

    def __init__(
        self,
        robot_id: str,
        *,
        source_kind: str = "aetheris_workcell",
        robot_type: str = "manipulator_7dof",
        environment: str = "simulation",
        directory: Optional[Path | str] = None,
        run_id: Optional[str] = None,
        max_bytes: int = DEFAULT_RUN_BYTES,
        directory_bytes: int = DEFAULT_DIRECTORY_BYTES,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if environment not in ("hardware", "simulation"):
            raise ValueError("environment must be 'hardware' or 'simulation'")
        clean_id = str(robot_id or "").strip()
        if not clean_id or len(clean_id) > 200:
            raise ValueError("robot_id must be 1..200 chars")
        rid = str(run_id or uuid.uuid4().hex).lower()
        if len(rid) != 32 or any(c not in "0123456789abcdef" for c in rid):
            raise ValueError("run_id must be a 32-char lowercase hex UUID")
        self.robot_id = clean_id
        self.source_kind = str(source_kind)
        self.robot_type = str(robot_type)
        self.environment = environment
        self.run_id = rid
        self.max_bytes = int(max_bytes)
        self.directory_bytes = int(directory_bytes)
        self.directory = resolve_clawmetry_robotics_dir(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.directory, 0o700)
        except OSError:
            pass
        self.path = self.directory / f"{self.run_id}.jsonl"
        self.status_path = self.directory / f"{self.run_id}.status.json"
        self._seq = 0
        self._written = 0
        self._bytes = 0
        self._dropped = 0
        self._errors = 0
        self._last_error: Optional[str] = None
        self._closed = False
        self._closed_at_ns: Optional[int] = None

        started = dict(metadata or {})
        started.update(
            {
                "robot_id": self.robot_id,
                "robot_type": self.robot_type,
                "source_kind": self.source_kind,
                "observation_only": True,
                "aetheris_integration": "v0.59.0",
            }
        )
        self.emit("run.started", started)

    def _directory_size(self) -> int:
        return sum(p.stat().st_size for p in self.directory.glob("*.jsonl") if p.is_file())

    def emit(
        self,
        kind: str,
        data: Dict[str, Any],
        *,
        wall_time_ns: Optional[int] = None,
        monotonic_ns: Optional[int] = None,
        terminal: bool = False,
    ) -> bool:
        if self._closed and not terminal:
            self._dropped += 1
            return False
        wall = int(wall_time_ns if wall_time_ns is not None else time.time_ns())
        mono = int(monotonic_ns if monotonic_ns is not None else time.monotonic_ns())
        event = {
            "schema": ROBOTICS_SCHEMA,
            "run_id": self.run_id,
            "robot_id": self.robot_id,
            "sequence": self._seq + 1,
            "kind": str(kind)[:80],
            "wall_time_ns": str(wall),
            "monotonic_ns": str(mono),
            "environment": self.environment,
            "dropped_total": self._dropped,
            "data": data,
        }
        line = (json.dumps(event, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
        reserve = 0 if terminal else min(2048, max(0, self.max_bytes // 4))
        if (
            len(line) > MAX_EVENT_BYTES
            or self._bytes + len(line) > self.max_bytes - reserve
            or self._directory_size() + len(line) > self.directory_bytes
        ):
            self._dropped += 1
            self._errors += 1
            self._last_error = "journal_storage_limit_reached"
            self._persist_status()
            return False
        flags = os.O_CREAT | os.O_APPEND | os.O_WRONLY
        fd = os.open(str(self.path), flags, 0o600)
        try:
            with os.fdopen(fd, "ab") as fh:
                fh.write(line)
                fh.flush()
        except OSError as exc:
            self._dropped += 1
            self._errors += 1
            self._last_error = str(exc)[:256]
            self._persist_status()
            return False
        self._seq += 1
        self._written += 1
        self._bytes += len(line)
        self._persist_status()
        return True

    def status(self) -> Dict[str, Any]:
        return {
            "schema": ROBOTICS_SCHEMA,
            "run_id": self.run_id,
            "robot_id": self.robot_id,
            "source_kind": self.source_kind,
            "active": not self._closed,
            "flushed": self._closed,
            "written": self._written,
            "dropped_total": self._dropped,
            "dropped": self._dropped,
            "errors": self._errors,
            "last_error": self._last_error,
            "bytes_written": self._bytes,
            "path": str(self.path),
            "incomplete": bool(self._dropped or self._errors),
            "closed_at_ns": str(self._closed_at_ns) if self._closed_at_ns is not None else None,
        }

    def _persist_status(self) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{self.status_path.name}.", suffix=".tmp", dir=str(self.directory))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(self.status(), allow_nan=False, separators=(",", ":")) + "\n")
                fh.flush()
            os.replace(tmp_name, self.status_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass

    def close(self, *, outcome: str = "unknown", physical_witness_verdict: Optional[str] = None) -> Dict[str, Any]:
        if self._closed:
            return self.status()
        self._closed = True
        self._closed_at_ns = time.time_ns()
        self.emit(
            "run.ended",
            {
                "status": "incomplete" if (self._dropped or self._errors) else "recorded",
                "dropped_total": self._dropped,
                "errors": self._errors,
                "outcome": str(outcome),
                "physical_witness_verdict": physical_witness_verdict,
                "complete_control_trace": False,
            },
            terminal=True,
        )
        return self.status()


def export_workcell_effect_to_clawmetry_journal(
    effect_bundle_v3: Dict[str, Any],
    physical_witness_v2: Optional[Dict[str, Any]] = None,
    *,
    robot_id: str = "aetheris-workcell-01",
    environment: str = "simulation",
    journal_dir: Optional[Path | str] = None,
    sample_joints: Optional[Sequence[Dict[str, Any]]] = None,
    vla_token_witness: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Export an enrolled workcell `effect-bundle/3` + `physical-witness/2` into `/asimov` format."""
    res_block = effect_bundle_v3.get("result") if isinstance(effect_bundle_v3.get("result"), dict) else {}
    claims = res_block.get("claims") if isinstance(res_block.get("claims"), dict) else (
        effect_bundle_v3.get("claims") if isinstance(effect_bundle_v3.get("claims"), dict) else {}
    )
    obs_block = effect_bundle_v3.get("observations") if isinstance(effect_bundle_v3.get("observations"), dict) else {}
    pw_eff = physical_witness_v2 if physical_witness_v2 is not None else (
        obs_block.get("physical_witness") or effect_bundle_v3.get("physical_witness")
    )
    int_block = effect_bundle_v3.get("integrity") if isinstance(effect_bundle_v3.get("integrity"), dict) else {}
    bundle_digest = (
        effect_bundle_v3.get("artifact_digest")
        or effect_bundle_v3.get("bundle_digest")
        or int_block.get("artifact_digest")
    )
    exp = ClawMetryRoboticsJournalExporter(
        robot_id=robot_id,
        source_kind="aetheris_physical_witness",
        environment=environment,
        directory=journal_dir,
        metadata={
            "effect_bundle_schema": effect_bundle_v3.get("schema"),
            "effect_bundle_digest": bundle_digest,
        },
    )
    raw_pw_claim = claims.get("physical_transition_observed")
    if isinstance(raw_pw_claim, str):
        pw_status = raw_pw_claim.strip() or ("unknown" if pw_eff is None else "evaluated")
    elif isinstance(raw_pw_claim, dict):
        pw_status = str(raw_pw_claim.get("status") or ("unknown" if pw_eff is None else "evaluated"))
    else:
        pw_status = "unknown" if pw_eff is None else "evaluated"
    mcap_digest = (
        (pw_eff.get("mcap_digest") or pw_eff.get("mcap_summary_digest"))
        if isinstance(pw_eff, dict)
        else None
    )
    exp.emit(
        "state.observed",
        normalize_robotics_state_sample(
            joints=sample_joints or [{"name": "joint_0", "position_rad": None}],
            mode="EFFECT_WITNESSED",
            mcap_digest=mcap_digest,
        ),
    )
    cmd_payload: Dict[str, Any] = {
        "effect_bundle_digest": bundle_digest,
        "physical_transition_observed": pw_status,
        "physical_witness": pw_eff,
        "max_sends_ceiling": 1,
    }
    if isinstance(vla_token_witness, dict):
        cmd_payload["vla_token_witness"] = {
            "schema": vla_token_witness.get("schema"),
            "decision": vla_token_witness.get("decision"),
            "token_dim": vla_token_witness.get("token_dim"),
            "n_actuators": vla_token_witness.get("n_actuators"),
            "authority_scale_q16": vla_token_witness.get("authority_scale_q16"),
            "bottleneck_verdict": vla_token_witness.get("bottleneck_verdict"),
            "regen_clamped": vla_token_witness.get("regen_clamped"),
            "adjustment_applied": vla_token_witness.get("adjustment_applied"),
            "committed_seq": vla_token_witness.get("committed_seq"),
            "stop_generation": vla_token_witness.get("stop_generation"),
            "observation_ticket_id": vla_token_witness.get("observation_ticket_id"),
            "proposal_sha256": vla_token_witness.get("proposal_sha256", vla_token_witness.get("raw_action_token_sha256")),
            "canonical_command_sha256": vla_token_witness.get("canonical_command_sha256"),
            "raw_action_token_sha256": vla_token_witness.get("raw_action_token_sha256"),
        }
    exp.emit("command.witnessed", cmd_payload)
    outcome = "verified_physical" if pw_status == "pass" else ("failed_physical" if pw_status == "fail" else "unknown")
    st = exp.close(outcome=outcome, physical_witness_verdict=pw_status)
    return {"ok": True, "outcome": outcome, "status": st}


@dataclass(frozen=True)
class ClawMetryTaskSpec:
    """Parity mirror of `clawmetry.physical_ai.governance.Task`."""

    task_id: str
    actions: frozenset[str]
    objects: frozenset[str] = frozenset()
    bounds_xy: Tuple[float, float, float, float] = (-0.86, 0.86, -0.58, 0.58)
    edge_margin_m: float = 0.12


@dataclass(frozen=True)
class ClawMetryTaskDecision:
    """Parity mirror of `clawmetry.physical_ai.governance.Decision` enriched with Aetheris proof status."""

    request_id: str
    task_id: str
    action: str
    status: str
    reason: str
    send_to_controller: bool = False
    physical_stop_confirmed: bool = False
    max_sends_ceiling: int = 1
    cbf_min_slack: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AetherisClawMetryTaskGateAdapter:
    """Wraps ClawMetry's `TaskGate` contract with Microbrains CBF slack & `PHYSICAL_ACTUATOR` `max_sends=1`."""

    def __init__(
        self,
        task: ClawMetryTaskSpec,
        *,
        supported_actions: Iterable[str] = (),
        controls_enabled: bool = False,
        min_cbf_slack: float = 0.0,
    ) -> None:
        self.task = task
        self.supported_actions = frozenset(supported_actions)
        self.controls_enabled = bool(controls_enabled)
        self.min_cbf_slack = float(min_cbf_slack)
        self._seen: set[str] = set()

    def decide(
        self,
        *,
        request_id: str,
        task_id: str,
        action: str,
        observation: Dict[str, Any],
        now_s: float,
        object_id: Optional[str] = None,
        target_xy: Optional[Tuple[float, float]] = None,
        cbf_min_slack: Optional[float] = None,
        physical_stop_witness_pass: bool = False,
    ) -> ClawMetryTaskDecision:
        def _res(status: str, reason: str, send: bool = False) -> ClawMetryTaskDecision:
            return ClawMetryTaskDecision(
                request_id=request_id,
                task_id=task_id,
                action=action,
                status=status,
                reason=reason,
                send_to_controller=send,
                physical_stop_confirmed=bool(physical_stop_witness_pass),
                max_sends_ceiling=1,
                cbf_min_slack=_finite_or_none(cbf_min_slack),
            )

        if not request_id or not str(request_id).strip():
            return _res("denied", "A request identity is required")
        if request_id in self._seen:
            return _res("denied", "This request has already been handled (max_sends=1)")
        self._seen.add(request_id)
        if task_id != self.task.task_id:
            return _res("denied", "This request belongs to a different task")
        if action not in self.task.actions:
            return _res("denied", "This action is outside the task allowlist")
        if object_id is not None and object_id not in self.task.objects:
            return _res("denied", "This object is outside the task scope")

        stamp = _finite_or_none(observation.get("time_s"))
        margin = _finite_or_none(observation.get("margin_m"))
        if (
            observation.get("finite") is not True
            or stamp is None
            or margin is None
            or not (0.0 <= float(now_s) - stamp < 0.15)
        ):
            return _res("unknown", "Fresh measured robot state is unavailable")
        if margin < self.task.edge_margin_m:
            return _res("denied", "The robot needs more clearance from the table edge")

        if cbf_min_slack is not None:
            slack_val = _finite_or_none(cbf_min_slack)
            if slack_val is None or slack_val < self.min_cbf_slack:
                return _res("denied", "CBF barrier slack violated")

        if target_xy is not None:
            tx, ty = _finite_or_none(target_xy[0]), _finite_or_none(target_xy[1])
            x0, x1, y0, y1 = self.task.bounds_xy
            inset = self.task.edge_margin_m + 0.30
            if tx is None or ty is None or not (x0 + inset <= tx <= x1 - inset and y0 + inset <= ty <= y1 - inset):
                return _res("denied", "Destination is too close to the table edge")

        if action not in self.supported_actions:
            return _res("unavailable", "No qualified controller skill for this action")
        if not self.controls_enabled:
            return _res("observed", "Observation only. Controls are disabled")
        return _res("allowed", "Within task bounds, freshness, and CBF clearance", send=True)
