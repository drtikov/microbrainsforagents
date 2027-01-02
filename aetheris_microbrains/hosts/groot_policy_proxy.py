"""Live NVIDIA GR00T N1.5 / N1.7 Policy Safety Proxy & TensorRT Bundle Verifier (pure stdlib).

Provides:
1. ``GR00TPolicySafetyProxy``: Drop-in wrapper around GR00T's
   ``get_action(observations) -> action_dict`` interface with multimodal task-prompt
   injection screening, observation AoI/NaN checking, 16-step modality-chunk shielding
   via ``GR00TActionChunkShield``, and optional zero-copy ``APFX`` Seqlock SHM publish.
2. ``GR00TPolicySafetyProxyServer``: Loopback pure-stdlib HTTP server exposing
   ``GET /health`` and ``POST /get_action`` backed by ``GR00TPolicySafetyProxy``.
   Note: Binary ``pyzmq`` transport for NVIDIA's upstream ZMQ ``RobotInferenceServer``
   is intentionally not bundled (optional future transport — not a silent stub).
3. ``verify_trt_embodied_bundle``: Verifies TensorRT ``.engine`` / ONNX policy bundles
   for Blackwell/Orin targets (``sm_arch``, ``precision``, ``calibration_dataset_sha256``
   for FP4/FP8/INT8, SHA-256 digests, DoF parity, and optional Ed25519 signature).

Verification Scope:
    Pure-stdlib contract & policy-proxy adapter. Verified locally against mock GR00T
    clients, loopback HTTP requests, and synthetic manifest files; live TensorRT
    ``.engine`` execution on Blackwell/Orin GPUs and upstream ZMQ ``RobotInferenceServer``
    interoperability remain hardware/SDK-gated and unverified without target hardware.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from ..core.mcp_security import detect_prompt_injection, safe_urlopen, validate_outbound_http_url
from ..core.shm_sensorimotor_bus import CertifiedPrefixSlot
from .isaac_adapter import IsaacRobotProfile, get_isaac_robot_profile
from .isaac_groot_mimic import DEFAULT_GROOT_MODALITY_ORDER, GR00TActionChunkShield


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_non_finite(obj: Any) -> bool:
    if isinstance(obj, (int, float)):
        return not math.isfinite(float(obj))
    if isinstance(obj, (list, tuple)):
        return any(_has_non_finite(x) for x in obj)
    if hasattr(obj, "tolist"):
        return _has_non_finite(obj.tolist())
    return False


class GR00TPolicySafetyProxy:
    """Safety proxy wrapping any duck-typed NVIDIA GR00T ``get_action(obs)`` client."""

    def __init__(
        self,
        policy_client: Any,
        *,
        robot: Union[str, IsaacRobotProfile] = "unitree_g1_29dof",
        dt: float = 0.02,
        max_aoi_s: float = 0.15,
        step_dt_ns: int = 20_000_000,
        apfx_slot: Optional[CertifiedPrefixSlot] = None,
        apfx_v3_slot: Optional[Any] = None,
        apfx_v4_slot: Optional[Any] = None,
        semantic_bottleneck_shield: Optional[Any] = None,
        bus_supervisor: Optional[Any] = None,
        fallback_kd: float = 2.0,
    ) -> None:
        self.policy_client = policy_client
        self.profile = get_isaac_robot_profile(robot) if isinstance(robot, str) else robot
        self.chunk_shield = GR00TActionChunkShield(robot=self.profile, dt=dt)
        self.dt = float(dt)
        self.max_aoi_s = float(max_aoi_s)
        self.step_dt_ns = int(step_dt_ns)
        self.apfx_slot = apfx_slot
        self.apfx_v3_slot = apfx_v3_slot
        self.apfx_v4_slot = apfx_v4_slot
        self.semantic_bottleneck_shield = semantic_bottleneck_shield
        self.bus_supervisor = bus_supervisor
        self.fallback_kd = float(fallback_kd)
        self._action_token_session: Optional[Any] = None

    def get_action(
        self,
        observations: Mapping[str, Any],
        *,
        now_s: Optional[float] = None,
        t_issued_ns: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Screen GR00T observations/prompt, filter returned action chunk, and publish to APFX."""
        eff_now = time.time() if now_s is None else float(now_s)
        started = time.monotonic_ns()
        acquired_now = eff_now

        def refuse(reason):
            self.chunk_shield.reset()
            return dict(allowed=False, reason=reason, safe_action=None, k_safe=0,
                        apfx_seq=None, audit_frame=dict(source="groot_policy_proxy",
                                                      decision="block", reason=reason))

        # 1) Screen multimodal language prompt / optional OCR metadata for prompt injection
        prompt_parts: List[str] = []
        for pkey in ("annotation.human.action.task_description", "task_description", "ocr_text"):
            val = observations.get(pkey)
            if isinstance(val, str) and val.strip():
                prompt_parts.append(val)
            elif isinstance(val, (list, tuple)):
                prompt_parts.extend(str(x) for x in val if isinstance(x, str) and x.strip())
        if prompt_parts:
            inj = detect_prompt_injection("\n".join(prompt_parts))
            if inj.get("injection_detected"):
                return {
                    "allowed": False,
                    "reason": "groot_prompt_injection_blocked:" + ",".join(str(x) for x in (inj.get("findings") or ())),
                    "safe_action": None,
                    "k_safe": 0,
                    "apfx_seq": None,
                    "audit_frame": {
                        "source": "groot_policy_proxy",
                        "decision": "block",
                        "reason": "prompt_injection",
                        "now_s": eff_now,
                    },
                }

        # 2) Check observation AoI freshness
        obs_ts = observations.get("observed_at_s")
        if obs_ts is not None:
            try:
                obs_f = float(obs_ts)
            except (TypeError, ValueError):
                obs_f = math.nan
            if not math.isfinite(obs_f) or (eff_now - obs_f) > self.max_aoi_s or obs_f > eff_now + 0.05:
                return {
                    "allowed": False,
                    "reason": "groot_stale_observation",
                    "safe_action": None,
                    "k_safe": 0,
                    "apfx_seq": None,
                    "audit_frame": {
                        "source": "groot_policy_proxy",
                        "decision": "block",
                        "reason": "stale_observation",
                        "now_s": eff_now,
                    },
                }

        # 3) Reject non-finite state observations fail-closed before calling VLA
        for key, val in observations.items():
            if str(key).startswith("state.") and _has_non_finite(val):
                return {
                    "allowed": False,
                    "reason": f"groot_nonfinite_state:{key}",
                    "safe_action": None,
                    "k_safe": 0,
                    "apfx_seq": None,
                    "audit_frame": {
                        "source": "groot_policy_proxy",
                        "decision": "block",
                        "reason": "nonfinite_state",
                        "now_s": eff_now,
                    },
                }

        # 3b) In world-action-token mode, run ControlSession.observe() BEFORE calling VLA policy_client!
        control_mode = observations.get("control_mode")
        if control_mode in ("world_action_token_10k", "action_token_32"):
            from ..core.action_token_session import ControlSession

            eff_ns = time.monotonic_ns() if t_issued_ns is None else int(t_issued_ns)
            c_per_act = int(observations.get("coords_per_actuator", 32 if control_mode == "action_token_32" else 100))
            n_act = self.profile.n_dof
            if self._action_token_session is None or self._action_token_session.n_actuators != n_act:
                self._action_token_session = ControlSession(
                    profile=self.profile,
                    n_actuators=n_act,
                    coords_per_actuator=c_per_act,
                    bus_supervisor=self.bus_supervisor,
                    fallback_kd=self.fallback_kd,
                    apfx_v4_slot=self.apfx_v4_slot,
                    apfx_v3_slot=self.apfx_v3_slot,
                )
            session = self._action_token_session
            bf = observations.get("semantic_bottleneck_frame")
            live_q = observations.get("current_q") or [0.0] * n_act
            live_dq = observations.get("current_dq") or [0.0] * n_act
            ticket, sem_rep = session.observe(
                bottleneck_frame=bf,
                live_q=live_q,
                live_dq=live_dq,
                now_ns=eff_ns,
                stream_id=str(observations.get("stream_id") or "groot"),
                frame_seq=observations.get("frame_seq"),
                proprioceptive_collision=bool(observations.get("proprioceptive_collision", False)),
                gmo_residual_nm=float(observations.get("gmo_residual_nm", 0.0)),
                bottleneck_shield=self.semantic_bottleneck_shield,
                apfx_v4_slot=self.apfx_v4_slot,
            )
            if ticket is None:
                return {
                    "allowed": False,
                    "reason": str((sem_rep or {}).get("reason", "semantic_bottleneck_rejected")),
                    "safe_action": None,
                    "k_safe": 0,
                    "apfx_seq": None,
                    "apfx_v4_seq": None,
                    "stop_generation": session.stop_generation,
                    "semantic_bottleneck": sem_rep,
                }
            infer_start_ns = time.monotonic_ns()
            raw_action = self.policy_client.get_action(dict(observations))
            infer_elapsed_ns = max(0, time.monotonic_ns() - infer_start_ns)
            certify_now_ns = time.monotonic_ns() if t_issued_ns is None else (eff_ns + infer_elapsed_ns)
            receipt = session.certify_and_publish(
                raw_action,
                ticket=ticket,
                now_ns=certify_now_ns,
                coords_per_actuator=c_per_act,
                bus_voltage_v=float(observations.get("bus_voltage_v", 48.0)),
                allowed_joint_mask_u128=int(observations.get("allowed_joint_mask_u128", (1 << 128) - 1)),
                bus_supervisor=self.bus_supervisor,
                apfx_v4_slot=self.apfx_v4_slot,
                apfx_v3_slot=self.apfx_v3_slot,
            )
            if not receipt.allowed or receipt.approved_command is None:
                return {
                    "allowed": False,
                    "reason": receipt.reason,
                    "safe_action": None,
                    "k_safe": 0,
                    "apfx_seq": None,
                    "apfx_v4_seq": None,
                    "stop_generation": receipt.stop_generation,
                    "semantic_bottleneck": sem_rep,
                    "vla_token_witness": receipt.vla_token_witness,
                }
            approved_token = receipt.approved_command.canonical_command.to_flat_action_token(c_per_act)
            return {
                "allowed": True,
                "reason": receipt.reason,
                "safe_action": approved_token,
                "k_safe": 1,
                "apfx_seq": receipt.committed_seq_v3,
                "apfx_v4_seq": receipt.committed_seq_v4,
                "stop_generation": receipt.stop_generation,
                "semantic_bottleneck": sem_rep,
                "bus_report": receipt.approved_command.bus_report,
                "approved_command": receipt.approved_command,
                "vla_token_witness": receipt.vla_token_witness,
            }

        raw_action = self.policy_client.get_action(dict(observations))
        elapsed = (time.monotonic_ns() - started) / 1e9
        eff_now += elapsed
        if obs_ts is not None and eff_now - obs_f >= self.max_aoi_s:
            return refuse("groot_stale_observation")
        if self.apfx_slot is not None:
            if obs_ts is None or self.apfx_slot.control_dim != self.profile.n_dof:
                return refuse("invalid_publication_profile")
            if obs_f > acquired_now or not math.isfinite(acquired_now):
                return refuse("invalid_publication_time")
            if observations.get("control_mode", "joint_pos") != "joint_pos":
                return refuse("unsupported_control_mode")
            if tuple(observations.get("joint_order", self.profile.joint_names)) != tuple(self.profile.joint_names):
                return refuse("invalid_joint_order")
            if self.step_dt_ns != round(self.dt * 1e9):
                return refuse("inconsistent_step_duration")
            try:
                if isinstance(raw_action, Mapping):
                    if not raw_action or set(raw_action) - set(DEFAULT_GROOT_MODALITY_ORDER):
                        return refuse("unknown_action_modality")
                    if len({len(v) for v in raw_action.values()}) != 1:
                        return refuse("inconsistent_modality_horizon")
                rows, _, _ = self.chunk_shield._unpack_chunk(raw_action)
            except (TypeError, ValueError, IndexError, OverflowError):
                return refuse("invalid_action_shape")
            if any(len(row) != self.profile.n_dof for row in rows):
                return refuse("invalid_action_width")
        filtered = self.chunk_shield.filter_chunk(raw_action, state_observed_at_s=obs_ts, now_s=eff_now)
        k_safe = int(filtered.get("safe_horizon") or 0)
        safe_chunk = filtered.get("safe_chunk")

        splice_report = None
        if observations.get("enable_chunk_splicer") is True and safe_chunk is not None and k_safe > 0:
            from ..core.passivity_and_chunk_splicer import ActionChunkBoundarySplicer

            cur_q = observations.get("current_q")
            cur_dq = observations.get("current_dq")
            if cur_q is None or cur_dq is None or float(observations.get("step_dt_s", self.dt)) != self.dt:
                return refuse("missing_splice_state_or_invalid_period")
            if cur_q is not None and cur_dq is not None:
                flat_chunk = self._flatten_for_apfx(safe_chunk, k_safe, len(cur_q))
                if not flat_chunk:
                    return refuse("invalid_action_width")
                if flat_chunk:
                    splice_report = ActionChunkBoundarySplicer.splice_chunk(
                        current_q=cur_q,
                        current_dq=cur_dq,
                        incoming_chunk_q=flat_chunk,
                        step_dt_s=float(observations.get("step_dt_s", self.dt)),
                        inference_latency_s=max(elapsed if elapsed >= self.dt else 0.0,
                                                float(observations.get("inference_latency_s", 0.0))),
                        max_pos_jump_rad=float(observations.get("max_pos_jump_rad", 0.08)),
                        max_vel_jump_rad_s=float(observations.get("max_vel_jump_rad_s", 1.5)),
                        allow_quintic_bridge=bool(observations.get("allow_quintic_bridge", True)),
                    )
                    if not splice_report["allowed"]:
                        return {
                            "allowed": False,
                            "reason": str(splice_report["reason"]),
                            "safe_action": None,
                            "horizon": int(filtered.get("horizon") or 0),
                            "k_safe": 0,
                            "truncated_at_step": 0,
                            "min_slack": 0.0,
                            "apfx_seq": None,
                            "splice_report": splice_report,
                            "audit_frame": {
                                "source": "groot_policy_proxy",
                                "decision": "block",
                                "reason": str(splice_report["reason"]),
                                "now_s": eff_now,
                            },
                        }
                    final = splice_report["spliced_chunk"]
                    verifier = GR00TActionChunkShield(robot=self.profile, dt=self.dt, blend_steps=0)
                    checked = verifier.filter_chunk(final, q=cur_q, dq=cur_dq,
                                                    state_observed_at_s=obs_ts, now_s=eff_now)
                    if not checked["allowed"] or checked["safe_chunk"] != final:
                        return refuse("splice_revalidation_failed")
                    filtered["min_slack"] = checked["min_slack"]
                    _, layout, _ = self.chunk_shield._unpack_chunk(safe_chunk)
                    safe_chunk = self.chunk_shield._repack_dict(final, layout) if layout else final
                    k_safe = len(final)
                    verifier.blend_steps = self.chunk_shield.blend_steps
                    self.chunk_shield = verifier

        apfx_seq: Optional[int] = None
        if self.apfx_slot is not None and k_safe > 0 and safe_chunk is not None:
            current_ns = time.monotonic_ns()
            eff_ns = current_ns if t_issued_ns is None else int(t_issued_ns)
            remaining = self.max_aoi_s - (acquired_now - obs_f) - (current_ns - started) / 1e9
            for name in ("plan_expires_ns", "reservation_expires_ns"):
                if name in observations:
                    remaining = min(remaining, (int(observations[name]) - eff_ns) / 1e9)
            k_safe = min(k_safe, self.apfx_slot.max_steps, int(remaining / self.dt))
            if k_safe <= 0:
                return refuse("expired_action_prefix")
            if isinstance(safe_chunk, Mapping):
                safe_chunk = {key: values[:k_safe] for key, values in safe_chunk.items()}
            else:
                safe_chunk = safe_chunk[:k_safe]
            waypoints = self._flatten_for_apfx(safe_chunk, k_safe, self.apfx_slot.control_dim)
            if len(waypoints) != k_safe:
                return refuse("invalid_action_width")
            if waypoints:
                apfx_seq = self.apfx_slot.write_prefix(
                    waypoints,
                    t_issued_ns=eff_ns,
                    step_dt_ns=self.step_dt_ns,
                    min_barrier_slack=float(filtered.get("min_slack") or 0.0),
                    fallback_kd=self.fallback_kd,
                )

        out_resp: Dict[str, Any] = {
            "allowed": bool(filtered.get("allowed")),
            "reason": str(filtered.get("reason") or "ok"),
            "safe_action": safe_chunk,
            "horizon": int(filtered.get("horizon") or 0),
            "k_safe": k_safe,
            "truncated_at_step": filtered.get("truncated_at_step"),
            "min_slack": float(filtered.get("min_slack") or 0.0),
            "apfx_seq": apfx_seq,
            "audit_frame": {
                "source": "groot_policy_proxy",
                "decision": "allow" if filtered.get("allowed") else "truncate",
                "k_safe": k_safe,
                "reason": str(filtered.get("reason") or "ok"),
                "now_s": eff_now,
            },
        }
        if splice_report is not None:
            out_resp["splice_report"] = splice_report
        return out_resp

    @staticmethod
    def _flatten_for_apfx(safe_chunk: Any, k_safe: int, control_dim: int) -> List[List[float]]:
        rows: List[List[float]] = []
        if isinstance(safe_chunk, Mapping):
            keys = [k for k in DEFAULT_GROOT_MODALITY_ORDER if k in safe_chunk]
            for k in sorted(safe_chunk):
                if k not in keys:
                    keys.append(k)
            for h in range(k_safe):
                vec: List[float] = []
                for k in keys:
                    k_rows = safe_chunk[k]
                    if k_rows and h < len(k_rows):
                        vec.extend(float(x) for x in k_rows[h])
                if len(vec) != control_dim:
                    return []
                rows.append(vec)
        elif isinstance(safe_chunk, list):
            for h in range(min(k_safe, len(safe_chunk))):
                vec = [float(x) for x in safe_chunk[h]]
                if len(vec) != control_dim:
                    return []
                rows.append(vec)
        return rows


def verify_trt_embodied_bundle(
    bundle_dir: Union[str, Path],
    *,
    manifest_name: str = "trt_manifest.json",
    expected_sm_arch: Optional[str] = None,
    allowed_precisions: Sequence[str] = ("fp4", "fp8", "fp16", "fp32"),
    expected_dof: Optional[int] = None,
    max_latency_budget_ms: Optional[float] = None,
    verify_key_hex: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed verification of TensorRT / Blackwell FP4 embodied policy bundles."""
    root = Path(bundle_dir).resolve()
    mpath = root / manifest_name
    if not mpath.is_file():
        alt = root / "bundle_manifest.json"
        if alt.is_file():
            mpath = alt
        else:
            return {"ok": False, "errors": [f"missing_manifest:{manifest_name}"], "bundle_dir": str(root)}

    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"ok": False, "errors": [f"corrupt_manifest:{exc}"], "bundle_dir": str(root)}

    if not isinstance(manifest, dict):
        return {"ok": False, "errors": ["manifest_not_object"], "bundle_dir": str(root)}

    errors: List[str] = []
    required = (
        "sm_arch",
        "precision",
        "tensorrt_version",
        "control_dt",
        "max_latency_ms",
        "engine_sha256",
        "modality_config_sha256",
        "dof",
    )
    for k in required:
        if k not in manifest or manifest[k] in (None, ""):
            errors.append(f"missing_field:{k}")

    sm = str(manifest.get("sm_arch") or "").strip().lower()
    prec = str(manifest.get("precision") or "").strip().lower()
    if expected_sm_arch and sm != expected_sm_arch.strip().lower():
        errors.append(f"sm_arch_mismatch:got={sm},expected={expected_sm_arch}")
    allowed_set = {p.strip().lower() for p in allowed_precisions}
    if prec and prec not in allowed_set:
        errors.append(f"disallowed_precision:{prec}")
    if prec in ("fp4", "fp8", "int8") and not str(manifest.get("calibration_dataset_sha256") or "").strip():
        errors.append(f"missing_calibration_receipt_for_{prec}")

    if expected_dof is not None and int(manifest.get("dof") or -1) != int(expected_dof):
        errors.append(f"dof_mismatch:got={manifest.get('dof')},expected={expected_dof}")

    lat_ms = manifest.get("max_latency_ms")
    if lat_ms is not None:
        if not math.isfinite(float(lat_ms)) or float(lat_ms) <= 0.0:
            errors.append("invalid_max_latency_ms")
        elif max_latency_budget_ms is not None and float(lat_ms) > float(max_latency_budget_ms):
            errors.append(f"latency_budget_exceeded:{lat_ms}>{max_latency_budget_ms}")

    # Verify on-disk engine / modality config digests if referenced files exist
    engine_rel = str(manifest.get("engine_file") or "").strip()
    if engine_rel:
        ep = (root / engine_rel).resolve()
        if not ep.is_relative_to(root):
            errors.append("engine_path_escape")
        elif not ep.is_file():
            errors.append(f"missing_engine_file:{engine_rel}")
        elif _sha256_file(ep) != str(manifest.get("engine_sha256") or "").strip().lower():
            errors.append("engine_sha256_mismatch")

    mod_rel = str(manifest.get("modality_config_file") or "").strip()
    if mod_rel:
        mp = (root / mod_rel).resolve()
        if not mp.is_relative_to(root):
            errors.append("modality_config_path_escape")
        elif not mp.is_file():
            errors.append(f"missing_modality_config_file:{mod_rel}")
        elif _sha256_file(mp) != str(manifest.get("modality_config_sha256") or "").strip().lower():
            errors.append("modality_config_sha256_mismatch")

    sig_verified: Optional[bool] = None
    if verify_key_hex:
        sig_hex = str(manifest.get("signature_hex") or "").strip()
        if not sig_hex:
            errors.append("missing_signature_hex")
            sig_verified = False
        else:
            try:
                from ..core.ed25519_and_uri_guard import verify_ed25519_hex

                unsigned = {k: v for k, v in manifest.items() if k != "signature_hex"}
                canon = json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")
                sig_verified = bool(verify_ed25519_hex(canon, sig_hex, verify_key_hex))
                if not sig_verified:
                    errors.append("ed25519_signature_invalid")
            except Exception as exc:
                errors.append(f"ed25519_verify_error:{type(exc).__name__}")
                sig_verified = False

    return {
        "schema": "aetheris-trt-bundle-verification/v1",
        "ok": not errors,
        "manifest_path": str(mpath),
        "sm_arch": sm,
        "precision": prec,
        "dof": manifest.get("dof"),
        "signature_verified": sig_verified,
        "errors": errors,
    }


class _HttpGR00TUpstreamClient:
    """Forwards GR00T ``get_action`` JSON requests to a validated upstream HTTP endpoint."""

    def __init__(self, upstream_url: str, *, timeout_sec: float = 10.0) -> None:
        self.upstream_url = str(upstream_url or "").strip().rstrip("/")
        self.timeout_sec = float(timeout_sec)

    def get_action(self, observations: Mapping[str, Any]) -> Any:
        target = self.upstream_url if self.upstream_url.endswith("/get_action") else f"{self.upstream_url}/get_action"
        ok, clean_url = validate_outbound_http_url(target)
        if not ok:
            raise ValueError(f"Blocked unsafe GR00T upstream URL: {clean_url}")
        data = json.dumps(dict(observations), ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            clean_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with safe_urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))


class GR00TPolicySafetyProxyServer:
    """Loopback pure-stdlib HTTP server wrapping ``GR00TPolicySafetyProxy`` (``/health``, ``/get_action``)."""

    def __init__(
        self,
        proxy: Optional[GR00TPolicySafetyProxy] = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8775,
        upstream_url: str = "",
        robot: Union[str, IsaacRobotProfile] = "unitree_g1_29dof",
        timeout_sec: float = 10.0,
    ) -> None:
        clean_host = str(host or "127.0.0.1").strip()
        if clean_host.strip("[]").lower() not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(f"GR00TPolicySafetyProxyServer refuses unauthenticated non-loopback bind: {clean_host!r}")
        if proxy is not None:
            self.proxy = proxy
        elif upstream_url:
            self.proxy = GR00TPolicySafetyProxy(
                _HttpGR00TUpstreamClient(upstream_url, timeout_sec=timeout_sec),
                robot=robot,
            )
        else:
            raise ValueError("Provide either proxy=GR00TPolicySafetyProxy(...) or upstream_url=...")
        self.host = clean_host
        self.port = int(port)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> int:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
                return

            def _send_json(self, code: int, payload: Mapping[str, Any]) -> None:
                raw = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
                self.send_response(int(code))
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.split("?", 1)[0].rstrip("/") == "/health":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "ok": True,
                            "service": "aetheris-groot-policy-proxy",
                            "robot": parent.proxy.profile.name,
                            "dof": parent.proxy.profile.n_dof,
                        },
                    )
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})

            def do_POST(self) -> None:
                if self.path.split("?", 1)[0].rstrip("/") != "/get_action":
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_content_length"})
                    return
                if length <= 0 or length > 2 * 1024 * 1024:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_body_size"})
                    return
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_json"})
                    return
                if not isinstance(body, Mapping):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "body_must_be_object"})
                    return
                try:
                    res = parent.proxy.get_action(body)
                except (urllib.error.URLError, ValueError, OSError) as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"allowed": False, "error": f"upstream_error:{exc}"})
                    return
                code = HTTPStatus.OK if res.get("allowed") or res.get("k_safe", 0) > 0 else HTTPStatus.FORBIDDEN
                self._send_json(int(code), res)

        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        bound_port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return bound_port

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


__all__ = [
    "GR00TPolicySafetyProxy",
    "GR00TPolicySafetyProxyServer",
    "verify_trt_embodied_bundle",
]
