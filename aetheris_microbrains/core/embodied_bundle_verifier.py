"""M1: Offline Embodied Policy Bundle Contract Verifier & Sim-vs-Export Action Parity Checker (pure stdlib)."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .ed25519_and_uri_guard import ed25519_verify

_LOG = logging.getLogger(__name__)

BUNDLE_SCHEMA_VERSION = 1
DEFAULT_CONTROL_DT_S = 0.02
DEFAULT_RUNTIME_OBSERVATIONS: frozenset[str] = frozenset({
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "velocity_commands",
    "measured_total_current",
})
REQUIRED_POLICY_OUTPUTS: Tuple[str, ...] = ("motor_targets", "stiffness", "damping")
UNSAFE_BUNDLE_SUFFIXES: frozenset[str] = frozenset({".pt", ".pth", ".pkl", ".pickle", ".joblib"})


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


# ---------------------------------------------------------------------------
# Minimal Pure-Stdlib ONNX Protobuf Reader (`ModelProto` -> `GraphProto` I/O)
# ---------------------------------------------------------------------------


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    shift = 0
    val = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
        if shift > 63:
            raise ValueError("Truncated/overflow varint in ONNX protobuf")
    raise ValueError("Unexpected EOF reading varint in ONNX protobuf")


def _iter_proto_fields(buf: bytes) -> Iterable[Tuple[int, int, Any]]:
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            if pos + 8 > n:
                raise ValueError("Truncated fixed64 in ONNX protobuf")
            yield field_num, wire_type, buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:
            ln, pos = _read_varint(buf, pos)
            if pos + ln > n:
                raise ValueError("Truncated length-delimited field in ONNX protobuf")
            yield field_num, wire_type, buf[pos : pos + ln]
            pos += ln
        elif wire_type == 5:
            if pos + 4 > n:
                raise ValueError("Truncated fixed32 in ONNX protobuf")
            yield field_num, wire_type, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire_type={wire_type}")


def _parse_value_info_proto(raw: bytes) -> Tuple[str, List[int]]:
    name = ""
    dims: List[int] = []
    for fnum, wtype, val in _iter_proto_fields(raw):
        if fnum == 1 and wtype == 2:
            name = val.decode("utf-8", errors="strict")
        elif fnum == 2 and wtype == 2:  # TypeProto
            for tf_num, tw_type, t_val in _iter_proto_fields(val):
                if tf_num == 1 and tw_type == 2:  # TypeProto.Tensor
                    for sf_num, sw_type, s_val in _iter_proto_fields(t_val):
                        if sf_num == 2 and sw_type == 2:  # TensorShapeProto
                            for df_num, dw_type, d_val in _iter_proto_fields(s_val):
                                if df_num == 1 and dw_type == 2:  # Dimension
                                    dim_v = -1
                                    for vf_num, vw_type, v_val in _iter_proto_fields(d_val):
                                        if vf_num == 1 and vw_type == 0:
                                            dim_v = int(v_val)
                                    dims.append(dim_v)
    return name, dims


def extract_onnx_io_signature(onnx_bytes: bytes) -> Dict[str, Any]:
    """Decode input and output tensor names + static shapes from raw ONNX protobuf bytes."""
    if not onnx_bytes:
        raise ValueError("Empty policy.onnx payload")
    graph_bytes: Optional[bytes] = None
    for fnum, wtype, val in _iter_proto_fields(onnx_bytes):
        if fnum == 7 and wtype == 2:  # ModelProto.graph
            graph_bytes = val
            break
    if graph_bytes is None:
        raise ValueError("ONNX ModelProto missing GraphProto (field 7)")

    inputs: Dict[str, List[int]] = {}
    outputs: Dict[str, List[int]] = {}
    initializers: set[str] = set()
    for fnum, wtype, val in _iter_proto_fields(graph_bytes):
        if fnum == 5 and wtype == 2:  # GraphProto.initializer (TensorProto)
            for tf_num, tw_type, t_val in _iter_proto_fields(val):
                if tf_num == 8 and tw_type == 2:  # TensorProto.name
                    initializers.add(t_val.decode("utf-8", errors="strict"))
        elif fnum == 11 and wtype == 2:  # GraphProto.input
            nm, sh = _parse_value_info_proto(val)
            if nm:
                inputs[nm] = sh
        elif fnum == 12 and wtype == 2:  # GraphProto.output
            nm, sh = _parse_value_info_proto(val)
            if nm:
                outputs[nm] = sh

    for init_name in initializers:
        inputs.pop(init_name, None)

    return {"inputs": inputs, "outputs": outputs}


# ---------------------------------------------------------------------------
# Bundle Contract Validator & Sim-vs-Export Equivalence Checker
# ---------------------------------------------------------------------------


def verify_embodied_policy_bundle(
    bundle_dir: Path | str,
    *,
    expected_control_dt: float = DEFAULT_CONTROL_DT_S,
    supported_hardware_revisions: Optional[Sequence[str]] = None,
    allowed_runtime_obs: Iterable[str] = DEFAULT_RUNTIME_OBSERVATIONS,
    current_limit_bounds: Tuple[float, float] = (0.1, 120.0),
    forbid_unsafe_files: bool = True,
    verify_key: Optional[bytes | str] = None,
    signing_key: Optional[bytes | str] = None,
) -> Dict[str, Any]:
    """Verify an offline embodied control bundle against structural, hash, gain, current, and graph contracts."""
    root = Path(bundle_dir)
    problems: List[str] = []
    if not root.is_dir():
        return {"ok": False, "bundle_dir": str(root), "problems": [f"Bundle directory does not exist: {root}"]}

    root_res = root.resolve()
    if forbid_unsafe_files:
        for child in root.rglob("*"):
            if child.suffix.lower() in UNSAFE_BUNDLE_SUFFIXES:
                problems.append(f"Unsafe serialized model file rejected in bundle: {child.name}")
            if child.is_symlink():
                problems.append(f"Symlink file rejected in bundle: {child.name}")

    settings_path = root / "settings.json"
    metadata_path = root / "metadata.json"
    onnx_path = root / "policy.onnx"

    for req_p in (settings_path, metadata_path, onnx_path):
        if not req_p.is_file():
            problems.append(f"Missing required bundle file: {req_p.name}")
        else:
            try:
                req_p.resolve().relative_to(root_res)
            except ValueError:
                problems.append(f"Bundle artifact escapes bundle root: {req_p.name}")

    settings: Dict[str, Any] = {}
    metadata: Dict[str, Any] = {}
    if settings_path.is_file():
        try:
            loaded_s = json.loads(settings_path.read_text(encoding="utf-8"))
            if not isinstance(loaded_s, dict):
                problems.append("settings.json root must be a JSON object")
            else:
                settings = loaded_s
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"Failed to parse settings.json: {exc}")

    if metadata_path.is_file():
        try:
            loaded_m = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not isinstance(loaded_m, dict):
                problems.append("metadata.json root must be a JSON object")
            else:
                metadata = loaded_m
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"Failed to parse metadata.json: {exc}")

    onnx_bytes = b""
    if onnx_path.is_file():
        try:
            onnx_bytes = onnx_path.read_bytes()
        except OSError as exc:
            problems.append(f"Failed to read policy.onnx: {exc}")

    if settings:
        ver = settings.get("bundle_schema_version")
        if ver != BUNDLE_SCHEMA_VERSION:
            problems.append(f"Unsupported bundle_schema_version={ver!r}; expected {BUNDLE_SCHEMA_VERSION}")

        dt = settings.get("control_dt")
        if not _is_finite_num(dt) or abs(float(dt) - float(expected_control_dt)) > 1e-9:
            problems.append(f"Invalid control_dt={dt!r}; expected {expected_control_dt}")

        hw_rev = settings.get("hardware_revision")
        if supported_hardware_revisions is not None:
            if hw_rev not in set(supported_hardware_revisions):
                problems.append(f"Unsupported hardware_revision={hw_rev!r}")
        elif not isinstance(hw_rev, str) or not hw_rev.strip():
            problems.append("settings.json missing non-empty hardware_revision")

        for rng_k in ("vx_range", "vy_range", "wz_range"):
            rval = settings.get(rng_k)
            if not (isinstance(rval, list) and len(rval) >= 2 and all(_is_finite_num(x) for x in rval)):
                problems.append(f"settings.json missing valid range '{rng_k}'")
            elif float(rval[0]) > float(rval[-1]):
                problems.append(f"settings.json range '{rng_k}' must be ordered low <= high")

        for opt_rng in ("root_height_range", "root_pitch_range", "root_roll_range", "compliance_range"):
            if opt_rng in settings:
                rval = settings[opt_rng]
                if not (isinstance(rval, list) and len(rval) >= 2 and all(_is_finite_num(x) for x in rval)) or float(rval[0]) > float(rval[-1]):
                    problems.append(f"settings.json optional range '{opt_rng}' invalid")

        names = settings.get("policy_joint_names")
        if not (isinstance(names, list) and names and all(isinstance(n, str) and n for n in names)):
            problems.append("policy_joint_names must be a non-empty list of joint names")
            names = []
        elif len(set(names)) != len(names):
            problems.append("policy_joint_names contains duplicates")

        for gain_k in ("default_pose", "default_pose_kp", "default_pose_kd"):
            vals = settings.get(gain_k)
            if not (isinstance(vals, list) and all(_is_finite_num(v) for v in vals)):
                problems.append(f"{gain_k} must be a list of finite numbers")
            elif names and len(vals) != len(names):
                problems.append(f"{gain_k} length ({len(vals)}) != len(policy_joint_names) ({len(names)})")
            elif gain_k != "default_pose" and any(float(v) < 0.0 for v in vals):
                problems.append(f"{gain_k} contains negative gain")

        scale = settings.get("joint_pos_action_scale", 0.25)
        if not (_is_finite_num(scale) and float(scale) > 0.0):
            problems.append("joint_pos_action_scale must be a positive finite number")

        if bool(settings.get("warn_max_current", False)):
            problems.append("warn_max_current debug override must be False for hardware deployment")
        if settings.get("apply_current_limits") is not True:
            problems.append("apply_current_limits must be strictly True for hardware deployment")
        max_cur = settings.get("max_total_current")
        lo_cur, hi_cur = float(current_limit_bounds[0]), float(current_limit_bounds[1])
        if not _is_finite_num(max_cur) or not (lo_cur <= float(max_cur) <= hi_cur):
            problems.append(f"max_total_current={max_cur!r} must fall in [{lo_cur}, {hi_cur}]")

        allowed_set = set(allowed_runtime_obs)
        p_inputs = settings.get("policy_inputs")
        if not (isinstance(p_inputs, list) and p_inputs and all(isinstance(i, str) and i for i in p_inputs)):
            problems.append("policy_inputs must be a non-empty list of observation names")
            p_inputs = []
        else:
            unknown = sorted(set(p_inputs) - allowed_set)
            if unknown:
                problems.append(f"Unsupported runtime observation inputs: {unknown}")
            if len(set(p_inputs)) != len(p_inputs):
                problems.append("policy_inputs contains duplicates")

        p_outputs = settings.get("policy_outputs")
        if not (isinstance(p_outputs, list) and all(isinstance(o, str) and o for o in p_outputs)):
            problems.append("policy_outputs must be a list of output names")
            p_outputs = []
        else:
            missing_req = [o for o in REQUIRED_POLICY_OUTPUTS if o not in p_outputs]
            if missing_req:
                problems.append(f"policy_outputs missing required keys: {missing_req}")

        carry = settings.get("carry", {})
        if not isinstance(carry, dict) or not all(
            isinstance(cname, str)
            and cname
            and isinstance(dims, list)
            and dims
            and all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in dims)
            for cname, dims in carry.items()
        ):
            problems.append("carry must map state names to lists of positive integer dimensions")
            carry = {}
        else:
            for cname in carry:
                if f"updated_{cname}" not in p_outputs:
                    problems.append(f"carry input '{cname}' missing matching 'updated_{cname}' output")

        if onnx_bytes and names and p_inputs and p_outputs:
            try:
                sig = extract_onnx_io_signature(onnx_bytes)
            except ValueError as exc:
                problems.append(f"Invalid ONNX graph in policy.onnx: {exc}")
                sig = None
            if sig is not None:
                expected_in = set(p_inputs) | set(carry.keys())
                got_in = set(sig["inputs"].keys())
                if got_in != expected_in:
                    problems.append(f"ONNX graph inputs {sorted(got_in)} != declared {sorted(expected_in)}")
                got_out = set(sig["outputs"].keys())
                for req_o in p_outputs:
                    if req_o not in got_out:
                        problems.append(f"ONNX graph missing declared output '{req_o}'")
                n_joints = len(names)
                for vec_out in REQUIRED_POLICY_OUTPUTS:
                    if vec_out in sig["outputs"] and sig["outputs"][vec_out]:
                        last_dim = sig["outputs"][vec_out][-1]
                        if last_dim > 0 and last_dim != n_joints:
                            problems.append(f"ONNX output '{vec_out}' trailing dim {last_dim} != {n_joints}")

    if metadata and onnx_bytes:
        hashes = metadata.get("hashes")
        if not isinstance(hashes, Mapping):
            problems.append("metadata.json missing 'hashes' object")
        else:
            want_hex = str(hashes.get("policy.onnx") or "").strip().lower()
            got_hex = hashlib.sha256(onnx_bytes).hexdigest()
            if not want_hex or want_hex != got_hex:
                problems.append("SHA-256 mismatch for policy.onnx vs metadata.json")
            data_path = root / "policy.onnx.data"
            if data_path.is_file():
                want_data = str(hashes.get("policy.onnx.data") or "").strip().lower()
                got_data = hashlib.sha256(data_path.read_bytes()).hexdigest()
                if not want_data or want_data != got_data:
                    problems.append("SHA-256 mismatch for policy.onnx.data vs metadata.json")

        sig_hex = metadata.get("signature")
        alg = str(metadata.get("signature_algorithm") or "").strip().lower()
        if verify_key is not None or signing_key is not None or sig_hex is not None:
            unsigned_meta = {k: v for k, v in metadata.items() if k not in {"signature", "signature_algorithm"}}
            payload_bytes = _canonical_json({"settings": settings, "metadata": unsigned_meta}).encode("utf-8")
            if alg == "ed25519" or verify_key is not None:
                if verify_key is None or not isinstance(sig_hex, str):
                    problems.append("Ed25519 bundle signature missing verify_key or signature hex")
                else:
                    try:
                        if not ed25519_verify(verify_key, payload_bytes, bytes.fromhex(sig_hex)):
                            problems.append("Ed25519 bundle signature verification failed")
                    except ValueError:
                        problems.append("Malformed Ed25519 signature hex in metadata.json")
            elif signing_key is not None:
                key_b = signing_key.encode("utf-8") if isinstance(signing_key, str) else bytes(signing_key)
                expected_mac = hmac.new(key_b, payload_bytes, hashlib.sha256).hexdigest()
                if not isinstance(sig_hex, str) or not hmac.compare_digest(expected_mac, sig_hex.lower()):
                    problems.append("HMAC-SHA256 bundle signature verification failed")

    return {
        "ok": len(problems) == 0,
        "bundle_dir": str(root),
        "problems": problems,
        "hardware_revision": settings.get("hardware_revision"),
        "joint_count": len(settings.get("policy_joint_names") or []),
    }


def verify_sim_export_action_equivalence(
    *,
    raw_actions: Sequence[float],
    exported_motor_targets: Sequence[float],
    action_scale: Union[float, Sequence[float]],
    action_offset: Union[float, Sequence[float]],
    uses_dynamic_offset: bool = False,
    term_is_dynamic_offset: bool = False,
    fixed_joint_overrides: Optional[Mapping[str, float]] = None,
    joint_names: Optional[Sequence[str]] = None,
    atol: float = 1e-4,
) -> Dict[str, Any]:
    """Verify exported inference motor targets match simulation affine scaling within `atol` rad."""
    if uses_dynamic_offset != term_is_dynamic_offset:
        return {
            "ok": False,
            "reason": "offset_strategy_mismatch",
            "max_abs_diff": float("inf"),
            "mismatched_joints": [],
        }

    n = len(raw_actions)
    if n == 0 or len(exported_motor_targets) != n:
        return {
            "ok": False,
            "reason": "action_length_mismatch",
            "max_abs_diff": float("inf"),
            "mismatched_joints": [],
        }

    def _expand(v: Union[float, Sequence[float]]) -> Optional[List[float]]:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return [float(v)] * n
        seq = list(v)
        if len(seq) != n:
            return None
        return [float(x) for x in seq]

    scales = _expand(action_scale)
    offsets = _expand(action_offset)
    if scales is None or offsets is None:
        return {
            "ok": False,
            "reason": "scale_or_offset_dimension_mismatch",
            "max_abs_diff": float("inf"),
            "mismatched_joints": [],
        }

    expected = [float(raw_actions[i]) * scales[i] + offsets[i] for i in range(n)]
    if fixed_joint_overrides:
        names = list(joint_names or [f"joint_{i}" for i in range(n)])
        idx_map = {name: idx for idx, name in enumerate(names)}
        for jname, fval in fixed_joint_overrides.items():
            if jname not in idx_map:
                return {
                    "ok": False,
                    "reason": f"unknown_fixed_joint:{jname}",
                    "max_abs_diff": float("inf"),
                    "mismatched_joints": [],
                }
            expected[idx_map[jname]] = float(fval)

    diffs = [abs(float(exported_motor_targets[i]) - expected[i]) for i in range(n)]
    max_diff = max(diffs)
    mismatched = [
        {
            "index": i,
            "joint": joint_names[i] if joint_names and i < len(joint_names) else f"joint_{i}",
            "diff_rad": diffs[i],
        }
        for i, d in enumerate(diffs)
        if not math.isfinite(d) or d > float(atol)
    ]
    return {
        "ok": len(mismatched) == 0 and math.isfinite(max_diff),
        "reason": "ok" if not mismatched else "motor_target_affine_mismatch",
        "max_abs_diff": max_diff,
        "mismatched_joints": mismatched,
    }


__all__ = [
    "BUNDLE_SCHEMA_VERSION",
    "DEFAULT_CONTROL_DT_S",
    "DEFAULT_RUNTIME_OBSERVATIONS",
    "REQUIRED_POLICY_OUTPUTS",
    "extract_onnx_io_signature",
    "verify_embodied_policy_bundle",
    "verify_sim_export_action_equivalence",
]
