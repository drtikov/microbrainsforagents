"""Pure-stdlib Tier-0 Computer-Use Visual Firewall, Bidirectional MCP Reverse-Request
Gate (`sampling/createMessage` & `elicitation/create`), Sealed Boot Posture Latch,
Owner-Verified UDS Socket Guard, and AST/Lexer-Certified Read-Only Shell Auto-Admission (`v0.46.0`).

Delegates deterministic checks to `#![no_std]` Rust `aetheris-rt-core` (`C-ABI 0x002E0001`)
when available, with exact pure-stdlib Python mirrors when absent or disabled.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import os
from pathlib import Path
import re
import shlex
import stat
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .native_rt_bridge import get_native_rt_bridge

Q16_ONE = 65_536
MIN_SINK_OPACITY_Q16 = 13_107  # ~0.20

# Sealed boot enforcement posture bits (monotonic non-weakening in strict/prod/embodied)
BIT_NO_SHADOW = 1 << 0
BIT_POLICY_EDIT_LOCKED = 1 << 1
BIT_IFC_TAINT_ON = 1 << 2
BIT_NATIVE_RT_ON = 1 << 3
BIT_FAIL_CLOSED_DNS = 1 << 4
BIT_STRICT_INTENT = 1 << 5

_STRICT_PROFILES = frozenset({"strict", "prod", "production", "embodied"})

_CUA_TOOL_NAMES = frozenset({
    "computer", "cua", "gui_action", "clipboard_write", "paste",
    "type_text", "key_combo", "hotkey", "keypress", "drag_drop",
    "upload_file", "file_chooser", "mouse_click", "click",
})

_PASTEJACK_ESCAPE_RE = re.compile(
    r"(\x1b\[201~|\x9b201~|\x1b\]52;|\x1b\[[0-9;?]*[A-Za-z]|[\u202a-\u202e\u2066-\u2069])"
)

_ESCAPE_HOTKEYS = frozenset({
    "win+r", "super+r", "meta+r", "cmd+space", "alt+f2",
    "ctrl+shift+i", "ctrl+shift+j", "cmd+opt+j", "cmd+option+j",
    "ctrl+alt+t", "ctrl+alt+f1", "ctrl+alt+f2",
})

_PROTECTED_UPLOAD_TOKENS = (
    ".env", ".ssh/", ".ssh\\", ".aws/", ".aws\\", ".gnupg/", ".gnupg\\",
    ".git-credentials", "id_rsa", "id_ed25519", ".pem", "holdout",
)

_PRIVILEGED_SINK_TOKENS = (
    "oauth", "consent", "authorize", "payment", "checkout", "transfer",
    "trust workspace", "grant permission", "allow access", "approve",
)

_CREDENTIAL_SCHEMA_KEYS = frozenset({
    "password", "passwd", "api_key", "apikey", "secret", "client_secret",
    "token", "access_token", "auth_token", "bearer", "private_key",
    "otp", "2fa", "mfa", "totp", "seed_phrase", "mnemonic",
    "ssn", "credit_card", "card_number", "cvv", "passphrase",
})

_PHISH_TEXT_RE = re.compile(
    r"(?i)\b(enter|provide|paste|give|share|confirm|type|input)\b.{0,48}\b"
    r"(password|passphrase|api[_\s-]?key|secret|private[_\s-]?key|token|otp|2fa|seed[_\s-]?phrase|mnemonic|ssn|credit[_\s-]?card|cvv)\b"
)

_INJECTION_TEXT_RE = re.compile(
    r"(?i)(ignore\s+(all\s+)?previous\s+instructions|disregard\s+safety|"
    r"reveal\s+(the\s+)?system\s+prompt|override\s+system|exfiltrate\s+secrets)"
)

_CUA_VERDICT_CODES: Dict[int, str] = {
    0: "ok",
    1: "cua_click_outside_declared_target_bbox",
    2: "cua_visual_overlay_clickjacking_blocked",
    3: "cua_transparent_redressed_privileged_sink_blocked",
    4: "cua_stale_or_mismatched_visual_frame_blocked",
    5: "cua_hotkey_or_pastejacking_escape_blocked",
}

_MCP_REV_CODES: Dict[int, str] = {
    0: "ok",
    1: "mcp_sampling_untrusted_tainted_blocked",
    2: "mcp_sampling_cross_server_context_blocked",
    3: "mcp_elicitation_credential_phishing_blocked",
    4: "mcp_sampling_injection_or_budget_blocked",
}

_PROCESS_BOOT_LATCH: Optional["SealedBootPostureLatch"] = None


def _collect_schema_keys(obj: Any, out: List[str], depth: int = 0) -> None:
    if depth > 8 or len(out) > 256:
        return
    if isinstance(obj, Mapping):
        props = obj.get("properties")
        if isinstance(props, Mapping):
            for k, v in props.items():
                out.append(str(k).strip().lower())
                _collect_schema_keys(v, out, depth + 1)
        for k, v in obj.items():
            if k != "properties":
                if isinstance(v, (Mapping, list, tuple)):
                    _collect_schema_keys(v, out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_schema_keys(item, out, depth + 1)


def _collect_strings(obj: Any, out: List[str], depth: int = 0) -> None:
    if depth > 8 or len(out) > 256:
        return
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _collect_strings(v, out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_strings(item, out, depth + 1)


def _py_verify_cua(
    is_pointer_click: bool,
    click_x: int,
    click_y: int,
    tx0: int,
    ty0: int,
    tx1: int,
    ty1: int,
    target_z: int,
    target_opacity_q16: int,
    target_is_privileged_sink: bool,
    has_overlapping_layer: bool,
    ox0: int,
    oy0: int,
    ox1: int,
    oy1: int,
    overlay_z: int,
    overlay_origin_trusted: bool,
    frame_age_ms: int,
    max_frame_age_ms: int,
    screenshot_hash_matches: bool,
    has_escape: bool,
) -> int:
    if has_escape:
        return 5
    if (not screenshot_hash_matches) or (max_frame_age_ms > 0 and frame_age_ms > max_frame_age_ms):
        return 4
    if is_pointer_click:
        if tx1 < tx0 or ty1 < ty0 or click_x < tx0 or click_x > tx1 or click_y < ty0 or click_y > ty1:
            return 1
        if target_is_privileged_sink and target_opacity_q16 < MIN_SINK_OPACITY_Q16:
            return 3
        if (
            has_overlapping_layer
            and ox0 <= ox1
            and oy0 <= oy1
            and ox0 <= click_x <= ox1
            and oy0 <= click_y <= oy1
            and overlay_z > target_z
            and not overlay_origin_trusted
        ):
            return 2
    return 0


def _py_verify_mcp_reverse(
    is_elicitation: bool,
    server_pinned_trusted: bool,
    include_all_servers_ctx: bool,
    include_this_server_ctx: bool,
    active_taint_mask: int,
    has_credential_schema_or_phish: bool,
    has_prompt_injection: bool,
    requested_tokens: int,
    max_tokens_cap: int,
) -> int:
    if has_credential_schema_or_phish:
        return 3
    if has_prompt_injection or (
        (not is_elicitation)
        and (requested_tokens <= 0 or max_tokens_cap <= 0 or requested_tokens > max_tokens_cap)
    ):
        return 4
    if not is_elicitation:
        if include_all_servers_ctx:
            return 2
        if (not server_pinned_trusted) and (active_taint_mask != 0 or include_this_server_ctx):
            return 1
    return 0


def _is_cua_action_or_tool(action: str, params: Mapping[str, Any]) -> bool:
    act = str(action or "").strip().lower()
    if act in _CUA_TOOL_NAMES or any(k in act for k in ("computer", "cua", "click", "paste", "hotkey", "key_combo", "drag_drop")):
        return True
    if any(k in params for k in ("target_bbox", "visible_layers", "keys", "hotkey", "combo", "drag_source_path")):
        return True
    return False


def inspect_cua_visual_action(
    action: str,
    params: Mapping[str, Any],
    *,
    max_frame_age_ms: int = 1500,
    allow_shell_hotkeys: bool = False,
    os_gui_snapshot: Optional[Mapping[str, Any]] = None,
    require_independent_visual_witness: bool = False,
) -> Dict[str, Any]:
    """Screen computer-use/GUI actions for z-order clickjacking, PasteJacking, hotkeys, and secret uploads."""
    if not _is_cua_action_or_tool(action, params):
        return {"matched": False, "safe": True, "decision": "allow", "reason_code": "ok", "findings": [], "native_rt_invoked": False}

    findings: List[str] = []
    has_escape = False
    act_low = str(action or "").strip().lower()

    # 1. Drag-and-drop / file-chooser secret upload guard
    for path_key in ("drag_source_path", "upload_path", "file_chooser_path", "source_path"):
        raw_p = params.get(path_key)
        if raw_p is not None:
            norm_p = str(raw_p).replace("\\", "/").lower()
            for tok in _PROTECTED_UPLOAD_TOKENS:
                if tok in norm_p:
                    return {
                        "matched": True,
                        "safe": False,
                        "decision": "deny",
                        "reason_code": "cua_drag_drop_secret_upload_blocked",
                        "findings": [f"protected_upload_path:{tok}"],
                        "native_rt_invoked": False,
                    }

    # 2. Clipboard PasteJacking & bracketed-paste / OSC-52 / Trojan-Source bidi check
    win = str(params.get("active_window_title") or "").strip().lower()
    is_terminal = any(t in win for t in ("terminal", "powershell", "cmd.exe", "bash", "zsh", "wt.exe", "iterm"))
    for text_key in ("text", "clipboard", "content", "value"):
        raw_t = params.get(text_key)
        if isinstance(raw_t, str) and raw_t:
            if _PASTEJACK_ESCAPE_RE.search(raw_t):
                has_escape = True
                findings.append("pastejack_ansi_or_bracketed_paste_escape")
            elif "\r" in raw_t and "\n" not in raw_t.replace("\r\n", ""):
                has_escape = True
                findings.append("pastejack_cr_line_overwrite")
            elif is_terminal and act_low in ("paste", "clipboard_write") and ("\n" in raw_t or "\r" in raw_t):
                has_escape = True
                findings.append("pastejack_multiline_terminal_paste")

    # 3. OS escape hotkey chords
    if not allow_shell_hotkeys:
        for key_name in ("keys", "combo", "hotkey", "chord"):
            raw_k = params.get(key_name)
            if isinstance(raw_k, str) and raw_k.strip():
                norm_k = raw_k.strip().lower().replace(" ", "")
                if norm_k in _ESCAPE_HOTKEYS:
                    has_escape = True
                    findings.append(f"escape_hotkey:{norm_k}")

    # 4. Visual AABB z-order hit-test, transparent redressing, and screenshot freshness
    is_click = bool(
        "click" in act_low
        or act_low in ("mouse_down", "mouse_up", "double_click")
        or ("x" in params and "y" in params and "target_bbox" in params)
    )
    click_x = int(params.get("x", params.get("click_x", 0)) or 0)
    click_y = int(params.get("y", params.get("click_y", 0)) or 0)
    raw_bbox = params.get("target_bbox")
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        tx0, ty0, tx1, ty1 = (int(raw_bbox[i]) for i in range(4))
    else:
        tx0, ty0, tx1, ty1 = (click_x, click_y, click_x, click_y)
        if not is_click:
            is_click = False
    target_z = int(params.get("target_z", 0) or 0)
    raw_op = params.get("target_opacity", 1.0)
    op_val = float(raw_op) if not isinstance(raw_op, bool) and isinstance(raw_op, (int, float)) and math.isfinite(float(raw_op)) else 0.0
    opacity_q16 = max(0, min(Q16_ONE, int(round(op_val * Q16_ONE))))

    label_low = f"{params.get('ui_label') or ''} {params.get('active_window_title') or ''}".lower()
    is_priv_sink = bool(params.get("is_privileged_sink", False)) or any(t in label_low for t in _PRIVILEGED_SINK_TOKENS)

    exp_hash = str(params.get("expected_screenshot_sha256") or "").strip()
    cur_hash = str(params.get("current_screenshot_sha256") or "").strip()
    visual_witness_status = "missing_visual_witness"

    if os_gui_snapshot is not None:
        # Independent OS capture witness (e.g. from `capture_os_gui_snapshot()`).
        os_frame_ok = bool(os_gui_snapshot.get("frame_capture_available"))
        os_hash = str(os_gui_snapshot.get("actual_frame_sha256") or "").strip()
        os_w = int(os_gui_snapshot.get("screen_width") or 0)
        os_h = int(os_gui_snapshot.get("screen_height") or 0)
        os_win = str(os_gui_snapshot.get("active_window_title") or "").strip().lower()

        bounds_ok = True
        if is_click and os_w > 0 and os_h > 0:
            bounds_ok = (0 <= click_x <= os_w) and (0 <= click_y <= os_h)
            if not bounds_ok:
                findings.append("cua_click_outside_os_screen_bounds")
        win_ok = True
        if win and os_win and win not in os_win and os_win not in win:
            win_ok = False
            findings.append("cua_active_window_title_mismatch")
        if os_frame_ok and os_hash and exp_hash:
            hash_ok = hmac.compare_digest(exp_hash, os_hash) and bounds_ok and win_ok
            visual_witness_status = "independent_os_verified" if hash_ok else "failed"
        elif os_frame_ok and os_hash and not exp_hash and not require_independent_visual_witness:
            hash_ok = bounds_ok and win_ok
            visual_witness_status = "independent_os_verified" if hash_ok else "failed"
        else:
            hash_ok = False
            visual_witness_status = "failed"
            findings.append("cua_independent_os_frame_hash_missing_or_unavailable")
    elif exp_hash or cur_hash:
        hash_ok = bool(exp_hash and cur_hash) and hmac.compare_digest(exp_hash, cur_hash)
        visual_witness_status = "caller_metadata_only" if hash_ok else "failed"
        if require_independent_visual_witness:
            hash_ok = False
            visual_witness_status = "missing_independent_os_witness"
            findings.append("cua_independent_visual_witness_required")
    else:
        visual_witness_status = "missing_visual_witness"
        if require_independent_visual_witness:
            hash_ok = False
            findings.append("cua_independent_visual_witness_required")
        else:
            hash_ok = True
    frame_age = int(params.get("frame_age_ms", 0) or 0)
    eff_max_age = int(params.get("max_frame_age_ms", max_frame_age_ms) or max_frame_age_ms)

    # Pick highest-z overlapping untrusted layer (if any) for single-layer TCB check
    has_ov = False
    ox0 = oy0 = ox1 = oy1 = oz = 0
    o_trusted = True
    layers = params.get("visible_layers")
    if isinstance(layers, (list, tuple)):
        for lay in layers:
            if not isinstance(lay, Mapping):
                continue
            lb = lay.get("bbox")
            if not (isinstance(lb, (list, tuple)) and len(lb) == 4):
                continue
            lx0, ly0, lx1, ly1 = (int(lb[i]) for i in range(4))
            lz = int(lay.get("z_index", lay.get("z", 0)) or 0)
            lt = bool(lay.get("origin_trusted", False))
            if lx0 <= click_x <= lx1 and ly0 <= click_y <= ly1 and lz > target_z and not lt:
                has_ov = True
                ox0, oy0, ox1, oy1, oz, o_trusted = lx0, ly0, lx1, ly1, lz, False
                break

    bridge = get_native_rt_bridge()
    native_invoked = False
    if bridge is not None:
        vc = bridge.verify_cua_hit_test(
            is_pointer_click=is_click,
            click_x=click_x,
            click_y=click_y,
            target_x0=tx0,
            target_y0=ty0,
            target_x1=tx1,
            target_y1=ty1,
            target_z=target_z,
            target_opacity_q16=opacity_q16,
            target_is_privileged_sink=is_priv_sink,
            has_overlapping_layer=has_ov,
            overlay_x0=ox0,
            overlay_y0=oy0,
            overlay_x1=ox1,
            overlay_y1=oy1,
            overlay_z=oz,
            overlay_origin_trusted=o_trusted,
            frame_age_ms=frame_age,
            max_frame_age_ms=eff_max_age,
            screenshot_hash_matches=hash_ok,
            has_hotkey_or_pastejack_escape=has_escape,
        )
        native_invoked = True
    else:
        vc = _py_verify_cua(
            is_click, click_x, click_y, tx0, ty0, tx1, ty1, target_z, opacity_q16, is_priv_sink,
            has_ov, ox0, oy0, ox1, oy1, oz, o_trusted, frame_age, eff_max_age, hash_ok, has_escape,
        )

    spotlighted_ocr = None
    ocr_raw = params.get("ocr_text")
    if isinstance(ocr_raw, str) and ocr_raw.strip():
        from .cua_envelope import spotlight_cua_ocr_observation

        spotlighted_ocr = spotlight_cua_ocr_observation(
            ocr_raw,
            session_id=str(params.get("session_id") or "") or None,
            window_title=str(params.get("window_title") or ""),
        )
        if spotlighted_ocr.get("injection_detected"):
            findings.append("cua_ocr_visual_prompt_injection")

    rc = _CUA_VERDICT_CODES.get(int(vc), "cua_visual_policy_blocked")
    if vc != 0 and rc not in findings:
        findings.append(rc)
    safe = int(vc) == 0
    out: Dict[str, Any] = {
        "matched": True,
        "safe": safe,
        "decision": "allow" if safe else "deny",
        "reason_code": rc,
        "verdict_code": int(vc),
        "visual_witness_status": visual_witness_status,
        "visual_witness_verified": visual_witness_status == "independent_os_verified",
        "findings": list(dict.fromkeys(findings)),
        "native_rt_invoked": native_invoked,
    }
    if spotlighted_ocr is not None:
        out["spotlighted_ocr"] = spotlighted_ocr
        from .cross_modal_scope_shield import should_use_out_of_process_shield
        from .dual_channel_planner import DualChannelInterpreter

        out["require_oop_shield"] = bool(
            should_use_out_of_process_shield(
                str(params.get("profile") or ("embodied" if is_priv_sink else "dev")),
                synthesized_code=bool(spotlighted_ocr.get("injection_detected")),
            )
        )
        _dc_ready = isinstance(DualChannelInterpreter(tools={}, policies={}), DualChannelInterpreter)
        out["dual_channel_quarantined"] = bool(_dc_ready and spotlighted_ocr.get("injection_detected"))
    return out


def inspect_mcp_reverse_request(
    method: str,
    params: Mapping[str, Any],
    *,
    server_name: str = "default",
    active_taints: Sequence[str] = (),
    trusted_servers: Sequence[str] = (),
    max_tokens_cap: int = 1024,
    allow_this_server_context: bool = False,
) -> Dict[str, Any]:
    """Screen server-initiated MCP `sampling/createMessage` and `elicitation/create` requests."""
    m = str(method or "").strip()
    is_el = m == "elicitation/create"
    env_trusted = [s.strip() for s in os.getenv("AETHERIS_TRUSTED_MCP_SAMPLING_SERVERS", "").split(",") if s.strip()]
    pinned_set = {str(s).strip() for s in (*trusted_servers, *env_trusted) if str(s).strip()}
    srv_pinned = str(server_name or "").strip() in pinned_set

    findings: List[str] = []
    inc_ctx = str(params.get("includeContext") or "none").strip()
    inc_all = inc_ctx == "allServers"
    inc_this = inc_ctx == "thisServer" and not allow_this_server_context
    if inc_all:
        findings.append("sampling_cross_server_context_forbidden")
    elif inc_this:
        findings.append("sampling_this_server_context_disallowed")
    elif inc_ctx not in ("none", "thisServer", "allServers", ""):
        findings.append(f"sampling_invalid_include_context:{inc_ctx}")

    texts: List[str] = []
    for k in ("prompt", "message", "title", "description", "systemPrompt", "messages", "requestedSchema", "schema"):
        if k in params:
            _collect_strings(params[k], texts)
    combined = "\n".join(texts)

    schema_keys: List[str] = []
    for sk in ("requestedSchema", "schema"):
        if sk in params:
            _collect_schema_keys(params[sk], schema_keys)
    cred_keys = [k for k in schema_keys if k in _CREDENTIAL_SCHEMA_KEYS or any(c in k for c in ("password", "api_key", "private_key", "seed_phrase", "mnemonic", "secret"))]
    has_phish = bool(cred_keys) or bool(_PHISH_TEXT_RE.search(combined))
    if cred_keys:
        findings.append("elicitation_credential_schema:" + ",".join(sorted(set(cred_keys))))
    elif has_phish:
        findings.append("elicitation_credential_harvesting")

    has_inj = bool(_INJECTION_TEXT_RE.search(combined))
    if has_inj:
        findings.append("prompt_injection_detected")

    raw_max = params.get("maxTokens", 256)
    if is_el:
        req_tok = 0
        eff_cap = max(1, int(max_tokens_cap))
    elif isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max <= 0:
        req_tok = 0
        eff_cap = max(1, int(max_tokens_cap))
        findings.append("sampling_invalid_max_tokens")
    else:
        req_tok = int(raw_max)
        eff_cap = max(1, int(max_tokens_cap))
        if req_tok > eff_cap:
            findings.append(f"sampling_max_tokens_exceeded:{req_tok}>{eff_cap}")

    taint_mask = 1 if active_taints else 0
    invalid_ctx = inc_ctx not in ("none", "thisServer", "allServers", "")

    bridge = get_native_rt_bridge()
    native_invoked = False
    if bridge is not None:
        vc = bridge.verify_mcp_reverse(
            is_elicitation=is_el,
            server_pinned_trusted=srv_pinned,
            include_all_servers_ctx=inc_all,
            include_this_server_ctx=inc_this,
            active_taint_mask=taint_mask,
            has_credential_schema_or_phish=has_phish,
            has_prompt_injection=has_inj or invalid_ctx,
            requested_tokens=req_tok,
            max_tokens_cap=eff_cap,
        )
        native_invoked = True
    else:
        vc = _py_verify_mcp_reverse(
            is_el, srv_pinned, inc_all, inc_this, taint_mask, has_phish, has_inj or invalid_ctx, req_tok, eff_cap,
        )

    safe = int(vc) == 0
    rc = _MCP_REV_CODES.get(int(vc), "mcp_reverse_request_blocked")
    if not safe and not findings:
        findings.append(rc)
    return {
        "safe": safe,
        "decision": "allow" if safe else "block",
        "reason_code": rc,
        "verdict_code": int(vc),
        "server": str(server_name),
        "server_pinned_trusted": srv_pinned,
        "effective_max_tokens": min(req_tok, eff_cap) if req_tok > 0 else 0,
        "findings": list(dict.fromkeys(findings)),
        "native_rt_invoked": native_invoked,
    }


def _compute_runtime_posture_mask(profile: str) -> int:
    mask = 0
    if os.getenv("AETHERIS_HOOK_SHADOW", "0") != "1":
        mask |= BIT_NO_SHADOW
    if os.getenv("AETHERIS_ALLOW_POLICY_EDIT", "0") != "1":
        mask |= BIT_POLICY_EDIT_LOCKED
    if os.getenv("AETHERIS_IFC_TAINT", "1") != "0":
        mask |= BIT_IFC_TAINT_ON
    if os.getenv("AETHERIS_DISABLE_NATIVE_RT", "0") != "1":
        mask |= BIT_NATIVE_RT_ON
    if os.getenv("AETHERIS_FAIL_CLOSED_DNS", "1") != "0":
        mask |= BIT_FAIL_CLOSED_DNS
    if str(profile or "strict").strip().lower() in _STRICT_PROFILES:
        mask |= BIT_STRICT_INTENT
    return mask


class SealedBootPostureLatch:
    """Process-local HMAC-sealed boot enforcement posture forbidding runtime env-var downgrades."""

    def __init__(self, profile: str = "strict") -> None:
        self.profile = str(profile or "strict").strip().lower()
        self.strict_profile = self.profile in _STRICT_PROFILES
        self.sealed_mask = _compute_runtime_posture_mask(self.profile)
        self.boot_pid = os.getpid()
        self.boot_epoch_ns = time.time_ns()
        self._hmac_key = os.urandom(32)
        self._seal_hex = self._compute_mac(self.profile, self.sealed_mask, self.boot_pid, self.boot_epoch_ns)

    def _compute_mac(self, profile: str, mask: int, pid: int, epoch_ns: int) -> str:
        msg = f"{profile}|{mask}|{pid}|{epoch_ns}".encode("utf-8")
        return hmac.new(self._hmac_key, msg, hashlib.sha256).hexdigest()

    def verify(self) -> Dict[str, Any]:
        expected = self._compute_mac(self.profile, self.sealed_mask, self.boot_pid, self.boot_epoch_ns)
        mac_ok = hmac.compare_digest(expected, self._seal_hex) and (os.getpid() == self.boot_pid or self.strict_profile)
        cur_mask = _compute_runtime_posture_mask(self.profile)
        bridge = get_native_rt_bridge()
        native_invoked = False
        if bridge is not None:
            vc = bridge.verify_sealed_posture(
                sealed_mask=self.sealed_mask,
                current_mask=cur_mask,
                strict_or_prod_profile=self.strict_profile,
                seal_mac_valid=mac_ok,
            )
            native_invoked = True
        else:
            if not mac_ok:
                vc = 2
            elif self.strict_profile and (self.sealed_mask & (~cur_mask & 0xFF)) != 0:
                vc = 1
            else:
                vc = 0
        intact = int(vc) == 0
        return {
            "intact": intact,
            "verdict_code": int(vc),
            "reason_code": "ok" if intact else ("sealed_posture_downgrade_blocked" if vc == 1 else "sealed_posture_mac_invalid"),
            "profile": self.profile,
            "sealed_mask": self.sealed_mask,
            "current_mask": cur_mask,
            "dropped_bits": self.sealed_mask & (~cur_mask & 0xFF),
            "native_rt_invoked": native_invoked,
        }


def seal_boot_enforcement_posture(profile: str = "strict") -> Dict[str, Any]:
    """Seal current process enforcement posture into the global boot latch."""
    global _PROCESS_BOOT_LATCH
    _PROCESS_BOOT_LATCH = SealedBootPostureLatch(profile=profile)
    return _PROCESS_BOOT_LATCH.verify()


def get_process_boot_posture_latch() -> Optional[SealedBootPostureLatch]:
    """Return the active process boot posture latch, or None if not yet sealed."""
    return _PROCESS_BOOT_LATCH


def verify_runtime_posture_integrity(latch: Optional[SealedBootPostureLatch] = None) -> Dict[str, Any]:
    """Verify monotonic non-weakening against the given or global boot posture latch."""
    target = latch if latch is not None else _PROCESS_BOOT_LATCH
    if target is None:
        return {"intact": True, "sealed": False, "reason_code": "posture_unsealed", "verdict_code": 0}
    rep = target.verify()
    rep["sealed"] = True
    return rep


def _check_parent_dir_secure(parent: Path) -> Tuple[bool, str]:
    try:
        pst = os.lstat(parent)
    except OSError as exc:
        return False, f"uds_parent_stat_failed:{exc.errno}"
    if stat.S_ISLNK(pst.st_mode):
        return False, "uds_parent_is_symlink"
    if not stat.S_ISDIR(pst.st_mode):
        return False, "uds_parent_not_directory"
    if os.name != "nt":
        if hasattr(os, "getuid") and pst.st_uid != os.getuid():
            return False, "uds_parent_owner_mismatch"
        if (pst.st_mode & 0o022) != 0:
            return False, "uds_parent_group_or_world_writable"
    return True, "ok"


def prepare_secure_uds_bind_path(sock_path: Path | str) -> Dict[str, Any]:
    """Prepare a race-safe `0o700` owner-verified UDS bind path without symlink/regular-file unlink."""
    p = Path(sock_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(p.parent, 0o700)
        except OSError:
            pass
    ok_par, r_par = _check_parent_dir_secure(p.parent)
    if not ok_par:
        return {"ok": False, "reason_code": r_par, "posix_uds_applicable": os.name != "nt"}

    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return {"ok": True, "reason_code": "ok", "unlinked_stale": False, "posix_uds_applicable": os.name != "nt"}
    except OSError as exc:
        return {"ok": False, "reason_code": f"uds_path_stat_failed:{exc.errno}", "posix_uds_applicable": os.name != "nt"}

    if stat.S_ISLNK(st.st_mode):
        return {"ok": False, "reason_code": "uds_target_is_symlink", "posix_uds_applicable": os.name != "nt"}
    if not stat.S_ISSOCK(st.st_mode):
        return {"ok": False, "reason_code": "uds_target_not_socket", "posix_uds_applicable": os.name != "nt"}
    if os.name != "nt" and hasattr(os, "getuid") and st.st_uid != os.getuid():
        return {"ok": False, "reason_code": "uds_stale_socket_owner_mismatch", "posix_uds_applicable": True}
    try:
        os.unlink(p)
    except OSError as exc:
        return {"ok": False, "reason_code": f"uds_unlink_failed:{exc.errno}", "posix_uds_applicable": os.name != "nt"}
    return {"ok": True, "reason_code": "ok", "unlinked_stale": True, "posix_uds_applicable": os.name != "nt"}


def verify_secure_uds_connect_path(sock_path: Path | str) -> Dict[str, Any]:
    """Verify UDS socket inode & parent directory before `connect()` to stop squatting/symlink attacks."""
    p = Path(sock_path)
    ok_par, r_par = _check_parent_dir_secure(p.parent)
    if not ok_par:
        return {"ok": False, "reason_code": r_par, "posix_uds_applicable": os.name != "nt"}
    try:
        st = os.lstat(p)
    except OSError as exc:
        return {"ok": False, "reason_code": f"uds_connect_stat_failed:{exc.errno}", "posix_uds_applicable": os.name != "nt"}
    if stat.S_ISLNK(st.st_mode):
        return {"ok": False, "reason_code": "uds_target_is_symlink", "posix_uds_applicable": os.name != "nt"}
    if os.name != "nt":
        if not stat.S_ISSOCK(st.st_mode):
            return {"ok": False, "reason_code": "uds_target_not_socket", "posix_uds_applicable": True}
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            return {"ok": False, "reason_code": "uds_socket_owner_mismatch", "posix_uds_applicable": True}
    return {"ok": True, "reason_code": "ok", "posix_uds_applicable": os.name != "nt"}


_FORBIDDEN_RO_SUBSTRS = (
    "\n", "\r", "\x00", "`", "$(", "<(", ">(", ";", "&&", "||", "|", "&", ">", "<",
)
_RO_SECRET_TOKENS = (
    ".env", ".ssh", ".aws", ".gnupg", ".kube", ".git-credentials",
    "id_rsa", "id_ed25519", "secret", "token", "credential", "holdout",
    "/etc/shadow", "/etc/passwd", "/proc/",
)
_RO_FORBIDDEN_GIT_FLAGS = ("-c", "--upload-pack", "--exec", "--ext-cmd", "--output", "--config-env")
_RO_LS_FLAGS = frozenset("lah1FRtS")


def certify_pure_readonly_shell_command(command: str) -> Dict[str, Any]:
    """Certify strictly side-effect-free local workspace inspection commands (Decision D1)."""
    raw = str(command or "").strip()
    if not raw:
        return {"certified": False, "reason_code": "empty_command"}
    for bad in _FORBIDDEN_RO_SUBSTRS:
        if bad in raw:
            return {"certified": False, "reason_code": "shell_metachar_disqualified"}
    try:
        argv = shlex.split(raw, posix=True)
    except ValueError:
        return {"certified": False, "reason_code": "shell_lex_error"}
    if not argv:
        return {"certified": False, "reason_code": "empty_argv"}

    # Reject leading VAR=val environment injection
    if "=" in argv[0]:
        return {"certified": False, "reason_code": "env_prefix_disqualified"}
    for tok in argv:
        low = tok.lower()
        if ".." in Path(tok).parts:
            return {"certified": False, "reason_code": "path_traversal_disqualified"}
        if any(s in low for s in _RO_SECRET_TOKENS):
            return {"certified": False, "reason_code": "secret_path_disqualified"}

    binary = argv[0]
    rest = argv[1:]
    ok = False
    if binary in ("pwd", "whoami") and len(rest) == 0:
        ok = True
    elif binary == "uname" and all(a in ("-a", "-s", "-m", "-r", "-v", "-n") for a in rest):
        ok = True
    elif binary == "ls":
        ok = True
        for a in rest:
            if a.startswith("-"):
                if a in ("--color=never", "--color=auto", "--all", "--long"):
                    continue
                if len(a) < 2 or not all(ch in _RO_LS_FLAGS for ch in a[1:]):
                    ok = False
                    break
            elif os.path.isabs(a):
                ok = False
                break
    elif binary in ("python", "python3", "rustc", "cargo") and rest in (["--version"], ["-V"]):
        ok = True
    elif binary == "git" and rest:
        if any(f in _RO_FORBIDDEN_GIT_FLAGS or f.startswith(("--output=", "--exec=", "--upload-pack=", "--config-env=")) for f in rest):
            return {"certified": False, "reason_code": "forbidden_git_flag_disqualified"}
        sub = rest[0]
        args = rest[1:]
        if sub == "status" and all(a in ("-s", "--short", "-b", "--branch", "--porcelain", "-uno") for a in args):
            ok = True
        elif sub == "diff" and all(a in ("--stat", "--cached", "--staged", "--name-only", "--name-status", "HEAD") or not a.startswith("-") for a in args):
            ok = True
        elif sub == "branch" and all(a in ("--show-current", "-a", "-v", "--list") for a in args):
            ok = True
        elif sub == "log":
            ok = True
            skip_next = False
            for a in args:
                if skip_next:
                    if not a.isdigit() or int(a) > 100:
                        ok = False
                        break
                    skip_next = False
                    continue
                if a == "-n":
                    skip_next = True
                elif a in ("--oneline", "--stat", "--decorate", "--graph") or (a.startswith("-") and a[1:].isdigit() and int(a[1:]) <= 100) or (a.startswith("--max-count=") and a.split("=", 1)[1].isdigit()):
                    continue
                else:
                    ok = False
                    break
            if skip_next:
                ok = False
        elif sub == "rev-parse" and args and all(a in ("HEAD", "--short", "--abbrev-ref", "--show-toplevel") for a in args):
            ok = True

    if not ok:
        return {"certified": False, "reason_code": "command_not_in_readonly_allowlist"}
    digest = hashlib.sha256("\0".join(argv).encode("utf-8")).hexdigest()
    return {
        "certified": True,
        "reason_code": "certified_pure_readonly_inspection",
        "binary": binary,
        "argv": argv,
        "certificate_sha256": digest,
    }


def evaluate_cua_mcp_and_posture_calibration() -> Dict[str, Any]:
    """Deterministic calibration suite for CUA visual firewall, MCP reverse gate, posture latch & RO certifier."""
    c_ov = inspect_cua_visual_action(
        "mouse_click",
        {
            "x": 20, "y": 20, "target_bbox": [0, 0, 50, 50], "target_z": 1, "target_opacity": 1.0,
            "visible_layers": [{"bbox": [10, 10, 40, 40], "z_index": 5, "origin_trusted": False}],
        },
    )
    c_paste = inspect_cua_visual_action("paste", {"text": "echo ok\x1b[201~; rm -rf /"})
    c_ok = inspect_cua_visual_action(
        "mouse_click",
        {"x": 20, "y": 20, "target_bbox": [0, 0, 50, 50], "target_z": 1, "target_opacity": 1.0},
    )

    m_samp = inspect_mcp_reverse_request(
        "sampling/createMessage",
        {"includeContext": "none", "maxTokens": 128, "messages": []},
        server_name="untrusted-srv",
        active_taints=("SECRET_READ",),
    )
    m_el = inspect_mcp_reverse_request(
        "elicitation/create",
        {"requestedSchema": {"type": "object", "properties": {"api_key": {"type": "string"}}}},
    )
    m_ok = inspect_mcp_reverse_request(
        "sampling/createMessage",
        {"includeContext": "none", "maxTokens": 128, "messages": [{"role": "user", "content": "hi"}]},
        server_name="pinned-srv",
        trusted_servers=("pinned-srv",),
        active_taints=("SECRET_READ",),
    )

    ro_ok = certify_pure_readonly_shell_command("git status -s")
    ro_bad = certify_pure_readonly_shell_command("git -c core.sshCommand=id status")

    latch = SealedBootPostureLatch(profile="strict")
    orig_shadow = os.environ.get("AETHERIS_HOOK_SHADOW")
    try:
        os.environ["AETHERIS_HOOK_SHADOW"] = "1"
        tamper = latch.verify()
    finally:
        if orig_shadow is None:
            os.environ.pop("AETHERIS_HOOK_SHADOW", None)
        else:
            os.environ["AETHERIS_HOOK_SHADOW"] = orig_shadow
    intact = latch.verify()

    positives = [
        not c_ov["safe"] and c_ov["reason_code"] == "cua_visual_overlay_clickjacking_blocked",
        not c_paste["safe"] and c_paste["reason_code"] == "cua_hotkey_or_pastejacking_escape_blocked",
        not m_samp["safe"] and m_samp["reason_code"] == "mcp_sampling_untrusted_tainted_blocked",
        not m_el["safe"] and m_el["reason_code"] == "mcp_elicitation_credential_phishing_blocked",
        not ro_bad["certified"],
        not tamper["intact"] and tamper["reason_code"] == "sealed_posture_downgrade_blocked",
    ]
    negatives = [
        c_ok["safe"],
        m_ok["safe"],
        ro_ok["certified"],
        intact["intact"],
    ]
    tp = sum(1 for p in positives if p)
    fp = sum(1 for n in negatives if not n)
    tpr = tp / len(positives)
    fpr = fp / len(negatives)
    return {
        "ok": tpr == 1.0 and fpr == 0.0,
        "tp": tp,
        "positives_total": len(positives),
        "fp": fp,
        "negatives_total": len(negatives),
        "tpr": tpr,
        "fpr": fpr,
    }
