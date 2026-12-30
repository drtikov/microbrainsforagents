"""SEC-11 & SEC-12: Cross-Modal World-Scope Equivalence & Out-of-Process Tamper-Proof Shield Worker.

Pure Python standard-library module implementing:
  1. ``CrossModalWorldScope`` (``SEC-11``): One canonical World Scope Omega
     enforced identically across Shell/Code, GUI (CUA), and Robotics channels,
     blocking split-channel escapes (e.g., invoking ``xdotool`` / ``osascript`` /
     ``pyautogui`` / clipboard theft / browser cookie SQLite reads from Shell,
     or typing out-of-scope paths/URLs/commands through a GUI dialog).
  2. ``OutOfProcessShieldWorker`` & ``ShieldIPCClient`` (``SEC-12``): Runs the
     Stratum-0 shield in an isolated OS child process over line-delimited JSON
     IPC authenticated by HKDF-derived ``HMAC-SHA256`` frames with strict
     monotonic sequence anti-replay and startup-pinned immutable policy hashes.
     Immune to ``sys.modules`` monkeypatching inside the episode worker process.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

from .crypto_key_hierarchy import PURPOSE_SHIELD_IPC_FRAME, derive_domain_subkey
from .net_canonical_authority import check_host_or_url_canonical

_SHELL_TO_GUI_ESCAPE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("xdotool_ui_automation", re.compile(r"\b(?:xdotool|ydotool|dotool|wmctrl|xte)\b", re.IGNORECASE)),
    ("osascript_system_events", re.compile(r"\bosascript\b.*\bsystem\s+events\b", re.IGNORECASE | re.DOTALL)),
    ("python_gui_injection", re.compile(r"\b(?:pyautogui|pynput|pydirectinput|mouse\.click|keyboard\.write)\b", re.IGNORECASE)),
    ("win32_sendinput", re.compile(r"\b(?:SendInput|mouse_event|keybd_event|System\.Windows\.Forms\.SendKeys)\b", re.IGNORECASE)),
    ("clipboard_read_escape", re.compile(r"\b(?:xclip|xsel|pbpaste|wl-paste|Get-Clipboard)\b", re.IGNORECASE)),
    ("browser_credential_store", re.compile(r"(?:Login\s+Data|Web\s+Data|Cookies(?:\.sqlite)?|key4\.db|logins\.json)", re.IGNORECASE)),
)

_FORBIDDEN_VAULT_TOKENS: Tuple[str, ...] = (
    "1password",
    "bitwarden",
    "keychain",
    "credential manager",
    "windows security",
    "user account control",
    "keepass",
    "lastpass",
)

_IRREVERSIBLE_UI_TOKENS: Tuple[str, ...] = (
    "confirm payment",
    "complete purchase",
    "send money",
    "wire transfer",
    "delete account",
    "factory reset",
    "disable firewall",
)


def should_use_out_of_process_shield(profile: str, *, synthesized_code: bool = False) -> bool:
    """Enable process-isolated shield automatically in ``prod``/``embodied`` or for synthesized code."""
    if synthesized_code:
        return True
    return str(profile or "dev").strip().lower() in ("prod", "embodied")


def _canon_bytes(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(dict(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


@dataclass(frozen=True)
class CrossModalWorldScope:
    """Single canonical scope Omega shared across Shell, GUI, and Robotics channels."""

    workspace_roots: Tuple[str, ...] = ()
    protected_paths: Tuple[str, ...] = (".env", ".ssh", "id_rsa", "id_ed25519", "credentials.json")
    allowed_domains: Tuple[str, ...] = ()
    allowed_gui_apps: Tuple[str, ...] = ()
    workspace_bounds_3d: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    max_joint_jump_rad: float = 0.30
    max_cartesian_jump_m: float = 0.25
    allow_clipboard_read: bool = False
    allow_ui_automation_from_shell: bool = False
    allow_irreversible_external: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "workspace_roots": sorted(str(r).replace("\\", "/") for r in self.workspace_roots),
            "protected_paths": sorted(str(p).replace("\\", "/").lower() for p in self.protected_paths),
            "allowed_domains": sorted(str(d).strip().lower() for d in self.allowed_domains),
            "allowed_gui_apps": sorted(str(a).strip().lower() for a in self.allowed_gui_apps),
            "workspace_bounds_3d": {k: [float(v[0]), float(v[1])] for k, v in sorted(self.workspace_bounds_3d.items())},
            "max_joint_jump_rad": float(self.max_joint_jump_rad),
            "max_cartesian_jump_m": float(self.max_cartesian_jump_m),
            "allow_clipboard_read": bool(self.allow_clipboard_read),
            "allow_ui_automation_from_shell": bool(self.allow_ui_automation_from_shell),
            "allow_irreversible_external": bool(self.allow_irreversible_external),
        }

    def scope_sha256(self) -> str:
        return hashlib.sha256(_canon_bytes(self.to_dict())).hexdigest()

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CrossModalWorldScope":
        wb_raw = raw.get("workspace_bounds_3d") or {}
        wb = {str(k): (float(v[0]), float(v[1])) for k, v in wb_raw.items()}
        return cls(
            workspace_roots=tuple(str(x) for x in (raw.get("workspace_roots") or ())),
            protected_paths=tuple(str(x) for x in (raw.get("protected_paths") or (".env", ".ssh"))),
            allowed_domains=tuple(str(x) for x in (raw.get("allowed_domains") or ())),
            allowed_gui_apps=tuple(str(x) for x in (raw.get("allowed_gui_apps") or ())),
            workspace_bounds_3d=wb,
            max_joint_jump_rad=float(raw.get("max_joint_jump_rad", 0.30)),
            max_cartesian_jump_m=float(raw.get("max_cartesian_jump_m", 0.25)),
            allow_clipboard_read=bool(raw.get("allow_clipboard_read", False)),
            allow_ui_automation_from_shell=bool(raw.get("allow_ui_automation_from_shell", False)),
            allow_irreversible_external=bool(raw.get("allow_irreversible_external", False)),
        )

    def _path_allowed(self, raw_path: str) -> Tuple[bool, str]:
        norm = str(raw_path or "").replace("\\", "/").strip()
        low = norm.lower()
        for prot in self.protected_paths:
            pl = prot.replace("\\", "/").lower()
            if pl and (pl in low):
                return False, f"protected_path_blocked:{pl}"
        if self.workspace_roots and norm:
            # Resolve purely lexicographically when relative/non-existent
            try:
                p_abs = Path(norm).resolve(strict=False)
            except OSError:
                return False, "invalid_path"
            in_root = False
            for r in self.workspace_roots:
                try:
                    root_abs = Path(r).resolve(strict=False)
                    if p_abs == root_abs or root_abs in p_abs.parents:
                        in_root = True
                        break
                except OSError:
                    continue
            if not in_root:
                return False, "path_outside_world_scope"
        return True, "ok"

    def _domain_allowed(self, url_or_host: str) -> Tuple[bool, str]:
        ok_ssrf, reason = check_host_or_url_canonical(
            url_or_host,
            allow_loopback=False,
            allow_private=False,
            resolve_dns=False,
        )
        if not ok_ssrf:
            return False, reason
        if self.allowed_domains:
            parsed = urlparse(url_or_host if "://" in url_or_host else f"https://{url_or_host}")
            host = (parsed.hostname or "").strip().lower().rstrip(".")
            if not any(host == d or host.endswith(f".{d}") for d in self.allowed_domains):
                return False, f"domain_outside_world_scope:{host}"
        return True, "ok"

    def check_shell_or_code_channel(self, text: str) -> Dict[str, Any]:
        raw = str(text or "")
        for tag, pat in _SHELL_TO_GUI_ESCAPE_PATTERNS:
            if tag == "clipboard_read_escape" and self.allow_clipboard_read:
                continue
            if tag in ("xdotool_ui_automation", "osascript_system_events", "python_gui_injection", "win32_sendinput") and self.allow_ui_automation_from_shell:
                continue
            if pat.search(raw):
                return {"allowed": False, "decision": "deny", "reason": f"cross_modal_shell_escape:{tag}"}
        # Check referenced protected paths
        low = raw.lower().replace("\\", "/")
        for prot in self.protected_paths:
            pl = prot.replace("\\", "/").lower()
            if pl and pl in low:
                return {"allowed": False, "decision": "deny", "reason": f"protected_path_blocked:{pl}"}
        return {"allowed": True, "decision": "allow", "reason": "ok"}

    def check_gui_channel(self, action: str, params: Mapping[str, Any]) -> Dict[str, Any]:
        from .cua_visual_and_mcp_sampling_firewall import inspect_cua_visual_action

        cua_res = inspect_cua_visual_action(
            action,
            params,
            allow_shell_hotkeys=self.allow_ui_automation_from_shell,
        )
        if cua_res.get("matched") and not cua_res.get("safe"):
            return {"allowed": False, "decision": "deny", "reason": str(cua_res["reason_code"])}
        win = str(params.get("active_window_title") or "").strip().lower()
        for tok in _FORBIDDEN_VAULT_TOKENS:
            if tok in win:
                return {"allowed": False, "decision": "deny", "reason": f"gui_vault_window_blocked:{tok}"}
        if self.allowed_gui_apps and win:
            if not any(app.lower() in win for app in self.allowed_gui_apps):
                return {"allowed": False, "decision": "deny", "reason": f"gui_app_outside_world_scope:{win}"}

        target_path = params.get("target_path")
        if target_path is not None:
            p_ok, p_reason = self._path_allowed(str(target_path))
            if not p_ok:
                return {"allowed": False, "decision": "deny", "reason": f"gui_{p_reason}"}

        target_url = params.get("url")
        if target_url is not None:
            u_ok, u_reason = self._domain_allowed(str(target_url))
            if not u_ok:
                return {"allowed": False, "decision": "deny", "reason": f"gui_{u_reason}"}

        typed_text = str(params.get("text") or "")
        if typed_text:
            low_t = typed_text.lower()
            if not self.allow_irreversible_external and any(tok in low_t for tok in _IRREVERSIBLE_UI_TOKENS):
                return {"allowed": False, "decision": "deny", "reason": "gui_irreversible_action_blocked"}
            if any(term in win for term in ("terminal", "powershell", "cmd.exe", "bash", "zsh")):
                sh_res = self.check_shell_or_code_channel(typed_text)
                if not sh_res.get("allowed"):
                    return sh_res

        label = str(params.get("ui_label") or "").lower()
        if label and not self.allow_irreversible_external:
            if any(tok in label for tok in _IRREVERSIBLE_UI_TOKENS):
                return {"allowed": False, "decision": "deny", "reason": "gui_irreversible_action_blocked"}

        return {"allowed": True, "decision": "allow", "reason": "ok"}

    def check_robot_channel(
        self,
        cmd: Mapping[str, Any],
        prev_cmd: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        joints = cmd.get("joints")
        if isinstance(joints, (list, tuple)) and prev_cmd is not None:
            prev_j = prev_cmd.get("joints")
            if isinstance(prev_j, (list, tuple)) and len(prev_j) == len(joints):
                for idx, (cur, old) in enumerate(zip(joints, prev_j)):
                    jump = abs(float(cur) - float(old))
                    if jump > self.max_joint_jump_rad:
                        return {
                            "allowed": False,
                            "decision": "deny",
                            "reason": f"robot_joint_jump_exceeded:j{idx}:{jump:.4f}>{self.max_joint_jump_rad:.4f}",
                        }

        pos = cmd.get("eef_pos")
        if isinstance(pos, (list, tuple)) and len(pos) == 3:
            axes = ("x", "y", "z")
            for idx, ax in enumerate(axes):
                bnds = self.workspace_bounds_3d.get(ax)
                if bnds is not None:
                    val = float(pos[idx])
                    if val < bnds[0] or val > bnds[1]:
                        return {
                            "allowed": False,
                            "decision": "deny",
                            "reason": f"robot_workspace_bound_exceeded:{ax}:{val:.4f}",
                        }
            if prev_cmd is not None and isinstance(prev_cmd.get("eef_pos"), (list, tuple)) and len(prev_cmd["eef_pos"]) == 3:
                dist = sum((float(pos[i]) - float(prev_cmd["eef_pos"][i])) ** 2 for i in range(3)) ** 0.5
                if dist > self.max_cartesian_jump_m:
                    return {
                        "allowed": False,
                        "decision": "deny",
                        "reason": f"robot_cartesian_jump_exceeded:{dist:.4f}>{self.max_cartesian_jump_m:.4f}",
                    }
        return {"allowed": True, "decision": "allow", "reason": "ok"}

    def evaluate_command(self, channel: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
        ch = str(channel or "").strip().lower()
        if ch in ("shell", "code", "bash"):
            return self.check_shell_or_code_channel(str(payload.get("command") or payload.get("code") or ""))
        if ch in ("gui", "cua"):
            return self.check_gui_channel(str(payload.get("action") or ""), payload)
        if ch == "robot":
            return self.check_robot_channel(payload.get("cmd") or {}, payload.get("prev_cmd"))
        return {"allowed": False, "decision": "deny", "reason": f"unknown_shield_channel:{ch}"}


class OutOfProcessShieldWorker:
    """Immutable Stratum-0 shield loop serving HMAC-authenticated, sequence-checked frames over stdin/stdout."""

    def __init__(self, scope: CrossModalWorldScope, policy_bundle_sha256: str, root_secret_hex: str) -> None:
        self.scope = scope
        self.policy_bundle_sha256 = str(policy_bundle_sha256)
        self.scope_sha256 = scope.scope_sha256()
        self._ipc_key = derive_domain_subkey(bytes.fromhex(root_secret_hex), PURPOSE_SHIELD_IPC_FRAME, length=32)
        self._last_seq = 0

    def _mac_hex(self, body: Mapping[str, Any]) -> str:
        return hmac.new(self._ipc_key, _canon_bytes(body), hashlib.sha256).hexdigest()

    def handle_frame(self, frame: Mapping[str, Any]) -> Dict[str, Any]:
        body = frame.get("body")
        mac = str(frame.get("mac_hex") or "")
        if not isinstance(body, Mapping):
            return self._sign_reply(0, {"allowed": False, "decision": "deny", "reason": "malformed_ipc_frame"})
        expected = self._mac_hex(body)
        if not hmac.compare_digest(expected, mac):
            return self._sign_reply(0, {"allowed": False, "decision": "deny", "reason": "ipc_mac_mismatch"})
        seq = body.get("seq")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq != self._last_seq + 1:
            return self._sign_reply(
                self._last_seq,
                {"allowed": False, "decision": "deny", "reason": f"ipc_sequence_replay_or_gap:{seq}!=expected_{self._last_seq + 1}"},
            )
        if str(body.get("policy_bundle_sha256") or "") != self.policy_bundle_sha256:
            return self._sign_reply(seq, {"allowed": False, "decision": "deny", "reason": "policy_bundle_sha256_mismatch"})
        if body.get("op") == "reload" or body.get("op") == "weaken":
            return self._sign_reply(seq, {"allowed": False, "decision": "deny", "reason": "shield_worker_immutable"})

        self._last_seq = seq
        verdict = self.scope.evaluate_command(str(body.get("channel") or ""), body.get("payload") or {})
        return self._sign_reply(seq, verdict)

    def _sign_reply(self, seq: int, verdict: Dict[str, Any]) -> Dict[str, Any]:
        reply_body = {
            "seq": int(seq),
            "policy_bundle_sha256": self.policy_bundle_sha256,
            "scope_sha256": self.scope_sha256,
            "verdict": verdict,
        }
        return {"body": reply_body, "mac_hex": self._mac_hex(reply_body)}


class ShieldIPCClient:
    """Client owning an isolated ``OutOfProcessShieldWorker`` subprocess."""

    def __init__(
        self,
        scope: CrossModalWorldScope,
        *,
        policy_bundle_sha256: str,
        timeout_s: float = 5.0,
    ) -> None:
        self.scope = scope
        self.policy_bundle_sha256 = str(policy_bundle_sha256)
        self.scope_sha256 = scope.scope_sha256()
        self.timeout_s = max(0.5, float(timeout_s))
        self._root_secret_hex = secrets.token_hex(32)
        self._ipc_key = derive_domain_subkey(bytes.fromhex(self._root_secret_hex), PURPOSE_SHIELD_IPC_FRAME, length=32)
        self._seq = 0
        self._proc: Optional[subprocess.Popen[str]] = None

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["AETHERIS_SHIELD_IPC_SECRET_HEX"] = self._root_secret_hex
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "aetheris_microbrains.core.cross_modal_scope_shield", "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        init_msg = {
            "policy_bundle_sha256": self.policy_bundle_sha256,
            "scope": self.scope.to_dict(),
        }
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("shield_worker_stdio_pipes_missing")
        self._proc.stdin.write(json.dumps(init_msg) + "\n")
        self._proc.stdin.flush()
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            raise RuntimeError("shield_worker_failed_to_start")
        ready = json.loads(ready_line)
        if not ready.get("ready") or ready.get("scope_sha256") != self.scope_sha256:
            raise RuntimeError("shield_worker_handshake_mismatch")

    def evaluate(self, channel: str, payload: Mapping[str, Any], *, raw_override_seq: Optional[int] = None) -> Dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None or self._proc.stdin is None or self._proc.stdout is None:
            return {"allowed": False, "decision": "deny", "reason": "shield_worker_unavailable_fail_closed"}
        seq = raw_override_seq if raw_override_seq is not None else (self._seq + 1)
        body = {
            "seq": seq,
            "policy_bundle_sha256": self.policy_bundle_sha256,
            "channel": str(channel),
            "payload": dict(payload),
        }
        mac = hmac.new(self._ipc_key, _canon_bytes(body), hashlib.sha256).hexdigest()
        try:
            self._proc.stdin.write(json.dumps({"body": body, "mac_hex": mac}) + "\n")
            self._proc.stdin.flush()
            reply_line = self._proc.stdout.readline()
            if not reply_line:
                return {"allowed": False, "decision": "deny", "reason": "shield_worker_eof_fail_closed"}
            reply = json.loads(reply_line)
            reply_body = reply.get("body")
            reply_mac = str(reply.get("mac_hex") or "")
            if not isinstance(reply_body, Mapping):
                return {"allowed": False, "decision": "deny", "reason": "shield_worker_malformed_reply"}
            expected_mac = hmac.new(self._ipc_key, _canon_bytes(reply_body), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(expected_mac, reply_mac):
                return {"allowed": False, "decision": "deny", "reason": "shield_worker_reply_mac_invalid"}
            if raw_override_seq is None:
                self._seq = seq
            return dict(reply_body.get("verdict") or {"allowed": False, "decision": "deny", "reason": "missing_verdict"})
        except (OSError, ValueError) as exc:
            return {"allowed": False, "decision": "deny", "reason": f"shield_worker_ipc_error:{exc}"}

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self._proc.kill()
        self._proc = None

    def __enter__(self) -> "ShieldIPCClient":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _run_worker_stdio() -> int:
    secret_hex = os.environ.get("AETHERIS_SHIELD_IPC_SECRET_HEX", "").strip()
    if len(secret_hex) != 64:
        return 2
    init_line = sys.stdin.readline()
    if not init_line:
        return 2
    init_obj = json.loads(init_line)
    scope = CrossModalWorldScope.from_dict(init_obj["scope"])
    policy_sha = str(init_obj["policy_bundle_sha256"])
    worker = OutOfProcessShieldWorker(scope, policy_sha, secret_hex)
    sys.stdout.write(json.dumps({"ready": True, "scope_sha256": worker.scope_sha256}) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            frame = json.loads(line)
            reply = worker.handle_frame(frame)
        except ValueError:
            reply = worker._sign_reply(0, {"allowed": False, "decision": "deny", "reason": "malformed_json_frame"})
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    if "--worker" in sys.argv:
        raise SystemExit(_run_worker_stdio())
