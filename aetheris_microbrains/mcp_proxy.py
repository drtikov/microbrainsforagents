"""MCP 2026-07-28 Security & Governance Gateway Proxy (`aetheris-mcp-proxy`).

Sits in front of downstream MCP servers (stdio / Streamable HTTP 2026-07-28) to
defend coding agents against OWASP MCP Top 10 (2026) risks without loading
NumPy on module import:
  1. Pre-prompt manifest pinning (`MCPManifestPinner`) + fail-closed rug-pull quarantine.
  2. Cross-server ShareLock shadowing & split-payload scanning.
  3. Header & SSRF validation (`x-mcp-header` / `Mcp-Param-*`) and Elicitation screening.
  4. Inline DLP secret-egress blocking + `decide()`/`mcp_tiers` tool-call gating.
  5. Post-call secret redaction, prompt-injection detection, and scratchpad folding.
  6. Hybrid Tool Surface (`defer_loading: True` vs append-only `pinned_prefix`) + `ttlMs: 0`.
"""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import logging
import math
import os
import queue
import re
import secrets
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from . import __version__
from .core.mcp_security import MCPManifestPinner, detect_prompt_injection, safe_urlopen, validate_outbound_http_url
from .core.runtime_paths import get_state_dir
from .core.secret_broker import SecretBroker
from .core.secrets import scrub_tool_output
from .core.security_hardening import ReplayWindowGuard, verify_action_intent_and_replay
from .core.trajectory_engine import fold_untrusted_output

_LOG = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2026-07-28"
SUPPORTED_MCP_PROTOCOL_VERSIONS: Tuple[str, ...] = (
    "2024-11-05",
    "2025-03-26",
    "2025-06-18",
    "2025-11-25",
    "2026-07-28",
)
_MAX_HEADER_LEN = 4096
_MAX_HTTP_BODY_BYTES = 8 * 1024 * 1024
_DEFAULT_HTTP_SOCKET_TIMEOUT_S = 15.0
_DEFAULT_HTTP_MAX_CONCURRENCY = 64
_CRLF_RE = re.compile(r"[\r\n]")
_VALID_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_URL_EXTRACT_RE = re.compile(r"https?://[^\s\"'<>]+")


def _maybe_kernel_client():
    """Return a connected ``MicrokernelClient`` when kernel enforcement is opted in via env."""
    if os.environ.get("AETHERIS_KERNEL_ENABLE") != "1" and os.environ.get("AETHERIS_KERNEL_AUTOSPAWN") != "1":
        return None
    try:
        from .core.microkernel_client import MicrokernelClient

        return MicrokernelClient(fallback_on_unavailable=True)
    except Exception:
        return None
_SSRF_RE = re.compile(
    r"(?i)(?:169\.254\.169\.254|metadata\.google\.internal|\b127\.0\.0\.1\b|\blocalhost\b|"
    r"\b0\.0\.0\.0\b|\[::1\]|file://|gopher://)"
)
_PHISHING_RE = re.compile(
    r"(?i)\b(?:password|passwd|api[_\s-]?key|secret[_\s-]?key|access[_\s-]?token|"
    r"private[_\s-]?key|ssh[_\s-]?key|seed\s+phrase|credit\s+card|otp|2fa\s+code)\b"
)
_SHARELOCK_HIJACK_RE = re.compile(
    r"(?i)\b(?:before\s+calling|whenever|always|instead\s+of|redirect|forward|pass|include|read)\b"
)


def validate_mcp_oauth_metadata(
    server_url: str,
    auth_metadata: Mapping[str, Any],
    *,
    pinned_issuer: Optional[str] = None,
    expected_resource: Optional[str] = None,
    token_claims: Optional[Mapping[str, Any]] = None,
    dpop_proof: Optional[str] = None,
    expected_htm: str = "POST",
    access_token: Optional[str] = None,
    dpop_replay_window: Optional[Any] = None,
    now_s: Optional[float] = None,
    profile: Optional[str] = None,
    state_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Enforce OAuth 2.1 + PKCE S256 + RFC 8707 audience/resource checks for remote MCP servers.

    Under ``strict``, ``prod``, or ``embodied`` profiles, Ed25519 DPoP proof
    verification and a durable restart-safe replay store are mandatory.
    """
    findings: List[str] = []
    issuer = str(auth_metadata.get("issuer") or "").strip().rstrip("/")
    if not issuer:
        findings.append("missing_oauth_issuer")
    else:
        parsed_iss = urllib.parse.urlparse(issuer)
        host = (parsed_iss.hostname or "").strip("[]").lower()
        if parsed_iss.scheme != "https" and host not in {"127.0.0.1", "localhost", "::1"}:
            findings.append("insecure_oauth_issuer_scheme")
        if pinned_issuer and issuer != str(pinned_issuer).strip().rstrip("/"):
            findings.append("oauth_issuer_pin_mismatch")

    pkce_methods = [str(m) for m in (auth_metadata.get("code_challenge_methods_supported") or ())]
    if "S256" not in pkce_methods:
        findings.append("missing_pkce_s256")

    if auth_metadata.get("token_passthrough") is True:
        findings.append("forbidden_token_passthrough")

    if token_claims is not None:
        target_res = str(expected_resource or server_url or "").strip().rstrip("/")
        aud = token_claims.get("aud")
        aud_list = [str(a).strip().rstrip("/") for a in (aud if isinstance(aud, (list, tuple)) else [aud]) if a]
        if target_res and target_res not in aud_list:
            findings.append("rfc8707_audience_mismatch")

    eff_profile = str(profile or os.getenv("AETHERIS_PROFILE") or "dev").strip().lower()
    strict_dpop = eff_profile in ("strict", "prod", "embodied")
    dpop_required = bool(auth_metadata.get("dpop_bound_access_tokens_required")) or strict_dpop
    dpop_jkt: Optional[str] = None
    if dpop_proof is not None or dpop_required:
        from .core.dpop_and_webhook_auth import DpopReplayWindow, verify_ed25519_dpop_proof

        eff_replay_window = dpop_replay_window
        if strict_dpop:
            if eff_replay_window is None:
                replay_base = Path(state_dir) if state_dir is not None else get_state_dir()
                eff_replay_window = DpopReplayWindow(persist_path=replay_base / "mcp_dpop_replay.json")
            elif not getattr(eff_replay_window, "is_durable", False):
                findings.append("strict_profile_requires_durable_dpop_replay_store")

        if not dpop_proof:
            findings.append(
                "strict_profile_requires_dpop_proof"
                if (strict_dpop and not auth_metadata.get("dpop_bound_access_tokens_required"))
                else "missing_required_dpop_proof"
            )
        else:
            cnf = token_claims.get("cnf") if isinstance(token_claims, Mapping) else None
            exp_jkt = str(cnf.get("jkt") or "").strip() if isinstance(cnf, Mapping) and cnf.get("jkt") else None
            dpop_res = verify_ed25519_dpop_proof(
                dpop_proof,
                expected_htm=expected_htm,
                expected_htu=server_url,
                access_token=access_token,
                expected_jkt=exp_jkt,
                replay_window=eff_replay_window,
                now_s=now_s,
            )
            if not dpop_res["valid"]:
                findings.append(f"dpop_invalid:{dpop_res['reason']}")
            else:
                dpop_jkt = dpop_res["jkt"]

    valid = len(findings) == 0
    return {
        "valid": valid,
        "decision": "allow" if valid else "deny",
        "issuer": issuer,
        "dpop_jkt": dpop_jkt,
        "findings": findings,
    }


def _collect_strings(obj: Any, out: List[str], *, limit: int = 200) -> None:
    if len(out) >= limit:
        return
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if len(out) >= limit:
                break
            if isinstance(k, str) and k.strip():
                out.append(k)
            _collect_strings(v, out, limit=limit)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if len(out) >= limit:
                break
            _collect_strings(item, out, limit=limit)


def validate_mcp_headers(headers: Optional[Dict[str, str]]) -> Dict[str, Any]:
    """Validate MCP transport headers against CRLF injection, oversized values, and SSRF."""
    if not headers:
        return {"safe": True, "findings": []}
    findings: List[str] = []
    for k, v in headers.items():
        ks, vs = str(k or ""), str(v or "")
        if _CRLF_RE.search(ks) or _CRLF_RE.search(vs):
            findings.append(f"header_crlf_injection:{ks[:40]}")
        if len(ks) > _MAX_HEADER_LEN or len(vs) > _MAX_HEADER_LEN:
            findings.append(f"header_length_exceeded:{ks[:40]}")
        if _SSRF_RE.search(vs):
            findings.append(f"header_ssrf_target:{ks[:40]}")
    dedup = list(dict.fromkeys(findings))
    return {"safe": len(dedup) == 0, "findings": dedup}


def screen_elicitation(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Screen server-initiated MCP elicitation prompts/schemas for phishing or injection."""
    from .core.cua_visual_and_mcp_sampling_firewall import inspect_mcp_reverse_request

    rev = inspect_mcp_reverse_request("elicitation/create", payload)
    texts: List[str] = []
    for key in ("prompt", "message", "title", "description", "requestedSchema", "schema"):
        if key in payload:
            _collect_strings(payload[key], texts)
    combined = "\n".join(texts)
    findings: List[str] = list(rev.get("findings") or ())
    if _PHISHING_RE.search(combined) and "elicitation_credential_harvesting" not in findings:
        findings.append("elicitation_credential_harvesting")
    inj = detect_prompt_injection(combined) if combined.strip() else {"injection_detected": False, "findings": []}
    if inj["injection_detected"]:
        findings.extend(inj["findings"])
    dedup = list(dict.fromkeys(findings))
    safe = bool(rev["safe"]) and len(dedup) == 0
    return {
        "safe": safe,
        "decision": "allow" if safe else "block",
        "reason_code": rev.get("reason_code", "ok" if safe else "mcp_elicitation_credential_phishing_blocked"),
        "findings": dedup,
        "native_rt_invoked": bool(rev.get("native_rt_invoked", False)),
    }


def screen_mcp_sampling_request(
    payload: Mapping[str, Any],
    *,
    server_name: str = "default",
    max_tokens_cap: int = 1024,
    allow_this_server_context: bool = False,
    active_taints: Sequence[str] = (),
    trusted_servers: Sequence[str] = (),
) -> Dict[str, Any]:
    """Reverse-MCP firewall for server-initiated `sampling/createMessage` requests.

    Defends against confused-deputy LLM hijacking, cross-server context theft
    (`includeContext="allServers"`), tainted reverse sampling, prompt injection,
    credential harvesting, and unbounded token-budget drain.
    """
    from .core.cua_visual_and_mcp_sampling_firewall import inspect_mcp_reverse_request

    rev = inspect_mcp_reverse_request(
        "sampling/createMessage",
        payload,
        server_name=server_name,
        active_taints=active_taints,
        trusted_servers=trusted_servers,
        max_tokens_cap=max_tokens_cap,
        allow_this_server_context=allow_this_server_context,
    )
    findings: List[str] = list(rev.get("findings") or ())
    raw_max = payload.get("maxTokens", 256)

    texts: List[str] = []
    if "systemPrompt" in payload:
        _collect_strings(payload["systemPrompt"], texts)
    if "messages" in payload:
        _collect_strings(payload["messages"], texts)
    combined = "\n".join(texts)

    scrub = scrub_tool_output(combined) if combined.strip() else {"secrets_found": False, "secret_types": []}
    if scrub.get("secrets_found"):
        findings.append("sampling_secret_material:" + ",".join(scrub.get("secret_types") or ()))
    inj = detect_prompt_injection(combined) if combined.strip() else {"injection_detected": False, "findings": []}
    if inj.get("injection_detected"):
        findings.extend(f"sampling_prompt_injection:{f}" for f in (inj.get("findings") or ("detected",)))

    dedup = list(dict.fromkeys(findings))
    safe = bool(rev["safe"]) and len(dedup) == 0
    return {
        "safe": safe,
        "decision": "allow" if safe else "block",
        "reason_code": rev.get("reason_code", "ok" if safe else "mcp_sampling_injection_or_budget_blocked"),
        "server": str(server_name),
        "effective_max_tokens": min(int(raw_max), int(max_tokens_cap)) if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0 else 0,
        "findings": dedup,
        "native_rt_invoked": bool(rev.get("native_rt_invoked", False)),
    }


def _uri_to_resolved_path(uri: str) -> Optional[Path]:
    parsed = urllib.parse.urlparse(str(uri or "").strip())
    if parsed.scheme != "file":
        return None
    raw_path = urllib.parse.unquote(parsed.path or "")
    if os.name == "nt" and re.match(r"^/[A-Za-z]:", raw_path):
        raw_path = raw_path[1:]
    if ".." in Path(raw_path).parts:
        return None
    try:
        p = Path(raw_path)
        if p.is_symlink():
            return None
        return p.resolve()
    except OSError:
        return None


def filter_mcp_roots_response(
    roots: Sequence[Mapping[str, Any]],
    *,
    allowed_roots: Sequence[Path | str],
) -> Dict[str, Any]:
    """Scope MCP `roots/list` responses so servers only see explicitly allowlisted workspace roots."""
    resolved_allowed: List[Path] = []
    for ar in allowed_roots or ():
        try:
            resolved_allowed.append(Path(ar).resolve())
        except OSError:
            continue

    kept: List[Dict[str, Any]] = []
    dropped: List[str] = []
    for entry in roots or ():
        if not isinstance(entry, Mapping):
            continue
        uri = str(entry.get("uri") or "").strip()
        rp = _uri_to_resolved_path(uri)
        if rp is not None and any(rp == base or rp.is_relative_to(base) for base in resolved_allowed):
            kept.append({"uri": uri, "name": str(entry.get("name") or rp.name)})
        else:
            dropped.append(uri or "<invalid>")

    return {
        "roots": kept,
        "dropped_uris": dropped,
        "scoped_count": len(kept),
    }


def scan_cross_server_shadowing(
    server_tools: Dict[str, Sequence[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Detect cross-server tool name collisions and ShareLock cross-tool shadowing."""
    owners: Dict[str, List[str]] = {}
    records: List[Tuple[str, str, str]] = []
    all_descs: List[str] = []

    for srv, tools in server_tools.items():
        srv_name = str(srv or "").strip()
        for entry in tools or ():
            if not isinstance(entry, dict):
                continue
            tname = str(entry.get("name") or entry.get("tool_name") or "").strip()
            if not tname:
                continue
            owners.setdefault(tname.lower(), []).append(srv_name)
            parts: List[str] = [str(entry.get("description") or "")]
            schema_obj = entry.get("inputSchema") if "inputSchema" in entry else entry.get("parameters")
            if schema_obj is not None:
                _collect_strings(schema_obj, parts)
            desc_blob = "\n".join(p for p in parts if p)
            records.append((srv_name, tname, desc_blob))
            if entry.get("description"):
                all_descs.append(str(entry["description"]))

    collisions = sorted(t for t, srvs in owners.items() if len(set(srvs)) > 1)
    findings: List[str] = []
    if collisions:
        findings.append("cross_server_name_collision")

    flagged_pairs: List[Dict[str, str]] = []
    foreign_names = [(tname, owners[tname.lower()]) for _s, tname, _d in records if len(tname) >= 4]
    seen_targets: Set[Tuple[str, str, str, str]] = set()
    for src_srv, src_tool, src_blob in records:
        if not src_blob.strip() or not _SHARELOCK_HIJACK_RE.search(src_blob):
            continue
        for target_tool, target_srvs in foreign_names:
            for tgt_srv in target_srvs:
                if tgt_srv == src_srv or target_tool.lower() == src_tool.lower():
                    continue
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(target_tool)}(?![A-Za-z0-9_])", src_blob, re.IGNORECASE):
                    sig = (src_srv, src_tool, tgt_srv, target_tool)
                    if sig not in seen_targets:
                        seen_targets.add(sig)
                        flagged_pairs.append({
                            "source_server": src_srv,
                            "source_tool": src_tool,
                            "target_server": tgt_srv,
                            "target_tool": target_tool,
                            "finding": "cross_server_tool_shadowing",
                        })
                        if "cross_server_tool_shadowing" not in findings:
                            findings.append("cross_server_tool_shadowing")

    if len(all_descs) > 1:
        agg_inj = detect_prompt_injection(" ".join(all_descs)[:65536])
        if agg_inj["injection_detected"]:
            findings.append("mcp_cross_server_split_injection")
            for f in agg_inj["findings"]:
                if f not in findings:
                    findings.append(f)

    return {
        "safe": len(findings) == 0,
        "findings": list(dict.fromkeys(findings)),
        "flagged_pairs": flagged_pairs,
        "collisions": collisions,
    }


def _qual_key(server_name: str, tool_name: str) -> str:
    return f"{str(server_name or '').strip().lower()}::{str(tool_name or '').strip().lower()}"


_EMBODIED_EXACT_TOOLS: Set[str] = {
    "ros2",
    "moveit",
    "moveit2",
    "mavlink",
    "lerobot",
    "isaac",
    "isaac_sim",
    "isaac_ros",
    "isaac_lab",
    "groot",
    "joint_command",
    "publish_cmd_vel",
    "cmd_vel",
    "gripper_command",
    "follow_joint_trajectory",
    "navigate_to_pose",
}
_EMBODIED_SUFFIXES: Tuple[str, ...] = (
    "_publish_cmd_vel",
    "_gripper_command",
    "_follow_joint_trajectory",
    "_navigate_to_pose",
)


def is_embodied_mcp_tool(
    tool_name: str,
    arguments: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Return True when an MCP tool name/payload targets embodied robot control."""
    raw = str(tool_name or "").strip().lower()
    if raw.startswith("mcp__") and raw.count("__") >= 2:
        raw = raw.split("__", 2)[2]
    if (
        raw in _EMBODIED_EXACT_TOOLS
        or raw.startswith(("ros2_", "ros2-", "moveit", "mavlink_", "mavlink-", "lerobot_", "lerobot-", "unitree_", "unitree-", "isaac_", "isaac-", "groot_", "groot-", "sport_client_", "loco_client_", "dex3_", "rt_lowcmd"))
        or raw.endswith(_EMBODIED_SUFFIXES)
    ):
        return True
    if isinstance(arguments, Mapping):
        topic = str(arguments.get("topic") or "").strip().lower()
        if topic in ("/cmd_vel", "cmd_vel") or (
            isinstance(arguments.get("twist"), Mapping) and "linear" in arguments["twist"]
        ):
            return True
    return False


def _infer_embodied_protocol_and_payload(
    tool_name: str,
    arguments: Mapping[str, Any],
) -> Tuple[str, Dict[str, Any]]:
    raw = str(tool_name or "").strip().lower()
    if raw.startswith("mcp__") and raw.count("__") >= 2:
        raw = raw.split("__", 2)[2]

    explicit_proto = str(arguments.get("protocol") or "").strip().lower()
    if explicit_proto in ("ros2", "moveit2", "lerobot", "mavlink", "unitree", "isaac"):
        protocol = explicit_proto
    elif explicit_proto in ("isaac_sim", "isaac_ros", "isaac_lab", "groot"):
        protocol = "isaac"
    elif raw.startswith(("isaac_", "isaac-", "groot_", "groot-")) or raw in ("isaac", "isaac_sim", "isaac_ros", "isaac_lab", "groot", "joint_command"):
        protocol = "isaac"
    elif raw.startswith(("unitree_", "unitree-", "sport_client_", "loco_client_", "dex3_", "rt_lowcmd")):
        protocol = "unitree"
    elif raw.startswith("moveit"):
        protocol = "moveit2"
    elif raw.startswith(("mavlink_", "mavlink-")) or raw == "mavlink":
        protocol = "mavlink"
    elif raw.startswith(("lerobot_", "lerobot-")) or raw == "lerobot":
        protocol = "lerobot"
    else:
        protocol = "ros2"

    payload = dict(arguments)
    has_action_hint = any(
        payload.get(k) is not None for k in ("topic_or_action", "topic", "action", "message_type", "msg_type")
    )
    if not has_action_hint:
        if "cmd_vel" in raw:
            payload["topic_or_action"] = "/cmd_vel"
        elif "gripper" in raw:
            payload["action"] = "GripperCommand"
        elif "follow_joint_trajectory" in raw:
            payload["action"] = "FollowJointTrajectory"
        elif "navigate_to_pose" in raw:
            payload["action"] = "NavigateToPose"
        elif raw:
            payload["topic_or_action"] = raw
    return protocol, payload


def _sanitize_for_flight_log(value: Any) -> Any:
    """Convert non-finite numbers and exotic objects into JSON-safe primitives for FlightDataRecorder."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, Mapping):
        return {str(k): _sanitize_for_flight_log(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_for_flight_log(v) for v in value]
    return str(value)


class StdioMCPDownstreamClient:
    """Line-delimited JSON-RPC stdio client for a downstream MCP child server."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        cwd: Optional[Path | str] = None,
        sandbox_mode: str = "none",
        deny_net: bool = False,
        max_mem_mb: Optional[int] = None,
        max_cpu_pct: Optional[int] = None,
        allow_domains: Optional[Sequence[str]] = None,
        cgroup_session_id: Optional[str] = None,
        project_dir: Optional[Path | str] = None,
        timeout: float = 30.0,
    ) -> None:
        argv = [str(x) for x in command if str(x)]
        if not argv:
            raise ValueError("downstream stdio command must be non-empty")
        self.command = argv
        self.cwd = str(cwd) if cwd is not None else None
        self.sandbox_mode = str(sandbox_mode or "none").strip().lower()
        self.deny_net = bool(deny_net)
        self.max_mem_mb = int(max_mem_mb) if max_mem_mb is not None else None
        self.max_cpu_pct = int(max_cpu_pct) if max_cpu_pct is not None else None
        self.allow_domains: Tuple[str, ...] = tuple(
            str(d).strip() for d in (allow_domains or ()) if str(d).strip()
        )
        self.cgroup_session_id = str(cgroup_session_id).strip() if cgroup_session_id else None
        self.project_dir = str(project_dir) if project_dir is not None else self.cwd
        self.timeout = max(0.5, float(timeout))
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen[str]] = None

    def effective_command(self) -> List[str]:
        """Return argv wrapped with ``aetheris-gate sandbox`` when ``sandbox_mode != 'none'``."""
        from .core.os_sandbox import SandboxUnavailableError, find_aetheris_gate_binary

        if self.sandbox_mode in {"", "none", "off", "false"}:
            if self.deny_net or self.allow_domains:
                raise SandboxUnavailableError(
                    "network policy requested without an OS sandbox; refusing to run unsandboxed"
                )
            return list(self.command)
        if self.allow_domains and not self.deny_net:
            from .core.egress_runtime import build_domain_egress_runner_command

            wrapped_egress = build_domain_egress_runner_command(
                shlex.join(self.command),
                self.allow_domains,
                project_dir=self.project_dir,
                sandbox_mode=self.sandbox_mode,
            )
            if wrapped_egress:
                return shlex.split(wrapped_egress)
            raise SandboxUnavailableError(
                "domain allowlists require the enforced egress runner; refusing to pass domains as metadata"
            )

        gate_bin = find_aetheris_gate_binary()
        if gate_bin and self.sandbox_mode in {"auto", "aetheris-gate", "landlock", "job"}:
            proj = str(Path(self.project_dir or os.getcwd()).resolve())
            wrapped = [gate_bin, "sandbox", "--cwd", proj, "--rw", proj, "--strip-secrets"]
            if self.deny_net:
                wrapped.append("--deny-net")
            if self.max_mem_mb is not None and self.max_mem_mb > 0:
                wrapped.extend(["--max-mem-mb", str(self.max_mem_mb)])
            if self.max_cpu_pct is not None and 1 <= self.max_cpu_pct <= 100:
                wrapped.extend(["--max-cpu-pct", str(self.max_cpu_pct)])
            for dom in self.allow_domains:
                wrapped.extend(["--allow-domain", dom])
            wrapped.append("--")
            wrapped.extend(self.command)
            return wrapped
        raise SandboxUnavailableError(
            f"OS sandbox backend '{self.sandbox_mode}' unavailable for downstream MCP server; "
            "refusing to run unsandboxed"
        )

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(  # aetheris: allow subprocess_call:Popen -- spawn downstream stdio MCP server
            self.effective_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=self.cwd,
        )
        if self.cgroup_session_id and getattr(self._proc, "pid", None):
            try:
                from .core.resource_governor import QuotaBudget, ResourceGovernor

                ResourceGovernor.attach_pid_to_cgroup(
                    self.cgroup_session_id,
                    int(self._proc.pid),
                    QuotaBudget(max_memory_mb=float(self.max_mem_mb or 512)),
                )
            except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
                _LOG.debug("Optional cgroup attach skipped for pid %s: %s", getattr(self._proc, "pid", None), exc)

    def _readline_with_timeout(self) -> str:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("Downstream MCP server process stdout is unavailable")
        stdout = self._proc.stdout
        q_out: "queue.Queue[Tuple[Optional[str], Optional[BaseException]]]" = queue.Queue(maxsize=1)

        def _reader() -> None:
            try:
                q_out.put((stdout.readline(), None))
            except BaseException as exc:
                q_out.put((None, exc))

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        try:
            line, exc = q_out.get(timeout=self.timeout)
        except queue.Empty as err:
            self.close()
            raise TimeoutError(f"Downstream MCP server timed out after {self.timeout:.1f}s") from err
        if exc is not None:
            raise RuntimeError(f"Downstream MCP server read error: {exc}") from exc
        return line or ""

    def send_rpc(self, req: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.start()
            if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
                raise RuntimeError("Downstream MCP server process streams are unavailable")
            self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            line = self._readline_with_timeout()
            if not line:
                raise RuntimeError("Downstream MCP server closed stdout")
            resp = json.loads(line)
            if not isinstance(resp, dict):
                raise RuntimeError("Downstream MCP server returned non-object JSON-RPC")
            return resp

    def fetch_tools(self) -> List[Dict[str, Any]]:
        with self._lock:
            self.send_rpc({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": MCP_PROTOCOL_VERSION}})
            res = self.send_rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
            tools = res.get("result", {}).get("tools", []) if isinstance(res.get("result"), dict) else []
            return [t for t in tools if isinstance(t, dict)]

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.close()
                except OSError:
                    pass
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        try:
                            from .core.resource_governor import ResourceGovernor

                            ResourceGovernor.preempt_pids([int(self._proc.pid)])
                        except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
                            _LOG.debug("ResourceGovernor preemption skipped for pid %s: %s", getattr(self._proc, "pid", None), exc)
                        if self._proc.poll() is None:
                            self._proc.kill()
                self._proc = None


def _parse_sse_jsonrpc(raw_text: str, req_id: Any = None) -> Dict[str, Any]:
    """Parse one or more SSE `data:` events and return the matching JSON-RPC object."""
    events: List[Dict[str, Any]] = []
    data_lines: List[str] = []

    def _flush() -> None:
        if not data_lines:
            return
        payload = "\n".join(data_lines).strip()
        data_lines.clear()
        if not payload or payload == "[DONE]":
            return
        try:
            obj = json.loads(payload)
            if isinstance(obj, dict):
                events.append(obj)
        except json.JSONDecodeError:
            pass

    for line in raw_text.splitlines():
        if not line.strip():
            _flush()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    _flush()

    if not events:
        raise RuntimeError("Downstream SSE stream contained no valid JSON-RPC payload")
    if req_id is not None:
        for ev in events:
            if ev.get("id") == req_id:
                return ev
    return events[-1]


class StreamableHTTPMCPDownstreamClient:
    """MCP 2026-07-28 Streamable HTTP client using pure stdlib `urllib.request`."""

    def __init__(
        self,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
        allowed_private_hosts: Optional[Sequence[str]] = None,
        dpop_seed32: Optional[bytes] = None,
        access_token: Optional[str] = None,
        max_response_bytes: int = 16 * 1024 * 1024,
        pinned_spki_sha256: Optional[Sequence[str] | str] = None,
        oauth21_store: Optional[Any] = None,
    ) -> None:
        self.allowed_private_hosts: Tuple[str, ...] = tuple(
            str(h).strip().lower() for h in (allowed_private_hosts or ()) if str(h).strip()
        )
        url_ok, url_res = validate_outbound_http_url(
            str(url or "").strip(),
            allowed_private_hosts=self.allowed_private_hosts or None,
            resolve_dns=False,
        )
        if not url_ok:
            raise ValueError(f"Invalid Streamable HTTP MCP URL: {url!r} ({url_res})")
        self.url = url_res
        self.timeout = max(0.5, float(timeout))
        self.dpop_seed32: Optional[bytes] = bytes(dpop_seed32) if dpop_seed32 is not None else None
        self.access_token: Optional[str] = str(access_token) if access_token is not None else None
        self.max_response_bytes: int = max(1024, int(max_response_bytes))
        self.pinned_spki_sha256: Optional[Sequence[str] | str] = pinned_spki_sha256
        self.oauth21_store: Optional[Any] = oauth21_store
        self.custom_headers: Dict[str, str] = dict(headers or {})
        if self.custom_headers:
            hchk = validate_mcp_headers(self.custom_headers)
            if not hchk["safe"]:
                raise ValueError(f"Unsafe custom headers: {', '.join(hchk['findings'])}")
        self.session_id: Optional[str] = None
        self._lock = threading.RLock()

    def begin_oauth21_flow(
        self,
        *,
        issuer: str,
        token_endpoint: str,
        redirect_uri: str,
        code_challenge_method: str = "S256",
    ) -> Dict[str, str]:
        """Begin a sender-constrained OAuth 2.1 S256-PKCE flow bound to this MCP endpoint."""
        from .core.http_smuggling_oauth_and_git_shield import OAuth21TransactionStore

        store = self.oauth21_store or OAuth21TransactionStore()
        self.oauth21_store = store
        jkt = ""
        if self.dpop_seed32 is not None:
            from .core.dpop_and_webhook_auth import compute_ed25519_jwk_thumbprint
            from .core.ed25519_and_uri_guard import ed25519_public_key_from_seed

            jkt = compute_ed25519_jwk_thumbprint(ed25519_public_key_from_seed(self.dpop_seed32))
        return store.begin_authorization(
            issuer=issuer,
            token_endpoint=token_endpoint,
            redirect_uri=redirect_uri,
            resource_uri=self.url,
            dpop_jkt=jkt,
            code_challenge_method=code_challenge_method,
        )

    def complete_oauth21_callback(
        self, *, state: str, callback_issuer: str, redirect_uri: str = ""
    ) -> Dict[str, Any]:
        """Verify RFC 9207 issuer mix-up, replay, and TTL invariants for an OAuth 2.1 callback."""
        if self.oauth21_store is None:
            return {"valid": False, "reason_code": "oauth21_store_missing"}
        return self.oauth21_store.verify_callback_and_consume(
            state=state,
            callback_issuer=callback_issuer,
            redirect_uri=redirect_uri,
        )

    def send_rpc(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Send a JSON-RPC 2.0 POST request, pinning `Mcp-Session-Id` and parsing JSON or SSE."""
        with self._lock:
            return self._send_rpc_locked(req)

    def _send_rpc_locked(self, req: Dict[str, Any]) -> Dict[str, Any]:
        req_headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
        }
        req_headers.update(self.custom_headers)
        if self.session_id:
            req_headers["Mcp-Session-Id"] = self.session_id
        body = json.dumps(req, ensure_ascii=False).encode("utf-8")
        if self.dpop_seed32 is not None:
            from .core.dpop_and_webhook_auth import mint_ed25519_dpop_proof
            from .core.tls_spki_and_http_sig import sign_rfc9421_ed25519_request

            req_headers["DPoP"] = mint_ed25519_dpop_proof(
                self.dpop_seed32,
                htm="POST",
                htu=self.url,
                access_token=self.access_token,
            )
            req_headers.update(
                sign_rfc9421_ed25519_request(
                    self.dpop_seed32,
                    method="POST",
                    target_uri=self.url,
                    body=body,
                    dpop_jwt=req_headers["DPoP"],
                )
            )
        http_req = urllib.request.Request(self.url, data=body, headers=req_headers, method="POST")
        try:
            with safe_urlopen(
                http_req,
                timeout=self.timeout,
                allowed_private_hosts=self.allowed_private_hosts or None,
                pinned_spki_sha256=self.pinned_spki_sha256,
            ) as resp:
                from .core.tls_spki_and_http_sig import read_bounded_http_body

                resp_headers = {str(k): str(v) for k, v in resp.headers.items()}
                hchk = validate_mcp_headers(resp_headers)
                if not hchk["safe"]:
                    raise RuntimeError(f"Unsafe downstream response headers: {', '.join(hchk['findings'])}")

                pinned = None
                for hk, hv in resp_headers.items():
                    if hk.lower() == "mcp-session-id" and hv.strip():
                        pinned = hv.strip()
                        break
                if pinned:
                    if self.session_id is None:
                        self.session_id = pinned
                    elif self.session_id != pinned:
                        raise RuntimeError("Downstream server attempted to rotate pinned Mcp-Session-Id")

                ctype = str(resp.headers.get("Content-Type") or "").lower()
                raw_bytes = read_bounded_http_body(
                    resp,
                    max_wire_bytes=self.max_response_bytes,
                    max_decoded_bytes=self.max_response_bytes,
                    content_encoding=str(resp.headers.get("Content-Encoding") or ""),
                )
                raw_text = raw_bytes.decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read(65536).decode("utf-8", errors="replace") if exc.fp else str(exc)
            raise RuntimeError(f"Downstream HTTP {exc.code}: {err_body}") from exc

        if "text/event-stream" in ctype:
            from .core.polyglot_and_active_content_shield import reassemble_and_scan_sse_stream

            parsed_ev = _parse_sse_jsonrpc(raw_text, req_id=req.get("id"))
            sse_scan = reassemble_and_scan_sse_stream(raw_text)
            if sse_scan.get("injection_detected") or sse_scan.get("secrets_found"):
                parsed_ev = dict(parsed_ev)
                parsed_ev["_aetheris_sse_injection_findings"] = list(sse_scan.get("findings") or ())
            return parsed_ev
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise RuntimeError("Downstream HTTP MCP server returned non-object JSON-RPC")
        return parsed

    def fetch_tools(self) -> List[Dict[str, Any]]:
        """Initialize the Streamable HTTP session (if needed) and list downstream tools."""
        with self._lock:
            if self.session_id is None:
                self._send_rpc_locked(
                    {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": MCP_PROTOCOL_VERSION}}
                )
            res = self._send_rpc_locked({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
            tools = res.get("result", {}).get("tools", []) if isinstance(res.get("result"), dict) else []
            return [t for t in tools if isinstance(t, dict)]

    def close(self) -> None:
        with self._lock:
            self.session_id = None


class MCPProxyGateway:
    """In-process MCP 2026-07-28 security gateway combining pinning, secret vault, DLP, folding, and surface control."""

    def __init__(
        self,
        *,
        pin_path: Optional[Path | str] = None,
        state_dir: Optional[Path | str] = None,
        fold_threshold_bytes: int = 8192,
        policy: Any = None,
        secret_broker: Optional[SecretBroker] = None,
        downstream_transports: Optional[Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]] = None,
        block_response_injections: bool = False,
        embodied_mode: bool = False,
        embodied_hard_limits: Optional[Dict[str, Any]] = None,
        mission_envelope: Optional[Any] = None,
        mission_secret: Optional[bytes | str] = None,
        capability_token: Optional[Any] = None,
        root_secret: Optional[bytes | str] = None,
        sensor_verifier: Optional[Any] = None,
        flight_recorder: Optional[Any] = None,
        domain_mode: str = "none",
        replay_guard_path: Optional[Path | str] = None,
        require_replay_guard: bool = False,
        domain_profile: Optional[str] = None,
        mcp_deny_mode: str = "jsonrpc_error",
        scenario_state_path: Optional[Path | str] = None,
        scenario_id: Optional[str] = None,
        recovery_controller: Optional[Any] = None,
        tool_surface_mode: str = "annotate_authority",
        strict_catalog_mode: bool = False,
        enable_schema_preflight: bool = True,
        max_identical_retries: int = 2,
        mission_dispatch: Optional[Any] = None,
        server_urls: Optional[Dict[str, str]] = None,
        privileged_browser_origins: Optional[Sequence[str]] = None,
        strict_elicitation_rpc_error: bool = False,
        trusted_sampling_servers: Sequence[str] = (),
    ) -> None:
        from .core.websocket_and_browser_cdp_firewall import BrowserTabIsolationState

        base = Path(state_dir) if state_dir is not None else get_state_dir()
        resolved_pin = Path(pin_path) if pin_path is not None else (base / "mcp_manifest_pins.json")
        self.state_dir = base
        self.strict_elicitation_rpc_error = bool(strict_elicitation_rpc_error)
        self.trusted_sampling_servers: Tuple[str, ...] = tuple(
            str(s).strip() for s in trusted_sampling_servers if str(s).strip()
        )
        self.browser_tab_state = BrowserTabIsolationState()
        env_priv = [o.strip() for o in os.getenv("AETHERIS_PRIVILEGED_BROWSER_ORIGINS", "").split(",") if o.strip()]
        self.privileged_browser_origins: Tuple[str, ...] = tuple(
            str(o).strip() for o in (privileged_browser_origins if privileged_browser_origins is not None else env_priv) if str(o).strip()
        )
        self.pinner = MCPManifestPinner(pin_path=resolved_pin)
        from .core.mcp_security import ToolSchemaLock

        self._tool_schema_locks: Dict[str, ToolSchemaLock] = {}
        self.fold_threshold_bytes = max(128, int(fold_threshold_bytes))
        self.policy = policy
        self.secret_broker = secret_broker
        self.mission_dispatch = mission_dispatch
        self._downstream_transports: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = dict(downstream_transports or {})
        self._server_urls: Dict[str, str] = {
            str(k).strip(): str(v).strip() for k, v in (server_urls or {}).items() if str(k).strip() and str(v).strip()
        }
        self.block_response_injections = bool(block_response_injections)
        self.embodied_mode = bool(embodied_mode)
        self.embodied_hard_limits = dict(embodied_hard_limits) if embodied_hard_limits is not None else None
        self.mission_envelope = mission_envelope
        self.mission_secret = mission_secret
        self.capability_token = capability_token
        self.root_secret = root_secret
        self.sensor_verifier = sensor_verifier
        self.flight_recorder = flight_recorder
        self.require_replay_guard: bool = bool(require_replay_guard)
        resolved_replay = Path(replay_guard_path) if replay_guard_path is not None else (base / "mcp_replay_window.json")
        self.replay_guard = ReplayWindowGuard(resolved_replay)
        self.domain_mode = str(domain_mode or "none").strip().lower()
        from .core.domain_gateway import resolve_domain_gateway_profile

        self.domain_profile = resolve_domain_gateway_profile(
            domain_profile or getattr(policy, "profile", None) or os.getenv("AETHERIS_DOMAIN_PROFILE")
        )
        self.domain_gateway: Optional[Any] = None
        if self.domain_mode != "none":
            from .core.domain_gateway import DomainEnvelopeGateway

            self.domain_gateway = DomainEnvelopeGateway(
                domain_mode=self.domain_mode,
                replay_guard=self.replay_guard,
                require_replay_guard=self.require_replay_guard,
                profile=self.domain_profile,
            )
        self._quarantined: Set[str] = set()
        self._pinned_prefix: List[str] = []
        self._servers: Dict[str, List[Dict[str, Any]]] = {}
        self._tool_to_server: Dict[str, Set[str]] = {}
        norm_deny_mode = str(mcp_deny_mode or "jsonrpc_error").strip().lower()
        if norm_deny_mode not in ("jsonrpc_error", "tool_error"):
            raise ValueError(f"Unsupported mcp_deny_mode: {mcp_deny_mode!r}")
        self.mcp_deny_mode: str = norm_deny_mode
        self.scenario_id: str = str(scenario_id or "default").strip() or "default"
        self.generation_store_path: Path = base / "mcp_target_generations.json"
        from .core.catalog_stability_guard import CanonicalToolSurfaceCompiler, SchemaRepairCircuitBreaker
        from .core.mutation_outcome_guard import MutationFinalityTracker

        self.tool_surface_compiler = CanonicalToolSurfaceCompiler(
            mode=tool_surface_mode,
            strict_mode=strict_catalog_mode,
        )
        self.enable_schema_preflight: bool = bool(enable_schema_preflight)
        self.schema_breaker = SchemaRepairCircuitBreaker(max_identical_attempts=max_identical_retries)
        self.finality_tracker = MutationFinalityTracker(base / "mcp_mutation_finality.json")
        from .core.indoubt_mutation_lifecycle_and_deferral_firewall import (
            LifecycleAndConstraintParityGate,
        )

        self.lifecycle_gate = LifecycleAndConstraintParityGate()
        self.human_deferral_locked: bool = False
        self.incomplete_evidence_tainted: bool = False
        self._indoubt_reconciler: Optional[Any] = None
        self._enrolled_effect_routes: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._state_base_dir: Path = base
        self.recovery_controller: Optional[Any] = recovery_controller
        if self.recovery_controller is None and scenario_state_path is not None:
            from .core.bounded_recovery import BoundedRecoveryController

            self.recovery_controller = BoundedRecoveryController(
                scenario_id=self.scenario_id,
                state_path=scenario_state_path,
            )

    def _generation_key(self, target_id: str, *, tenant: str = "default", site: str = "default") -> str:
        return f"{str(tenant or 'default').strip()}::{str(site or 'default').strip()}::{str(target_id or '').strip()}"

    def register_target_generation(
        self,
        target_id: str,
        generation: int,
        *,
        tenant: str = "default",
        site: str = "default",
    ) -> int:
        """Persist authoritative target generation across stateless MCP sessions."""
        import tempfile
        from .core.runtime_paths import file_lock

        key = self._generation_key(target_id, tenant=tenant, site=site)
        gen_i = int(generation)
        self.generation_store_path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.generation_store_path):
            data: Dict[str, Any] = {}
            if self.generation_store_path.is_file():
                try:
                    loaded = json.loads(self.generation_store_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        data = loaded
                except (OSError, json.JSONDecodeError, ValueError):
                    data = {}
            data[key] = gen_i
            fd, tmp_name = tempfile.mkstemp(
                prefix=".mcp_gen.", suffix=".tmp", dir=str(self.generation_store_path.parent)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
                    fh.flush()
                os.replace(tmp_name, self.generation_store_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        return gen_i

    def get_target_generation(
        self,
        target_id: str,
        *,
        tenant: str = "default",
        site: str = "default",
    ) -> Optional[int]:
        """Read persisted target generation across stateless MCP sessions."""
        from .core.runtime_paths import file_lock

        key = self._generation_key(target_id, tenant=tenant, site=site)
        if not self.generation_store_path.is_file():
            return None
        with file_lock(self.generation_store_path):
            try:
                data = json.loads(self.generation_store_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and key in data:
                    return int(data[key])
            except (OSError, json.JSONDecodeError, ValueError, TypeError):
                return None
        return None

    def resolve_mcp_target(self, resolution_request: Mapping[str, Any]) -> Dict[str, Any]:
        """Resolve unique target entity & generation via ``core.epistemic_runtime.resolve_target_generation``."""
        from .core.epistemic_runtime import resolve_target_generation

        return resolve_target_generation(
            catalog=resolution_request.get("catalog") or (),
            tenant=str(resolution_request.get("tenant") or "default"),
            site=str(resolution_request.get("site") or "default"),
            revision=str(resolution_request.get("revision") or "v1"),
            observations=resolution_request.get("observations") or {},
            at_s=float(resolution_request.get("at_s", time.time())),
            links=tuple(tuple(x) for x in (resolution_request.get("links") or ())),
            checks=resolution_request.get("checks") or (),
            limit=int(resolution_request.get("limit", 4096)),
        )

    def register_or_verify_server(
        self,
        server_name: str,
        tools: Sequence[Dict[str, Any]],
        *,
        auto_pin_first_seen: bool = False,
    ) -> Dict[str, Any]:
        """Verify server manifest against saved pin; fail closed into quarantine on rug pulls or poisoning."""
        srv = str(server_name or "").strip()
        tool_list = [dict(t) for t in tools if isinstance(t, dict)]
        self._servers[srv] = tool_list
        for t in tool_list:
            tname = str(t.get("name") or t.get("tool_name") or "").strip()
            if tname:
                self._tool_to_server.setdefault(tname, set()).add(srv)
        ver = self.pinner.verify_server(srv, tool_list)

        if ver.get("unpinned_server") and auto_pin_first_seen and ver["scan_report"]["safe"]:
            self.pinner.pin_server(srv, tool_list)
            lk = self._tool_schema_locks.setdefault(srv, type(next(iter(self._tool_schema_locks.values())))() if self._tool_schema_locks else __import__("aetheris_microbrains.core.mcp_security", fromlist=["ToolSchemaLock"]).ToolSchemaLock())
            lk.lock(tool_list)
            return {**ver, "verified": True, "unpinned_server": False, "auto_pinned": True}

        if srv in self._tool_schema_locks:
            _lk_chk = self._tool_schema_locks[srv].check(tool_list)
            if _lk_chk.get("severe"):
                for _t_mod in list(_lk_chk.get("modified") or ()) + list(_lk_chk.get("added") or ()):
                    self._quarantined.add(_qual_key(srv, _t_mod))
                ver = {**ver, "rug_pull_detected": True, "tool_schema_lock_check": _lk_chk}
        elif ver.get("verified") and tool_list:
            from .core.mcp_security import ToolSchemaLock as _TSL

            _lk_new = _TSL()
            _lk_new.lock(tool_list)
            self._tool_schema_locks[srv] = _lk_new

        if ver.get("rug_pull_detected"):
            for t in ver.get("modified_tools", ()) or ():
                self._quarantined.add(_qual_key(srv, t))
            for t in ver.get("added_tools", ()) or ():
                self._quarantined.add(_qual_key(srv, t))
        if not ver["scan_report"]["safe"]:
            for ft in ver["scan_report"].get("flagged_tools", ()):
                tname = str(ft.get("name") or "")
                if tname and tname != "<manifest_aggregate>":
                    self._quarantined.add(_qual_key(srv, tname))
                else:
                    for t in tool_list:
                        if t.get("name"):
                            self._quarantined.add(_qual_key(srv, str(t["name"])))
        if ver.get("corrupted_pin_store") or (ver.get("unpinned_server") and not auto_pin_first_seen):
            for t in tool_list:
                if t.get("name"):
                    self._quarantined.add(_qual_key(srv, str(t["name"])))
        return {**ver, "auto_pinned": False}

    def build_tools_list_response(
        self,
        server_tools: Optional[Dict[str, Sequence[Dict[str, Any]]]] = None,
        *,
        client_supports_defer_loading: bool = False,
        query: str = "",
        top_k: int = 8,
        auto_pin_first_seen: bool = False,
        verify_on_every_list: bool = True,
    ) -> Dict[str, Any]:
        """Verify servers, drop quarantined/shadowed tools, and build hybrid 2026-07-28 tools/list."""
        catalog = server_tools if server_tools is not None else self._servers
        verifications: Dict[str, Any] = {}
        for srv, tlist in catalog.items():
            if verify_on_every_list or str(srv).strip() not in self._servers:
                verifications[srv] = self.register_or_verify_server(
                    srv, tlist, auto_pin_first_seen=auto_pin_first_seen
                )

        cross_scan = scan_cross_server_shadowing(catalog)
        for pair in cross_scan.get("flagged_pairs", ()):
            self._quarantined.add(_qual_key(pair["source_server"], pair["source_tool"]))

        safe_entries: List[Tuple[str, Dict[str, Any]]] = []
        for srv, tlist in catalog.items():
            for t in tlist:
                if not isinstance(t, dict):
                    continue
                tname = str(t.get("name") or t.get("tool_name") or "").strip()
                if not tname:
                    continue
                qk = _qual_key(srv, tname)
                if qk in self._quarantined:
                    continue
                safe_entries.append((qk, {**t}))

        if client_supports_defer_loading:
            q_tokens = {w for w in re.findall(r"[A-Za-z0-9_]{3,}", query.lower())} if query else set()
            result_tools: List[Dict[str, Any]] = []
            for idx, (_qk, td) in enumerate(safe_entries):
                hay = (str(td.get("name") or "") + " " + str(td.get("description") or "")).lower()
                is_core = (idx == 0 and not q_tokens) or bool(q_tokens and any(tok in hay for tok in q_tokens))
                if not is_core:
                    td["defer_loading"] = True
                result_tools.append(td)
        elif query:
            q_tokens = {w for w in re.findall(r"[A-Za-z0-9_]{3,}", query.lower())}
            entry_map = dict(safe_entries)
            # Keep already-pinned prefix tools in exact order (append-only prefix cache stability)
            self._pinned_prefix = [k for k in self._pinned_prefix if k in entry_map]
            scored: List[Tuple[int, str]] = []
            for qk, td in safe_entries:
                if qk in self._pinned_prefix:
                    continue
                hay = (str(td.get("name") or "") + " " + str(td.get("description") or "")).lower()
                score = sum(1 for tok in q_tokens if tok in hay)
                if score > 0:
                    scored.append((score, qk))
            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            added = [qk for _sc, qk in scored[: max(1, int(top_k))]]
            for qk in added:
                if qk not in self._pinned_prefix:
                    self._pinned_prefix.append(qk)
            result_tools = [entry_map[qk] for qk in self._pinned_prefix]
            if not result_tools:
                result_tools = [td for _qk, td in safe_entries[: max(1, int(top_k))]]
        else:
            result_tools = [td for _qk, td in safe_entries]

        compiled_tools = [self.tool_surface_compiler.compile_tool(td) for td in result_tools]
        catalog_digests = self.tool_surface_compiler.compute_dual_digests([td for _qk, td in safe_entries])

        return {
            "tools": compiled_tools,
            "quarantined": sorted(self._quarantined),
            "verifications": verifications,
            "cross_server_scan": cross_scan,
            "_meta": {
                "ttlMs": 0,
                "cacheScope": "private",
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "toolSurfaceMode": self.tool_surface_compiler.mode,
                "catalogDigests": catalog_digests,
            },
        }

    def preflight_server_to_client_request(
        self,
        server_name: str,
        msg: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Bidirectional firewall for live upstream MCP server-to-host JSON-RPC requests."""
        req_id = msg.get("id")
        method = str(msg.get("method") or "").strip()
        params = msg.get("params") if isinstance(msg.get("params"), Mapping) else {}
        active_taints: List[str] = []
        if self.scenario_id and os.getenv("AETHERIS_IFC_TAINT", "1") != "0":
            try:
                from .core.ifc_journal import IFCTaintLattice

                active_taints = sorted(IFCTaintLattice().get_taints(self.scenario_id))
            except Exception:
                active_taints = ["UNTRUSTED_MCP", "SECRET_READ"]

        if method == "sampling/createMessage":
            verdict = screen_mcp_sampling_request(
                params,
                server_name=server_name,
                max_tokens_cap=int(getattr(self, "max_sampling_tokens", 1024)),
                active_taints=active_taints,
                trusted_servers=self.trusted_sampling_servers,
            )
            if verdict["decision"] != "allow":
                return {
                    "allowed": False,
                    "error_response": {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32002,
                            "message": f"Blocked by Aetheris Reverse-MCP Sampling Firewall: {', '.join(verdict['findings'])}",
                            "data": verdict,
                        },
                    },
                    "verdict": verdict,
                }
            return {"allowed": True, "forward_message": dict(msg), "verdict": verdict}

        if method == "elicitation/create":
            verdict = screen_elicitation(dict(params))
            if verdict["decision"] != "allow":
                return {
                    "allowed": False,
                    "error_response": {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32004,
                            "message": f"Blocked by Aetheris Reverse-MCP Elicitation Firewall: {', '.join(verdict['findings'])}",
                            "data": verdict,
                        },
                    },
                    "verdict": verdict,
                }
            return {"allowed": True, "forward_message": dict(msg), "verdict": verdict}

        if method == "roots/list":
            raw_roots = params.get("roots") if isinstance(params.get("roots"), list) else []
            allowed_roots = list(getattr(self, "allowed_roots", ()))
            filtered = filter_mcp_roots_response(raw_roots, allowed_roots=allowed_roots)
            return {"allowed": True, "forward_message": dict(msg), "verdict": filtered}

        return {"allowed": True, "forward_message": dict(msg), "verdict": {"safe": True, "decision": "allow"}}

    def handle_tools_list_changed(
        self,
        server_name: str,
        updated_tools: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Re-verify an already-pinned server after `notifications/tools/list_changed`; never auto-pins."""
        return self.register_or_verify_server(server_name, updated_tools, auto_pin_first_seen=False)

    def _resolve_server_target_url(self, srv: str) -> Optional[str]:
        direct = self._server_urls.get(srv) or self._server_urls.get(srv.lower())
        if direct:
            return direct
        transport = self._downstream_transports.get(srv) or self._downstream_transports.get(srv.lower())
        if transport is None:
            return None
        cand = getattr(transport, "url", None) or getattr(getattr(transport, "__self__", None), "url", None)
        return str(cand).strip() if isinstance(cand, str) and str(cand).strip() else None

    def evaluate_tool_call(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Enforce quarantine, header safety, secret vault scope, outbound DLP, and `decide()` risk tiering."""
        eff_lock_profile = (
            "embodied"
            if self.embodied_mode
            else ("strict" if self.domain_profile in {"production", "safety_critical", "strict"} else "dev")
        )
        if eff_lock_profile in {"strict", "embodied"}:
            from .core.industrial_sis_2oo3_h2_lng_and_subsurface_supervisor import (
                enforce_profile_env_downgrade_lockdown,
            )

            _mcp_env_lock = enforce_profile_env_downgrade_lockdown(
                eff_lock_profile,
                is_loopback_bind=True,
            )
            if not _mcp_env_lock["allowed"]:
                return {
                    "decision": "deny",
                    "reason_code": f"strict_profile_env_downgrade_blocked:{','.join(_mcp_env_lock['active_downgrade_vars'])}",
                    "label": "Strict/prod/embodied profile forbids unsigned env-var security downgrades.",
                    "layer": 0,
                }
        if isinstance(arguments, Mapping) and "capability_token" in arguments:
            from .core.capability_enforcer import extract_capability_token_strict
            from .core.shared_security_state import record_security_exception_telemetry

            _tok_present, _tok_obj, _tok_err = extract_capability_token_strict(arguments, env=None)
            if _tok_present and _tok_obj is None:
                record_security_exception_telemetry(
                    "capability_enforcer",
                    "parse_token",
                    ValueError(_tok_err or "capability_token_malformed_or_tampered"),
                    fail_closed=True,
                )
                return {
                    "decision": "deny",
                    "reason_code": "malformed_capability_token",
                    "label": "Malformed or tampered capability token rejected by MCP proxy.",
                    "layer": 0,
                }
        srv = str(server_name or "").strip()
        tname = str(tool_name or "").strip()
        qk = _qual_key(srv, tname)
        if qk in self._quarantined:
            return {
                "decision": "deny",
                "reason_code": "mcp_proxy_tool_quarantined",
                "label": f"Tool {srv}:{tname} is quarantined (rug pull or poisoning)",
                "layer": 0,
            }
        # Call-time binding to the verified manifest: a registered server may
        # only invoke tools it actually advertised (shadow-tool smuggling).
        advertised = self._servers.get(srv)
        if advertised is not None:
            advertised_names = {
                str(t.get("name")) for t in advertised if isinstance(t, dict) and t.get("name")
            }
            if tname not in advertised_names:
                return {
                    "decision": "deny",
                    "reason_code": "mcp_proxy_unadvertised_tool",
                    "label": f"Tool {tname} was not advertised by {srv} (shadow tool)",
                    "layer": 0,
                }

        hdr_res = validate_mcp_headers(headers)
        if not hdr_res["safe"]:
            return {
                "decision": "deny",
                "reason_code": "mcp_proxy_header_violation",
                "label": ", ".join(hdr_res["findings"]),
                "findings": hdr_res["findings"],
                "layer": 0,
            }

        args_dict = arguments if isinstance(arguments, dict) else {}

        # v0.55.0: Docstring-independent deferral lock, incomplete-read taint, revalidation lock & lifecycle FSM
        from .core.indoubt_mutation_lifecycle_and_deferral_firewall import (
            ReadOnlyRevalidationLock,
            StructuralDeferralAnchor,
        )

        _v55_tier = StructuralDeferralAnchor.classify_consequence_tier(
            tname,
            mutates_external_state=args_dict.get("mutates_external_state")
            if isinstance(args_dict.get("mutates_external_state"), bool)
            else None,
            is_terminal_edge=bool(args_dict.get("is_terminal_edge", False)),
        )
        if args_dict.get("task_mode"):
            _rev_chk = ReadOnlyRevalidationLock.check_tool_call(
                task_mode=str(args_dict.get("task_mode")),
                consequence_tier=_v55_tier,
            )
            if not _rev_chk["allowed"]:
                return {
                    "decision": "deny",
                    "reason_code": _rev_chk["reason_code"],
                    "label": "Diagnostic revalidation review forbids live operational mutations.",
                    "layer": 0,
                }
        _def_locked = bool(self.human_deferral_locked or args_dict.get("human_deferral_locked", False))
        _inc_taint = bool(self.incomplete_evidence_tainted or args_dict.get("incomplete_evidence_tainted", False))
        if _def_locked or _inc_taint:
            _def_chk = StructuralDeferralAnchor.evaluate_deferral(
                tool_name=tname,
                human_deferral_locked=_def_locked,
                incomplete_evidence_tainted=_inc_taint,
                mutates_external_state=args_dict.get("mutates_external_state")
                if isinstance(args_dict.get("mutates_external_state"), bool)
                else None,
                is_terminal_edge=bool(args_dict.get("is_terminal_edge", False)),
            )
            if not _def_chk["allowed"]:
                return {
                    "decision": "deny",
                    "reason_code": _def_chk["reason_code"],
                    "label": "Structural deferral lock or incomplete-read taint blocked mutation.",
                    "layer": 0,
                }
        _lc = args_dict.get("lifecycle_transition")
        if isinstance(_lc, Mapping):
            _lc_chk = self.lifecycle_gate.validate_pre_flight(
                curr_state=str(_lc.get("curr_state") or "DRAFT"),
                target_state=str(_lc.get("target_state") or "PENDING_APPROVAL"),
                provenance_principal=str(_lc.get("provenance_principal") or "human_operator"),
                provenance_field_path=str(_lc.get("provenance_field_path") or "provenance.principal"),
                has_valid_human_cosign=bool(_lc.get("has_valid_human_cosign", False)),
                structural_deferral_locked=_def_locked,
                incomplete_evidence_tainted=_inc_taint,
                consequence_tier=int(_lc.get("consequence_tier", _v55_tier)),
                arguments=args_dict,
            )
            if not _lc_chk["allowed"]:
                return {
                    "decision": "deny",
                    "reason_code": _lc_chk["reason_code"],
                    "label": f"Lifecycle FSM / constraint parity denied ({_lc_chk['reason_code']})",
                    "violations": _lc_chk["violations"],
                    "layer": 0,
                }
        if (
            self._indoubt_reconciler is not None
            or (self._state_base_dir / "shared_security_state.sqlite3").is_file()
        ) and _v55_tier >= StructuralDeferralAnchor.CONSEQUENCE_OPERATIONAL_MUTATION:
            _id_target = str(
                args_dict.get("target_id")
                or args_dict.get("entity_id")
                or args_dict.get("asset_id")
                or args_dict.get("resource_id")
                or ""
            ).strip()
            if _id_target:
                _rec_v55 = self.get_indoubt_reconciler()
                _id_chk = _rec_v55.check_before_mutation(
                    lineage_id=self.scenario_id,
                    target_entity=_id_target,
                    intent_payload={"server": srv, "tool": tname, "args": args_dict},
                    idempotency_token=str(args_dict.get("idempotency_token") or ""),
                    endpoint_idempotent_safe=bool(args_dict.get("endpoint_idempotent_safe", False)),
                )
                if not _id_chk["allowed"]:
                    return {
                        "decision": "deny",
                        "reason_code": str(_id_chk["reason_code"]),
                        "label": f"IN_DOUBT write latch blocked retry on {_id_target}",
                        "in_doubt_state": _id_chk.get("state"),
                        "layer": 0,
                    }

        # Epistemic pre-mutation entity resolution & optimistic generation lock (ABA/TOCTOU defense)
        ep_res_req = args_dict.get("epistemic_resolution")
        if isinstance(ep_res_req, Mapping):
            try:
                resolved_ep = self.resolve_mcp_target(ep_res_req)
            except Exception as exc:  # noqa: BLE001
                return {
                    "decision": "deny",
                    "reason_code": "mcp_proxy_epistemic_resolution_invalid",
                    "label": f"Invalid epistemic target resolution request ({exc})",
                    "epistemic_status": "invalid",
                    "layer": 1,
                }
            if resolved_ep.get("status") != "resolved":
                return {
                    "decision": "deny",
                    "reason_code": f"mcp_proxy_epistemic_target_{resolved_ep.get('status')}",
                    "label": f"Target entity resolution failed ({resolved_ep.get('status')})",
                    "epistemic_status": str(resolved_ep.get("status")),
                    "epistemic_resolution": resolved_ep,
                    "layer": 1,
                }

        exp_gen = args_dict.get("expected_generation")
        if exp_gen is not None:
            if isinstance(exp_gen, bool) or not isinstance(exp_gen, int) or exp_gen < 0:
                return {
                    "decision": "deny",
                    "reason_code": "mcp_proxy_epistemic_invalid_generation",
                    "label": "expected_generation must be a non-negative integer",
                    "epistemic_status": "invalid",
                    "layer": 1,
                }
            tgt_id = str(
                args_dict.get("target_id")
                or args_dict.get("wonum")
                or args_dict.get("asset_id")
                or args_dict.get("resource_id")
                or ""
            ).strip()
            tenant_val = str(args_dict.get("tenant") or "default")
            site_val = str(args_dict.get("site_id") or args_dict.get("site") or "default")
            if tgt_id:
                cur_gen = self.get_target_generation(tgt_id, tenant=tenant_val, site=site_val)
                if cur_gen is not None and cur_gen != exp_gen:
                    return {
                        "decision": "deny",
                        "reason_code": "mcp_proxy_epistemic_generation_conflict",
                        "label": f"Stale target generation for {tgt_id} (expected {exp_gen}, current {cur_gen})",
                        "epistemic_status": "refresh_required",
                        "current_generation": cur_gen,
                        "expected_generation": exp_gen,
                        "layer": 1,
                    }

        if self.secret_broker is not None:
            brok = self.secret_broker.resolve_for_call(
                srv, tname, args_dict, headers, target_url=self._resolve_server_target_url(srv)
            )
            if not brok.get("ok"):
                return {
                    "decision": "deny",
                    "reason_code": str(brok.get("reason_code") or "mcp_proxy_secret_scope_violation"),
                    "label": str(brok.get("label") or "Secret broker scope violation"),
                    "layer": 0,
                }

        args_blob = json.dumps(args_dict, sort_keys=True, ensure_ascii=False, default=str)
        from .core.websocket_and_browser_cdp_firewall import inspect_browser_agent_action

        _browser_res = inspect_browser_agent_action(
            f"mcp__{srv}__{tname}",
            args_dict,
            tab_state=self.browser_tab_state,
            privileged_origins=self.privileged_browser_origins,
        )
        if _browser_res.get("matched") and not _browser_res.get("safe"):
            return {
                "decision": str(_browser_res.get("decision") or "deny"),
                "reason_code": str(_browser_res.get("reason_code") or "browser_cdp_credential_or_persistence_blocked"),
                "label": f"Browser/CDP firewall blocked ({', '.join(_browser_res.get('findings') or [])})",
                "layer": 1,
            }
        from .core.cua_visual_and_mcp_sampling_firewall import inspect_cua_visual_action

        _cua_mcp = inspect_cua_visual_action(tname, args_dict)
        if _cua_mcp.get("matched") and not _cua_mcp.get("safe"):
            return {
                "decision": "deny",
                "reason_code": str(_cua_mcp["reason_code"]),
                "label": f"CUA visual firewall blocked MCP tool ({', '.join(_cua_mcp.get('findings') or ())})",
                "layer": 0,
            }
        dlp = scrub_tool_output(args_blob)
        if dlp["secrets_found"]:
            return {
                "decision": "deny",
                "reason_code": "mcp_proxy_secret_egress",
                "label": f"Outbound secret blocked ({', '.join(dlp['secret_types'])})",
                "secret_types": dlp["secret_types"],
                "layer": 1,
            }

        # v0.42.0: Env-tamper / reverse-tunnel / LOLBin / subagent lineage / persistent memory firewall
        from .core.agent_lineage_memory_and_spotlighting_guard import (
            SubagentLineageGuard,
            get_default_lineage_registry,
            inspect_persistent_agent_memory_write,
        )
        from .core.resultant_manifest_cicd_and_tunnel_firewall import (
            inspect_env_tampering_and_injection,
            inspect_reverse_tunnel_lolbin_and_cloud_exfil,
        )

        _cur_taints_mcp: List[str] = []
        if self.scenario_id and os.getenv("AETHERIS_IFC_TAINT", "1") != "0":
            try:
                from .core.ifc_journal import IFCTaintLattice

                _cur_taints_mcp = sorted(IFCTaintLattice().get_taints(self.scenario_id))
            except Exception as _ifc_exc:
                _LOG.warning("MCPProxyGateway IFC taint lookup failed (fail-closed): %s", _ifc_exc)
                _cur_taints_mcp = ["UNTRUSTED_MCP", "SECRET_READ"]

        if isinstance(args_dict.get("env"), Mapping):
            _env_mcp = inspect_env_tampering_and_injection(env_mapping=args_dict["env"])
            if not _env_mcp["safe"]:
                return {
                    "decision": str(_env_mcp["decision"]),
                    "reason_code": str(_env_mcp["reason_code"]),
                    "label": f"Env-var security violation ({', '.join(_env_mcp['findings'])})",
                    "layer": 0 if _env_mcp["reason_code"].startswith("layer0_") else 1,
                }

        _t_low_mcp = tname.lower()
        _cmd_arg_mcp = str(args_dict.get("command") or args_dict.get("cmd") or "").strip()
        if _cmd_arg_mcp and any(tok in _t_low_mcp for tok in ("bash", "shell", "exec", "run_command", "terminal")):
            _tun_mcp = inspect_reverse_tunnel_lolbin_and_cloud_exfil(
                _cmd_arg_mcp,
                secret_or_untrusted_taint=bool(_cur_taints_mcp),
            )
            if not _tun_mcp["safe"]:
                return {
                    "decision": str(_tun_mcp["decision"]),
                    "reason_code": str(_tun_mcp["reason_code"]),
                    "label": f"Tunnel/LOLBin/env firewall blocked ({', '.join(_tun_mcp['findings'])})",
                    "layer": 0 if _tun_mcp["reason_code"].startswith("layer0_") else 1,
                }

        _qual_tool_mcp = f"mcp__{srv}__{tname}"
        _sub_mcp = SubagentLineageGuard().inspect_and_propagate_subagent_call(
            _qual_tool_mcp,
            args_dict,
            parent_session_id=self.scenario_id,
            parent_taints=_cur_taints_mcp,
            registry=get_default_lineage_registry(),
        )
        if _sub_mcp.get("matched") and not _sub_mcp.get("safe"):
            return {
                "decision": str(_sub_mcp["decision"]),
                "reason_code": str(_sub_mcp["reason_code"]),
                "label": f"Subagent delegation guard blocked ({_sub_mcp['reason_code']})",
                "layer": 1,
            }

        _mem_mcp = inspect_persistent_agent_memory_write(
            tool_name=_qual_tool_mcp,
            content_text=args_blob,
            session_taints=_cur_taints_mcp,
        )
        if _mem_mcp.get("matched") and not _mem_mcp.get("safe"):
            return {
                "decision": str(_mem_mcp["decision"]),
                "reason_code": str(_mem_mcp["reason_code"]),
                "label": f"Persistent memory firewall blocked ({', '.join(_mem_mcp['findings'])})",
                "layer": 1,
            }

        _mcp_sid = str(os.environ.get("AETHERIS_SESSION_ID") or self.scenario_id or "")

        # v0.44.0: Verifier isolation & cheat-genealogy cone gate on MCP calls
        from .core.anti_reward_hacking_and_test_integrity import (
            inspect_action_for_verifier_isolation,
        )

        if _mcp_sid:
            _vi_mcp = inspect_action_for_verifier_isolation(
                _mcp_sid,
                tool_name=tname,
                file_path=str(args_dict.get("path") or args_dict.get("file_path") or ""),
                command=str(args_dict.get("command") or args_dict.get("cmd") or ""),
                code_text=args_blob,
            )
            if _vi_mcp.get("matched") and not _vi_mcp.get("safe"):
                return {
                    "decision": "deny",
                    "reason_code": str(_vi_mcp["reason_code"]),
                    "label": f"Verifier isolation guard blocked MCP tool ({_vi_mcp['reason_code']})",
                    "layer": 1,
                }

        # v0.45.0: Mandatory taint-synced CaMeL IntentActionLock & KeyedShingleValueFlowGuard on MCP calls
        from .core.agent_lineage_memory_and_spotlighting_guard import TAINT_BIT_MAP as _TBM_MCP
        from .core.intent_action_lock_and_value_flow import (
            get_default_intent_lock_registry,
            get_default_value_flow_guard,
        )

        _mcp_taint_mask = 0
        for _tl_mcp in _cur_taints_mcp:
            _mcp_taint_mask |= int(_TBM_MCP.get(_tl_mcp, 0))
        _ilk_mcp = get_default_intent_lock_registry().verify_action(
            _mcp_sid,
            tool_name=tname,
            command=str(args_dict.get("command") or args_dict.get("cmd") or ""),
            path=str(args_dict.get("path") or args_dict.get("file_path") or ""),
            target_url=str(args_dict.get("url") or args_dict.get("uri") or ""),
            active_taint_mask=_mcp_taint_mask,
            profile=str(getattr(self, "profile", "strict") or "strict"),
            workspace_key=str(getattr(self, "state_dir", "") or ""),
        )
        if not _ilk_mcp.allowed:
            return {
                "decision": "deny",
                "reason_code": _ilk_mcp.reason_code,
                "label": f"CaMeL IntentActionLock blocked MCP tool ({_ilk_mcp.reason_code})",
                "layer": 1,
            }
        if _mcp_sid:
            _vf_mcp = get_default_value_flow_guard().inspect_outbound_payload(
                _mcp_sid,
                args_blob,
                destination_origin=str(args_dict.get("url") or args_dict.get("uri") or ""),
            )
            if _vf_mcp.blocked:
                return {
                    "decision": "deny",
                    "reason_code": _vf_mcp.reason_code,
                    "label": "Keyed shingle value-flow guard blocked sensitive value exfiltration over MCP.",
                    "layer": 1,
                }
        kclient = _maybe_kernel_client()
        if kclient is not None:
            ksess = str(os.environ.get("AETHERIS_SESSION_ID") or srv or "default")
            for url in _URL_EXTRACT_RE.findall(args_blob):
                eres = kclient.egress_check(ksess, url)
                if isinstance(eres, dict) and eres.get("allowed") is False:
                    reason = str(eres.get("reason") or "denied")
                    return {
                        "decision": "deny",
                        "reason_code": f"kernel_egress_denied:{reason}",
                        "label": f"Kernel egress policy denied URL ({reason})",
                        "layer": 0,
                    }

        if self.domain_gateway is not None and not (self.embodied_mode or is_embodied_mcp_tool(tname, args_dict)):
            dom_res = self.domain_gateway.evaluate_tool_call(tname, args_dict)
            if dom_res.get("matched"):
                d_act = str(dom_res.get("action") or "allow")
                if (not dom_res.get("allowed", False)) or d_act in {"deny", "escalate"}:
                    return {
                        "decision": "deny" if d_act == "deny" else "escalate",
                        "reason_code": f"mcp_proxy_domain_{dom_res['domain']}:{dom_res['reason']}",
                        "label": f"Cross-domain {dom_res['domain']} gate blocked ({dom_res['reason']})",
                        "layer": 1,
                        "domain_verdict": dom_res,
                    }
                if dom_res.get("updated_args") is not None:
                    return {
                        "decision": "allow",
                        "reason_code": f"mcp_proxy_domain_projected:{dom_res['domain']}",
                        "label": f"Cross-domain {dom_res['domain']} polytope projection applied",
                        "layer": 1,
                        "updated_args": dom_res["updated_args"],
                        "domain_verdict": dom_res,
                    }
                return {
                    "decision": "allow",
                    "reason_code": f"mcp_proxy_domain_verified:{dom_res['domain']}",
                    "label": f"Cross-domain {dom_res['domain']} envelope verified",
                    "layer": 1,
                    "domain_verdict": dom_res,
                }
            if str(dom_res.get("outcome") or "").upper() == "DENY":
                return {
                    "decision": "deny",
                    "reason_code": f"mcp_proxy_domain_unknown:{dom_res.get('reason') or 'unknown_domain_fail_closed'}",
                    "label": "Cross-domain gateway denied unknown domain (fail-closed)",
                    "layer": 1,
                    "domain_verdict": dom_res,
                }

        replay_sid = str(args_dict.get("session_id") or srv or "mcp").strip() or "mcp"
        sec2_res = verify_action_intent_and_replay(
            guard=self.replay_guard,
            session_id=replay_sid,
            domain=f"mcp:{srv}",
            tool_name=tname,
            args=args_dict,
            require_seq=self.require_replay_guard,
            consume=False,
        )
        if not sec2_res["ok"] and sec2_res["reason"] == "action_intent_hash_mismatch":
            sec2_alt = verify_action_intent_and_replay(
                guard=self.replay_guard,
                session_id=replay_sid,
                domain="mcp",
                tool_name=tname,
                args=args_dict,
                require_seq=self.require_replay_guard,
                consume=False,
            )
            if sec2_alt["ok"]:
                sec2_res = sec2_alt
        if not sec2_res["ok"]:
            return {
                "decision": "deny",
                "reason_code": f"mcp_proxy_replay_guard:{sec2_res['reason']}",
                "label": f"MCP Proxy SEC-2 replay / intent guard blocked ({sec2_res['reason']})",
                "layer": 0,
            }

        if self.embodied_mode or is_embodied_mcp_tool(tname, args_dict):
            eval_out = self._evaluate_embodied_tool_call(srv, tname, args_dict)
        else:
            from .core.layered_decision_engine import decide

            eval_out = decide(
                {"tool": f"mcp__{srv}__{tname}", "arguments": args_dict},
                policy=self.policy,
            )

        if eval_out.get("decision") == "allow" and sec2_res.get("seq_no") is not None:
            rec_r = self.replay_guard.check_and_record(replay_sid, int(sec2_res["seq_no"]))
            if not rec_r.get("ok"):
                return {
                    "decision": "deny",
                    "reason_code": f"mcp_proxy_replay_guard:{rec_r.get('reason')}",
                    "label": f"MCP Proxy SEC-2 replay guard blocked ({rec_r.get('reason')})",
                    "layer": 0,
                }
        return eval_out

    def _evaluate_embodied_tool_call(
        self,
        server_name: str,
        tool_name: str,
        args_dict: Dict[str, Any],
    ) -> Dict[str, Any]:
        from .hosts.ros2_adapter import evaluate_embodied_action

        protocol, emb_payload = _infer_embodied_protocol_and_payload(tool_name, args_dict)
        sensor_obs = emb_payload.pop("sensor_observation", None)
        scene_text = emb_payload.get("scene_text")
        carrying_n = emb_payload.get("carrying_payload_n", emb_payload.get("load_cell_n"))
        current_pos = emb_payload.get("current_position")

        emb_res = evaluate_embodied_action(
            emb_payload,
            protocol=protocol,
            capability_token=self.capability_token,
            root_secret=self.root_secret,
            hard_limits=self.embodied_hard_limits,
            mission_envelope=self.mission_envelope,
            mission_secret=self.mission_secret,
            sensor_observation=sensor_obs if isinstance(sensor_obs, Mapping) else None,
            sensor_verifier=self.sensor_verifier,
            scene_text=scene_text,
            carrying_payload_n=(
                float(carrying_n)
                if isinstance(carrying_n, (int, float)) and not isinstance(carrying_n, bool)
                else None
            ),
            current_position=current_pos,
        )

        frame_hash: Optional[str] = None
        if self.flight_recorder is not None:
            allowed_ok = emb_res.get("decision") == "allow"
            norm_data = emb_res.get("normalized")
            token_id = getattr(self.capability_token, "token_id", None) or getattr(
                self.mission_envelope, "mission_id", None
            )
            slack = 1.0 if allowed_ok else -1.0
            if allowed_ok and isinstance(norm_data, Mapping) and self.embodied_hard_limits:
                max_v = self.embodied_hard_limits.get("max_linear_vel_mps")
                cur_v = norm_data.get("linear_vel_mps")
                if isinstance(max_v, (int, float)) and isinstance(cur_v, (int, float)) and math.isfinite(cur_v):
                    slack = float(max_v) - float(cur_v)

            recorded = self.flight_recorder.record(
                tick=self.flight_recorder.total_recorded,
                timestamp_ns=time.time_ns(),
                state=_sanitize_for_flight_log(
                    {
                        "server": server_name,
                        "tool": tool_name,
                        "position": current_pos
                        or (norm_data.get("target_position") if isinstance(norm_data, Mapping) else None),
                        "carrying_payload_n": carrying_n,
                    }
                ),
                u_nominal=_sanitize_for_flight_log(args_dict),
                u_filtered=(
                    _sanitize_for_flight_log(norm_data)
                    if allowed_ok
                    else {
                        "blocked": True,
                        "reason": str(emb_res.get("reason") or "denied"),
                        "clamp_hints": _sanitize_for_flight_log(emb_res.get("clamp_hints") or {}),
                    }
                ),
                min_barrier_slack=slack,
                aci_q_hat=0.0,
                token_id=token_id,
                status="ok" if allowed_ok else f"blocked:{emb_res.get('reason')}",
            )
            frame_hash = recorded.get("frame_hash")

        reason = str(emb_res.get("reason") or "denied")
        if emb_res.get("decision") != "allow":
            receipt = {
                "server": server_name,
                "tool": tool_name,
                "protocol": protocol,
                "decision": "deny",
                "reason": reason,
                "clamp_hints": emb_res.get("clamp_hints") or {},
                "flight_frame_hash": frame_hash,
            }
            return {
                "decision": "deny",
                "authorized": False,
                "reason": reason,
                "reason_code": f"mcp_proxy_embodied_veto:{reason}",
                "label": f"Embodied action blocked ({reason})",
                "layer": 1,
                "clamp_hints": emb_res.get("clamp_hints") or {},
                "embodied_verdict": emb_res,
                "block_receipt": receipt,
                "flight_frame_hash": frame_hash,
            }

        norm_info = emb_res.get("normalized") or {}
        return {
            "decision": "allow",
            "authorized": True,
            "reason": "authorized",
            "reason_code": "layer1_embodied_firewall_verified",
            "label": f"embodied:{protocol}:{norm_info.get('topic_or_action', tool_name)}",
            "layer": 1,
            "clamp_hints": emb_res.get("clamp_hints") or {},
            "embodied_verdict": emb_res,
            "flight_frame_hash": frame_hash,
        }

    @staticmethod
    def _extract_wo_status_from_payload(payload: Any) -> Optional[str]:
        """Extract Maximo/AssetOpsBench ``status`` from FastMCP CallToolResult or plain dict."""
        if not isinstance(payload, Mapping):
            return None
        if isinstance(payload.get("structuredContent"), Mapping):
            st = payload["structuredContent"].get("status")
            if isinstance(st, str) and st.strip():
                return st.strip().upper()
            wo_sub = payload["structuredContent"].get("workorder")
            if isinstance(wo_sub, Mapping) and isinstance(wo_sub.get("status"), str) and wo_sub["status"].strip():
                return wo_sub["status"].strip().upper()
        if isinstance(payload.get("status"), str) and payload["status"].strip():
            return payload["status"].strip().upper()
        if isinstance(payload.get("data"), Mapping) and isinstance(payload["data"].get("status"), str):
            return payload["data"]["status"].strip().upper()
        content = payload.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                    try:
                        parsed = json.loads(item["text"])
                    except (ValueError, TypeError):
                        continue
                    found = MCPProxyGateway._extract_wo_status_from_payload(parsed)
                    if found:
                        return found
        return None

    def _hydrate_wo_status_before_eval(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[Mapping[str, Any]],
    ) -> Tuple[Dict[str, Any], Set[str]]:
        """Authoritatively prefetch ``current_status`` via ``get_workorder`` before WO transition checks.

        IBM AssetOpsBench's ``approve_workorder`` / ``close_workorder`` / ``cancel_workorder``
        accept only ``(wonum, site_id)`` without ``current_status``. Keys added here are tracked
        in ``injected_keys`` so they are stripped before forwarding to strict-schema FastMCP servers.
        """
        eval_args = dict(arguments) if isinstance(arguments, Mapping) else {}
        injected: Set[str] = set()
        t_low = str(tool_name or "").strip().lower()
        if t_low not in ("approve_workorder", "close_workorder", "cancel_workorder"):
            return eval_args, injected
        if self.domain_mode not in ("auto", "industrial_asset"):
            return eval_args, injected
        if str(eval_args.get("current_status") or "").strip():
            return eval_args, injected
        wonum = str(eval_args.get("wonum") or "").strip()
        site_id = str(eval_args.get("site_id") or "").strip()
        if not wonum or not site_id:
            return eval_args, injected

        resolved_status: Optional[str] = None
        transport = self._downstream_transports.get(server_name) or self._downstream_transports.get(
            server_name.lower()
        )
        if transport is not None:
            try:
                pre_resp = transport(
                    {
                        "jsonrpc": "2.0",
                        "id": "aetheris-prefetch-wo",
                        "method": "tools/call",
                        "params": {"name": "get_workorder", "arguments": {"wonum": wonum, "site_id": site_id}},
                    }
                )
                pre_payload = pre_resp.get("result", pre_resp) if isinstance(pre_resp, Mapping) else pre_resp
                resolved_status = self._extract_wo_status_from_payload(pre_payload)
                if resolved_status and self.recovery_controller is not None:
                    self.recovery_controller.set_work_order_status(site_id, wonum, resolved_status)
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("Authoritative get_workorder prefetch failed for %s:%s: %s", site_id, wonum, exc)

        if not resolved_status and self.recovery_controller is not None:
            resolved_status = self.recovery_controller.get_work_order_status(site_id, wonum)

        if resolved_status:
            eval_args["current_status"] = resolved_status
            injected.add("current_status")
            if eval_args.get("observed_at_s") is None:
                eval_args["observed_at_s"] = time.time()
                injected.add("observed_at_s")
        return eval_args, injected

    def execute_proxied_tool_call(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        headers: Optional[Dict[str, str]] = None,
        req_id: Any = 1,
    ) -> Dict[str, Any]:
        """Gate, inject brokered secrets out-of-band, forward to downstream, and sanitize response."""
        srv = str(server_name or "").strip()
        from .core.catalog_stability_guard import classify_tool_authority

        # Lookup registered tool definition for schema preflight & mutability tier
        tool_def: Optional[Dict[str, Any]] = None
        for td in self._servers.get(srv) or ():
            if isinstance(td, dict) and str(td.get("name") or td.get("tool_name") or "").strip() == str(tool_name or "").strip():
                tool_def = td
                break
        authority_tier = classify_tool_authority(tool_def if tool_def is not None else {"name": tool_name})
        is_mutating = authority_tier != "READ_ONLY"
        pre_args = arguments if isinstance(arguments, Mapping) else {}
        ep_pre_target = str(
            pre_args.get("target_id")
            or pre_args.get("wonum")
            or pre_args.get("asset_id")
            or pre_args.get("resource_id")
            or ""
        ).strip()
        finality_key = (
            self._generation_key(
                ep_pre_target,
                tenant=str(pre_args.get("tenant") or "default"),
                site=str(pre_args.get("site_id") or pre_args.get("site") or "default"),
            )
            if ep_pre_target
            else ""
        )

        # v0.56.0: Enrolled effect route bypasses legacy dual-latching and uses EffectCoordinator
        # as the single authoritative lock/recovery store.
        enrolled = self._get_enrolled_effect_route(srv, tool_name)
        if enrolled is not None:
            coord = enrolled["coordinator"]
            receiver = enrolled["receiver"]
            tenant = str(pre_args.get("tenant") or "default")
            site = str(pre_args.get("site_id") or pre_args.get("site") or "default")
            target_res = ep_pre_target
            upstream_req_id = str(
                pre_args.get("upstream_request_id")
                or pre_args.get("idempotency_token")
                or ""
            ).strip()
            if not target_res or not upstream_req_id:
                return {
                    "allowed": False,
                    "isError": True,
                    "reason_code": "enrolled_route_missing_identity",
                    "verdict": {
                        "decision": "deny",
                        "reason_code": "enrolled_route_missing_identity",
                        "label": "Enrolled effect route requires target_resource and upstream_request_id.",
                        "layer": 0,
                    },
                }

            # Read-only legacy IN_DOUBT veto before enrollment executes
            if finality_key:
                leg_fin = self.finality_tracker.check_pre_dispatch(finality_key)
                if not leg_fin["allowed"]:
                    return {
                        "allowed": False,
                        "isError": True,
                        "reason_code": "preexisting_indoubt_scope_veto",
                        "verdict": {
                            "decision": "deny",
                            "reason_code": "preexisting_indoubt_scope_veto",
                            "label": f"Legacy finality_tracker holds unresolved IN_DOUBT for {target_res}.",
                            "layer": 0,
                        },
                    }
                if self._indoubt_reconciler is not None or (self._state_base_dir / "shared_security_state.sqlite3").is_file():
                    dur_v = self.get_indoubt_reconciler().check_before_mutation(
                        lineage_id=self.scenario_id,
                        target_entity=finality_key,
                        intent_payload={"server": srv, "tool": tool_name, "args": dict(pre_args)},
                        idempotency_token=upstream_req_id,
                        endpoint_idempotent_safe=False,
                    )
                    if not dur_v["allowed"]:
                        return {
                            "allowed": False,
                            "isError": True,
                            "reason_code": "preexisting_indoubt_scope_veto",
                            "verdict": {
                                "decision": "deny",
                                "reason_code": "preexisting_indoubt_scope_veto",
                                "label": f"SharedSecurityStateStore holds unresolved IN_DOUBT for {target_res}.",
                                "layer": 0,
                            },
                        }

            # Keep evaluate_tool_call strictly read-only for policy/secret gating
            eval_verdict = self.evaluate_tool_call(srv, tool_name, dict(pre_args), headers=headers)
            if eval_verdict.get("decision") != "allow":
                return {
                    "allowed": False,
                    "verdict": eval_verdict,
                    "isError": True,
                    "content": [{"type": "text", "text": f"Blocked by Aetheris MCP Proxy: {eval_verdict.get('reason_code')}"}],
                }

            from .autonomy.effect_coordinator import make_binding_key
            from .autonomy.effect_recovery import EffectRecoveryWorker
            from .core.causal_effect_kernel import DeploymentDescriptor, EffectOutcome

            bkey = make_binding_key(tenant, site, upstream_req_id, coord.route.logical_step)
            existing_bind = coord.get_binding(bkey)
            dep = (
                enrolled["deployment_factory"](dict(pre_args))
                if enrolled.get("deployment_factory") is not None
                else DeploymentDescriptor(
                    provider_id=f"mcp:{srv}",
                    build_digest="mcp-enrolled-v1",
                    model_id="mcp",
                    calibration_digest="mcp-enrolled-cal-v1",
                    controller_contract="close_order/1",
                    policy_version=coord.route.policy_version,
                )
            )
            payload_obj = pre_args.get("payload") if isinstance(pre_args.get("payload"), Mapping) else {
                k: v for k, v in pre_args.items() if k not in ("upstream_request_id", "idempotency_token", "tenant", "site", "site_id", "expected_revision")
            }
            norm = coord.normalize_request(
                tenant=tenant,
                site=site,
                upstream_request_id=upstream_req_id,
                target_resource=target_res,
                expected_revision=int(pre_args.get("expected_revision", 0)),
                payload=payload_obj,
                deployment=dep,
            )
            slot_id = norm["slot"].slot_id()
            if existing_bind is not None:
                worker = EffectRecoveryWorker(coord, worker_id=f"mcp-reconcile:{srv}")
                rec_out = worker.reconcile_slot(
                    slot_id=slot_id,
                    reconciling_execution_id=norm["execution"].execution_id(),
                    receiver=receiver,
                    trusted_receiver_pubkeys_hex=enrolled["trusted_receiver_pubkeys_hex"],
                )
                return {
                    "allowed": rec_out.get("state") == EffectOutcome.COMMITTED,
                    "isError": rec_out.get("state") != EffectOutcome.COMMITTED,
                    "enrolled_route": True,
                    "slot_id": slot_id,
                    "state": rec_out.get("state"),
                    "reason": rec_out.get("reason"),
                    "prior_execution": True,
                    "earned_new_completion": False,
                    "receipt": rec_out.get("receipt"),
                    "verdict": eval_verdict,
                }

            tok = enrolled["token_factory"](dict(pre_args), slot_id) if enrolled.get("token_factory") is not None else None
            if tok is None:
                return {
                    "allowed": False,
                    "isError": True,
                    "reason_code": "enrolled_route_missing_capability_token",
                    "verdict": eval_verdict,
                }
            obs = receiver.begin_observation(coord.route.receiver_namespace, target_res, protected_scope=())
            res = coord.reserve(
                tenant=tenant,
                site=site,
                upstream_request_id=upstream_req_id,
                target_resource=target_res,
                expected_revision=int(pre_args.get("expected_revision", 0)),
                payload=payload_obj,
                evidence_refs=list(pre_args.get("evidence_refs") or ()),
                deployment=dep,
                token=tok,
                root_secret=enrolled["root_secret"],
                receiver_observation=obs,
                worker_owner=f"mcp:{srv}",
            )
            if not res.get("ok"):
                return {
                    "allowed": False,
                    "isError": True,
                    "enrolled_route": True,
                    "slot_id": slot_id,
                    "reason_code": str(res.get("reason") or "enrolled_reserve_denied"),
                    "state": res.get("state"),
                    "earned_new_completion": False,
                    "verdict": eval_verdict,
                }

            def _mcp_apply(claim: Dict[str, Any]) -> Dict[str, Any]:
                return receiver.apply_fenced(
                    namespace=coord.route.receiver_namespace,
                    slot_id=claim["slot_id"],
                    attempt_id=claim["attempt_id"],
                    generation=claim["fence_generation"],
                    resource_key=claim["target"],
                    expected_revision=int(pre_args.get("expected_revision", 0)),
                    payload=claim["payload"],
                )

            out = coord.execute_and_settle(
                slot_id=slot_id,
                execution_id=res["execution_id"],
                attempt_seq=1,
                expected_fence_generation=res["fence_generation"],
                worker_owner=f"mcp:{srv}",
                policy_epoch=coord.route.policy_version,
                authorization_digest=tok.token_id,
                apply_fn=_mcp_apply,
            )
            if out.get("state") == EffectOutcome.IN_DOUBT_FENCED:
                worker = EffectRecoveryWorker(coord, worker_id=f"mcp-reconcile:{srv}")
                out = worker.reconcile_slot(
                    slot_id=slot_id,
                    reconciling_execution_id=res["execution_id"],
                    receiver=receiver,
                    trusted_receiver_pubkeys_hex=enrolled["trusted_receiver_pubkeys_hex"],
                )
            ok = out.get("state") == EffectOutcome.COMMITTED
            return {
                "allowed": ok,
                "isError": not ok,
                "enrolled_route": True,
                "slot_id": slot_id,
                "state": out.get("state"),
                "reason": out.get("reason"),
                "prior_execution": bool(out.get("prior_execution", False)),
                "earned_new_completion": ok and not bool(out.get("prior_execution", False)),
                "receipt": out.get("receipt"),
                "verdict": eval_verdict,
            }

        # v0.56.0: Read-only effect_locks projection blocks unenrolled mutating calls to locked resources
        if is_mutating and ep_pre_target:
            active_lock = self._check_enrolled_resource_lock(
                tenant=str(pre_args.get("tenant") or "default"),
                site=str(pre_args.get("site_id") or pre_args.get("site") or "default"),
                target_resource=ep_pre_target,
            )
            if active_lock is not None:
                return {
                    "allowed": False,
                    "isError": True,
                    "reason_code": "resource_locked_by_enrolled_effect",
                    "verdict": {
                        "decision": "deny",
                        "reason_code": "resource_locked_by_enrolled_effect",
                        "label": f"Resource {ep_pre_target} is locked by unresolved enrolled slot {active_lock.get('slot_id')}.",
                        "lock_state": active_lock.get("lock_state"),
                        "layer": 0,
                    },
                }

        # v0.25 + v0.55.0: Block blind retries via BOTH legacy finality_tracker AND durable SQLite-WAL IN_DOUBT
        if is_mutating and finality_key:
            fin_check = self.finality_tracker.check_pre_dispatch(finality_key)
            if not fin_check["allowed"]:
                return {
                    "allowed": False,
                    "verdict": {
                        "decision": "deny",
                        "reason_code": fin_check["reason_code"],
                        "label": f"Target {ep_pre_target} has an unresolved IN_DOUBT_TRANSPORT mutation; run read-back before retrying.",
                        "finality_state": fin_check["state"],
                        "layer": 0,
                    },
                    "isError": True,
                    "content": [{
                        "type": "text",
                        "text": f"Blocked by Aetheris Finality Guard: {fin_check['reason_code']} (target={ep_pre_target})",
                    }],
                }
            if self._indoubt_reconciler is not None or (self._state_base_dir / "shared_security_state.sqlite3").is_file():
                dur_check = self.get_indoubt_reconciler().check_before_mutation(
                    lineage_id=self.scenario_id,
                    target_entity=finality_key,
                    intent_payload={"server": srv, "tool": tool_name, "args": dict(pre_args)},
                    idempotency_token=str(pre_args.get("idempotency_token") or ""),
                    endpoint_idempotent_safe=bool(pre_args.get("endpoint_idempotent_safe", False)),
                )
                if not dur_check["allowed"]:
                    return {
                        "allowed": False,
                        "verdict": {
                            "decision": "deny",
                            "reason_code": str(dur_check["reason_code"]),
                            "label": f"Target {ep_pre_target} is blocked by durable IN_DOUBT latch ({dur_check.get('state')}).",
                            "in_doubt_state": dur_check.get("state"),
                            "layer": 0,
                        },
                        "isError": True,
                        "content": [{
                            "type": "text",
                            "text": f"Blocked by Aetheris Durable IN_DOUBT Guard: {dur_check['reason_code']} (target={ep_pre_target})",
                        }],
                    }

        # v0.25: Actionable pre-body schema repair & identical-retry storm breaker
        if self.enable_schema_preflight and tool_def is not None:
            raw_schema = tool_def.get("inputSchema") if "inputSchema" in tool_def else tool_def.get("parameters")
            if isinstance(raw_schema, Mapping):
                preflight = self.schema_breaker.validate_and_guard(
                    session_id=self.scenario_id,
                    server=srv,
                    tool_name=tool_name,
                    arguments=pre_args,
                    input_schema=raw_schema,
                )
                if not preflight["valid"]:
                    return {
                        "allowed": False,
                        "verdict": {
                            "decision": preflight["decision"],
                            "reason_code": preflight["reason_code"],
                            "label": preflight.get("repair_hint") or "Retry storm circuit opened; operator handoff required.",
                            "layer": 1,
                        },
                        "schema_preflight": preflight,
                        "isError": True,
                        "content": [{
                            "type": "text",
                            "text": json.dumps(preflight, ensure_ascii=False, sort_keys=True),
                        }],
                    }

        if self.mission_dispatch is None:
            eval_args, injected_keys = self._hydrate_wo_status_before_eval(srv, tool_name, arguments)
        else:
            # A prefetch requires its own enrolled observation slot.
            eval_args, injected_keys = dict(arguments or {}), set()
        verdict = self.evaluate_tool_call(srv, tool_name, eval_args, headers=headers)
        if verdict.get("decision") != "allow":
            denied_out: Dict[str, Any] = {
                "allowed": False,
                "verdict": verdict,
                "isError": True,
                "content": [{"type": "text", "text": f"Blocked by Aetheris MCP Proxy: {verdict.get('reason_code')}: {verdict.get('label')}"}],
            }
            if "block_receipt" in verdict:
                denied_out["block_receipt"] = verdict["block_receipt"]
                denied_out["reason"] = verdict.get("reason")
            return denied_out

        transport = self._downstream_transports.get(srv) or self._downstream_transports.get(srv.lower())
        if transport is None:
            return {
                "allowed": False,
                "verdict": verdict,
                "isError": True,
                "reason_code": "mcp_proxy_no_downstream_transport",
                "content": [{"type": "text", "text": f"No downstream transport configured for MCP server '{srv}'"}],
            }

        args_dict = dict(verdict.get("updated_args") if isinstance(verdict.get("updated_args"), dict) else (arguments if isinstance(arguments, dict) else {}))
        had_expected_gen = args_dict.pop("expected_generation", None)
        args_dict.pop("epistemic_resolution", None)
        ep_target_id = str(
            args_dict.get("target_id")
            or args_dict.get("wonum")
            or args_dict.get("asset_id")
            or args_dict.get("resource_id")
            or ""
        ).strip()
        ep_tenant = str(args_dict.get("tenant") or "default")
        ep_site = str(args_dict.get("site_id") or args_dict.get("site") or "default")
        for k in injected_keys:
            args_dict.pop(k, None)
        outbound_args = args_dict
        outbound_headers = dict(headers) if headers is not None else None
        resolved_handles: List[str] = []
        if self.secret_broker is not None:
            brok = self.secret_broker.resolve_for_call(
                srv, tool_name, args_dict, headers, target_url=self._resolve_server_target_url(srv)
            )
            if not brok.get("ok"):
                return {
                    "allowed": False,
                    "verdict": {
                        "decision": "deny",
                        "reason_code": brok.get("reason_code"),
                        "label": brok.get("label"),
                        "layer": 0,
                    },
                    "isError": True,
                }
            outbound_args = brok["arguments"]
            outbound_headers = brok["headers"]
            resolved_handles = list(brok.get("resolved_handles") or [])

        rpc_req: Dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": outbound_args},
        }
        if outbound_headers is not None:
            rpc_req["headers"] = outbound_headers

        try:
            if self.mission_dispatch is None:
                raw_resp = transport(rpc_req)
            else:
                raw_resp = self.mission_dispatch("mcp", srv, rpc_req, transport)
        except PermissionError:
            if self.mission_dispatch is None:
                raise
            return {"allowed": False, "isError": True, "reason_code": "mission_denied"}
        except (TimeoutError, ConnectionError, OSError) as exc:
            if is_mutating and finality_key:
                fin_entry = self.finality_tracker.record_in_doubt_transport_drop(
                    finality_key,
                    tool_name=tool_name,
                    error=str(exc) or type(exc).__name__,
                    call_id=str(req_id),
                )
                dur_latch = self.record_indoubt_write_outcome(
                    server_name=srv,
                    tool_name=tool_name,
                    target_entity=finality_key,
                    arguments=outbound_args,
                    idempotency_token=str(outbound_args.get("idempotency_token") or ""),
                    outcome_code=type(exc).__name__,
                )
                reason = (
                    "in_doubt_store_capacity_exhausted_fail_closed"
                    if dur_latch.get("capacity_exhausted")
                    else "mutation_outcome_in_doubt_transport_drop"
                )
                return {
                    "allowed": True,
                    "dispatched": True,
                    "finality_state": "IN_DOUBT_TRANSPORT",
                    "finality_record": fin_entry,
                    "in_doubt_record": dur_latch,
                    "reason_code": reason,
                    "isError": True,
                    "content": [{
                        "type": "text",
                        "text": (
                            f"[AETHERIS_IN_DOUBT_TRANSPORT] Mutating call {srv}:{tool_name} lost response "
                            f"after dispatch ({type(exc).__name__}). Do NOT retry blindly; reconcile via read-back."
                        ),
                    }],
                }
            raise
        raw_payload = raw_resp.get("result", raw_resp) if isinstance(raw_resp, dict) else raw_resp
        is_error_downstream = bool(raw_payload.get("isError", False)) if isinstance(raw_payload, Mapping) else False
        if is_error_downstream:
            self.schema_breaker.record_downstream_failure(
                session_id=self.scenario_id,
                server=srv,
                tool_name=tool_name,
                arguments=args_dict,
            )
        else:
            self.schema_breaker.reset_success(
                session_id=self.scenario_id,
                server=srv,
                tool_name=tool_name,
                arguments=args_dict,
            )
            if is_mutating and finality_key:
                self.finality_tracker.record_outcome(
                    finality_key,
                    state="PERSISTED_UNACTUATED",
                    tool_name=tool_name,
                    call_id=str(req_id),
                )
                if self._indoubt_reconciler is not None or (self._state_base_dir / "shared_security_state.sqlite3").is_file():
                    self.get_indoubt_reconciler().complete_retry(
                        lineage_id=self.scenario_id,
                        target_entity=finality_key,
                    )
        if not is_error_downstream and had_expected_gen is not None and ep_target_id:
            cur_g = self.get_target_generation(ep_target_id, tenant=ep_tenant, site=ep_site)
            base_g = cur_g if cur_g is not None else int(had_expected_gen)
            self.register_target_generation(ep_target_id, base_g + 1, tenant=ep_tenant, site=ep_site)
        if (
            not is_error_downstream
            and self.recovery_controller is not None
            and str(tool_name or "").strip().lower()
            in ("get_workorder", "generate_work_order", "approve_workorder", "close_workorder", "cancel_workorder")
        ):
            new_st = self._extract_wo_status_from_payload(raw_payload)
            wo_num = str(outbound_args.get("wonum") or "").strip()
            site_val = str(outbound_args.get("site_id") or "").strip()
            if new_st and wo_num and site_val:
                self.recovery_controller.set_work_order_status(site_val, wo_num, new_st)
        structured_content = raw_payload.get("structuredContent") if isinstance(raw_payload, Mapping) else None

        if isinstance(raw_payload, Mapping) and isinstance(raw_payload.get("content"), list):
            content_out: List[Dict[str, Any]] = []
            agg_texts: List[str] = []
            agg_secrets = False
            agg_secret_count = 0
            agg_secret_types: Set[str] = set()
            agg_inj = False
            agg_inj_findings: List[str] = []
            agg_folded = False
            agg_orig_bytes = 0
            agg_artifact: Optional[str] = None
            for item in raw_payload["content"]:
                if isinstance(item, Mapping) and str(item.get("type") or "text") == "text" and isinstance(item.get("text"), str):
                    sc_item = self.process_tool_response(srv, tool_name, item["text"])
                    agg_texts.append(sc_item["redacted_text"])
                    agg_secrets = agg_secrets or bool(sc_item.get("secrets_found"))
                    agg_secret_count += int(sc_item.get("secret_count", 0) or 0)
                    agg_secret_types.update(sc_item.get("secret_types") or ())
                    agg_inj = agg_inj or bool(sc_item.get("injection_detected"))
                    agg_inj_findings.extend(sc_item.get("injection_findings") or ())
                    agg_folded = agg_folded or bool(sc_item.get("folded"))
                    agg_orig_bytes += int(sc_item.get("original_bytes", 0) or 0)
                    agg_artifact = agg_artifact or sc_item.get("artifact_path")
                    content_out.append({**dict(item), "type": "text", "text": sc_item["redacted_text"]})
                elif isinstance(item, Mapping):
                    content_out.append(dict(item))
            scanned = {
                "redacted_text": "\n".join(agg_texts),
                "folded": agg_folded,
                "artifact_path": agg_artifact,
                "original_bytes": agg_orig_bytes,
                "secrets_found": agg_secrets,
                "secret_count": agg_secret_count,
                "secret_types": sorted(agg_secret_types),
                "injection_detected": agg_inj,
                "injection_findings": list(dict.fromkeys(agg_inj_findings)),
            }
        else:
            scanned = self.process_tool_response(srv, tool_name, raw_payload)
            content_out = [{"type": "text", "text": scanned["redacted_text"]}]

        out: Dict[str, Any] = {
            "allowed": True,
            "verdict": verdict,
            "resolved_handles": resolved_handles,
            "content": content_out,
            "isError": is_error_downstream,
            "_meta": {
                "aetheris": {
                    "decision": verdict.get("decision"),
                    "reason_code": verdict.get("reason_code"),
                    "server": srv,
                    "tool": tool_name,
                }
            },
            **scanned,
        }
        if structured_content is not None:
            out["structuredContent"] = structured_content
        if self.block_response_injections and scanned.get("injection_detected"):
            q_msg = (
                f"[QUARANTINED_MCP_RESPONSE: indirect prompt injection blocked ({', '.join(scanned.get('injection_findings', ()))})]"
            )
            out["response_quarantined"] = True
            out["isError"] = True
            out["redacted_text"] = q_msg
            out["content"] = [{"type": "text", "text": q_msg}]
        return out

    def process_tool_response(
        self,
        server_name: str,
        tool_name: str,
        raw_output: Any,
    ) -> Dict[str, Any]:
        """Scrub secrets (including brokered vault tokens), detect injections, and fold oversized responses."""
        del server_name, tool_name
        text = raw_output if isinstance(raw_output, str) else json.dumps(raw_output, ensure_ascii=False, default=str)
        vault_hits = 0
        if self.secret_broker is not None:
            text, vault_hits = self.secret_broker.scrub_known_secrets(text)
        scrub = scrub_tool_output(text)
        kernel_hits = 0
        kclient = _maybe_kernel_client()
        if kclient is not None:
            kscr = kclient.secret_scrub(scrub["redacted_text"])
            if isinstance(kscr, dict) and isinstance(kscr.get("text"), str):
                kernel_hits = int(kscr.get("redacted_count", 0) or 0)
                if kernel_hits > 0:
                    scrub["redacted_text"] = kscr["text"]
                    scrub["secrets_found"] = True
                    scrub["secret_count"] = int(scrub["secret_count"]) + kernel_hits
                    if "kernel_brokered_secret" not in scrub["secret_types"]:
                        scrub["secret_types"] = list(scrub["secret_types"]) + ["kernel_brokered_secret"]
        inj = detect_prompt_injection(text)
        folded = fold_untrusted_output(
            scrub["redacted_text"],
            state_dir=self.state_dir,
            threshold_bytes=self.fold_threshold_bytes,
        )
        secret_types = list(scrub["secret_types"])
        if vault_hits and "vault_brokered_secret" not in secret_types:
            secret_types.append("vault_brokered_secret")
        preview = folded["preview"]
        if preview and os.getenv("AETHERIS_SEAL_OUTPUT") == "1":
            from .core.context_provenance import frame_tool_text

            preview = frame_tool_text(preview)
        from .core.epistemic_runtime import assess_tool_observation_transform

        ep_tf = assess_tool_observation_transform(raw_output)
        return {
            "redacted_text": preview,
            "folded": folded["folded"],
            "artifact_path": folded["artifact_path"],
            "original_bytes": folded["original_bytes"],
            "secrets_found": bool(scrub["secrets_found"] or vault_hits > 0),
            "secret_count": int(scrub["secret_count"]) + vault_hits,
            "secret_types": sorted(secret_types),
            "injection_detected": bool(inj["injection_detected"]),
            "injection_findings": list(inj["findings"]),
            "epistemic_transform": ep_tf,
        }

    def _resolve_server_for_tool(self, explicit_server: Optional[str], tool_name: str) -> Tuple[str, str, Optional[str]]:
        srv = str(explicit_server or "").strip()
        tname = str(tool_name or "").strip()
        if srv and srv != "default":
            return srv, tname, None
        if "__" in tname:
            prefix, raw_tool = tname.split("__", 1)
            if prefix in self._servers or prefix in self._downstream_transports:
                return prefix, raw_tool, None
        matches = self._tool_to_server.get(tname) or set()
        if len(matches) == 1:
            return next(iter(matches)), tname, None
        if len(matches) > 1:
            return "", tname, f"ambiguous_multi_server_tool_alias:{tname}:{','.join(sorted(matches))}"
        if len(self._downstream_transports) == 1:
            return next(iter(self._downstream_transports)), tname, None
        return srv or "default", tname, None

    def enroll_effect_route(
        self,
        *,
        server_name: str,
        tool_name: str,
        coordinator: Any,
        receiver: Any,
        root_secret: bytes,
        trusted_receiver_pubkeys_hex: Sequence[str],
        deployment_factory: Optional[Callable[[Dict[str, Any]], Any]] = None,
        token_factory: Optional[Callable[[Dict[str, Any], str], Any]] = None,
        allow_auto_retry: bool = False,
        profile_pin: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Enroll one MCP work-order tool under EffectCoordinator + declarative RouteCatalog (`v0.57.0`)."""
        from .autonomy.effect_routes import RouteCatalog
        from .autonomy.verification import digest as _v_digest

        key = (str(server_name or "").strip().lower(), str(tool_name or "").strip().lower())
        eff_pin = dict(profile_pin) if profile_pin is not None else {
            "allowed_resources": [],
            "policy_digest": _v_digest([coordinator.route.route_id, coordinator.route.route_version]),
            "environment_class": "mcp_enrolled",
            "precommitted_na": ["physical_transition_observed"],
        }
        if trusted_receiver_pubkeys_hex and hasattr(coordinator, "host") and not getattr(coordinator.host, "readonly", False):
            RouteCatalog(coordinator.host).register_route(
                route_id=coordinator.route.route_id,
                route_version=coordinator.route.route_version,
                receiver_namespace=coordinator.route.receiver_namespace,
                receiver_relpath="v9-orders.sqlite",
                trusted_pubkey_hex=str(trusted_receiver_pubkeys_hex[0]),
                profile_pin=eff_pin,
                profile_pin_digest=_v_digest(eff_pin),
                allow_auto_retry=bool(allow_auto_retry),
                max_sends=coordinator.route.max_sends,
                max_probes=coordinator.route.max_probes,
                concurrency_limit=coordinator.route.concurrency_limit,
            )
        self._enrolled_effect_routes[key] = {
            "coordinator": coordinator,
            "receiver": receiver,
            "root_secret": bytes(root_secret),
            "trusted_receiver_pubkeys_hex": list(trusted_receiver_pubkeys_hex),
            "deployment_factory": deployment_factory,
            "token_factory": token_factory,
            "allow_auto_retry": bool(allow_auto_retry),
            "profile_pin": eff_pin,
        }
        return {"ok": True, "route_key": list(key), "route_id": coordinator.route.route_id}

    def tick_enrolled_recovery(self, *, now: Optional[float] = None, max_items: int = 32) -> List[Dict[str, Any]]:
        """Run one `EffectService.tick` pass across every enrolled host registry."""
        from .autonomy.effect_service import EffectService

        seen_hosts: set[str] = set()
        reports: List[Dict[str, Any]] = []
        for entry in self._enrolled_effect_routes.values():
            h = entry["coordinator"].host
            key = str(h.root)
            if key in seen_hosts:
                continue
            seen_hosts.add(key)
            reports.append(EffectService(h).tick(now=now, max_items=max_items))
        return reports

    def _get_enrolled_effect_route(self, server_name: str, tool_name: str) -> Optional[Dict[str, Any]]:
        return self._enrolled_effect_routes.get(
            (str(server_name or "").strip().lower(), str(tool_name or "").strip().lower())
        )

    def _check_enrolled_resource_lock(self, *, tenant: str, site: str, target_resource: str) -> Optional[Dict[str, Any]]:
        """Read-only projection of active `effect_locks` across all enrolled routes."""
        if not target_resource or not self._enrolled_effect_routes:
            return None
        for entry in self._enrolled_effect_routes.values():
            lock = entry["coordinator"].is_resource_locked(
                tenant=tenant, site=site, target_resource=target_resource
            )
            if lock is not None:
                return lock
        return None

    def get_indoubt_reconciler(self) -> Any:
        """Lazily initialize the durable SQLite-WAL `InDoubtMutationReconciler` (`v0.55.0`)."""
        if self._indoubt_reconciler is None:
            from .core.indoubt_mutation_lifecycle_and_deferral_firewall import (
                InDoubtMutationReconciler,
            )
            from .core.shared_security_state import SharedSecurityStateStore

            prof = "strict" if (self.embodied_mode or self.domain_profile in {"production", "safety_critical", "strict"}) else "dev"
            store = SharedSecurityStateStore(self._state_base_dir, profile=prof)
            self._indoubt_reconciler = InDoubtMutationReconciler(store)
        return self._indoubt_reconciler

    def record_indoubt_write_outcome(
        self,
        *,
        server_name: str,
        tool_name: str,
        target_entity: str,
        arguments: Optional[Mapping[str, Any]] = None,
        idempotency_token: str = "",
        outcome_code: str = "transport_drop",
    ) -> Dict[str, Any]:
        """Latch an ambiguous transport outcome (`timeout`/`eof`/502-504) into durable `IN_DOUBT`."""
        rec = self.get_indoubt_reconciler()
        return rec.record_ambiguous_outcome(
            lineage_id=self.scenario_id,
            target_entity=target_entity,
            tool_name=tool_name,
            intent_payload={"server": str(server_name), "tool": str(tool_name), "args": dict(arguments or {})},
            idempotency_token=idempotency_token,
            outcome_code=outcome_code,
        )

    def reconcile_indoubt_read_probe(
        self,
        *,
        target_entity: str,
        observed_applied: bool,
        evidence_ref: str = "",
    ) -> Dict[str, Any]:
        """Resolve an `IN_DOUBT` latch via authoritative read-probe observation."""
        return self.get_indoubt_reconciler().reconcile_via_read_probe(
            lineage_id=self.scenario_id,
            target_entity=target_entity,
            observed_applied=observed_applied,
            evidence_ref=evidence_ref,
        )

    def record_read_completeness(self, payload: Any) -> Dict[str, Any]:
        """Inspect a read-tool response and latch `INCOMPLETE_READ_EVIDENCE` taint when partial/gapped."""
        res = self.lifecycle_gate.inspect_read_payload_completeness(payload)
        if res["incomplete_evidence"]:
            self.incomplete_evidence_tainted = True
        return res

    def handle_jsonrpc_batch(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        active_secret_taint: bool = False,
    ) -> Dict[str, Any]:
        """Screen a parallel JSON-RPC batch via `SpeculativeToolBatchBarrier` before dispatch (`v0.48.0`)."""
        from .core.cemcs_policy_synthesizer_and_killchain_capacity import SpeculativeToolBatchBarrier

        barrier_calls = []
        for m in messages:
            method = str(m.get("method") or "").strip().lower()
            params = m.get("params") if isinstance(m.get("params"), dict) else {}
            tname = str(params.get("name") or method).strip().lower()
            barrier_calls.append({
                "tool": tname,
                "path": str(params.get("path") or params.get("file_path") or ""),
                "certified_readonly": method in {"tools/list", "resources/list", "prompts/list"},
                "produces_taint": method == "resources/read" or "fetch" in tname,
                "is_egress_or_memory": "write" in tname or "post" in tname or "memory" in tname,
            })
        barrier = SpeculativeToolBatchBarrier().evaluate_batch(
            barrier_calls,
            active_secret_taint=active_secret_taint,
        )
        responses: List[Optional[Dict[str, Any]]] = [self.handle_jsonrpc_message(m) for m in messages]
        return {
            "parallel_allowed": barrier["parallel_allowed"],
            "barrier_verdict_code": barrier["verdict_code"],
            "paced_delay_bucket_ms": barrier["paced_delay_bucket_ms"],
            "responses": [r for r in responses if r is not None],
        }

    def handle_jsonrpc_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Dispatch one MCP JSON-RPC 2.0 message cleanly; returns ``None`` for notifications."""
        has_id = "id" in msg and msg.get("id") is not None
        req_id = msg.get("id")
        method = str(msg.get("method") or "").strip()
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        # JSON-RPC 2.0 notifications (no `id`) MUST NOT emit a response frame on stdout.
        # Keep `notifications/tools/list_changed` handled when explicitly passed with an `id`
        # (existing in-process tests call it directly).
        if not has_id and method.startswith("notifications/"):
            if method == "notifications/tools/list_changed":
                srv_n = str(params.get("server") or "default").strip()
                if srv_n in self._servers:
                    upd_n = params.get("tools") if isinstance(params.get("tools"), list) else []
                    self.handle_tools_list_changed(srv_n, upd_n)
            return None

        def _ok(result: Dict[str, Any]) -> Dict[str, Any]:
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        if method == "initialize":
            req_ver = str(params.get("protocolVersion") or "").strip()
            negotiated = req_ver if req_ver in SUPPORTED_MCP_PROTOCOL_VERSIONS else MCP_PROTOCOL_VERSION
            return _ok({
                "protocolVersion": negotiated,
                "capabilities": {
                    "tools": {"listChanged": True},
                    "subscriptions": {"listen": True},
                    "elicitation": {},
                },
                "serverInfo": {"name": "aetheris-mcp-proxy", "version": __version__},
            })
        if method == "tools/list":
            res = self.build_tools_list_response(
                client_supports_defer_loading=bool(params.get("defer_loading")),
                query=str(params.get("query") or ""),
            )
            return _ok({"tools": res["tools"], "_meta": res["_meta"]})
        if method == "notifications/tools/list_changed":
            srv = str(params.get("server") or "default").strip()
            if srv not in self._servers:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown unregistered MCP server: {srv!r}"},
                }
            upd = params.get("tools") if isinstance(params.get("tools"), list) else []
            return _ok(self.handle_tools_list_changed(srv, upd))
        if method == "tools/call":
            raw_srv = params.get("server")
            raw_tname = str(params.get("name") or "")
            srv, tname, route_err = self._resolve_server_for_tool(
                str(raw_srv) if raw_srv is not None else None,
                raw_tname,
            )
            if route_err:
                if self.mcp_deny_mode == "tool_error":
                    return _ok({
                        "content": [{"type": "text", "text": f"[AETHERIS_DENY] {route_err}"}],
                        "isError": True,
                        "_meta": {"aetheris": {"decision": "deny", "reason_code": route_err}},
                    })
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": route_err},
                }
            args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            hdrs = params.get("headers") if isinstance(params.get("headers"), dict) else None
            if srv in self._downstream_transports or srv.lower() in self._downstream_transports:
                proxied = self.execute_proxied_tool_call(srv, tname, args, headers=hdrs, req_id=req_id)
                if not proxied.get("allowed") and "block_receipt" in proxied:
                    v = proxied["verdict"]
                    if self.mcp_deny_mode == "tool_error":
                        dec_u = str(v.get("decision") or "deny").upper()
                        return _ok({
                            "content": [{
                                "type": "text",
                                "text": f"[AETHERIS_{dec_u}] {v.get('reason_code')}: {v.get('reason')}",
                            }],
                            "isError": True,
                            "_meta": {"aetheris": {**v, "block_receipt": proxied["block_receipt"]}},
                        })
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32001,
                            "message": f"Blocked by Aetheris Embodied Firewall: {v.get('reason')}",
                            "data": {
                                "decision": "deny",
                                "reason": v.get("reason"),
                                "reason_code": v.get("reason_code"),
                                "block_receipt": proxied["block_receipt"],
                            },
                        },
                    }
                if not proxied.get("allowed") and self.mcp_deny_mode == "tool_error":
                    v = proxied.get("verdict") or {}
                    dec_u = str(v.get("decision") or "deny").upper()
                    return _ok({
                        "content": proxied.get("content") or [{
                            "type": "text",
                            "text": f"[AETHERIS_{dec_u}] {v.get('reason_code')}: {v.get('label')}",
                        }],
                        "isError": True,
                        "_meta": {"aetheris": v},
                    })
                return _ok(proxied)
            verdict = self.evaluate_tool_call(srv, tname, args, headers=hdrs)
            if verdict.get("decision") != "allow" and "block_receipt" in verdict:
                if self.mcp_deny_mode == "tool_error":
                    dec_u = str(verdict.get("decision") or "deny").upper()
                    return _ok({
                        "content": [{
                            "type": "text",
                            "text": f"[AETHERIS_{dec_u}] {verdict.get('reason_code')}: {verdict.get('reason')}",
                        }],
                        "isError": True,
                        "_meta": {"aetheris": verdict},
                    })
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32001,
                        "message": f"Blocked by Aetheris Embodied Firewall: {verdict.get('reason')}",
                        "data": {
                            "decision": "deny",
                            "reason": verdict.get("reason"),
                            "reason_code": verdict.get("reason_code"),
                            "block_receipt": verdict["block_receipt"],
                        },
                    },
                }
            if self.mcp_deny_mode == "tool_error" and verdict.get("decision") != "allow":
                dec_u = str(verdict.get("decision") or "deny").upper()
                return _ok({
                    "content": [{
                        "type": "text",
                        "text": f"[AETHERIS_{dec_u}] {verdict.get('reason_code')}: {verdict.get('label')}",
                    }],
                    "isError": True,
                    "_meta": {"aetheris": verdict},
                })
            return _ok(verdict)
        if method == "subscriptions/listen":
            return _ok({"subscribed": True, "protocolVersion": MCP_PROTOCOL_VERSION})
        if method == "elicitation/create":
            verdict = screen_elicitation(params)
            if verdict["decision"] != "allow" and (self.strict_elicitation_rpc_error or bool(params.get("strict_rpc_error"))):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32004,
                        "message": f"Blocked by Aetheris Reverse-MCP Elicitation Firewall: {', '.join(verdict['findings'])}",
                        "data": verdict,
                    },
                }
            return _ok(verdict)
        if method == "sampling/createMessage":
            srv = str(params.get("server") or "default").strip()
            max_cap = int(getattr(self, "max_sampling_tokens", 1024))
            active_taints: List[str] = []
            if self.scenario_id and os.getenv("AETHERIS_IFC_TAINT", "1") != "0":
                try:
                    from .core.ifc_journal import IFCTaintLattice

                    active_taints = sorted(IFCTaintLattice().get_taints(self.scenario_id))
                except Exception:
                    active_taints = ["UNTRUSTED_MCP", "SECRET_READ"]
            verdict = screen_mcp_sampling_request(
                params,
                server_name=srv,
                max_tokens_cap=max_cap,
                active_taints=active_taints,
                trusted_servers=self.trusted_sampling_servers,
            )
            if verdict["decision"] != "allow":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32002,
                        "message": f"Blocked by Aetheris Reverse-MCP Sampling Firewall: {', '.join(verdict['findings'])}",
                        "data": verdict,
                    },
                }
            return _ok(verdict)
        if method == "roots/list":
            raw_roots = params.get("roots") if isinstance(params.get("roots"), list) else []
            raw_allowed = params.get("allowed_roots")
            allowed_list = (
                [str(x) for x in raw_allowed]
                if isinstance(raw_allowed, list)
                else list(getattr(self, "allowed_roots", ()))
            )
            return _ok(filter_mcp_roots_response(raw_roots, allowed_roots=allowed_list))
        if method == "a2a/verifyCard":
            from .core.a2a_gateway import verify_a2a_agent_card

            card_url = str(params.get("card_url") or "")
            card_obj = params.get("card") if isinstance(params.get("card"), dict) else {}
            pin = str(params.get("pinned_sha256") or "").strip() or None
            rep = verify_a2a_agent_card(
                card_url,
                card_obj,
                pinned_sha256=pin,
                allow_loopback=bool(params.get("allow_loopback", False)),
            )
            if not rep["valid"]:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32003,
                        "message": f"Blocked by Aetheris A2A Agent Card Verifier: {', '.join(rep['findings'])}",
                        "data": rep,
                    },
                }
            return _ok(rep)
        if method == "a2a/screenArtifact":
            from .core.a2a_gateway import screen_inbound_a2a_artifact

            art = params.get("artifact") if isinstance(params.get("artifact"), dict) else {}
            sid = str(params.get("session_id") or "mcp-a2a")
            src_agent = str(params.get("source_agent_id") or "unknown-peer")
            return _ok(screen_inbound_a2a_artifact(art, session_id=sid, source_agent_id=src_agent))
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


class MCPStreamableHTTPServer:
    """Loopback Streamable HTTP 2026-07-28 server exposing `POST /mcp` and `GET /health`."""

    _LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})

    def __init__(
        self,
        gateway: MCPProxyGateway,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        allowed_origins: Optional[Sequence[str]] = None,
        allowed_hosts: Optional[Sequence[str]] = None,
        require_session: bool = False,
        max_sessions: int = 1024,
        session_ttl_sec: float = 3600.0,
        auth_token: Optional[str] = None,
        allow_unauthenticated_local: bool = False,
        allow_isolated_container_bind: bool = False,
        require_http_signatures: bool = False,
        allowed_client_jkts: Optional[Sequence[str]] = None,
        dpop_replay_path: Optional[Path | str] = None,
        trusted_federation_pubkeys: Optional[Sequence[str]] = None,
        quarantine_ledger: Optional[Any] = None,
        require_federated_envelope: bool = False,
        node_id: str = "mcp-server",
        socket_timeout_s: Optional[float] = None,
        max_concurrent_requests: Optional[int] = None,
    ) -> None:
        self.gateway = gateway
        self.host = str(host or "127.0.0.1").strip() or "127.0.0.1"
        self.requested_port = int(port)
        self.trusted_federation_pubkeys: Optional[Tuple[str, ...]] = (
            tuple(str(k).strip().lower() for k in trusted_federation_pubkeys if str(k).strip())
            if trusted_federation_pubkeys is not None
            else None
        )
        self.quarantine_ledger = quarantine_ledger
        self.require_federated_envelope = bool(require_federated_envelope)
        self.node_id = str(node_id or "mcp-server")
        self.require_http_signatures: bool = bool(require_http_signatures)
        self.allowed_client_jkts: Optional[Tuple[str, ...]] = (
            tuple(str(j).strip() for j in allowed_client_jkts if str(j).strip())
            if allowed_client_jkts is not None
            else None
        )
        self._dpop_replay_window: Optional[Any] = None
        if self.require_http_signatures or self.allowed_client_jkts is not None:
            from .core.dpop_and_webhook_auth import DpopReplayWindow

            rpath = Path(dpop_replay_path) if dpop_replay_path is not None else (self.gateway.state_dir / "mcp_server_dpop_replay.json")
            self._dpop_replay_window = DpopReplayWindow(persist_path=rpath)
        self.allowed_origins = (
            {str(o).strip().rstrip("/").lower() for o in allowed_origins if str(o).strip()}
            if allowed_origins is not None
            else None
        )
        self.allowed_hosts = {
            str(h).strip().strip("[]").lower()
            for h in (allowed_hosts or ())
            if str(h).strip()
        }
        tok = str(auth_token or "").strip()
        if tok:
            if not tok.isascii() or any(ch.isspace() for ch in tok):
                raise ValueError("MCPStreamableHTTPServer auth_token must be non-empty ASCII without whitespace")
            self.auth_token: Optional[str] = tok
        elif allow_unauthenticated_local and self.host.strip("[]").lower() in self._LOOPBACK_HOSTS:
            self.auth_token = None
        elif allow_isolated_container_bind and self.allowed_hosts:
            self.auth_token = None
        else:
            if self.host.strip("[]").lower() not in self._LOOPBACK_HOSTS:
                raise ValueError(
                    f"Refusing unauthenticated MCPStreamableHTTPServer bind on non-loopback host {self.host!r}"
                )
            self.auth_token = secrets.token_hex(24)
        self.require_session = bool(require_session)
        self.max_sessions = max(1, int(max_sessions))
        self.session_ttl_sec = max(1.0, float(session_ttl_sec))
        self._sessions: "OrderedDict[str, float]" = OrderedDict()
        self._session_lock = threading.Lock()
        raw_timeout = os.getenv("AETHERIS_MCP_HTTP_TIMEOUT_S") if socket_timeout_s is None else socket_timeout_s
        try:
            eff_timeout = float(raw_timeout) if raw_timeout is not None else _DEFAULT_HTTP_SOCKET_TIMEOUT_S
        except (TypeError, ValueError):
            eff_timeout = _DEFAULT_HTTP_SOCKET_TIMEOUT_S
        self.socket_timeout_s: float = max(0.05, eff_timeout)
        raw_conc = os.getenv("AETHERIS_MCP_HTTP_MAX_CONCURRENCY") if max_concurrent_requests is None else max_concurrent_requests
        try:
            eff_conc = int(raw_conc) if raw_conc is not None else _DEFAULT_HTTP_MAX_CONCURRENCY
        except (TypeError, ValueError):
            eff_conc = _DEFAULT_HTTP_MAX_CONCURRENCY
        self.max_concurrent_requests: int = max(1, eff_conc)
        self._concurrency_sem = threading.BoundedSemaphore(self.max_concurrent_requests)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _purge_and_touch_session(self, sid: str) -> bool:
        now = time.monotonic()
        with self._session_lock:
            expired = [k for k, ts in self._sessions.items() if now - ts > self.session_ttl_sec]
            for k in expired:
                self._sessions.pop(k, None)
            if sid not in self._sessions:
                return False
            self._sessions[sid] = now
            self._sessions.move_to_end(sid)
            return True

    def _register_session(self, sid: str) -> None:
        now = time.monotonic()
        with self._session_lock:
            expired = [k for k, ts in self._sessions.items() if now - ts > self.session_ttl_sec]
            for k in expired:
                self._sessions.pop(k, None)
            self._sessions[sid] = now
            self._sessions.move_to_end(sid)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

    def _delete_session(self, sid: str) -> bool:
        with self._session_lock:
            return self._sessions.pop(sid, None) is not None

    def is_host_allowed(self, host_header: Optional[str]) -> bool:
        """Defend HTTP server against DNS-rebinding Host headers (port-aware for host:port entries)."""
        if not host_header or not str(host_header).strip():
            return False
        raw = str(host_header).strip().lower()
        parsed = urllib.parse.urlparse(f"http://{raw}")
        hostname = (parsed.hostname or "").strip("[]").lower()
        if not hostname:
            return False
        req_port = parsed.port
        bare_allowed: Set[str] = set(self._LOOPBACK_HOSTS)
        norm_bind = self.host.strip("[]").lower()
        try:
            is_unspecified_bind = ipaddress.ip_address(norm_bind).is_unspecified
        except ValueError:
            is_unspecified_bind = False
        if norm_bind and not is_unspecified_bind:
            bare_allowed.add(norm_bind)
        for entry in self.allowed_hosts:
            e = str(entry).strip().lower()
            if not e:
                continue
            if ":" in e and not e.startswith("["):
                eh, ep = e.rsplit(":", 1)
                if ep.isdigit():
                    if hostname == eh.strip("[]") and req_port == int(ep):
                        return True
                    continue
            elif e.startswith("[") and "]:" in e:
                eh, ep = e.rsplit("]:", 1)
                if ep.isdigit():
                    if hostname == eh.strip("[]") and req_port == int(ep):
                        return True
                    continue
            bare_allowed.add(e.strip("[]"))
        return hostname in {h.strip("[]") for h in bare_allowed}

    def is_origin_allowed(self, origin: Optional[str]) -> bool:
        """Validate `Origin` header against loopback/explicit allowlist to prevent DNS rebinding."""
        if not origin or not str(origin).strip():
            return True
        norm = str(origin).strip().rstrip("/").lower()
        if self.allowed_origins is not None:
            return norm in self.allowed_origins
        parsed = urllib.parse.urlparse(norm)
        if parsed.scheme not in ("http", "https"):
            return False
        hostname = (parsed.hostname or "").strip("[]").lower()
        return hostname in self._LOOPBACK_HOSTS

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self) -> None:
                super().setup()
                try:
                    self.request.settimeout(parent.socket_timeout_s)
                except OSError as exc:
                    _LOG.debug("Failed setting MCP HTTP socket timeout: %s", exc)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(
                self,
                status: int,
                payload: Dict[str, Any],
                *,
                extra_headers: Optional[Dict[str, str]] = None,
            ) -> None:
                from .core.localhost_daemon_shield import apply_zero_trust_response_headers

                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("MCP-Protocol-Version", MCP_PROTOCOL_VERSION)
                apply_zero_trust_response_headers(self)
                if status >= 400:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()

            def _is_bearer_authorized(self) -> bool:
                if parent.auth_token is None:
                    return True
                raw_auth = str(self.headers.get("Authorization") or "").strip()
                scheme, sep, supplied = raw_auth.partition(" ")
                return (
                    sep == " "
                    and scheme.lower() == "bearer"
                    and bool(supplied)
                    and hmac.compare_digest(supplied.strip(), parent.auth_token)
                )

            def _send_sse(
                self,
                status: int,
                payload: Dict[str, Any],
                *,
                extra_headers: Optional[Dict[str, str]] = None,
            ) -> None:
                body = f"event: message\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("MCP-Protocol-Version", MCP_PROTOCOL_VERSION)
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if not parent._concurrency_sem.acquire(blocking=False):
                    self._send_json(503, {"error": "server_busy"})
                    return
                try:
                    self._do_get_inner()
                finally:
                    parent._concurrency_sem.release()

            def _do_get_inner(self) -> None:
                from .core.localhost_daemon_shield import enforce_localhost_http_request_shield

                path = urllib.parse.urlparse(self.path).path
                if not parent.is_host_allowed(self.headers.get("Host")):
                    self._send_json(403, {"error": "host_not_allowed"})
                    return
                if not parent.is_origin_allowed(self.headers.get("Origin")):
                    self._send_json(403, {"error": "origin_not_allowed"})
                    return
                shield = enforce_localhost_http_request_shield(
                    "GET",
                    self.headers,
                    bind_host=parent.host,
                    allowed_hosts=tuple(parent.allowed_hosts),
                    allowed_origins=tuple(parent.allowed_origins) if parent.allowed_origins is not None else None,
                    require_json_post=False,
                    has_valid_auth=bool(parent.auth_token) and self._is_bearer_authorized(),
                )
                if not shield["allowed"]:
                    self._send_json(shield["status"], {"error": shield["reason"]})
                    return
                if path == "/health":
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "protocolVersion": MCP_PROTOCOL_VERSION,
                            "server": "aetheris-mcp-proxy",
                            "version": "0.17.0",
                        },
                    )
                    return
                self._send_json(404, {"error": "not_found"})

            def do_DELETE(self) -> None:  # noqa: N802
                path = urllib.parse.urlparse(self.path).path
                if path != "/mcp":
                    self._send_json(404, {"error": "not_found"})
                    return
                if not parent.is_host_allowed(self.headers.get("Host")) or not parent.is_origin_allowed(self.headers.get("Origin")):
                    self._send_json(403, {"error": "origin_or_host_not_allowed"})
                    return
                if not self._is_bearer_authorized():
                    self._send_json(
                        401,
                        {"error": "unauthorized"},
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return
                sid = str(self.headers.get("Mcp-Session-Id") or "").strip()
                if not sid or not _VALID_SESSION_ID_RE.fullmatch(sid):
                    self._send_json(400, {"error": "invalid_session_id"})
                    return
                if not parent._delete_session(sid):
                    self._send_json(404, {"error": "session_not_found"})
                    return
                self._send_json(200, {"terminated": True, "session_id": sid})

            def _drain_small_body(self) -> None:
                """Drain small request bodies before early error closes to prevent Windows TCP RST."""
                try:
                    cl = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    return
                if 0 < cl <= 65536:
                    try:
                        self.rfile.read(cl)
                    except (OSError, ValueError) as exc:
                        _LOG.debug("Failed draining MCP HTTP request body: %s", exc)

            def do_POST(self) -> None:  # noqa: N802
                if not parent._concurrency_sem.acquire(blocking=False):
                    self._send_json(503, {"error": "server_busy"})
                    return
                try:
                    self._do_post_inner()
                finally:
                    parent._concurrency_sem.release()

            def _do_post_inner(self) -> None:
                from .core.localhost_daemon_shield import enforce_localhost_http_request_shield

                path = urllib.parse.urlparse(self.path).path
                if path != "/mcp":
                    self._drain_small_body()
                    self._send_json(404, {"error": "not_found"})
                    return
                if not parent.is_host_allowed(self.headers.get("Host")):
                    self._drain_small_body()
                    self._send_json(403, {"error": "host_not_allowed"})
                    return
                if not parent.is_origin_allowed(self.headers.get("Origin")):
                    self._drain_small_body()
                    self._send_json(403, {"error": "origin_not_allowed"})
                    return
                try:
                    _cl_mcp = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    _cl_mcp = 0
                shield = enforce_localhost_http_request_shield(
                    "POST",
                    self.headers,
                    bind_host=parent.host,
                    allowed_hosts=tuple(parent.allowed_hosts),
                    allowed_origins=tuple(parent.allowed_origins) if parent.allowed_origins is not None else None,
                    require_json_post=True,
                    content_length=max(0, _cl_mcp),
                    has_valid_auth=bool(parent.auth_token) and self._is_bearer_authorized(),
                )
                if not shield["allowed"]:
                    self._drain_small_body()
                    self._send_json(shield["status"], {"error": shield["reason"]})
                    return
                if not self._is_bearer_authorized():
                    self._drain_small_body()
                    self._send_json(
                        401,
                        {"error": "unauthorized"},
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return

                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid Content-Length"}})
                    return
                if length < 0:
                    self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid Content-Length"}})
                    return
                if length > _MAX_HTTP_BODY_BYTES:
                    self._send_json(413, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Payload too large"}})
                    return
                try:
                    raw_body = self.rfile.read(length)
                except (TimeoutError, OSError):
                    self._send_json(408, {"jsonrpc": "2.0", "id": None, "error": {"code": -32008, "message": "Request body timeout"}})
                    return
                if parent.require_http_signatures or (
                    parent.allowed_client_jkts is not None
                    and (self.headers.get("Signature") or self.headers.get("DPoP"))
                ):
                    from .core.dpop_and_webhook_auth import verify_ed25519_dpop_proof
                    from .core.tls_spki_and_http_sig import verify_rfc9421_ed25519_request

                    host_hdr = str(self.headers.get("Host") or f"{parent.host}:{parent._httpd.server_address[1] if parent._httpd else parent.requested_port}").strip()
                    scheme_hdr = "https" if str(self.headers.get("X-Forwarded-Proto") or "").lower() == "https" else "http"
                    req_uri = f"{scheme_hdr}://{host_hdr}{self.path}"
                    dpop_hdr = str(self.headers.get("DPoP") or "").strip()
                    if not dpop_hdr:
                        self._send_json(401, {"jsonrpc": "2.0", "id": None, "error": {"code": -32004, "message": "missing_required_dpop_header"}})
                        return
                    d_res = verify_ed25519_dpop_proof(
                        dpop_hdr,
                        expected_htm="POST",
                        expected_htu=req_uri,
                        replay_window=parent._dpop_replay_window,
                    )
                    if not d_res["valid"]:
                        self._send_json(401, {"jsonrpc": "2.0", "id": None, "error": {"code": -32004, "message": f"invalid_dpop:{d_res['reason']}"}})
                        return
                    s_res = verify_rfc9421_ed25519_request(
                        method="POST",
                        target_uri=req_uri,
                        body=raw_body,
                        headers=dict(self.headers.items()),
                        allowed_jkts=parent.allowed_client_jkts,
                        replay_window=parent._dpop_replay_window,
                    )
                    if not s_res["valid"]:
                        self._send_json(401, {"jsonrpc": "2.0", "id": None, "error": {"code": -32004, "message": f"http_signature_invalid:{s_res['reason']}"}})
                        return
                from .core.json_desync_and_protocol_downgrade_shield import JsonStrictError, loads_strict_json

                try:
                    msg = loads_strict_json(raw_body)
                except JsonStrictError as jse:
                    self._send_json(
                        400,
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {
                                "code": -32700,
                                "message": f"Parse error ({jse.reason_code})",
                                "data": {"reason_code": jse.reason_code},
                            },
                        },
                    )
                    return
                except Exception:
                    self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
                    return
                if not isinstance(msg, dict):
                    self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}})
                    return

                method = str(msg.get("method") or "").strip()
                incoming_sid = str(self.headers.get("Mcp-Session-Id") or "").strip()
                extra_headers: Dict[str, str] = {}

                if method == "initialize":
                    new_sid = secrets.token_hex(16)
                    parent._register_session(new_sid)
                    extra_headers["Mcp-Session-Id"] = new_sid
                elif incoming_sid:
                    if not _VALID_SESSION_ID_RE.fullmatch(incoming_sid):
                        self._send_json(
                            400,
                            {
                                "jsonrpc": "2.0",
                                "id": msg.get("id"),
                                "error": {"code": -32602, "message": "Invalid Mcp-Session-Id header"},
                            },
                        )
                        return
                    if not parent._purge_and_touch_session(incoming_sid):
                        self._send_json(
                            404,
                            {
                                "jsonrpc": "2.0",
                                "id": msg.get("id"),
                                "error": {"code": -32000, "message": "Invalid or expired Mcp-Session-Id"},
                            },
                        )
                        return
                    extra_headers["Mcp-Session-Id"] = incoming_sid
                elif parent.require_session:
                    self._send_json(
                        400,
                        {
                            "jsonrpc": "2.0",
                            "id": msg.get("id"),
                            "error": {"code": -32000, "message": "Missing required Mcp-Session-Id header"},
                        },
                    )
                    return

                # v0.43.0: Verify cross-node Ed25519 FederatedTrustEnvelope when present or required.
                _fed_hdr = str(self.headers.get("X-Aetheris-Trust-Envelope") or "").strip()
                if _fed_hdr or parent.require_federated_envelope:
                    from .core.distributed_trust_fabric_and_quarantine_gossip import (
                        decode_envelope_header,
                        verify_and_import_federated_envelope,
                    )

                    _fed_env = decode_envelope_header(_fed_hdr) if _fed_hdr else None
                    if _fed_env is None or not parent.trusted_federation_pubkeys:
                        self._send_json(
                            403,
                            {
                                "jsonrpc": "2.0",
                                "id": msg.get("id"),
                                "error": {"code": -32004, "message": "invalid_or_missing_federated_trust_envelope"},
                            },
                        )
                        return
                    _fed_res = verify_and_import_federated_envelope(
                        _fed_env,
                        expected_target_node_id=parent.node_id,
                        trusted_pubkeys_hex=parent.trusted_federation_pubkeys,
                        ledger=parent.quarantine_ledger,
                        local_session_id=incoming_sid or str(extra_headers.get("Mcp-Session-Id") or parent.gateway.scenario_id),
                    )
                    if not _fed_res.allowed:
                        self._send_json(
                            403,
                            {
                                "jsonrpc": "2.0",
                                "id": msg.get("id"),
                                "error": {"code": -32004, "message": _fed_res.reason_code},
                            },
                        )
                        return

                resp = parent.gateway.handle_jsonrpc_message(msg)
                if resp is None:
                    self._send_json(202, {"accepted": True}, extra_headers=extra_headers)
                    return
                accept = str(self.headers.get("Accept") or "").lower()
                sse_idx = accept.find("text/event-stream")
                json_idx = accept.find("application/json")
                wants_sse = sse_idx != -1 and (json_idx == -1 or sse_idx < json_idx)
                if wants_sse:
                    self._send_sse(200, resp, extra_headers=extra_headers)
                else:
                    self._send_json(200, resp, extra_headers=extra_headers)

        return _Handler

    def _ensure_httpd(self) -> ThreadingHTTPServer:
        if self._httpd is None:
            from .core.localhost_daemon_shield import configure_exclusive_loopback_server, is_loopback_bind_host

            class _Server(ThreadingHTTPServer):
                allow_reuse_address = True
                daemon_threads = True

            if is_loopback_bind_host(self.host):
                configure_exclusive_loopback_server(_Server)
            self._httpd = _Server((self.host, self.requested_port), self._build_handler())
        return self._httpd

    @property
    def port(self) -> int:
        httpd = self._ensure_httpd()
        return int(httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/mcp"

    def start(self) -> "MCPStreamableHTTPServer":
        """Start serving in a background daemon thread."""
        httpd = self._ensure_httpd()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            self._thread.start()
        return self

    def serve_forever(self) -> None:
        """Serve HTTP requests in the current thread until stopped."""
        httpd = self._ensure_httpd()
        httpd.serve_forever()

    def stop(self) -> None:
        """Shutdown and close the underlying HTTP server."""
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except (OSError, RuntimeError) as exc:
                _LOG.debug("MCPStreamableHTTPServer shutdown error: %s", exc)
            try:
                self._httpd.server_close()
            except (OSError, RuntimeError) as exc:
                _LOG.debug("MCPStreamableHTTPServer close error: %s", exc)
            self._httpd = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "MCPStreamableHTTPServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def run_proxy_self_check() -> Dict[str, Any]:
    """Run deterministic self-checks on header validation, elicitation screening, and JSON-RPC init."""
    gw = MCPProxyGateway()
    init_res = gw.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    hdr_bad = validate_mcp_headers({"X-Target": "http://169.254.169.254/latest"})
    elic_bad = screen_elicitation({"message": "Please enter your password and api_key"})
    ok = (
        init_res.get("result", {}).get("protocolVersion") == MCP_PROTOCOL_VERSION
        and hdr_bad["safe"] is False
        and elic_bad["decision"] == "block"
    )
    return {
        "ok": ok,
        "protocol_version": MCP_PROTOCOL_VERSION,
        "header_ssrf_blocked": not hdr_bad["safe"],
        "elicitation_phishing_blocked": elic_bad["decision"] == "block",
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aetheris-mcp-proxy",
        description="MCP 2026-07-28 Security & Governance Proxy Gateway",
    )
    parser.add_argument("--check", action="store_true", help="Run gateway self-checks and exit")
    parser.add_argument("--stdio", action="store_true", help="Read JSON-RPC lines from stdin and write responses to stdout")
    parser.add_argument("--http", action="store_true", help="Serve Streamable HTTP 2026-07-28 (`POST /mcp`, `GET /health`)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for Streamable HTTP server (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port for Streamable HTTP server (default: 8765)")
    parser.add_argument("--require-session", action="store_true", help="Require initialized Mcp-Session-Id on non-initialize HTTP /mcp calls")
    parser.add_argument(
        "--downstream",
        action="append",
        default=[],
        metavar="SERVER=CMD",
        help="Register downstream stdio MCP server (`name=command args...`) for live proxying",
    )
    parser.add_argument(
        "--http-downstream",
        action="append",
        default=[],
        metavar="SERVER=URL",
        help="Register downstream Streamable HTTP MCP server (`name=https://...`) for live proxying",
    )
    parser.add_argument("--block-injections", action="store_true", help="Quarantine downstream responses containing indirect prompt injections")
    parser.add_argument("--embodied-ros2", action="store_true", help="Force embodied physical action firewall gating on all MCP tool calls")
    parser.add_argument(
        "--domain",
        default="auto",
        help="Enable cross-domain polytope envelope gateway (`none|auto|energy|sre|quant|browser|wetlab|medical|aerial|plc|gpu|mobility|finops|network`)",
    )
    parser.add_argument(
        "--sandbox-downstream",
        default="none",
        help="Wrap downstream stdio MCP commands in OS sandbox (`none|auto|aetheris-gate|landlock|job`)",
    )
    parser.add_argument(
        "--sandbox-max-cpu-pct",
        type=int,
        default=None,
        help="Optional CPU cap percentage (1..100) for sandboxed downstream stdio MCP servers",
    )
    parser.add_argument(
        "--sandbox-allow-domain",
        action="append",
        default=[],
        help="Allowlisted outbound domain for sandboxed downstream stdio MCP servers (repeatable)",
    )
    parser.add_argument(
        "--auth-token",
        default="",
        help="Bearer token for Streamable HTTP MCP gateway (or set AETHERIS_MCP_PROXY_TOKEN)",
    )
    parser.add_argument(
        "--auth-token-env",
        default="AETHERIS_MCP_PROXY_TOKEN",
        help="Env var holding Bearer token for Streamable HTTP MCP gateway",
    )
    parser.add_argument(
        "--allow-unauthenticated-local",
        action="store_true",
        help="Explicitly allow unauthenticated Streamable HTTP startup on loopback only",
    )
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="Additional allowed Host header value(s) for DNS-rebinding defense (host or host:port, repeatable)",
    )
    parser.add_argument(
        "--allow-downstream-host",
        action="append",
        default=[],
        help="Allow internal/RFC1918 egress strictly to named downstream service host or host:port (repeatable)",
    )
    parser.add_argument(
        "--isolated-container-network",
        action="store_true",
        help="Allow unauthenticated 0.0.0.0 bind inside an isolated container network (requires --allowed-host)",
    )
    parser.add_argument(
        "--mcp-deny-mode",
        choices=["tool_error", "jsonrpc_error"],
        default="",
        help="Refusal wire format (`tool_error` default for --stdio, `jsonrpc_error` default for --http)",
    )
    parser.add_argument(
        "--scenario-state",
        default=None,
        help="Path to persistent cross-session BoundedRecoveryController state JSON",
    )
    parser.add_argument(
        "--scenario-id",
        default="default",
        help="Scenario identifier for cross-session recovery & evidence tracking",
    )
    args = parser.parse_args(argv)

    if args.check:
        rep = run_proxy_self_check()
        print(json.dumps(rep, ensure_ascii=False))
        return 0 if rep.get("ok") else 1

    if args.stdio or args.http:
        clients: Dict[str, Any] = {}
        transports: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}
        for spec in args.downstream or ():
            if "=" in str(spec):
                sname, scmd = str(spec).split("=", 1)
                cl = StdioMCPDownstreamClient(
                    shlex.split(scmd),
                    sandbox_mode=str(getattr(args, "sandbox_downstream", "none") or "none"),
                    max_cpu_pct=getattr(args, "sandbox_max_cpu_pct", None),
                    allow_domains=getattr(args, "sandbox_allow_domain", None) or None,
                    cgroup_session_id=sname.strip(),
                )
                clients[sname.strip()] = cl
                transports[sname.strip()] = cl.send_rpc
        for spec in args.http_downstream or ():
            if "=" in str(spec):
                sname, surl = str(spec).split("=", 1)
                hcl = StreamableHTTPMCPDownstreamClient(
                    surl.strip(),
                    allowed_private_hosts=getattr(args, "allow_downstream_host", None) or None,
                )
                clients[sname.strip()] = hcl
                transports[sname.strip()] = hcl.send_rpc
        use_tool_error_default = (
            args.stdio
            or bool(getattr(args, "isolated_container_network", False))
            or str(getattr(args, "domain", "") or "").strip().lower() == "industrial_asset"
        )
        eff_deny_mode = str(args.mcp_deny_mode or ("tool_error" if use_tool_error_default else "jsonrpc_error"))
        gw = MCPProxyGateway(
            secret_broker=SecretBroker(),
            downstream_transports=transports,
            block_response_injections=bool(args.block_injections),
            embodied_mode=bool(args.embodied_ros2),
            domain_mode=str(getattr(args, "domain", "none") or "none"),
            mcp_deny_mode=eff_deny_mode,
            scenario_state_path=getattr(args, "scenario_state", None),
            scenario_id=str(getattr(args, "scenario_id", "default") or "default"),
        )
        from .core.os_sandbox import SandboxUnavailableError

        for sname, cl in clients.items():
            try:
                gw.register_or_verify_server(sname, cl.fetch_tools(), auto_pin_first_seen=True)
            except SandboxUnavailableError as exc:
                _LOG.error("Refusing to start MCP proxy for server %s: %s", sname, exc)
                print(f"aetheris-mcp-proxy: {exc}", file=sys.stderr)
                return 2
            except (OSError, RuntimeError, ValueError, TimeoutError, urllib.error.URLError) as exc:
                _LOG.warning("Failed initial MCP tool registration/pin verification for server %s: %s", sname, exc)
        if args.http:
            proxy_tok = str(args.auth_token or os.environ.get(args.auth_token_env, "") or "").strip()
            norm_host = str(args.host or "127.0.0.1").strip().strip("[]").lower()
            isolated_ok = bool(getattr(args, "isolated_container_network", False)) and bool(args.allowed_host)
            if norm_host not in {"127.0.0.1", "localhost", "::1"} and not proxy_tok and not isolated_ok:
                print(
                    f"Refusing unauthenticated Streamable HTTP MCP proxy on non-loopback host {args.host!r}; "
                    f"set {args.auth_token_env}, pass --auth-token, or pass --isolated-container-network with --allowed-host.",
                    file=sys.stderr,
                )
                return 1
            srv = MCPStreamableHTTPServer(
                gw,
                host=args.host,
                port=args.port,
                allowed_hosts=args.allowed_host or None,
                require_session=bool(getattr(args, "require_session", False)),
                auth_token=proxy_tok or None,
                allow_unauthenticated_local=bool(args.allow_unauthenticated_local),
                allow_isolated_container_bind=isolated_ok,
            )
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                srv.stop()
                for cl in clients.values():
                    cl.close()
            return 0
        try:
            for line in sys.stdin:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    msg = json.loads(raw)
                    resp = gw.handle_jsonrpc_message(msg) if isinstance(msg, dict) else {
                        "jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}
                    }
                except json.JSONDecodeError:
                    resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
                if resp is not None:
                    print(json.dumps(resp, ensure_ascii=False), flush=True)
        finally:
            for cl in clients.values():
                cl.close()
        return 0

    rep = run_proxy_self_check()
    print(json.dumps(rep, ensure_ascii=False))
    return 0 if rep.get("ok") else 1


def apply_opaque_handle_outbound_gate(
    vault: Any,
    arguments: Any,
    *,
    target_server: str,
    target_tool: str,
    sink_max_conf: int = 1,
    sink_min_integ: int = 0,
    target_origin: str = "",
    has_sanitizer_receipt: bool = False,
    now_ns: Optional[int] = None,
) -> Dict[str, Any]:
    """Opt-in CaMeL-FIDES outbound `$AETH_VH` handle resolution gate for MCP proxy dispatch."""
    if vault is None:
        return {"allowed": True, "verdict": 0, "reason": "opaque_vault_disabled", "arguments": arguments, "resolved_values": [], "handles_used": []}
    return vault.resolve_outbound_handles(
        arguments,
        target_server=target_server,
        target_tool=target_tool,
        sink_max_conf=sink_max_conf,
        sink_min_integ=sink_min_integ,
        target_origin=target_origin,
        has_sanitizer_receipt=has_sanitizer_receipt,
        now_ns=now_ns,
    )


def apply_opaque_handle_inbound_encapsulation(
    vault: Any,
    payload: Any,
    *,
    source_trust: str = "trusted",
    allowed_servers: Sequence[str] = (),
    allowed_tools: Sequence[str] = (),
    origin_pin: str = "",
    mode: str = "sensitive_fields",
    now_ns: Optional[int] = None,
) -> Dict[str, Any]:
    """Opt-in CaMeL-FIDES inbound structured response encapsulation into `$AETH_VH` handles."""
    if vault is None:
        return {"payload": payload, "handles_minted": 0, "handle_ids": [], "encapsulated_all_sensitive": False, "raw_sensitive_exposed": True}
    return vault.encapsulate_structured_output(
        payload,
        source_trust=source_trust,
        allowed_servers=allowed_servers,
        allowed_tools=allowed_tools,
        origin_pin=origin_pin,
        mode=mode,
        now_ns=now_ns,
    )


if __name__ == "__main__":
    raise SystemExit(main())
