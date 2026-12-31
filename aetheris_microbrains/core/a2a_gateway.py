"""Agent-to-Agent (A2A) Protocol Security Gateway (pure Python stdlib, zero third-party deps).

Secures cross-agent JSON-RPC 2.0 & Agent Card (`/.well-known/agent.json`) communication:
  1. ``verify_a2a_agent_card``: Pins canonical SHA-256 digests of remote Agent Cards
     (rug-pull defense), enforces HTTPS/SSRF-safe endpoint URLs, and scans skill
     descriptions for indirect prompt injection.
  2. ``prepare_outbound_a2a_task``: Enforces ``IFCTaintLattice`` secret-taint egress
     blocking toward untrusted peer agents, scans outbound ``TextPart`` / ``DataPart`` /
     ``FilePart`` payloads for leaked secrets, and attaches an HMAC-SHA256 attenuated
     delegation envelope binding ``target_agent_id``, ``allowed_skills``, and TTL.
  3. ``screen_inbound_a2a_artifact``: Scrubs secrets, blocks unsafe ``FilePart`` URIs
     (``file://``, ``gopher://``, private/metadata SSRF), spotlights prompt-injected
     peer responses, and records untrusted external taint in ``IFCTaintLattice``.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .ifc_journal import (
    IFCTaintLattice,
    TAINT_HOLDOUT_RAW,
    TAINT_SECRET_READ,
    TAINT_UNTRUSTED_MCP,
)
from .mcp_security import detect_prompt_injection, safe_urlopen, validate_outbound_http_url
from .secrets import scrub_tool_output

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_A2A_HTTP_BYTES = 2 * 1024 * 1024


def canonical_agent_card_sha256(card: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest over a canonicalized A2A Agent Card."""
    canon = json.dumps(dict(card), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


def _validate_agent_url(
    raw_url: str,
    *,
    require_https: bool = True,
    allow_loopback: bool = False,
    resolve_dns: bool = True,
    resolver_fn: Optional[Any] = None,
) -> Optional[str]:
    url = str(raw_url or "").strip()
    if not url:
        return "missing_agent_url"
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").strip("[]").lower()
    if not host:
        return "invalid_agent_url_host"
    if host in _LOOPBACK_HOSTS:
        if not allow_loopback:
            return "loopback_agent_url_disallowed"
        if parsed.scheme not in ("http", "https"):
            return f"unsupported_url_scheme:{parsed.scheme}"
        return None
    if require_https and parsed.scheme != "https":
        return "insecure_agent_url_scheme_requires_https"
    ok, reason = validate_outbound_http_url(
        url,
        allow_loopback=allow_loopback,
        allow_private=False,
        resolve_dns=resolve_dns,
        fail_closed_dns=True,
        resolver_fn=resolver_fn,
    )
    if not ok:
        return f"unsafe_agent_url:{reason}"
    if resolve_dns:
        from .http_smuggling_oauth_and_git_shield import get_default_pinned_dns_cache
        from .mcp_security import parse_ip_canonical

        if parse_ip_canonical(host) is None:
            eff_port = parsed.port or (443 if parsed.scheme == "https" else 80)
            try:
                get_default_pinned_dns_cache().resolve_and_pin(
                    host,
                    eff_port,
                    allow_loopback=allow_loopback,
                    allow_private=False,
                    resolver_fn=resolver_fn,
                )
            except (OSError, PermissionError) as exc:
                return f"unsafe_agent_url:dns_pin_failed:{exc}"
    return None


def verify_a2a_agent_card(
    card_url: str,
    card_payload: Mapping[str, Any],
    *,
    pinned_sha256: Optional[str] = None,
    require_https: bool = True,
    allow_loopback: bool = False,
    resolve_dns: bool = True,
    resolver_fn: Optional[Any] = None,
    transparency_receipt: Optional[Mapping[str, Any]] = None,
    trusted_log_pubkey32: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Fail-closed validation, rug-pull digest pinning, and optional RFC 6962 transparency verification."""
    findings: List[str] = []

    err_src = _validate_agent_url(
        card_url,
        require_https=require_https,
        allow_loopback=allow_loopback,
        resolve_dns=resolve_dns,
        resolver_fn=resolver_fn,
    )
    if err_src:
        findings.append(f"card_url:{err_src}")

    if not isinstance(card_payload, Mapping):
        return {"valid": False, "decision": "deny", "sha256": "", "findings": ["card_not_object"]}

    for req_key in ("name", "url", "version", "skills"):
        if req_key not in card_payload or card_payload[req_key] in (None, ""):
            findings.append(f"missing_required_field:{req_key}")

    endpoint_url = str(card_payload.get("url") or "").strip()
    if endpoint_url:
        err_ep = _validate_agent_url(
            endpoint_url,
            require_https=require_https,
            allow_loopback=allow_loopback,
            resolve_dns=resolve_dns,
            resolver_fn=resolver_fn,
        )
        if err_ep:
            findings.append(f"endpoint_url:{err_ep}")

    skills = card_payload.get("skills")
    text_blobs: List[str] = [
        str(card_payload.get("name") or ""),
        str(card_payload.get("description") or ""),
    ]
    if not isinstance(skills, list) or not skills:
        findings.append("empty_or_invalid_skills")
    else:
        for idx, sk in enumerate(skills):
            if not isinstance(sk, Mapping) or not str(sk.get("id") or sk.get("name") or "").strip():
                findings.append(f"invalid_skill_entry:{idx}")
                continue
            text_blobs.append(str(sk.get("name") or ""))
            text_blobs.append(str(sk.get("description") or ""))
            for ex in sk.get("examples") or ():
                if isinstance(ex, str):
                    text_blobs.append(ex)

    combined_text = "\n".join(t for t in text_blobs if t)
    inj = detect_prompt_injection(combined_text)
    if inj.get("injection_detected"):
        findings.extend(f"card_prompt_injection:{f}" for f in (inj.get("findings") or ("detected",)))

    digest = canonical_agent_card_sha256(card_payload)
    if pinned_sha256 and not hmac.compare_digest(digest, str(pinned_sha256).strip().lower()):
        findings.append("agent_card_pin_mismatch_rug_pull")

    if transparency_receipt is not None:
        from .transparency_merkle_and_slsa import verify_transparency_receipt

        canon_bytes = json.dumps(dict(card_payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        tr = verify_transparency_receipt(
            transparency_receipt,
            expected_leaf_data=canon_bytes,
            trusted_log_pubkey32=trusted_log_pubkey32,
        )
        if not tr.get("valid"):
            findings.append(f"agent_card_transparency_proof_invalid:{tr.get('reason_code')}")

    dedup = list(dict.fromkeys(findings))
    valid = len(dedup) == 0
    return {
        "valid": valid,
        "decision": "allow" if valid else "deny",
        "sha256": digest,
        "agent_name": str(card_payload.get("name") or ""),
        "endpoint_url": endpoint_url,
        "findings": dedup,
    }


def _extract_a2a_parts_strings(obj: Any, out: List[str]) -> None:
    if isinstance(obj, str):
        if obj:
            out.append(obj)
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            if k in ("text", "bytes", "uri", "name", "description") and isinstance(v, str):
                out.append(v)
            else:
                _extract_a2a_parts_strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _extract_a2a_parts_strings(item, out)


def mint_a2a_delegation_envelope(
    *,
    root_secret: bytes | str,
    parent_session_id: str,
    target_agent_id: str,
    task_id: str,
    allowed_skills: Sequence[str],
    ttl_s: float = 300.0,
    now_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Mint an HMAC-SHA256 attenuated capability envelope for an outbound A2A task."""
    key = root_secret.encode("utf-8") if isinstance(root_secret, str) else bytes(root_secret)
    if not key:
        raise ValueError("root_secret must be non-empty")
    issued = float(time.time() if now_s is None else now_s)
    body = {
        "version": 1,
        "delegation_id": f"a2a-del-{uuid.uuid4().hex[:12]}",
        "parent_session_id": str(parent_session_id),
        "target_agent_id": str(target_agent_id),
        "task_id": str(task_id),
        "allowed_skills": sorted({str(s).strip() for s in allowed_skills if str(s).strip()}),
        "issued_at_s": round(issued, 3),
        "expires_at_s": round(issued + max(1.0, float(ttl_s)), 3),
    }
    canon = b"aetheris-a2a-delegation-v1|" + json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig = hmac.new(key, canon, hashlib.sha256).hexdigest()
    return {**body, "hmac_sha256": sig}


def verify_a2a_delegation_envelope(
    envelope: Mapping[str, Any],
    *,
    root_secret: bytes | str,
    expected_agent_id: Optional[str] = None,
    requested_skill: Optional[str] = None,
    now_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify an inbound HMAC-SHA256 A2A delegation envelope fail-closed."""
    key = root_secret.encode("utf-8") if isinstance(root_secret, str) else bytes(root_secret)
    if not key or not isinstance(envelope, Mapping):
        return {"valid": False, "reason": "missing_key_or_envelope"}
    sig = str(envelope.get("hmac_sha256") or "")
    body = {k: v for k, v in envelope.items() if k != "hmac_sha256"}
    canon = b"aetheris-a2a-delegation-v1|" + json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    expected_sig = hmac.new(key, canon, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return {"valid": False, "reason": "invalid_delegation_signature"}
    ts = float(time.time() if now_s is None else now_s)
    if ts > float(body.get("expires_at_s") or 0.0):
        return {"valid": False, "reason": "delegation_expired"}
    if expected_agent_id and str(body.get("target_agent_id") or "") != str(expected_agent_id):
        return {"valid": False, "reason": "target_agent_mismatch"}
    allowed = set(body.get("allowed_skills") or ())
    if requested_skill and allowed and str(requested_skill) not in allowed:
        return {"valid": False, "reason": f"skill_not_authorized:{requested_skill}"}
    return {"valid": True, "reason": "ok", "delegation": body}


def prepare_outbound_a2a_task(
    task_payload: Mapping[str, Any],
    *,
    session_id: str,
    target_agent_id: str,
    trusted_agent: bool = False,
    target_agent_role: Optional[str] = None,
    thresholdout_sanitized: bool = False,
    root_secret: Optional[bytes | str] = None,
    allowed_skills: Sequence[str] = (),
    ttl_s: float = 300.0,
    ifc_lattice: Optional[IFCTaintLattice] = None,
    provenance_graph: Optional[Any] = None,
    input_node_ids: Optional[Sequence[str]] = None,
    privacy_ledger: Optional[Any] = None,
    privacy_query: Optional[Mapping[str, Any]] = None,
    now_s: Optional[float] = None,
    dpop_seed32: Optional[bytes] = None,
    target_url: Optional[str] = None,
    federation_privkey: Optional[bytes] = None,
    lineage_root_id: str = "",
    sender_node_id: str = "a2a-coordinator",
    lamport_epoch: int = 1,
    revocation_epoch: int = 1,
    cap_bitmask: int = 0xFFFFFFFF,
    intent_lock_hash: str = "",
) -> Dict[str, Any]:
    """Screen outbound A2A `tasks/send` payload for IFC/provenance taint, privacy budget, DLP leaks, and delegation."""
    role_norm = str(target_agent_role or "").strip().lower()
    if provenance_graph is not None:
        prov_res = provenance_graph.evaluate_sink_egress(
            sink_name=f"a2a:{target_agent_id}",
            input_node_ids=input_node_ids,
            trusted_sink=trusted_agent or role_norm == "isolated_evaluator",
            thresholdout_sanitized=thresholdout_sanitized,
        )
        if not prov_res.get("allowed"):
            return {
                "allowed": False,
                "decision": "deny",
                "reason": str(prov_res.get("reason") or "a2a_provenance_egress_blocked"),
                "taints": list(prov_res.get("effective_taints") or ()),
                "provenance_mode": prov_res.get("mode"),
                "forwarded_task": None,
            }
    else:
        lattice = ifc_lattice or IFCTaintLattice()
        taints = set(lattice.get_taints(session_id))
        if (
            TAINT_HOLDOUT_RAW in taints
            and not thresholdout_sanitized
            and role_norm != "isolated_evaluator"
        ):
            return {
                "allowed": False,
                "decision": "deny",
                "reason": "a2a_ifc_holdout_raw_egress_blocked",
                "taints": sorted(taints),
                "forwarded_task": None,
            }
        if not trusted_agent and TAINT_SECRET_READ in taints:
            return {
                "allowed": False,
                "decision": "deny",
                "reason": "a2a_ifc_secret_taint_egress_blocked",
                "taints": sorted(taints),
                "forwarded_task": None,
            }

    if privacy_ledger is not None and isinstance(privacy_query, Mapping):
        priv_res = privacy_ledger.charge_query(
            str(privacy_query.get("cohort_id") or session_id),
            max_epsilon=float(privacy_query["max_epsilon"]),
            target_delta=float(privacy_query.get("target_delta", 1e-6)),
            l2_sensitivity=privacy_query.get("l2_sensitivity"),
            gaussian_sigma=privacy_query.get("gaussian_sigma"),
            pure_epsilon=privacy_query.get("pure_epsilon"),
            rdp_epsilons=privacy_query.get("rdp_epsilons"),
        )
        if not priv_res.get("allowed"):
            return {
                "allowed": False,
                "decision": "deny",
                "reason": str(priv_res.get("reason") or "privacy_leakage_budget_exhausted"),
                "privacy": priv_res,
                "forwarded_task": None,
            }

    texts: List[str] = []
    _extract_a2a_parts_strings(task_payload, texts)
    joined_texts = "\n".join(texts)
    scrub = scrub_tool_output(joined_texts)
    if scrub.get("secrets_found"):
        return {
            "allowed": False,
            "decision": "deny",
            "reason": "a2a_secret_egress_blocked:" + ",".join(scrub.get("secret_types") or ()),
            "forwarded_task": None,
        }

    # v0.43.0: Non-regex shingle value-flow DLP screening on outbound A2A payloads.
    if session_id and joined_texts:
        from .intent_action_lock_and_value_flow import get_default_value_flow_guard

        vf_a2a = get_default_value_flow_guard().inspect_outbound_payload(
            session_id,
            joined_texts,
            destination_origin=str(target_url or target_agent_id),
        )
        if vf_a2a.blocked:
            return {
                "allowed": False,
                "decision": "deny",
                "reason": vf_a2a.reason_code,
                "forwarded_task": None,
            }

    out = copy.deepcopy(dict(task_payload))
    task_id = str(out.get("id") or f"task-{uuid.uuid4().hex[:12]}")
    out["id"] = task_id
    if root_secret:
        meta = dict(out.get("metadata") or {})
        meta["aetheris_delegation"] = mint_a2a_delegation_envelope(
            root_secret=root_secret,
            parent_session_id=session_id,
            target_agent_id=target_agent_id,
            task_id=task_id,
            allowed_skills=allowed_skills,
            ttl_s=ttl_s,
            now_s=now_s,
        )
        out["metadata"] = meta

    if federation_privkey is not None or lineage_root_id:
        from .agent_lineage_memory_and_spotlighting_guard import TAINT_BIT_MAP
        from .distributed_trust_fabric_and_quarantine_gossip import (
            encode_envelope_header,
            mint_federated_trust_envelope,
        )

        _t_mask = 0
        _eff_lat = ifc_lattice or IFCTaintLattice()
        for _tl in _eff_lat.get_taints(session_id):
            _t_mask |= int(TAINT_BIT_MAP.get(str(_tl), 0))
        meta = dict(out.get("metadata") or {})
        _fed_env = mint_federated_trust_envelope(
            lineage_root_id=str(lineage_root_id or f"a2a:{session_id}"),
            sender_node_id=str(sender_node_id or "a2a-coordinator"),
            target_node_id=str(target_agent_id),
            lamport_epoch=int(lamport_epoch),
            revocation_epoch=int(revocation_epoch),
            taint_bitmask=_t_mask,
            cap_bitmask=int(cap_bitmask),
            intent_lock_hash=str(intent_lock_hash or ""),
            ttl_s=ttl_s,
            privkey_bytes=federation_privkey,
            now_s=now_s,
        )
        meta["aetheris_trust_envelope"] = _fed_env
        meta["aetheris_trust_envelope_header"] = encode_envelope_header(_fed_env)
        out["metadata"] = meta

    dpop_proof: Optional[str] = None
    if dpop_seed32 is not None and target_url:
        from .dpop_and_webhook_auth import mint_ed25519_dpop_proof

        dpop_proof = mint_ed25519_dpop_proof(
            seed32=dpop_seed32,
            htm="POST",
            htu=str(target_url),
            now_s=now_s,
        )
        meta = dict(out.get("metadata") or {})
        meta["dpop_proof"] = dpop_proof
        out["metadata"] = meta

    result: Dict[str, Any] = {
        "allowed": True,
        "decision": "allow",
        "reason": "ok",
        "task_id": task_id,
        "forwarded_task": out,
    }
    if dpop_proof is not None:
        result["dpop_proof"] = dpop_proof
    return result


def _sanitize_inbound_parts(
    parts: Any,
    source_agent_id: str,
    findings: List[str],
    secret_types: List[str],
    *,
    resolve_dns: bool = True,
    resolver_fn: Optional[Any] = None,
) -> Any:
    if not isinstance(parts, list):
        return parts
    cleaned_parts = []
    for part in parts:
        if not isinstance(part, Mapping):
            cleaned_parts.append(part)
            continue
        p_copy = dict(part)
        ptype = str(p_copy.get("type") or "").strip().lower()
        if ptype == "text" or isinstance(p_copy.get("text"), str):
            raw_t = str(p_copy.get("text") or "")
            sc = scrub_tool_output(raw_t)
            txt = str(sc.get("redacted_text", raw_t))
            if sc.get("secrets_found"):
                secret_types.extend(str(s) for s in (sc.get("secret_types") or ()))
            inj = detect_prompt_injection(txt)
            if inj.get("injection_detected"):
                findings.extend(str(x) for x in (inj.get("findings") or ("prompt_injection",)))
                txt = f'<untrusted_a2a_artifact agent="{source_agent_id}">\n{txt}\n</untrusted_a2a_artifact>'
            p_copy["text"] = txt
        if isinstance(p_copy.get("file"), Mapping):
            f_obj = dict(p_copy["file"])
            uri = str(f_obj.get("uri") or "").strip()
            if uri:
                ok, reason = validate_outbound_http_url(
                    uri,
                    allow_loopback=False,
                    allow_private=False,
                    resolve_dns=resolve_dns,
                    fail_closed_dns=True,
                    resolver_fn=resolver_fn,
                )
                if not ok:
                    findings.append(f"unsafe_file_part_uri:{reason}")
                    f_obj["uri"] = "[BLOCKED_UNSAFE_A2A_URI]"
            p_copy["file"] = f_obj
        if isinstance(p_copy.get("data"), (Mapping, list)):
            raw_d = json.dumps(p_copy["data"], ensure_ascii=False)
            sc_d = scrub_tool_output(raw_d)
            if sc_d.get("secrets_found"):
                secret_types.extend(str(s) for s in (sc_d.get("secret_types") or ()))
                p_copy["data"] = json.loads(str(sc_d.get("redacted_text", raw_d)))
            inj_d = detect_prompt_injection(raw_d)
            if inj_d.get("injection_detected"):
                findings.extend(str(x) for x in (inj_d.get("findings") or ("data_prompt_injection",)))
        cleaned_parts.append(p_copy)
    return cleaned_parts


def screen_inbound_a2a_artifact(
    artifact_or_event: Mapping[str, Any],
    *,
    session_id: str,
    source_agent_id: str,
    ifc_lattice: Optional[IFCTaintLattice] = None,
    resolve_dns: bool = True,
    resolver_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Scrub secrets, block unsafe FilePart URIs, spotlight injections, and taint session on inbound A2A data."""
    out = copy.deepcopy(dict(artifact_or_event))
    findings: List[str] = []
    secret_types: List[str] = []

    if isinstance(out.get("parts"), list):
        out["parts"] = _sanitize_inbound_parts(
            out["parts"], source_agent_id, findings, secret_types, resolve_dns=resolve_dns, resolver_fn=resolver_fn
        )
    if isinstance(out.get("artifact"), Mapping) and isinstance(out["artifact"].get("parts"), list):
        art = dict(out["artifact"])
        art["parts"] = _sanitize_inbound_parts(
            art["parts"], source_agent_id, findings, secret_types, resolve_dns=resolve_dns, resolver_fn=resolver_fn
        )
        out["artifact"] = art
    if isinstance(out.get("artifacts"), list):
        new_arts = []
        for art_item in out["artifacts"]:
            if isinstance(art_item, Mapping) and isinstance(art_item.get("parts"), list):
                a_copy = dict(art_item)
                a_copy["parts"] = _sanitize_inbound_parts(
                    a_copy["parts"], source_agent_id, findings, secret_types, resolve_dns=resolve_dns, resolver_fn=resolver_fn
                )
                new_arts.append(a_copy)
            else:
                new_arts.append(art_item)
        out["artifacts"] = new_arts

    lattice = ifc_lattice or IFCTaintLattice()
    if findings:
        lattice.add_taint(
            session_id,
            [TAINT_UNTRUSTED_MCP],
            tool_name="a2a_inbound_artifact",
            source=f"a2a:{source_agent_id}",
            reason=",".join(dict.fromkeys(findings)),
        )

    has_unsafe_uri = any(f.startswith("unsafe_file_part_uri:") for f in findings)
    return {
        "safe": len(findings) == 0,
        "decision": "quarantine" if (findings or has_unsafe_uri) else "allow",
        "sanitized": out,
        "secrets_redacted": sorted(set(secret_types)),
        "findings": list(dict.fromkeys(findings)),
        "tainted_session": bool(findings),
    }


def _is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").strip("[]").lower()
    return host in _LOOPBACK_HOSTS


def _read_bounded_http_json(req: urllib.request.Request, *, url: str, allow_loopback: bool, timeout_s: float) -> Dict[str, Any]:
    with safe_urlopen(
        req,
        timeout=float(timeout_s),
        allow_loopback=allow_loopback,
        allow_private=False,
    ) as resp:
        raw = resp.read(_MAX_A2A_HTTP_BYTES + 1)
    if len(raw) > _MAX_A2A_HTTP_BYTES:
        raise ValueError("a2a_response_exceeds_size_limit")
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("a2a_response_not_json_object")
    return parsed


class A2AHTTPClient:
    """Pure-stdlib HTTP JSON-RPC 2.0 client for verified A2A Agent Cards and `tasks/send`."""

    def __init__(self, *, mission_dispatch=None):
        self.mission_dispatch = mission_dispatch

    def fetch_and_verify_agent_card(
        self,
        card_url: str,
        *,
        pinned_sha256: Optional[str] = None,
        require_https: bool = True,
        allow_loopback: bool = False,
        timeout_s: float = 10.0,
    ) -> Dict[str, Any]:
        """Fetch a remote `/.well-known/agent.json` card and validate fail-closed."""
        url_err = _validate_agent_url(
            card_url, require_https=require_https, allow_loopback=allow_loopback, resolve_dns=True
        )
        if url_err:
            return {"valid": False, "decision": "deny", "sha256": "", "findings": [f"card_url:{url_err}"]}
        req = urllib.request.Request(card_url, headers={"Accept": "application/json"}, method="GET")
        try:
            card_obj = _read_bounded_http_json(
                req, url=card_url, allow_loopback=allow_loopback, timeout_s=timeout_s
            )
        except (OSError, ValueError, urllib.error.URLError, json.JSONDecodeError) as exc:
            return {
                "valid": False,
                "decision": "deny",
                "sha256": "",
                "findings": [f"fetch_agent_card_error:{type(exc).__name__}"],
            }
        return verify_a2a_agent_card(
            card_url,
            card_obj,
            pinned_sha256=pinned_sha256,
            require_https=require_https,
            allow_loopback=allow_loopback,
        )

    def send_task(
        self,
        endpoint_url: str,
        task_payload: Mapping[str, Any],
        *,
        session_id: str,
        target_agent_id: str,
        trusted_agent: bool = False,
        root_secret: Optional[bytes | str] = None,
        allowed_skills: Sequence[str] = (),
        ttl_s: float = 300.0,
        ifc_lattice: Optional[IFCTaintLattice] = None,
        require_https: bool = True,
        allow_loopback: bool = False,
        timeout_s: float = 15.0,
        dpop_seed32: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        """Screen outbound task, POST JSON-RPC `tasks/send`, and screen inbound result."""
        url_err = _validate_agent_url(
            endpoint_url, require_https=require_https, allow_loopback=allow_loopback, resolve_dns=True
        )
        if url_err:
            return {"allowed": False, "decision": "deny", "reason": f"endpoint_url:{url_err}", "response": None}

        prep = prepare_outbound_a2a_task(
            task_payload,
            session_id=session_id,
            target_agent_id=target_agent_id,
            trusted_agent=trusted_agent,
            root_secret=root_secret,
            allowed_skills=allowed_skills,
            ttl_s=ttl_s,
            ifc_lattice=ifc_lattice,
            dpop_seed32=dpop_seed32,
            target_url=endpoint_url,
        )
        if not prep.get("allowed"):
            return {**prep, "response": None}

        rpc_req = {
            "jsonrpc": "2.0",
            "id": prep["task_id"],
            "method": "tasks/send",
            "params": prep["forwarded_task"],
        }
        body = json.dumps(rpc_req, ensure_ascii=False).encode("utf-8")
        req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if prep.get("dpop_proof"):
            req_headers["DPoP"] = str(prep["dpop_proof"])
            if dpop_seed32 is not None:
                from .tls_spki_and_http_sig import sign_rfc9421_ed25519_request

                req_headers.update(
                    sign_rfc9421_ed25519_request(
                        dpop_seed32,
                        method="POST",
                        target_uri=endpoint_url,
                        body=body,
                        dpop_jwt=req_headers["DPoP"],
                    )
                )
        req = urllib.request.Request(
            endpoint_url,
            data=body,
            headers=req_headers,
            method="POST",
        )
        try:
            def deliver(_payload):
                return _read_bounded_http_json(
                    req, url=endpoint_url, allow_loopback=allow_loopback, timeout_s=timeout_s
                )
            if self.mission_dispatch is None:
                resp_obj = deliver(rpc_req)
            else:
                resp_obj = self.mission_dispatch("a2a", endpoint_url, rpc_req, deliver)
        except PermissionError:
            if self.mission_dispatch is None:
                raise
            return {"allowed": False, "decision": "deny", "reason": "mission_denied", "response": None}
        except urllib.error.HTTPError as exc:
            raw_err = exc.read(_MAX_A2A_HTTP_BYTES) if exc.fp else b""
            parsed_err: Any = None
            try:
                parsed_err = json.loads(raw_err.decode("utf-8", errors="replace")) if raw_err else None
            except json.JSONDecodeError:
                parsed_err = raw_err.decode("utf-8", errors="replace")[:512]
            return {
                "allowed": False,
                "decision": "deny",
                "reason": f"a2a_http_error:{exc.code}",
                "http_status": int(exc.code),
                "response": parsed_err,
            }
        except (OSError, ValueError, urllib.error.URLError, json.JSONDecodeError) as exc:
            return {
                "allowed": False,
                "decision": "deny",
                "reason": f"a2a_transport_error:{type(exc).__name__}",
                "response": None,
            }

        if "error" in resp_obj:
            return {
                "allowed": False,
                "decision": "deny",
                "reason": "a2a_remote_rpc_error",
                "task_id": prep["task_id"],
                "response": resp_obj,
            }

        result_obj = resp_obj.get("result")
        screened: Optional[Dict[str, Any]] = None
        if isinstance(result_obj, dict):
            screened = screen_inbound_a2a_artifact(
                result_obj,
                session_id=session_id,
                source_agent_id=target_agent_id,
                ifc_lattice=ifc_lattice,
            )
            resp_obj = dict(resp_obj, result=screened["sanitized"])
        return {
            "allowed": True,
            "decision": screened["decision"] if screened else "allow",
            "reason": "ok",
            "task_id": prep["task_id"],
            "response": resp_obj,
            "inbound_screen": screened,
        }


class A2ASecurityProxyServer:
    """Loopback-default HTTP server exposing `/health`, `/.well-known/agent.json`, and `POST /a2a`."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        agent_id: str = "aetheris-a2a-proxy",
        agent_card: Optional[Mapping[str, Any]] = None,
        root_secret: Optional[bytes | str] = None,
        upstream_url: Optional[str] = None,
        task_handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        allow_loopback_upstream: bool = True,
        require_https_upstream: bool = False,
        ifc_lattice: Optional[IFCTaintLattice] = None,
        require_verified_completion: bool = False,
        state_dir: Optional[Any] = None,
        require_http_signatures: bool = False,
        allowed_client_jkts: Optional[Sequence[str]] = None,
        trusted_federation_pubkeys: Optional[Sequence[str]] = None,
        quarantine_ledger: Optional[Any] = None,
        require_federated_envelope: bool = False,
    ) -> None:
        self.host = str(host or "127.0.0.1")
        self.port = int(port)
        self.agent_id = str(agent_id or "aetheris-a2a-proxy")
        self.trusted_federation_pubkeys: Optional[Tuple[str, ...]] = (
            tuple(str(k).strip().lower() for k in trusted_federation_pubkeys if str(k).strip())
            if trusted_federation_pubkeys is not None
            else None
        )
        self.quarantine_ledger = quarantine_ledger
        self.require_federated_envelope = bool(require_federated_envelope)
        self.agent_card = dict(agent_card) if isinstance(agent_card, Mapping) else None
        self.root_secret = root_secret
        self.upstream_url = str(upstream_url).strip() if upstream_url else None
        self.task_handler = task_handler
        self.allow_loopback_upstream = bool(allow_loopback_upstream)
        self.require_https_upstream = bool(require_https_upstream)
        self.ifc_lattice = ifc_lattice
        self.require_verified_completion = bool(require_verified_completion)
        self.state_dir = state_dir
        self.require_http_signatures: bool = bool(require_http_signatures)
        self.allowed_client_jkts: Optional[Tuple[str, ...]] = (
            tuple(str(j).strip() for j in allowed_client_jkts if str(j).strip())
            if allowed_client_jkts is not None
            else None
        )
        self._dpop_replay_window: Optional[Any] = None
        if self.require_http_signatures or self.allowed_client_jkts is not None:
            from pathlib import Path
            from .dpop_and_webhook_auth import DpopReplayWindow
            from .runtime_paths import get_state_dir

            rbase = Path(state_dir) if state_dir is not None else get_state_dir()
            self._dpop_replay_window = DpopReplayWindow(persist_path=rbase / "a2a_server_dpop_replay.json")
        self._client = A2AHTTPClient()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        parent = self

        class _A2AHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, payload: Mapping[str, Any]) -> None:
                from .localhost_daemon_shield import apply_zero_trust_response_headers

                raw = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
                self.send_response(int(code))
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                apply_zero_trust_response_headers(self)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                from .localhost_daemon_shield import enforce_localhost_http_request_shield

                shield = enforce_localhost_http_request_shield(
                    "GET",
                    self.headers,
                    bind_host=parent.host,
                    require_json_post=False,
                )
                if not shield["allowed"]:
                    self._send_json(shield["status"], {"error": shield["reason"]})
                    return
                path = urllib.parse.urlparse(self.path).path
                if path == "/health":
                    self._send_json(HTTPStatus.OK, {"status": "ok", "server": "aetheris-a2a-proxy"})
                    return
                if path == "/.well-known/agent.json":
                    if parent.agent_card is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "agent_card_not_configured"})
                        return
                    self._send_json(HTTPStatus.OK, parent.agent_card)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                from .localhost_daemon_shield import enforce_localhost_http_request_shield

                try:
                    _cl_a2a = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    _cl_a2a = 0
                shield = enforce_localhost_http_request_shield(
                    "POST",
                    self.headers,
                    bind_host=parent.host,
                    require_json_post=True,
                    content_length=max(0, _cl_a2a),
                )
                if not shield["allowed"]:
                    self._send_json(shield["status"], {"error": shield["reason"]})
                    return
                path = urllib.parse.urlparse(self.path).path
                if path != "/a2a":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                    return
                try:
                    content_len = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid Content-Length"}})
                    return
                if content_len < 0 or content_len > _MAX_A2A_HTTP_BYTES:
                    self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Payload too large"}})
                    return
                raw_body = self.rfile.read(content_len) if content_len > 0 else b""
                if parent.require_http_signatures or (
                    parent.allowed_client_jkts is not None
                    and (self.headers.get("Signature") or self.headers.get("DPoP"))
                ):
                    from .dpop_and_webhook_auth import verify_ed25519_dpop_proof
                    from .tls_spki_and_http_sig import verify_rfc9421_ed25519_request

                    host_hdr = str(
                        self.headers.get("Host")
                        or f"{parent.host}:{parent._httpd.server_address[1] if parent._httpd else parent.port}"
                    ).strip()
                    req_uri = f"http://{host_hdr}{self.path}"
                    dpop_hdr = str(self.headers.get("DPoP") or "").strip()
                    if not dpop_hdr:
                        self._send_json(HTTPStatus.UNAUTHORIZED, {"jsonrpc": "2.0", "id": None, "error": {"code": -32004, "message": "missing_required_dpop_header"}})
                        return
                    d_res = verify_ed25519_dpop_proof(
                        dpop_hdr,
                        expected_htm="POST",
                        expected_htu=req_uri,
                        replay_window=parent._dpop_replay_window,
                    )
                    if not d_res["valid"]:
                        self._send_json(HTTPStatus.UNAUTHORIZED, {"jsonrpc": "2.0", "id": None, "error": {"code": -32004, "message": f"invalid_dpop:{d_res['reason']}"}})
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
                        self._send_json(HTTPStatus.UNAUTHORIZED, {"jsonrpc": "2.0", "id": None, "error": {"code": -32004, "message": f"http_signature_invalid:{s_res['reason']}"}})
                        return
                from .json_desync_and_protocol_downgrade_shield import JsonStrictError, loads_strict_json

                try:
                    msg = loads_strict_json(raw_body) if raw_body else {}
                except JsonStrictError as jse:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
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
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
                    return
                if not isinstance(msg, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "JSON-RPC body must be an object"}})
                    return
                req_id = msg.get("id")
                method = str(msg.get("method") or "").strip()
                params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                if method != "tasks/send":
                    self._send_json(HTTPStatus.NOT_FOUND, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})
                    return

                meta = params.get("metadata") if isinstance(params.get("metadata"), Mapping) else {}
                if parent.root_secret:
                    del_env = meta.get("aetheris_delegation")
                    if not isinstance(del_env, Mapping):
                        self._send_json(HTTPStatus.FORBIDDEN, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32004, "message": "Missing required aetheris_delegation envelope"}})
                        return
                    v_del = verify_a2a_delegation_envelope(
                        del_env,
                        root_secret=parent.root_secret,
                        expected_agent_id=parent.agent_id,
                        requested_skill=str(meta.get("skill") or "").strip() or None,
                    )
                    if not v_del.get("valid"):
                        self._send_json(
                            HTTPStatus.FORBIDDEN,
                            {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32004, "message": f"Invalid delegation envelope: {v_del.get('reason')}", "data": v_del}},
                        )
                        return

                sid = str(params.get("sessionId") or params.get("id") or "a2a-proxy")
                # v0.43.0: Verify cross-node Ed25519 FederatedTrustEnvelope (metadata or header).
                _fed_env = meta.get("aetheris_trust_envelope")
                _fed_hdr = str(self.headers.get("X-Aetheris-Trust-Envelope") or "").strip()
                if not isinstance(_fed_env, Mapping) and _fed_hdr:
                    from .distributed_trust_fabric_and_quarantine_gossip import decode_envelope_header

                    _fed_env = decode_envelope_header(_fed_hdr)
                if isinstance(_fed_env, Mapping) or parent.require_federated_envelope:
                    from .distributed_trust_fabric_and_quarantine_gossip import (
                        get_default_quarantine_ledger,
                        verify_and_import_federated_envelope,
                    )

                    if not isinstance(_fed_env, Mapping) or not parent.trusted_federation_pubkeys:
                        self._send_json(
                            HTTPStatus.FORBIDDEN,
                            {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32004, "message": "invalid_or_missing_federated_trust_envelope"}},
                        )
                        return
                    _fed_res = verify_and_import_federated_envelope(
                        _fed_env,
                        expected_target_node_id=parent.agent_id,
                        trusted_pubkeys_hex=parent.trusted_federation_pubkeys,
                        ledger=parent.quarantine_ledger or get_default_quarantine_ledger(),
                        local_session_id=sid,
                    )
                    if not _fed_res.allowed:
                        self._send_json(
                            HTTPStatus.FORBIDDEN,
                            {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32004, "message": _fed_res.reason_code}},
                        )
                        return
                inbound_msg = params.get("message")
                if isinstance(inbound_msg, Mapping) and isinstance(inbound_msg.get("parts"), list):
                    in_chk = screen_inbound_a2a_artifact(
                        inbound_msg,
                        session_id=sid,
                        source_agent_id=str(meta.get("source_agent_id") or "remote-peer"),
                        ifc_lattice=parent.ifc_lattice,
                    )
                    if in_chk["decision"] != "allow":
                        self._send_json(
                            HTTPStatus.FORBIDDEN,
                            {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32005, "message": "Inbound A2A message quarantined", "data": in_chk}},
                        )
                        return

                if parent.task_handler is not None:
                    result = parent.task_handler(params)
                elif parent.upstream_url:
                    fwd = parent._client.send_task(
                        parent.upstream_url,
                        params,
                        session_id=sid,
                        target_agent_id=parent.agent_id,
                        ifc_lattice=parent.ifc_lattice,
                        require_https=parent.require_https_upstream,
                        allow_loopback=parent.allow_loopback_upstream,
                    )
                    if not fwd.get("allowed"):
                        self._send_json(
                            HTTPStatus.BAD_GATEWAY,
                            {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32006, "message": str(fwd.get("reason") or "upstream_failed"), "data": fwd}},
                        )
                        return
                    raw_resp = fwd.get("response") or {}
                    result = raw_resp.get("result") if isinstance(raw_resp, dict) and isinstance(raw_resp.get("result"), dict) else {}
                else:
                    self._send_json(
                        HTTPStatus.BAD_GATEWAY,
                        {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32006, "message": "No task_handler or upstream_url configured"}},
                    )
                    return

                if isinstance(result, dict):
                    out_chk = screen_inbound_a2a_artifact(
                        result,
                        session_id=sid,
                        source_agent_id=parent.agent_id,
                        ifc_lattice=parent.ifc_lattice,
                    )
                    result = out_chk["sanitized"]
                    if parent.require_verified_completion:
                        st_obj = result.get("status") if isinstance(result.get("status"), Mapping) else {}
                        st_state = str(st_obj.get("state") or result.get("state") or "").strip().lower()
                        if st_state in {"completed", "complete", "succeeded"}:
                            from .epistemic_runtime import EpistemicSessionLedger

                            txt_parts: List[str] = []
                            _extract_a2a_parts_strings(result, txt_parts)
                            ep_v = EpistemicSessionLedger(sid, state_dir=parent.state_dir).evaluate_completion(
                                claimed_success=True,
                                final_message="\n".join(txt_parts),
                                strict_override=True,
                            )
                            if ep_v.get("should_block"):
                                self._send_json(
                                    HTTPStatus.CONFLICT,
                                    {
                                        "jsonrpc": "2.0",
                                        "id": req_id,
                                        "error": {
                                            "code": -32007,
                                            "message": f"A2A completion handback blocked ({ep_v.get('reason')})",
                                            "data": ep_v,
                                        },
                                    },
                                )
                                return
                            result = {**result, "epistemic_completion": ep_v}
                self._send_json(HTTPStatus.OK, {"jsonrpc": "2.0", "id": req_id, "result": result})

        return _A2AHandler

    def start(self) -> int:
        """Start the HTTP server in a daemon thread and return the bound port."""
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        from .localhost_daemon_shield import configure_exclusive_loopback_server, is_loopback_bind_host

        class _Server(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        if is_loopback_bind_host(self.host):
            configure_exclusive_loopback_server(_Server)
        self._httpd = _Server((self.host, self.port), self._build_handler())
        bound_port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return bound_port

    def stop(self) -> None:
        """Gracefully shut down the HTTP server."""
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


__all__ = [
    "A2AHTTPClient",
    "A2ASecurityProxyServer",
    "canonical_agent_card_sha256",
    "mint_a2a_delegation_envelope",
    "prepare_outbound_a2a_task",
    "screen_inbound_a2a_artifact",
    "verify_a2a_agent_card",
    "verify_a2a_delegation_envelope",
]
