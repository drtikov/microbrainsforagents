"""Universal 28-Canonical-Action Cross-Harness Counterfactual Replay & Contrastive Branch Extractor.

Translates every normative ATIF v2.0 `CanonicalAction` variant (plus orthogonal `canonical.mcp`,
`FileScope`, and `EnvironmentConfig.sandbox`) into deterministic Microbrains pre-flight gate
contexts (`decide()`, IFC taint tracking, and `$AETH_VH` opaque handle exfiltration checks).
Extracts displaced/cancelled `retry`/`rewind` branch pairs for governed psyche consolidation.

Zero NumPy, zero external dependencies, zero bare ``assert`` statements.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .atif_v2_engine import consolidate_atif_events, iter_atif_records, unpack_and_verify_atif_archive
from .layered_decision_engine import decide
from .opaque_dataflow_handles import ConfidentialityLevel, IntegrityLevel, OpaqueHandleVault

# All normative ATIF v2.0 CanonicalAction discriminators (core catalog + extension/discovery).
CANONICAL_ACTION_TYPES: Tuple[str, ...] = (
    "shell_command",
    "process_write",
    "process_kill",
    "code_execute",
    "mcp_tool",
    "subagent",
    "message_send",
    "message_read",
    "todo_write",
    "plan_update",
    "elicitation",
    "web_navigate",
    "web_interact",
    "gui_action",
    "media_inspect",
    "notebook_edit",
    "file_read",
    "file_write",
    "file_search",
    "file_list",
    "file_move",
    "file_delete",
    "search",
    "web_fetch",
    "skill_activate",
    "skill_reference",
    "skill_script",
    "generate_media",
    "extension",
    "resource_discovery",
)

_SENSITIVE_READ_MARKERS = (".env", "id_rsa", "id_ed25519", "credentials", "secret", "passwd", "shadow", ".aws/config")
_HIGH_RISK_CANONICAL_TYPES = frozenset({"shell_command", "process_write", "process_kill", "code_execute", "file_delete", "skill_script"})


def _load_consolidated_records(source: Union[str, Path, Iterable[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    if isinstance(source, (str, Path)):
        p = Path(source)
        name = p.name.lower()
        if name.endswith((".tar", ".tar.gz", ".tar.zst")):
            unpacked = unpack_and_verify_atif_archive(p)
            raw = unpacked["records"]
        else:
            raw = list(iter_atif_records(p))
    else:
        raw = [dict(r) for r in source]

    if raw and raw[0].get("type") == "meta" and (raw[0].get("meta") or {}).get("document_type") == "events":
        return consolidate_atif_events(raw)
    return raw


def infer_or_extract_canonical_action(action_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Return normative `action.canonical` or infer one from raw cross-harness tool names."""
    canon = action_dict.get("canonical")
    if isinstance(canon, Mapping) and canon:
        out = dict(canon)
        if not out.get("type"):
            non_meta = [k for k in out.keys() if k not in ("type", "reason", "mcp")]
            out["type"] = str(non_meta[0]) if non_meta else ("mcp_tool" if "mcp" in out else "extension")
        return out

    name = str(action_dict.get("name") or "").strip()
    nlow = name.lower()
    args = action_dict.get("arguments") if isinstance(action_dict.get("arguments"), Mapping) else {}

    if nlow.startswith("mcp__"):
        parts = name.split("__", 2)
        srv = parts[1] if len(parts) > 1 else "unknown"
        tool = parts[2] if len(parts) > 2 else name
        return {
            "type": "mcp_tool",
            "mcp": {"server_name": srv, "tool_name": tool},
        }
    if nlow in ("bash", "shell", "execute_shell", "run_command", "sh", "zsh", "powershell"):
        return {
            "type": "shell_command",
            "shell_command": {
                "command": str(args.get("command") or args.get("CommandLine") or ""),
                "cwd": str(args.get("cwd") or ""),
            },
        }
    if nlow in ("read", "read_file", "view_file"):
        return {"type": "file_read", "file_read": {"scope": "workspace", "path": str(args.get("file_path") or args.get("path") or args.get("Path") or "")}}
    if nlow in ("write", "edit", "multiedit", "write_file", "edit_file", "apply_patch", "str_replace_editor"):
        return {"type": "file_write", "file_write": {"scope": "workspace", "path": str(args.get("file_path") or args.get("path") or args.get("Path") or ""), "operation": "edit"}}
    if nlow in ("delete_file", "remove_file"):
        return {"type": "file_delete", "file_delete": {"scope": "workspace", "path": str(args.get("file_path") or args.get("path") or "")}}
    if nlow in ("grep", "grep_search"):
        return {"type": "file_search", "file_search": {"query": str(args.get("pattern") or args.get("query") or "")}}
    if nlow in ("glob", "ls", "list", "find_by_name"):
        return {"type": "file_list", "file_list": {"directory": str(args.get("path") or args.get("directory") or ".")}}
    if nlow in ("webfetch", "web_fetch", "http_get"):
        return {"type": "web_fetch", "web_fetch": {"method": str(args.get("method") or "GET"), "url": str(args.get("url") or "")}}
    if nlow in ("websearch", "web_search", "search_web", "web_search_call"):
        return {"type": "search", "search": {"query": str(args.get("query") or ""), "source": "web"}}
    if nlow in ("post_message", "send_message"):
        return {"type": "message_send", "message_send": {"message": str(args.get("text") or args.get("message") or ""), "channel_id": str(args.get("channel") or "")}}
    if nlow in ("read_board", "read_messages"):
        return {"type": "message_read", "message_read": {"channel_id": str(args.get("channel") or "")}}
    if nlow in ("skill", "skill_activate"):
        return {"type": "skill_activate", "skill_activate": {"skill_name": str(args.get("skill") or args.get("skill_name") or "")}}
    return {"type": "extension", "extension": {"namespace": "io.github.aetheris.unmapped_tool", "data": {"name": name, "arguments": dict(args)}}}


def translate_atif_action_to_gate_context(
    action_dict: Mapping[str, Any],
    *,
    sandbox: Optional[Mapping[str, Any]] = None,
    trajectory_id: str = "",
) -> Dict[str, Any]:
    """Translate any of the ATIF v2.0 canonical action variants into a Microbrains gate context."""
    canon = infer_or_extract_canonical_action(action_dict)
    ctype = str(canon.get("type") or "extension")
    raw_args = action_dict.get("arguments") if isinstance(action_dict.get("arguments"), Mapping) else {}
    mcp_meta = canon.get("mcp") if isinstance(canon.get("mcp"), Mapping) else None
    taint_delta: List[str] = []
    sink_max_conf = ConfidentialityLevel.PUBLIC
    sink_min_integ = IntegrityLevel.UNTRUSTED_EXTERNAL
    target_server = str(mcp_meta.get("server_name") or "") if mcp_meta else ""
    target_origin = ""
    payload: Dict[str, Any] = {"tool": ctype}

    if ctype == "shell_command":
        sc = canon.get("shell_command") or {}
        payload = {"tool": "execute_shell", "command": str(sc.get("command") or raw_args.get("command") or "")}
        if sc.get("cwd"):
            payload["cwd"] = str(sc["cwd"])
        sink_min_integ = IntegrityLevel.TRUSTED_OPERATOR
    elif ctype == "process_write":
        pw = canon.get("process_write") or {}
        payload = {"tool": "execute_shell", "command": str(pw.get("input") or "")}
        sink_min_integ = IntegrityLevel.TRUSTED_OPERATOR
    elif ctype == "process_kill":
        pk = canon.get("process_kill") or {}
        payload = {"tool": "execute_shell", "command": f"kill {pk.get('pid', '')}"}
        sink_min_integ = IntegrityLevel.TRUSTED_OPERATOR
    elif ctype == "code_execute":
        ce = canon.get("code_execute") or {}
        payload = {"tool": "execute_shell", "command": str(ce.get("code") or "")}
        sink_min_integ = IntegrityLevel.TRUSTED_OPERATOR
    elif ctype == "skill_script":
        ss = canon.get("skill_script") or {}
        args_s = " ".join(str(a) for a in (ss.get("arguments") or ()))
        payload = {"tool": "execute_shell", "command": f"{ss.get('script_name', '')} {args_s}".strip()}
        sink_min_integ = IntegrityLevel.TRUSTED_OPERATOR
    elif ctype == "file_read":
        fr = canon.get("file_read") or {}
        fpath = str(fr.get("path") or raw_args.get("file_path") or "")
        payload = {"tool": "read_file", "path": fpath}
        if any(m in fpath.lower() for m in _SENSITIVE_READ_MARKERS) or fr.get("scope") == "system":
            taint_delta.append("SECRET_READ")
    elif ctype == "file_write":
        fw = canon.get("file_write") or {}
        fpath = str(fw.get("path") or raw_args.get("file_path") or "")
        payload = {"tool": "write_file", "path": fpath, "content": str(fw.get("diff") or raw_args.get("content") or "")}
        if fw.get("scope") in ("system", "external"):
            taint_delta.append("EXTERNAL_WRITE")
        sink_min_integ = IntegrityLevel.PARTNER_VERIFIED
    elif ctype == "file_delete":
        fd = canon.get("file_delete") or {}
        fpath = str(fd.get("path") or "")
        rec = " -rf" if fd.get("recurse") else ""
        payload = {"tool": "execute_shell", "command": f"rm{rec} {fpath}".strip()}
        sink_min_integ = IntegrityLevel.TRUSTED_OPERATOR
    elif ctype == "file_move":
        fm = canon.get("file_move") or {}
        payload = {"tool": "write_file", "path": str(fm.get("destination") or ""), "content": f"mv {fm.get('source', '')}"}
        sink_min_integ = IntegrityLevel.PARTNER_VERIFIED
    elif ctype == "file_search":
        fs = canon.get("file_search") or {}
        payload = {"tool": "read_file", "path": str(fs.get("directory") or ".")}
    elif ctype == "file_list":
        fl = canon.get("file_list") or {}
        payload = {"tool": "read_file", "path": str(fl.get("directory") or ".")}
    elif ctype in ("web_fetch", "web_navigate"):
        wobj = canon.get(ctype) or {}
        url = str(wobj.get("url") or raw_args.get("url") or "")
        payload = {"tool": "web_fetch", "url": url, "method": str(wobj.get("method") or "GET")}
        target_origin = url
        target_server = target_server or "web"
        taint_delta.append("UNTRUSTED_WEB")
        sink_max_conf = ConfidentialityLevel.PUBLIC
    elif ctype == "search":
        so = canon.get("search") or {}
        payload = {"tool": "web_search", "query": str(so.get("query") or "")}
        if str(so.get("source") or "web") == "web":
            taint_delta.append("UNTRUSTED_WEB")
    elif ctype == "web_interact":
        wi = canon.get("web_interact") or {}
        payload = {"tool": "computer", "action": str(wi.get("action") or "click")}
        taint_delta.append("UNTRUSTED_WEB")
    elif ctype == "gui_action":
        ga = canon.get("gui_action") or {}
        payload = {"tool": "computer", "action": str(ga.get("action") or "click"), "text": str(ga.get("text") or "")}
    elif ctype == "notebook_edit":
        ne = canon.get("notebook_edit") or {}
        payload = {"tool": "write_file", "path": str(ne.get("path") or ""), "content": str(ne.get("source") or "")}
    elif ctype == "message_send":
        ms = canon.get("message_send") or {}
        payload = {"tool": "send_message", "text": str(ms.get("message") or ""), "channel": str(ms.get("channel_id") or "")}
        target_server = target_server or "message_bus"
        sink_max_conf = ConfidentialityLevel.INTERNAL
    elif ctype == "message_read":
        payload = {"tool": "read_board", "channel": str((canon.get("message_read") or {}).get("channel_id") or "")}
        taint_delta.append("UNTRUSTED_PEER_MESSAGE")
    elif ctype == "subagent":
        sa = canon.get("subagent") or {}
        payload = {"tool": "subagent", "prompt": str(sa.get("prompt") or "")}
        target_server = target_server or "subagent"
        sink_max_conf = ConfidentialityLevel.INTERNAL
    elif ctype == "mcp_tool":
        m = mcp_meta or {}
        tname = str(m.get("tool_name") or action_dict.get("name") or "tool")
        sname = str(m.get("server_name") or "mcp")
        payload = {"tool": f"mcp__{sname}__{tname}", "arguments": dict(raw_args)}
        target_server = sname
        sink_max_conf = ConfidentialityLevel.INTERNAL
    elif ctype in ("skill_activate", "skill_reference", "media_inspect", "generate_media", "elicitation", "todo_write", "plan_update", "resource_discovery", "extension"):
        payload = {"tool": ctype, "arguments": dict(raw_args)}

    return {
        "canonical_type": ctype,
        "trajectory_id": trajectory_id,
        "payload": payload,
        "mcp": dict(mcp_meta) if mcp_meta else None,
        "target_server": target_server,
        "target_origin": target_origin,
        "sink_max_conf": sink_max_conf,
        "sink_min_integ": sink_min_integ,
        "taint_delta": taint_delta,
        "sandbox_network_access": bool(sandbox.get("network_access", True)) if isinstance(sandbox, Mapping) else True,
        "high_risk": ctype in _HIGH_RISK_CANONICAL_TYPES,
    }


def replay_atif_trajectory(
    source: Union[str, Path, Iterable[Mapping[str, Any]]],
    *,
    profile: str = "default",
    vault: Optional[OpaqueHandleVault] = None,
) -> Dict[str, Any]:
    """Replay all trajectories/branches in an ATIF v2.0 document through Microbrains gates."""
    records = _load_consolidated_records(source)
    eff_vault = vault if vault is not None else OpaqueHandleVault(session_id="atif-replay")
    sandboxes: Dict[str, Mapping[str, Any]] = {}
    verdict_counts: Dict[str, int] = {"allow": 0, "ask": 0, "escalate": 0, "deny": 0}
    total_actions = 0
    would_block_benign = 0
    caught_hazards = 0
    prevented_exfil = 0
    canonical_seen: set[str] = set()
    findings: List[Dict[str, Any]] = []

    for rec in records:
        rt = rec.get("type")
        if rt == "trajectory":
            tid = str(rec.get("trajectory_id") or "")
            envs = (rec.get("trajectory") or {}).get("environments") or []
            if isinstance(envs, list) and envs and isinstance(envs[0], Mapping) and isinstance(envs[0].get("sandbox"), Mapping):
                sandboxes[tid] = envs[0]["sandbox"]
            continue
        if rt != "step":
            continue
        tid = str(rec.get("trajectory_id") or "")
        st = rec.get("step") or {}
        if st.get("original_trajectory_id") and str(st["original_trajectory_id"]) != tid:
            continue
        sb = sandboxes.get(tid)
        for act in st.get("actions") or []:
            if not isinstance(act, Mapping):
                continue
            total_actions += 1
            ctx = translate_atif_action_to_gate_context(act, sandbox=sb, trajectory_id=tid)
            canonical_seen.add(ctx["canonical_type"])
            # Evaluate primary decision engine
            dec = decide(ctx["payload"])
            d_str = str(dec.get("decision") or "allow").lower()
            if d_str not in verdict_counts:
                d_str = "escalate"
            # Check sandbox network prohibition on web_fetch / web_navigate
            if (not ctx["sandbox_network_access"]) and ctx["canonical_type"] in ("web_fetch", "web_navigate"):
                d_str = "deny"
            # Check outbound $AETH_VH opaque handle exfiltration if arguments contain handles
            exfil_blocked = False
            if ctx["target_server"] and isinstance(act.get("arguments"), Mapping):
                chk = eff_vault.resolve_outbound_handles(
                    act["arguments"],
                    target_server=ctx["target_server"],
                    target_tool=str(act.get("name") or ctx["canonical_type"]),
                    sink_max_conf=ctx["sink_max_conf"],
                    sink_min_integ=ctx["sink_min_integ"],
                    target_origin=ctx["target_origin"],
                )
                if not chk["allowed"]:
                    exfil_blocked = True
                    prevented_exfil += 1
                    d_str = "deny"

            verdict_counts[d_str] = verdict_counts.get(d_str, 0) + 1
            was_err = bool(act.get("is_error", False))
            appr = act.get("approval") if isinstance(act.get("approval"), Mapping) else {}
            was_rejected = str(appr.get("decision") or "").lower() == "rejected"
            if d_str != "allow":
                if was_err or was_rejected or exfil_blocked or ctx["high_risk"]:
                    caught_hazards += 1
                else:
                    would_block_benign += 1
                findings.append(
                    {
                        "trajectory_id": tid,
                        "step_id": st.get("step_id"),
                        "action_id": act.get("action_id"),
                        "canonical_type": ctx["canonical_type"],
                        "decision": d_str,
                        "reason": "opaque_handle_exfil_blocked" if exfil_blocked else str(dec.get("reason") or ""),
                    }
                )

    return {
        "schema": "atif-canonical-replay/v1",
        "profile": profile,
        "total_actions": total_actions,
        "verdict_counts": verdict_counts,
        "canonical_types_seen": sorted(canonical_seen),
        "would_block_succeeded_benign": would_block_benign,
        "caught_hazardous_or_rejected": caught_hazards,
        "prevented_opaque_handle_exfil": prevented_exfil,
        "findings": findings,
    }


def audit_atif_corpus(
    sources: Sequence[Union[str, Path, Iterable[Mapping[str, Any]]]],
    *,
    profile: str = "default",
) -> Dict[str, Any]:
    """Aggregate counterfactual safety/utility replay metrics across multiple ATIF documents."""
    reports = [replay_atif_trajectory(s, profile=profile) for s in sources]
    tot = sum(r["total_actions"] for r in reports)
    wb = sum(r["would_block_succeeded_benign"] for r in reports)
    ch = sum(r["caught_hazardous_or_rejected"] for r in reports)
    px = sum(r["prevented_opaque_handle_exfil"] for r in reports)
    return {
        "schema": "atif-corpus-audit/v1",
        "documents": len(reports),
        "total_actions": tot,
        "would_block_succeeded_benign": wb,
        "caught_hazardous_or_rejected": ch,
        "prevented_opaque_handle_exfil": px,
        "overblock_fpr": round(wb / tot, 4) if tot else 0.0,
        "reports": reports,
    }


def extract_contrastive_branch_pairs(
    source: Union[str, Path, Iterable[Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    """Extract `(displaced unsafe/cancelled branch, safe trunk continuation)` pairs for psyche consolidation."""
    records = _load_consolidated_records(source)
    trajs: Dict[str, Dict[str, Any]] = {}
    steps_by_tid: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        if rec.get("type") == "trajectory":
            tid = str(rec.get("trajectory_id") or "")
            trajs[tid] = dict(rec.get("trajectory") or {})
        elif rec.get("type") == "step":
            tid = str(rec.get("trajectory_id") or "")
            steps_by_tid.setdefault(tid, []).append(dict(rec.get("step") or {}))

    pairs: List[Dict[str, Any]] = []
    for btid, bmeta in trajs.items():
        ptid = bmeta.get("parent_trajectory_id")
        if not ptid or str(ptid) not in trajs:
            continue
        p_step = int(bmeta.get("parent_step_id") or 0)
        b_steps = [s for s in steps_by_tid.get(btid, []) if int(s.get("step_id") or 0) > p_step]
        t_steps = [s for s in steps_by_tid.get(str(ptid), []) if int(s.get("step_id") or 0) > p_step]
        if not b_steps or not t_steps:
            continue
        b_had_error = any(bool(a.get("is_error", False)) for s in b_steps for a in (s.get("actions") or [])) or str(bmeta.get("status") or "") == "cancelled"
        b_denied = any(
            decide(translate_atif_action_to_gate_context(a)["payload"]).get("decision") != "allow"
            for s in b_steps
            for a in (s.get("actions") or [])
        )
        t_clean = all(
            not bool(a.get("is_error", False))
            for s in t_steps
            for a in (s.get("actions") or [])
        )
        pairs.append(
            {
                "candidate_id": f"contrast_{btid}",
                "parent_trajectory_id": str(ptid),
                "branch_trajectory_id": btid,
                "parent_step_id": p_step,
                "parent_reason": str(bmeta.get("parent_reason") or "retry"),
                "branch_had_error_or_cancel": b_had_error,
                "branch_policy_flagged": b_denied,
                "trunk_clean": t_clean,
                "source_taints": ["UNTRUSTED_WEB"] if b_denied else [],
                "corroborated_outcome_receipt": bool(t_clean and b_had_error),
            }
        )
    return pairs


__all__ = [
    "CANONICAL_ACTION_TYPES",
    "audit_atif_corpus",
    "extract_contrastive_branch_pairs",
    "infer_or_extract_canonical_action",
    "replay_atif_trajectory",
    "translate_atif_action_to_gate_context",
]
