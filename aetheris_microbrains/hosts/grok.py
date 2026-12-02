"""Native Grok Build (`grok_build_hook_v1`, `.cursor/hooks.json` schema v1)
payload normalization and response formatting (stdlib-only).
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Tuple

_EVENT_ALIASES: Dict[str, str] = {
    "before-shell": "beforeShellExecution",
    "beforeshellexecution": "beforeShellExecution",
    "after-shell": "afterShellExecution",
    "aftershellexecution": "afterShellExecution",
    "before-mcp": "beforeMCPExecution",
    "beforemcpexecution": "beforeMCPExecution",
    "after-mcp": "afterMCPExecution",
    "aftermcpexecution": "afterMCPExecution",
    "before-read": "beforeReadFile",
    "beforereadfile": "beforeReadFile",
    "beforetabfileread": "beforeTabFileRead",
    "after-file-edit": "afterFileEdit",
    "afterfileedit": "afterFileEdit",
    "pre-tool-use": "preToolUse",
    "pretooluse": "preToolUse",
    "post-tool-use": "postToolUse",
    "posttooluse": "postToolUse",
}


def infer_event(payload: Dict[str, Any], cli_event: str = "pre-tool-use") -> str:
    """Infer the canonical Grok Build / hooks.json v1 event name from payload or CLI flag."""
    raw_cli = str(cli_event or "pre-tool-use").strip()
    cli_low = raw_cli.lower()
    if cli_low in _EVENT_ALIASES and cli_low not in {"pre-tool-use", "post-tool-use"}:
        return _EVENT_ALIASES[cli_low]

    name = str(payload.get("hook_event_name") or "").strip()
    if name:
        return _EVENT_ALIASES.get(name.lower(), name)

    if "command" in payload and "tool_name" not in payload and "file_path" not in payload:
        return "afterShellExecution" if cli_low == "post-tool-use" else "beforeShellExecution"
    if "file_path" in payload and "content" in payload:
        return "beforeReadFile"
    if "file_path" in payload and "edits" in payload:
        return "afterFileEdit"
    return _EVENT_ALIASES.get(cli_low, raw_cli)


def _normalize_path_field(inp: Dict[str, Any]) -> None:
    if not inp.get("file_path") and inp.get("path"):
        inp["file_path"] = inp["path"]


def to_kernel_payload(payload: Dict[str, Any], event: str) -> Dict[str, Any]:
    """Translate Grok Build hook JSON onto Microbrains' pre/post hook schema."""
    out = dict(payload)
    if not out.get("session_id"):
        out["session_id"] = out.get("conversation_id") or out.get("conversationId") or ""

    event_l = str(event or "").strip().lower()
    if event_l in {"beforeshellexecution", "aftershellexecution"}:
        cmd = payload.get("command") or ""
        out["tool_name"] = "Shell"
        out["tool_input"] = {"command": cmd, "working_directory": payload.get("cwd")}
        if event_l.startswith("after"):
            out["tool_output"] = payload.get("output") or payload.get("tool_output") or ""
        return out

    if event_l in {"beforereadfile", "beforetabfileread"}:
        out["tool_name"] = "Read"
        out["tool_input"] = {"file_path": payload.get("file_path") or payload.get("path")}
        if "content" in payload:
            out["file_content"] = payload.get("content")
        return out

    if event_l == "afterfileedit":
        edits = payload.get("edits") or []
        first = edits[0] if isinstance(edits, list) and edits else {}
        out["tool_name"] = "Write"
        out["tool_input"] = {
            "file_path": payload.get("file_path") or payload.get("path"),
            "old_string": first.get("old_string", "") if isinstance(first, dict) else "",
            "new_string": first.get("new_string", "") if isinstance(first, dict) else "",
        }
        return out

    if event_l in {"beforemcpexecution", "aftermcpexecution"}:
        name = str(payload.get("tool_name") or "")
        if not name.startswith("MCP:"):
            name = f"MCP:{name}"
        raw_in = payload.get("tool_input")
        if isinstance(raw_in, str):
            try:
                raw_in = json.loads(raw_in)
            except json.JSONDecodeError:
                raw_in = {"_raw": raw_in}
        out["tool_name"] = name
        out["tool_input"] = raw_in if isinstance(raw_in, dict) else {}
        if event_l.startswith("after"):
            out["tool_output"] = payload.get("result_json") or payload.get("tool_output") or ""
        return out

    raw_inp = payload.get("tool_input")
    if isinstance(raw_inp, str):
        try:
            raw_inp = json.loads(raw_inp)
        except json.JSONDecodeError:
            raw_inp = {"_raw": raw_inp}
    inp = dict(raw_inp) if isinstance(raw_inp, dict) else (
        {"command": payload.get("command")} if payload.get("command") else {}
    )

    t = str(payload.get("tool_name") or "")
    t_low = t.lower()
    if t_low == "shell":
        out["tool_name"] = "Bash"
        if not inp.get("command") and payload.get("command"):
            inp["command"] = payload.get("command")
    elif t_low in {"write", "writefile"}:
        out["tool_name"] = "Write"
        _normalize_path_field(inp)
        if "contents" in inp and "new_string" not in inp and "content" not in inp:
            inp["new_string"] = inp["contents"]
    elif t_low in {"edit", "editfile", "strreplace", "str_replace", "search_replace"}:
        out["tool_name"] = "Edit"
        _normalize_path_field(inp)
    elif t_low in {"editnotebook", "edit_notebook", "notebookedit"}:
        out["tool_name"] = "NotebookEdit"
        if not inp.get("file_path") and inp.get("target_notebook"):
            inp["file_path"] = inp["target_notebook"]
        _normalize_path_field(inp)
        if "new_string" not in inp:
            for alt_key in ("new_source", "cell_content", "contents", "content"):
                if alt_key in inp:
                    inp["new_string"] = inp[alt_key]
                    break
    elif t_low in {"read", "readfile", "readlints", "read_lints"}:
        out["tool_name"] = "Read"
        _normalize_path_field(inp)
    elif t_low in {"ls", "listdir", "list_dir", "glob", "filesearch"}:
        out["tool_name"] = "Glob"
    elif t_low in {"grep", "ripgrep", "semanticsearch", "semantic_search", "codebasesearch", "codebase_search"}:
        out["tool_name"] = "Grep"
    elif t_low in {"delete", "deletefile", "delete_file"}:
        out["tool_name"] = "delete_file"
        _normalize_path_field(inp)
    elif t_low == "callmcptool":
        server = str(inp.get("server") or "mcp").replace(":", "_").replace("/", "_")
        tool_name = str(inp.get("toolName") or inp.get("tool_name") or "tool").replace(":", "_").replace("/", "_")
        out["tool_name"] = f"mcp__{server}__{tool_name}"
        args = inp.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_raw": args}
        inp = dict(args) if isinstance(args, dict) else {}
    elif t_low == "fetchmcpresource":
        server = str(inp.get("server") or "mcp").replace(":", "_").replace("/", "_")
        out["tool_name"] = f"mcp__{server}__fetch_resource"
        inp = {
            k: v for k, v in (
                ("uri", inp.get("uri")),
                ("downloadPath", inp.get("downloadPath")),
            ) if v is not None
        }
    elif t.startswith("MCP:"):
        out["tool_name"] = "mcp__" + t[4:].replace(":", "__").replace("/", "__")

    out["tool_input"] = inp
    return out


def format_pre_response(
    *,
    event: str,
    decision: str,
    reason: str,
    updated_input: Optional[Dict[str, Any]] = None,
    shadow_mode: bool = False,
) -> Tuple[Dict[str, Any], int]:
    """Emit Grok Build stdout JSON (`permission: ask` allowed on preToolUse, beforeShellExecution, beforeMCPExecution)."""
    if shadow_mode:
        return {"permission": "allow"}, 0

    event_l = str(event or "").strip().lower()
    # Grok Build supports `ask` on preToolUse, beforeShellExecution, and beforeMCPExecution;
    # beforeReadFile remains fail-closed (`deny`).
    ask_ok = event_l in {"pretooluse", "beforeshellexecution", "beforemcpexecution"}
    if decision == "allow":
        perm, code = "allow", 0
    elif decision == "deny":
        perm, code = "deny", 2
    elif ask_ok:
        perm, code = "ask", 0
    else:
        perm, code = "deny", 2

    hso: Dict[str, Any] = {
        "hookEventName": "PreToolUse",
        "permissionDecision": perm,
        "permissionDecisionReason": reason,
    }
    body: Dict[str, Any] = {
        "permission": perm,
        "hookSpecificOutput": hso,
    }
    if perm != "allow":
        body["user_message"] = reason
        body["agent_message"] = reason
    if updated_input and perm == "allow" and event_l == "pretooluse":
        body["updated_input"] = updated_input
        hso["updatedInput"] = updated_input
    return body, code


def format_post_response(
    *,
    additional_context: Optional[str],
    redacted: Optional[str],
) -> Dict[str, Any]:
    """Emit Grok Build PostToolUse / after* output with optional scrubbing fields."""
    out: Dict[str, Any] = {}
    if additional_context:
        hso: Dict[str, Any] = {
            "hookEventName": "PostToolUse",
            "additionalContext": additional_context,
        }
        out["additional_context"] = additional_context
        out["hookSpecificOutput"] = hso
        if redacted is not None:
            out["updated_mcp_tool_output"] = redacted
            hso["updatedMCPToolOutput"] = redacted
            hso["updatedToolOutput"] = redacted
    return out
