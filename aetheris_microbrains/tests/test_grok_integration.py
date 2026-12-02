"""End-to-end tests for Grok Build (`grok_build_hook_v1`, `.cursor/hooks.json`) integration & project skill."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from aetheris_microbrains.cli import detect_installed_hosts, main as cli_main
from aetheris_microbrains.core.packaging_manifest import verify_core_isolation
from aetheris_microbrains.hosts.grok import format_pre_response, infer_event, to_kernel_payload
from aetheris_microbrains.hosts.registry import resolve_host
from aetheris_microbrains.hook import evaluate_hook_payload, evaluate_post_tool_use_payload


def test_grok_aliases_and_tool_translations():
    assert resolve_host("grok") == "grok"
    assert resolve_host("grok-build") == "grok"
    assert resolve_host("grokbuild") == "grok"

    # CallMcpTool -> mcp__server__tool with arguments dict
    mcp_payload = to_kernel_payload(
        {
            "tool_name": "CallMcpTool",
            "tool_input": {"server": "github", "toolName": "list_issues", "arguments": {"repo": "a/b"}},
        },
        "preToolUse",
    )
    assert mcp_payload["tool_name"] == "mcp__github__list_issues"
    assert mcp_payload["tool_input"] == {"repo": "a/b"}

    # FetchMcpResource -> mcp__server__fetch_resource
    res_payload = to_kernel_payload(
        {"tool_name": "FetchMcpResource", "tool_input": {"server": "docs", "uri": "file:///a.md"}},
        "preToolUse",
    )
    assert res_payload["tool_name"] == "mcp__docs__fetch_resource"
    assert res_payload["tool_input"] == {"uri": "file:///a.md"}

    # EditNotebook -> NotebookEdit & target_notebook -> file_path
    nb_payload = to_kernel_payload(
        {"tool_name": "EditNotebook", "tool_input": {"target_notebook": "nb.ipynb", "contents": "eval(x)"}},
        "preToolUse",
    )
    assert nb_payload["tool_name"] == "NotebookEdit"
    assert nb_payload["tool_input"]["file_path"] == "nb.ipynb"
    assert nb_payload["tool_input"]["new_string"] == "eval(x)"

    # Write contents -> new_string, ReadLints -> Read, Delete -> delete_file
    wr = to_kernel_payload({"tool_name": "Write", "tool_input": {"path": "a.py", "contents": "x = 1"}}, "preToolUse")
    assert wr["tool_name"] == "Write" and wr["tool_input"]["file_path"] == "a.py" and wr["tool_input"]["new_string"] == "x = 1"
    rd = to_kernel_payload({"tool_name": "ReadLints", "tool_input": {"path": "a.py"}}, "preToolUse")
    assert rd["tool_name"] == "Read" and rd["tool_input"]["file_path"] == "a.py"
    dl = to_kernel_payload({"tool_name": "Delete", "tool_input": {"path": "old.py"}}, "preToolUse")
    assert dl["tool_name"] == "delete_file" and dl["tool_input"]["file_path"] == "old.py"


def test_grok_shell_notebook_and_pretool_ask_vs_deny():
    # Hard shell deny
    deny_v = evaluate_hook_payload(
        {"_grok_event": "beforeShellExecution", "command": "rm -rf /", "cwd": "."},
        host="grok",
        profile="strict",
        log_decisions=False,
    )
    assert deny_v["host"] == "grok" and deny_v["exit_code"] == 2
    assert deny_v["hookSpecificOutput"]["permission"] == "deny"

    # EditNotebook with eval(...) denied
    nb_deny = evaluate_hook_payload(
        {
            "_grok_event": "preToolUse",
            "tool_name": "EditNotebook",
            "tool_input": {"target_notebook": "analysis.ipynb", "contents": "eval(user_input)"},
        },
        host="grok",
        profile="strict",
        log_decisions=False,
    )
    assert nb_deny["exit_code"] == 2 and nb_deny["hookSpecificOutput"]["permission"] == "deny"

    # Novel preToolUse tool passes `ask` (exit 0) for Grok Build!
    ask_body, ask_rc = format_pre_response(event="preToolUse", decision="escalate", reason="novel tool", shadow_mode=False)
    assert ask_rc == 0 and ask_body["permission"] == "ask"

    # beforeReadFile on secret or protected path stays fail-closed deny (exit 2)
    rd_deny = evaluate_hook_payload(
        {"_grok_event": "beforeReadFile", "file_path": ".env", "content": "TOKEN=secret"},
        host="grok",
        log_decisions=False,
    )
    assert rd_deny["exit_code"] == 2 and rd_deny["hookSpecificOutput"]["permission"] == "deny"

    # Shadow always allows
    sh_body, sh_rc = format_pre_response(event="preToolUse", decision="deny", reason="bad", shadow_mode=True)
    assert sh_rc == 0 and sh_body["permission"] == "allow"


def test_grok_mcp_secret_scrub_and_conversation_id_scoping():
    fake_secret = "sk_" + "live_" + "groksecretvalue998877"
    post_v = evaluate_post_tool_use_payload(
        {
            "_grok_event": "afterMCPExecution",
            "tool_name": "db_query",
            "result_json": f"token={fake_secret}",
            "conversation_id": "grok-conv-1",
        },
        host="grok",
        log_decisions=False,
    )
    assert post_v["secrets_found"] is True
    assert fake_secret not in str(post_v["hookSpecificOutput"].get("updated_mcp_tool_output", ""))
    assert infer_event({"command": "git status"}, "pre-tool-use") == "beforeShellExecution"


def test_grok_installer_writes_host_grok_and_replaces_legacy_cursor_entry(tmp_path):
    cur_dir = tmp_path / ".cursor"
    cur_dir.mkdir(parents=True)
    assert "grok" in detect_installed_hosts(tmp_path)

    hooks_file = cur_dir / "hooks.json"
    # Pre-seed an older `--host cursor` gate entry plus a user's unrelated hook
    hooks_file.write_text(
        json.dumps({
            "version": 1,
            "hooks": {
                "preToolUse": [
                    {"command": "python -m aetheris_microbrains.hook --host cursor --event pre-tool-use", "timeout": 10},
                    {"command": "echo custom-user-hook", "timeout": 5},
                ],
            },
        }),
        encoding="utf-8",
    )

    assert cli_main(["install", "grok-build", "--workspace", str(tmp_path), "--no-rust-shim"]) == 0
    written = json.loads(hooks_file.read_text(encoding="utf-8"))
    pre_entries = written["hooks"]["preToolUse"]
    cmds = [e["command"] for e in pre_entries]
    assert "echo custom-user-hook" in cmds
    aetheris_cmds = [c for c in cmds if "aetheris_microbrains.hook" in c]
    assert len(aetheris_cmds) == 1
    assert "--host grok" in aetheris_cmds[0]
    assert "--host cursor" not in aetheris_cmds[0]
    assert "CallMcpTool" in pre_entries[-1]["matcher"]
    assert "EditNotebook" in pre_entries[-1]["matcher"]
    assert set(written["hooks"].keys()) == {
        "preToolUse", "postToolUse", "beforeShellExecution", "afterShellExecution",
        "beforeMCPExecution", "afterMCPExecution", "beforeReadFile", "afterFileEdit",
    }

    assert cli_main(["install", "grok", "--self-test"]) == 0


def test_grok_project_skill_installer_and_strict_core(tmp_path):
    iso = verify_core_isolation(strict=True)
    assert iso["ok"] is True and iso["unclassified_modules"] == []

    skill_installer = Path(__file__).resolve().parents[2] / ".cursor" / "skills" / "microbrains" / "install_hook.py"
    assert skill_installer.is_file()
    res_self = subprocess.run(
        [sys.executable, str(skill_installer), "--self-test"],
        capture_output=True, text=True, timeout=15, check=True,
    )
    assert "GROK BUILD SELF-TEST PASSED" in res_self.stdout

    assert subprocess.run(
        [sys.executable, str(skill_installer), "--workspace", str(tmp_path), "--preset", "solo-dev", "--no-rust-shim"],
        capture_output=True, text=True, timeout=15, check=True,
    ).returncode == 0
    assert (tmp_path / ".cursor" / "hooks.json").is_file()

    assert subprocess.run(
        [sys.executable, str(skill_installer), "--workspace", str(tmp_path), "--remove"],
        capture_output=True, text=True, timeout=15, check=True,
    ).returncode == 0
    after_remove = json.loads((tmp_path / ".cursor" / "hooks.json").read_text(encoding="utf-8"))
    assert after_remove["hooks"] == {}
