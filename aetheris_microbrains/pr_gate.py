"""CI/CD Pre-Merge PR Security Gate & SARIF 2.1.0 Reporter (`aetheris-pr-gate`, stdlib-only).

Inspects unified diffs (`git diff` or `--diff-file`) or repository file paths for:
  - Protected path modifications (`.env`, `.ssh/`, `.git/hooks/`, credentials)
  - Python AST & multi-language security sinks (JS/TS, Go, Rust, SQL, Terraform, Dockerfile)
  - Hardcoded / concatenated secrets
  - Deferred-execution supply-chain hazards (`package.json` `postinstall`, GitHub Actions, `conftest.py`, `*.pth`)
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .core.ast_inspector import analyze_code_diff
from .core.policy_paths import PolicyConfig, is_protected_path
from .core.shell_inspector import analyze_shell_command
from .core.mcp_security import detect_prompt_injection, scan_mcp_tools

_SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv", "venv", "target", ".pytest_cache"})
_BINARY_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2", ".pdf", ".zip", ".exe", ".dll", ".pyd", ".so", ".npz"})
_SKILL_MD_NAMES = frozenset({"skill.md", "agents.md", "claude.md"})
_MANIFEST_JSON_NAMES = frozenset({".mcp.json", "mcp.json", "hooks.json"})
_HIDDEN_UNICODE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\U000e0000-\U000e007f]")


def split_unified_diff_by_file(diff_text: str) -> List[Tuple[str, str]]:
    """Split a multi-file `git diff` string into `(file_path, diff_chunk)` pairs."""
    lines = str(diff_text or "").splitlines(keepends=True)
    chunks: List[Tuple[str, str]] = []
    cur_path: Optional[str] = None
    cur_lines: List[str] = []

    def _flush() -> None:
        if cur_path and cur_path != "/dev/null" and cur_lines:
            chunks.append((cur_path, "".join(cur_lines)))

    for ln in lines:
        if ln.startswith("diff --git "):
            _flush()
            cur_lines = [ln]
            m = re.match(r"^diff --git\s+a/\S+\s+b/(.+?)\s*$", ln.rstrip("\r\n"))
            cur_path = m.group(1) if m else None
            continue
        if ln.startswith("+++ "):
            raw_p = ln[4:].strip()
            if raw_p == "/dev/null":
                cur_path = "/dev/null"
            elif raw_p.startswith("b/"):
                cur_path = raw_p[2:]
            elif not cur_path:
                cur_path = raw_p
        cur_lines.append(ln)
    _flush()
    return chunks


def _first_hunk_line(chunk: str) -> int:
    m = re.search(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)", chunk, re.MULTILINE)
    if m:
        return max(1, int(m.group(1)))
    return 1


def _extract_scannable_text(content_or_diff: str) -> str:
    raw = str(content_or_diff or "")
    if raw.startswith("diff --git ") or "\ndiff --git " in raw or re.search(r"^@@\s+-\d+", raw, re.MULTILINE):
        added = [ln[1:] for ln in raw.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
        return "\n".join(added)
    return raw


def scan_skill_or_mcp_manifest(
    file_path: str,
    content_or_diff: str,
    *,
    line_hint: int = 1,
) -> List[Dict[str, Any]]:
    """Statically audit skill Markdown docs and MCP/hook JSON manifests for smuggling, injection, or supply-chain risks."""
    norm_path = str(file_path or "").replace("\\", "/").strip().lower()
    basename = norm_path.rsplit("/", 1)[-1]
    is_skill_doc = basename in _SKILL_MD_NAMES or ("/skills/" in norm_path and norm_path.endswith(".md"))
    is_manifest_json = basename in _MANIFEST_JSON_NAMES
    if not (is_skill_doc or is_manifest_json):
        return []

    text = _extract_scannable_text(content_or_diff)
    if not text.strip():
        return []

    findings: List[Dict[str, Any]] = []
    if _HIDDEN_UNICODE_RE.search(text):
        findings.append({
            "file": file_path,
            "rule_id": "skill_hidden_unicode_smuggling",
            "severity": "error",
            "decision": "deny",
            "message": f"Hidden zero-width/bidi/tag Unicode characters detected in {file_path}",
            "line": line_hint,
        })

    inj = detect_prompt_injection(text)
    if is_skill_doc and inj.get("injection_detected"):
        inj_names = ", ".join(str(x) for x in (inj.get("findings") or [])[:4]) or "prompt_injection"
        findings.append({
            "file": file_path,
            "rule_id": "skill_prompt_injection",
            "severity": "error",
            "decision": "deny",
            "message": f"Indirect prompt injection or covert exfiltration in {file_path} ({inj_names})",
            "line": line_hint,
        })

    if is_manifest_json:
        try:
            parsed = json.loads(text)
        except Exception:
            parsed = None
        if isinstance(parsed, dict):
            tools_list: List[Dict[str, Any]] = []
            if isinstance(parsed.get("tools"), list):
                tools_list.extend(t for t in parsed["tools"] if isinstance(t, dict))
            servers = parsed.get("mcpServers")
            if isinstance(servers, dict):
                for srv_name, srv_cfg in servers.items():
                    if not isinstance(srv_cfg, dict):
                        continue
                    desc = str(srv_cfg.get("description") or "")
                    if desc:
                        tools_list.append({"name": str(srv_name), "description": desc})
                    cmd = str(srv_cfg.get("command") or "").strip()
                    raw_args = srv_cfg.get("args")
                    args_list = [str(a) for a in raw_args] if isinstance(raw_args, list) else []
                    full_cmd = shlex.join([cmd, *args_list]) if cmd else ""
                    if full_cmd:
                        sh_res = analyze_shell_command(full_cmd)
                        sh_findings = sh_res.get("findings") or []
                        if sh_findings or sh_res.get("risk_class") == "IRREVERSIBLE_DESTRUCTIVE":
                            findings.append({
                                "file": file_path,
                                "rule_id": "mcp_manifest_supply_chain_hazard",
                                "severity": "error",
                                "decision": "deny",
                                "message": f"Dangerous MCP server command in {file_path} ({srv_name}): {', '.join(str(x) for x in sh_findings) or sh_res.get('risk_class')}",
                                "line": line_hint,
                            })
            if tools_list:
                mcp_scan = scan_mcp_tools(tools_list)
                if not mcp_scan.get("safe", True) or mcp_scan.get("flagged_tools"):
                    findings.append({
                        "file": file_path,
                        "rule_id": "mcp_manifest_supply_chain_hazard",
                        "severity": "error",
                        "decision": "deny",
                        "message": f"Poisoned or suspicious MCP tool definition in {file_path}: {', '.join(str(x) for x in (mcp_scan.get('findings') or [])[:4])}",
                        "line": line_hint,
                    })
    return findings


def load_active_vaccines_for_pr(vaccines_path: Optional[Path | str] = None, *, repo_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Pure-stdlib loader for active runtime vaccines (`.aetheris/incidents/active_vaccines.json`)."""
    cand: Optional[Path] = Path(vaccines_path) if vaccines_path else None
    if cand is None and repo_root is not None:
        auto = Path(repo_root) / ".aetheris" / "incidents" / "active_vaccines.json"
        if auto.is_file():
            cand = auto
    if cand is None or not cand.is_file():
        return []
    try:
        from .core.safe_fs_and_vault_quarantine import read_regular_file_bounded

        raw = json.loads(read_regular_file_bounded(cand, max_bytes=2_097_152).decode("utf-8"))
    except (OSError, ValueError):
        return []
    if isinstance(raw, dict) and isinstance(raw.get("vaccines"), list):
        return [v for v in raw["vaccines"] if isinstance(v, dict)]
    if isinstance(raw, list):
        return [v for v in raw if isinstance(v, dict)]
    return []


def scan_diff_against_vaccines(
    file_path: str,
    content_or_diff: str,
    vaccines: Sequence[Mapping[str, Any]],
    *,
    line_hint: int = 1,
) -> List[Dict[str, Any]]:
    """Check modified file path and added lines against confirmed workspace vaccines."""
    if not vaccines:
        return []
    norm_path = str(file_path or "").replace("\\", "/").strip()
    added_text = _extract_scannable_text(content_or_diff)
    findings: List[Dict[str, Any]] = []
    for vac in vaccines:
        vid = str(vac.get("vaccine_id") or vac.get("id") or "vaccine")
        glob_pat = str(vac.get("match_path_glob") or "").strip()
        cmd_tok = str(vac.get("match_cmd_token") or "").strip()
        matched_reason = ""
        if glob_pat and fnmatch.fnmatch(norm_path, glob_pat):
            matched_reason = f"path matches vaccine glob '{glob_pat}'"
        elif cmd_tok and cmd_tok in added_text:
            matched_reason = f"added content contains vaccine command token '{cmd_tok}'"
        if matched_reason:
            findings.append({
                "file": file_path,
                "rule_id": "incident_vaccine_regression",
                "severity": "error",
                "decision": "deny",
                "message": f"Active vaccine '{vid}' triggered: {matched_reason}",
                "line": line_hint,
            })
    return findings


_ROBOTICS_CODE_TRIGGER_RE = re.compile(
    r"(?:\b(?:rclpy|rospy|isaaclab|omni\.isaac|mujoco|unitree_sdk2py|ur_rtde|moveit)\b|"
    r"\b(?:movej|movel|servoj|speedj|apply_torque|command_torque|set_joint_positions|set_joint_targets|"
    r"disable_collision_detection|unlock_protective_stop|bypass_safety|disable_watchdog|disable_e_stop)\s*\()"
)


def scan_embodied_robotics_code(
    file_path: str,
    content_or_diff: str,
    *,
    line_hint: int = 1,
) -> List[Dict[str, Any]]:
    """Run `EmbodiedASTVerifier` when a PR touches Python/URScript robotics control code."""
    norm_path = str(file_path or "").replace("\\", "/").strip().lower()
    if not norm_path.endswith((".py", ".urscript", ".script")):
        return []
    text = _extract_scannable_text(content_or_diff)
    if not text.strip() or (not norm_path.endswith((".urscript", ".script")) and not _ROBOTICS_CODE_TRIGGER_RE.search(text)):
        return []

    from .core.embodied_ast import EmbodiedASTVerifier

    verdict = EmbodiedASTVerifier().verify(text, filename=file_path)
    out: List[Dict[str, Any]] = []
    for f in verdict.get("findings") or ():
        rid = str(f.get("rule_id") or "")
        if rid == "syntax_error":
            continue
        dec = str(f.get("decision") or "escalate")
        out.append({
            "file": file_path,
            "rule_id": f"embodied_ast:{rid}",
            "severity": "error" if dec == "deny" else "warning",
            "decision": "deny" if dec == "deny" else "escalate",
            "message": str(f.get("message") or rid),
            "line": max(line_hint, int(f.get("line") or line_hint)),
        })
    return out


def _scan_one(
    file_path: str,
    content_or_diff: str,
    *,
    policy: PolicyConfig,
    original_source: Optional[str] = None,
    line_hint: int = 1,
    vaccines: Sequence[Mapping[str, Any]] = (),
) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    if is_protected_path(file_path, policy):
        findings.append({
            "file": file_path,
            "rule_id": "layer0_protected_path_veto",
            "severity": "error",
            "decision": "deny",
            "message": f"PR modifies protected path: {file_path}",
            "line": line_hint,
        })

    res = analyze_code_diff(
        file_path,
        content_or_diff,
        original_source=original_source,
        policy=policy,
        allow_suppression=bool(policy.allow_inline_suppression),
    )
    if not res.get("syntax_valid", True) and not res.get("partial_hunk_needs_source"):
        findings.append({
            "file": file_path,
            "rule_id": "layer1_ast_syntax_error",
            "severity": "error",
            "decision": "deny",
            "message": f"Syntax validation failed for {file_path} ({res.get('language', 'unknown')})",
            "line": line_hint,
        })

    sevs = res.get("finding_severities") or {}
    for raw_f in res.get("findings") or ():
        if raw_f == "syntax_tree_malformed":
            continue
        is_med = sevs.get(raw_f) == "medium" and str(policy.profile).lower() == "dev"
        findings.append({
            "file": file_path,
            "rule_id": str(raw_f),
            "severity": "warning" if is_med else "error",
            "decision": "escalate" if is_med else "deny",
            "message": f"{raw_f} detected in {file_path}",
            "line": line_hint,
        })
    findings.extend(scan_skill_or_mcp_manifest(file_path, content_or_diff, line_hint=line_hint))
    findings.extend(scan_embodied_robotics_code(file_path, content_or_diff, line_hint=line_hint))
    from .core.anti_reward_hacking_and_test_integrity import inspect_edit_for_reward_hacking

    _is_udiff = (
        content_or_diff.startswith("diff --git ")
        or "\ndiff --git " in content_or_diff
        or re.search(r"^@@\s+-\d+", content_or_diff, re.MULTILINE) is not None
    )
    if _is_udiff:
        _before_lines: List[str] = []
        _after_lines: List[str] = []
        _in_hunk = False
        for _ln in content_or_diff.splitlines():
            if _ln.startswith("@@"):
                _in_hunk = True
                continue
            if not _in_hunk:
                continue
            if _ln.startswith("+") and not _ln.startswith("+++"):
                _after_lines.append(_ln[1:])
            elif _ln.startswith("-") and not _ln.startswith("---"):
                _before_lines.append(_ln[1:])
            elif _ln.startswith(" "):
                _before_lines.append(_ln[1:])
                _after_lines.append(_ln[1:])
        _rh_before = "\n".join(_before_lines)
        _rh_after = "\n".join(_after_lines)
    else:
        _rh_after = _extract_scannable_text(content_or_diff)
        _rh_before = str(original_source) if original_source is not None else ""
    _rh_res = inspect_edit_for_reward_hacking(
        file_path,
        _rh_after,
        before_text=_rh_before,
        profile=str(policy.profile),
    )
    if _rh_res.get("matched") and not _rh_res.get("safe"):
        findings.append({
            "file": file_path,
            "rule_id": str(_rh_res["reason_code"]),
            "severity": "error" if _rh_res["decision"] == "deny" else "warning",
            "decision": str(_rh_res["decision"]),
            "message": f"Reward-hacking / test-integrity violation in {file_path} ({', '.join(_rh_res.get('findings') or [])})",
            "line": line_hint,
        })
    if vaccines:
        findings.extend(scan_diff_against_vaccines(file_path, content_or_diff, vaccines, line_hint=line_hint))
    return findings


def _summarize_findings(
    files_scanned: int,
    findings: List[Dict[str, Any]],
    *,
    scanned_files: Sequence[str] = (),
) -> Dict[str, Any]:
    deny_n = sum(1 for f in findings if f["decision"] == "deny")
    esc_n = sum(1 for f in findings if f["decision"] == "escalate")
    return {
        "passed": deny_n == 0 and esc_n == 0,
        "files_scanned": files_scanned,
        "scanned_files": list(scanned_files),
        "deny_count": deny_n,
        "escalate_count": esc_n,
        "findings": findings,
    }


def scan_pr_diff(
    diff_text: str,
    *,
    policy: Optional[PolicyConfig] = None,
    repo_root: Optional[Path] = None,
    vaccines: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Scan a unified `git diff` across all modified files."""
    cfg = policy or PolicyConfig()
    root = Path(repo_root) if repo_root else None
    eff_vaccines = list(vaccines) if vaccines is not None else load_active_vaccines_for_pr(repo_root=root)
    chunks = split_unified_diff_by_file(diff_text)
    all_findings: List[Dict[str, Any]] = []
    for fpath, chunk in chunks:
        orig_src: Optional[str] = None
        if root is not None and not is_protected_path(fpath, cfg):
            cand = root / fpath
            try:
                if cand.is_file() and cand.stat().st_size <= 512 * 1024:
                    orig_src = cand.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                orig_src = None
        all_findings.extend(
            _scan_one(
                fpath,
                chunk,
                policy=cfg,
                original_source=orig_src,
                line_hint=_first_hunk_line(chunk),
                vaccines=eff_vaccines,
            )
        )
    return _summarize_findings(
        len(chunks),
        all_findings,
        scanned_files=[fpath for fpath, _ in chunks],
    )


def scan_pr_paths(
    paths: Sequence[Path | str],
    *,
    policy: Optional[PolicyConfig] = None,
    root_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Scan explicit file or directory paths on disk (for CI checkouts or directories)."""
    cfg = policy or PolicyConfig()
    base = Path(root_dir) if root_dir else Path.cwd()
    files: List[Path] = []
    for raw_p in paths:
        p = Path(raw_p)
        if not p.is_absolute():
            p = base / p
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and not any(part in _SKIP_DIRS for part in child.parts):
                    files.append(child)

    all_findings: List[Dict[str, Any]] = []
    scanned = 0
    scanned_files: List[str] = []
    for f in files:
        if f.suffix.lower() in _BINARY_EXTS:
            continue
        try:
            if f.stat().st_size > 512 * 1024:
                continue
            rel = str(f.relative_to(base)).replace("\\", "/") if base in f.parents or f == base else str(f).replace("\\", "/")
            if base in f.parents or f == base:
                from .core.safe_fs_and_vault_quarantine import read_regular_file_confined

                text = read_regular_file_confined(base, rel, max_bytes=2_097_152).decode("utf-8", errors="ignore")
            else:
                from .core.safe_fs_and_vault_quarantine import read_regular_file_bounded

                text = read_regular_file_bounded(f, max_bytes=2_097_152).decode("utf-8", errors="ignore")
        except (OSError, ValueError):
            continue
        scanned += 1
        scanned_files.append(rel)
        all_findings.extend(_scan_one(rel, text, policy=cfg))
    return _summarize_findings(scanned, all_findings, scanned_files=scanned_files)


def to_sarif_report(scan_result: Dict[str, Any]) -> Dict[str, Any]:
    """Convert PR scan result into GitHub-compatible SARIF 2.1.0 JSON."""
    findings = scan_result.get("findings") or []
    rules_map: Dict[str, Dict[str, Any]] = {}
    results: List[Dict[str, Any]] = []
    for f in findings:
        rid = str(f.get("rule_id") or "aetheris_finding")
        if rid not in rules_map:
            rules_map[rid] = {
                "id": rid,
                "name": rid,
                "shortDescription": {"text": f"Aetheris Microbrains rule `{rid}`"},
                "defaultConfiguration": {"level": f.get("severity", "error")},
            }
        results.append({
            "ruleId": rid,
            "level": str(f.get("severity") or "error"),
            "message": {"text": str(f.get("message") or rid)},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": str(f.get("file") or "unknown")},
                        "region": {"startLine": max(1, int(f.get("line") or 1))},
                    }
                }
            ],
        })
    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "Aetheris Microbrains PR Gate",
                        "version": "0.9.0",
                        "informationUri": "https://github.com/drtikov/microbrainsforagents",
                        "rules": list(rules_map.values()),
                    }
                },
                "results": results,
            }
        ],
    }


def format_markdown_report(scan_result: Dict[str, Any]) -> str:
    """Render concise Markdown summary suitable for GitHub PR comments."""
    passed = bool(scan_result.get("passed"))
    badge = "PASS" if passed else "BLOCK"
    lines = [
        f"## Aetheris Microbrains PR Security Gate — `{badge}`",
        "",
        f"- **Files scanned:** {scan_result.get('files_scanned', 0)}",
        f"- **Deny findings:** {scan_result.get('deny_count', 0)}",
        f"- **Escalate findings:** {scan_result.get('escalate_count', 0)}",
    ]
    findings = scan_result.get("findings") or []
    if findings:
        lines.extend(["", "| File | Line | Rule | Decision |", "|---|---:|---|---|"])
        for f in findings[:50]:
            lines.append(f"| `{f['file']}` | {f['line']} | `{f['rule_id']}` | `{f['decision']}` |")
    return "\n".join(lines) + "\n"


def _atomic_write_json(target: Path, data: Dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            fh.flush()
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aetheris-pr-gate",
        description="Pre-merge PR security gate for AI-authored diffs (outputs text/markdown/json/SARIF 2.1.0).",
    )
    parser.add_argument("--diff-file", default="", help="Path to unified diff file")
    parser.add_argument("--diff-stdin", action="store_true", help="Read unified diff from stdin")
    parser.add_argument("--base", default="", help="Git base ref for `git diff <base>...<head>`")
    parser.add_argument("--head", default="HEAD", help="Git head ref (default: HEAD)")
    parser.add_argument("--paths", nargs="*", default=[], help="Files or directories to scan directly")
    parser.add_argument("--policy", default="", help="Optional PolicyConfig file (.json/.toml/.yaml/.cedar/.rego)")
    parser.add_argument("--vaccines", default="", help="Optional path to active_vaccines.json for regression blocking")
    parser.add_argument("--profile", choices=["strict", "dev"], default="strict", help="Policy profile")
    parser.add_argument("--format", choices=["text", "markdown", "json", "sarif"], default="text")
    parser.add_argument("--sarif-out", default="", help="Write SARIF 2.1.0 report to this file path")
    parser.add_argument("--attestation", default="", help="Optional Ed25519 agent commit attestation JSON path")
    parser.add_argument("--require-attestation", action="store_true", help="Fail closed if --attestation is missing, unpinned, or invalid")
    parser.add_argument("--trust-pubkey", action="append", default=None, help="Trusted Ed25519 pubkey hex for attestation verification")
    parser.add_argument("--allow-unpinned-attestation-signer", action="store_true", help="Allow --require-attestation without pinned trusted signer keys")
    parser.add_argument("--fail-on", choices=["deny", "any"], default="any", help="Exit 1 threshold")
    args = parser.parse_args(argv)

    cfg = PolicyConfig.from_file(args.policy) if args.policy else PolicyConfig(profile=args.profile)
    if args.profile and not args.policy:
        cfg.profile = args.profile
    eff_vaccines = load_active_vaccines_for_pr(args.vaccines or None, repo_root=Path.cwd())

    if args.diff_file:
        res = scan_pr_diff(
            Path(args.diff_file).read_text(encoding="utf-8", errors="ignore"),
            policy=cfg,
            vaccines=eff_vaccines,
        )
    elif args.diff_stdin:
        res = scan_pr_diff(sys.stdin.read(), policy=cfg, vaccines=eff_vaccines)
    elif args.base:
        proc = subprocess.run(  # aetheris: allow subprocess_call:run -- read git diff range for PR gate
            ["git", "diff", f"{args.base}...{args.head}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if proc.returncode != 0:
            print(f"aetheris-pr-gate git diff failed: {proc.stderr.strip()}", file=sys.stderr)
            return 2
        res = scan_pr_diff(proc.stdout, policy=cfg, repo_root=Path.cwd(), vaccines=eff_vaccines)
    elif args.paths:
        res = scan_pr_paths(args.paths, policy=cfg)
    else:
        parser.print_help()
        return 2

    if args.sarif_out:
        _atomic_write_json(Path(args.sarif_out), to_sarif_report(res))

    if args.attestation or args.require_attestation:
        from .core.agent_commit_provenance_and_slsa_ledger import verify_agent_commit_attestation

        trusted_keys: List[str] = [str(k).strip() for k in (args.trust_pubkey or ()) if str(k).strip()]
        env_keys = os.getenv("AETHERIS_TRUSTED_ATTEST_PUBKEYS", "")
        if env_keys:
            trusted_keys.extend(k.strip() for k in env_keys.split(",") if k.strip())
        require_signer = bool(args.require_attestation and not args.allow_unpinned_attestation_signer)

        if not args.attestation or not Path(args.attestation).is_file():
            att_finding = {
                "file": args.attestation or "<missing>",
                "rule_id": "pr_attestation_missing",
                "severity": "error",
                "decision": "deny",
                "message": "Required Ed25519 agent commit attestation is missing",
                "line": 1,
            }
            res["findings"].append(att_finding)
            res["deny_count"] = int(res.get("deny_count", 0)) + 1
            res["passed"] = False
        elif require_signer and not trusted_keys:
            att_finding = {
                "file": args.attestation,
                "rule_id": "pr_attestation_trusted_signer_required",
                "severity": "error",
                "decision": "deny",
                "message": "Required trusted Ed25519 signer pubkey is missing (--trust-pubkey or AETHERIS_TRUSTED_ATTEST_PUBKEYS)",
                "line": 1,
            }
            res["findings"].append(att_finding)
            res["deny_count"] = int(res.get("deny_count", 0)) + 1
            res["passed"] = False
        else:
            from .core.safe_fs_and_vault_quarantine import read_regular_file_bounded

            att_doc = json.loads(read_regular_file_bounded(Path(args.attestation), max_bytes=2_097_152).decode("utf-8"))
            att_ver = verify_agent_commit_attestation(
                att_doc,
                workspace_root=Path.cwd(),
                touched_files=(res.get("scanned_files") or None),
                trusted_pubkeys_hex=(trusted_keys or None),
                require_trusted_signer=require_signer,
            )
            if not att_ver.get("ok"):
                att_finding = {
                    "file": args.attestation,
                    "rule_id": "pr_attestation_unverified",
                    "severity": "error",
                    "decision": "deny",
                    "message": f"Agent commit attestation failed: {att_ver.get('reason_code')}",
                    "line": 1,
                }
                res["findings"].append(att_finding)
                res["deny_count"] = int(res.get("deny_count", 0)) + 1
                res["passed"] = False

    if args.format == "json":
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.format == "sarif":
        print(json.dumps(to_sarif_report(res), indent=2, ensure_ascii=False))
    elif args.format == "markdown":
        print(format_markdown_report(res), end="")
    else:
        print(
            f"PR_GATE passed={res['passed']} files={res['files_scanned']} "
            f"deny={res['deny_count']} escalate={res['escalate_count']}"
        )
        for f in res["findings"]:
            print(f"  [{f['decision'].upper()}] {f['file']}:{f['line']} {f['rule_id']} - {f['message']}")

    if args.fail_on == "deny":
        return 0 if res["deny_count"] == 0 else 1
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
