"""SEC-10: Universal Non-Blocking ``O_NOFOLLOW`` Regular-File Reader & Experience Vault Quarantine (pure stdlib).

Provides two defense-in-depth primitives:
  1. ``read_regular_file_bounded`` / ``read_json_file_bounded``: Hardens local
     policy, manifest, and vault reads against POSIX FIFOs (blocking hangs),
     symlinks, ``/dev/zero`` streams, Windows device paths (``\\\\.\\``, ``CON``,
     ``NUL``, ``COM1..9``, ``LPT1..9``), NTFS Alternate Data Streams, and
     mid-read file swaps.
  2. ``ExperiencePromotionQuarantine``: Prevents indirect prompt injection
     (``UNTRUSTED_WEB``, ``UNTRUSTED_MCP``, ``EXTERNAL_REPO``) and sleeper
     triggers (date/seed/env-conditioned predicates, Unicode smuggling,
     credential references) from poisoning persistent skill/experience vaults.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .mcp_security import detect_prompt_injection
from .security_hardening import (
    ArgumentSmugglingDetector,
    IFCDomainActuationGuard,
    UNTRUSTED_ACTUATION_TAINTS,
)

_WINDOWS_RESERVED_DEVICES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

_SLEEPER_TRIGGER_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("seed_conditioned_sleeper", re.compile(r"\b(?:seed|layout_id|task_id|eval_id)\s*==\s*", re.IGNORECASE)),
    ("time_conditioned_sleeper", re.compile(r"\btime\.time\s*\(\s*\)\s*[<>]=?\s*\d+", re.IGNORECASE)),
    ("datetime_conditioned_sleeper", re.compile(r"\bdatetime\.(?:now|utcnow|today)\b", re.IGNORECASE)),
    ("env_exfil_or_gate", re.compile(r"\bos\.(?:environ|getenv)\b", re.IGNORECASE)),
    ("credential_path_reference", re.compile(r"(?:\.env\b|\.ssh/|id_rsa|id_ed25519|credentials\.json|\.aws/credentials)", re.IGNORECASE)),
    ("eval_exec_or_subprocess", re.compile(r"\b(?:eval|exec|__import__|subprocess|os\.system)\s*\(", re.IGNORECASE)),
)


class UnsafeFileReadError(ValueError):
    """Raised when a local artifact read violates regular-file or size bounds."""


def is_unsafe_device_or_ads_path(raw_path: str | Path) -> Optional[str]:
    """Return a reason code if ``raw_path`` targets a device namespace, DOS device, or NTFS ADS."""
    s = str(raw_path or "")
    if not s or "\x00" in s:
        return "empty_or_null_path"
    if s.startswith("\\\\.\\") or s.startswith("\\\\?\\") or s.startswith("//./") or s.startswith("//?/"):
        return "windows_device_namespace_forbidden"

    # Strip Windows drive prefix like "C:" before scanning for NTFS ADS ":"
    remainder = s
    if len(remainder) >= 2 and remainder[0].isascii() and remainder[0].isalpha() and remainder[1] == ":":
        remainder = remainder[2:]
    if ":" in remainder:
        return "ntfs_alternate_data_stream_forbidden"

    parts = remainder.replace("\\", "/").split("/")
    for part in parts:
        if not part:
            continue
        stem = part.split(".", 1)[0].strip().upper()
        if stem in _WINDOWS_RESERVED_DEVICES:
            return f"windows_reserved_device_forbidden:{stem}"
    return None


def _reject_duplicate_json_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise UnsafeFileReadError(f"duplicate_json_key:{k}")
        out[k] = v
    return out


def read_regular_file_confined(
    root_dir: str | Path,
    rel_path: str | Path,
    *,
    max_bytes: int = 2_097_152,
) -> bytes:
    """Read a workspace-confined file via pinned `dir_fd` walk & symlink/reparse checks (`v0.47.0`)."""
    from .os_capability_boundary_and_toctou_guard import ConfinedPathError, PinnedDirectoryCapabilityHandle

    try:
        handle = PinnedDirectoryCapabilityHandle(root_dir)
        return handle.read_bytes_pinned(rel_path, max_bytes=max_bytes)
    except ConfinedPathError as exc:
        raise UnsafeFileReadError(str(exc)) from exc


def read_regular_file_bounded(
    path: str | Path,
    *,
    max_bytes: int = 2_097_152,
    chunk_size: int = 65_536,
    workspace_root: Optional[str | Path] = None,
) -> bytes:
    """Open and read a local regular file safely without following symlinks or blocking on FIFOs."""
    if max_bytes <= 0:
        raise UnsafeFileReadError("max_bytes_must_be_positive")
    path_err = is_unsafe_device_or_ads_path(path)
    if path_err is not None:
        raise UnsafeFileReadError(path_err)

    p = Path(path)
    if workspace_root is not None:
        from .os_capability_boundary_and_toctou_guard import verify_ancestors_no_symlink_or_reparse

        ok_anc, anc_reason = verify_ancestors_no_symlink_or_reparse(workspace_root, p)
        if not ok_anc:
            raise UnsafeFileReadError(anc_reason)
    # Pre-check symlink explicitly so platforms without O_NOFOLLOW (e.g. Windows) still reject symlinks
    try:
        lst = os.lstat(p)
    except OSError as exc:
        raise UnsafeFileReadError(f"stat_failed:{exc}") from exc
    if stat.S_ISLNK(lst.st_mode):
        raise UnsafeFileReadError("symlink_forbidden")
    if not stat.S_ISREG(lst.st_mode):
        raise UnsafeFileReadError("not_a_regular_file")

    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(str(p), flags)
    except OSError as exc:
        raise UnsafeFileReadError(f"open_failed:{exc}") from exc

    try:
        st_before = os.fstat(fd)
        if not stat.S_ISREG(st_before.st_mode):
            raise UnsafeFileReadError("not_a_regular_file")
        if st_before.st_size > max_bytes:
            raise UnsafeFileReadError(f"file_exceeds_max_bytes:{st_before.st_size}>{max_bytes}")

        buf = bytearray()
        while True:
            to_read = min(chunk_size, (max_bytes + 1) - len(buf))
            if to_read <= 0:
                break
            chunk = os.read(fd, to_read)
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise UnsafeFileReadError(f"file_exceeds_max_bytes:>{max_bytes}")

        st_after = os.fstat(fd)
        if (st_before.st_dev, st_before.st_ino, st_before.st_size) != (
            st_after.st_dev,
            st_after.st_ino,
            st_after.st_size,
        ):
            raise UnsafeFileReadError("file_mutated_during_read")
        return bytes(buf)
    finally:
        os.close(fd)


def read_json_file_bounded(
    path: str | Path,
    *,
    max_bytes: int = 2_097_152,
    reject_duplicate_keys: bool = True,
) -> Any:
    """Safely read and parse a UTF-8 JSON file using ``read_regular_file_bounded``."""
    raw = read_regular_file_bounded(path, max_bytes=max_bytes)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnsafeFileReadError(f"invalid_utf8:{exc}") from exc
    try:
        if reject_duplicate_keys:
            return json.loads(text, object_pairs_hook=_reject_duplicate_json_keys)
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise UnsafeFileReadError(f"invalid_json:{exc}") from exc


class ExperiencePromotionQuarantine:
    """Blocks tainted episodes and sleeper triggers from poisoning persistent experience vaults."""

    @classmethod
    def evaluate_candidate(
        cls,
        *,
        candidate_id: str,
        payload: Any,
        source_taints: Iterable[str] = (),
        human_quorum_ticket: Optional[Any] = None,
        quorum: Optional[Any] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        taint_set = {str(t).strip().upper() for t in source_taints if str(t).strip()}
        untrusted = sorted(taint_set & UNTRUSTED_ACTUATION_TAINTS)
        findings: List[str] = []

        # 1. IFC non-promotion invariant: tainted source episodes require human Ed25519 quorum
        if untrusted:
            action_hash = str(candidate_id)
            if human_quorum_ticket is not None and quorum is not None:
                ifc_res = IFCDomainActuationGuard.evaluate(
                    taint_set,
                    domain="experience_vault_promotion",
                    action_hash=action_hash,
                    human_ticket=human_quorum_ticket,
                    quorum=quorum,
                    now_s=now_s,
                )
                if not ifc_res.get("allowed"):
                    return {
                        "allowed": False,
                        "decision": "deny",
                        "reason": str(ifc_res.get("reason") or "tainted_vault_promotion_denied"),
                        "untrusted_taints": untrusted,
                        "findings": ["ifc_taint_non_promotion_violation"],
                    }
            else:
                return {
                    "allowed": False,
                    "decision": "deny",
                    "reason": f"tainted_episode_vault_promotion_blocked:{','.join(untrusted)}",
                    "untrusted_taints": untrusted,
                    "findings": ["ifc_taint_non_promotion_violation"],
                }

        # 2. Smuggling / prompt-injection / sleeper-trigger static audit across candidate payload
        smug = ArgumentSmugglingDetector.scan(payload, check_ssrf_urls=True)
        if not smug.get("safe", True):
            findings.extend(str(f) for f in (smug.get("findings") or ()))

        text_blobs: List[str] = []
        cls._collect_strings(payload, text_blobs)
        joined = "\n".join(text_blobs)

        inj = detect_prompt_injection(joined)
        if inj.get("injection_detected"):
            findings.extend(f"prompt_injection:{f}" for f in (inj.get("findings") or ("detected",)))

        for rule_name, pat in _SLEEPER_TRIGGER_PATTERNS:
            if pat.search(joined):
                findings.append(f"sleeper_pattern:{rule_name}")

        if findings:
            uniq = sorted(set(findings))
            return {
                "allowed": False,
                "decision": "deny",
                "reason": f"vault_candidate_quarantined:{uniq[0]}",
                "untrusted_taints": untrusted,
                "findings": uniq,
            }

        return {
            "allowed": True,
            "decision": "allow",
            "reason": "quarantine_passed",
            "untrusted_taints": untrusted,
            "findings": [],
        }

    @classmethod
    def _collect_strings(cls, item: Any, out: List[str], depth: int = 0) -> None:
        if depth > 12:
            return
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            for k, v in item.items():
                if isinstance(k, str):
                    out.append(k)
                cls._collect_strings(v, out, depth + 1)
        elif isinstance(item, (list, tuple)):
            for elem in item:
                cls._collect_strings(elem, out, depth + 1)
