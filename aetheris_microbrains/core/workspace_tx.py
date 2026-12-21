"""Speculative workspace transaction manager with atomic rollback (stdlib-only).

Provides file-level snapshotting, path-escape confinement, atomic restoration,
newly-created-file cleanup, and automatic rollback on exceptions, failed
validators, or secret leakage detected via ``scrub_tool_output``.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from aetheris_microbrains.core.atomic import atomic_replace
from aetheris_microbrains.core.secrets import scrub_tool_output

DEFAULT_SKIP_DIRS: Tuple[str, ...] = (
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "target",
)


class WorkspaceTransactionError(RuntimeError):
    """Raised when a workspace transaction cannot be initialized or violates bounds."""


@dataclass(frozen=True)
class TransactionRecord:
    """Snapshot of a single path captured at transaction start."""

    path: Path
    existed: bool
    content: Optional[bytes] = None
    mtime_ns: Optional[int] = None
    mode: Optional[int] = None
    size: int = 0
    skipped_oversize: bool = False


class WorkspaceTransactionManager:
    """Manage a rollback-capable filesystem transaction confined to ``workspace_root``."""

    def __init__(
        self,
        workspace_root: Path | str,
        *,
        target_paths: Optional[Sequence[Path | str]] = None,
        max_file_bytes: int = 2 * 1024 * 1024,
        skip_dirs: Sequence[str] = DEFAULT_SKIP_DIRS,
    ) -> None:
        if max_file_bytes <= 0:
            raise ValueError(f"max_file_bytes must be > 0, got {max_file_bytes}")
        self.workspace_root: Path = Path(workspace_root).resolve()
        self._raw_target_paths: Optional[Tuple[Path | str, ...]] = (
            tuple(target_paths) if target_paths is not None else None
        )
        self.max_file_bytes: int = int(max_file_bytes)
        self.skip_dirs: Tuple[str, ...] = tuple(skip_dirs)
        self._skip_dirs_set: Set[str] = set(self.skip_dirs)

        self._snapshots: Dict[Path, TransactionRecord] = {}
        self._initial_files: Set[Path] = set()
        self._initial_stats: Dict[Path, Tuple[int, int]] = {}
        self._initial_dirs: Set[Path] = set()
        self._active: bool = False
        self._committed: bool = False
        self._rolled_back: bool = False
        self._last_rollback_report: Optional[Dict[str, Any]] = None

    def _resolve_within_root(self, raw_path: Path | str) -> Path:
        """Resolve ``raw_path`` and ensure it stays inside ``self.workspace_root``."""
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = self.workspace_root / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.workspace_root):
            raise WorkspaceTransactionError(
                f"Path escapes workspace root {self.workspace_root}: {raw_path}"
            )
        return resolved

    def _rel_posix(self, path: Path) -> str:
        return path.relative_to(self.workspace_root).as_posix()

    def _walk_workspace(self) -> Tuple[Set[Path], Set[Path]]:
        """Return ``(files, dirs)`` under ``workspace_root`` excluding ``skip_dirs``."""
        files: Set[Path] = set()
        dirs: Set[Path] = set()
        for dirpath, dirnames, filenames in os.walk(self.workspace_root, followlinks=False):
            dirnames[:] = [d for d in dirnames if d not in self._skip_dirs_set]
            cur_dir = Path(dirpath)
            for dname in dirnames:
                dpath = cur_dir / dname
                try:
                    d_resolved = dpath.resolve()
                except OSError:
                    continue
                if d_resolved.is_relative_to(self.workspace_root):
                    dirs.add(d_resolved)
            for fname in filenames:
                fpath = cur_dir / fname
                try:
                    if fpath.is_symlink():
                        resolved = fpath.resolve()
                        if not resolved.is_relative_to(self.workspace_root):
                            continue
                    else:
                        resolved = fpath.resolve()
                    if resolved.is_relative_to(self.workspace_root) and resolved.is_file():
                        files.add(resolved)
                except OSError:
                    continue
        return files, dirs

    def _snapshot_file(self, resolved: Path) -> TransactionRecord:
        """Capture existence, stat metadata, and bytes (up to ``max_file_bytes``) for ``resolved``."""
        if not resolved.exists():
            return TransactionRecord(path=resolved, existed=False)
        st = resolved.stat()
        size = int(st.st_size)
        if size > self.max_file_bytes:
            return TransactionRecord(
                path=resolved,
                existed=True,
                content=None,
                mtime_ns=int(st.st_mtime_ns),
                mode=int(st.st_mode),
                size=size,
                skipped_oversize=True,
            )
        data = resolved.read_bytes()
        return TransactionRecord(
            path=resolved,
            existed=True,
            content=data,
            mtime_ns=int(st.st_mtime_ns),
            mode=int(st.st_mode),
            size=size,
            skipped_oversize=False,
        )

    def _atomic_write_bytes(self, target: Path, data: bytes) -> None:
        """Write ``data`` to ``target`` via a sibling temp file and ``atomic_replace``."""
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".wtx_",
            suffix=".tmp",
            dir=str(target.parent),
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            atomic_replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def begin(self) -> None:
        """Snapshot workspace state and start the transaction."""
        if self._active:
            raise WorkspaceTransactionError("Transaction is already active")
        if not self.workspace_root.exists() or not self.workspace_root.is_dir():
            raise WorkspaceTransactionError(
                f"Workspace root is not an existing directory: {self.workspace_root}"
            )

        self._snapshots.clear()
        self._initial_files.clear()
        self._initial_stats.clear()
        self._initial_dirs.clear()
        self._committed = False
        self._rolled_back = False
        self._last_rollback_report = None

        initial_files, initial_dirs = self._walk_workspace()
        self._initial_files = initial_files
        self._initial_dirs = initial_dirs
        for fpath in initial_files:
            try:
                st = fpath.stat()
                self._initial_stats[fpath] = (int(st.st_mtime_ns), int(st.st_size))
            except OSError:
                continue

        if self._raw_target_paths is not None:
            for raw_target in self._raw_target_paths:
                resolved = self._resolve_within_root(raw_target)
                if resolved == self.workspace_root:
                    for fpath in sorted(initial_files):
                        self._snapshots[fpath] = self._snapshot_file(fpath)
                elif resolved.is_dir():
                    for dirpath, dirnames, filenames in os.walk(resolved, followlinks=False):
                        dirnames[:] = [d for d in dirnames if d not in self._skip_dirs_set]
                        for fname in filenames:
                            child = self._resolve_within_root(Path(dirpath) / fname)
                            if child.is_file():
                                self._snapshots[child] = self._snapshot_file(child)
                else:
                    self._snapshots[resolved] = self._snapshot_file(resolved)
        else:
            for fpath in sorted(initial_files):
                self._snapshots[fpath] = self._snapshot_file(fpath)

        self._active = True

    def _changed_files(self) -> List[Path]:
        """Return currently existing files that were modified or created since ``begin()``."""
        if not self._active:
            return []
        current_files, _dirs = self._walk_workspace()
        changed: List[Path] = []
        seen: Set[Path] = set()

        for fpath in sorted(current_files):
            if fpath not in self._initial_files:
                changed.append(fpath)
                seen.add(fpath)
                continue
            if fpath in self._snapshots:
                rec = self._snapshots[fpath]
                if not rec.existed:
                    changed.append(fpath)
                    seen.add(fpath)
                elif rec.content is not None:
                    try:
                        if fpath.read_bytes() != rec.content:
                            changed.append(fpath)
                            seen.add(fpath)
                    except OSError:
                        pass
                continue
            prev_stat = self._initial_stats.get(fpath)
            if prev_stat is not None:
                try:
                    st = fpath.stat()
                    if (int(st.st_mtime_ns), int(st.st_size)) != prev_stat:
                        changed.append(fpath)
                        seen.add(fpath)
                except OSError:
                    pass

        for spath, rec in sorted(self._snapshots.items()):
            if spath in seen or not spath.exists() or not spath.is_file():
                continue
            if not rec.existed or (rec.content is not None and spath.read_bytes() != rec.content):
                changed.append(spath)
                seen.add(spath)

        return changed

    def rollback(self, reason: str = "") -> Dict[str, Any]:
        """Restore modified/deleted files atomically and remove newly created files."""
        if self._rolled_back and self._last_rollback_report is not None:
            return dict(self._last_rollback_report)
        if self._committed:
            raise WorkspaceTransactionError("Cannot rollback: transaction already committed")
        if not self._active:
            raise WorkspaceTransactionError("Cannot rollback: transaction has not begun")

        restored_files: List[str] = []
        deleted_created_files: List[str] = []
        unrestored_files: List[str] = []
        deleted_set: Set[Path] = set()

        for path, rec in sorted(self._snapshots.items()):
            if not rec.existed:
                if path.exists() or path.is_symlink():
                    path.unlink(missing_ok=True)
                    deleted_set.add(path)
                    deleted_created_files.append(self._rel_posix(path))
                continue

            if rec.skipped_oversize or rec.content is None:
                init_stat = self._initial_stats.get(path)
                if not path.exists():
                    unrestored_files.append(self._rel_posix(path))
                else:
                    try:
                        st = path.stat()
                        cur_stat = (int(st.st_mtime_ns), int(st.st_size))
                        if init_stat is None or cur_stat != init_stat:
                            unrestored_files.append(self._rel_posix(path))
                    except OSError:
                        unrestored_files.append(self._rel_posix(path))
                continue

            needs_restore = False
            if not path.exists():
                needs_restore = True
            else:
                try:
                    if path.read_bytes() != rec.content:
                        needs_restore = True
                except OSError:
                    needs_restore = True

            if needs_restore:
                self._atomic_write_bytes(path, rec.content)
                try:
                    if rec.mode is not None:
                        os.chmod(path, stat.S_IMODE(rec.mode))
                    if rec.mtime_ns is not None:
                        os.utime(path, ns=(rec.mtime_ns, rec.mtime_ns))
                except OSError:
                    pass
                restored_files.append(self._rel_posix(path))

        current_files, current_dirs = self._walk_workspace()
        for fpath in sorted(current_files):
            if fpath not in self._initial_files and fpath not in deleted_set:
                fpath.unlink(missing_ok=True)
                deleted_set.add(fpath)
                deleted_created_files.append(self._rel_posix(fpath))

        new_dirs = sorted(
            (d for d in current_dirs if d not in self._initial_dirs),
            key=lambda p: len(p.parts),
            reverse=True,
        )
        for dpath in new_dirs:
            try:
                dpath.rmdir()
            except OSError:
                pass

        report: Dict[str, Any] = {
            "rolled_back": len(unrestored_files) == 0,
            "partial_rollback": len(unrestored_files) > 0,
            "unrestored_files": sorted(unrestored_files),
            "reason": reason,
            "restored_files": sorted(restored_files),
            "deleted_created_files": sorted(deleted_created_files),
        }

        self._snapshots.clear()
        self._initial_files.clear()
        self._initial_stats.clear()
        self._initial_dirs.clear()
        self._active = False
        self._rolled_back = True
        self._last_rollback_report = report
        return report

    def commit(self) -> Dict[str, Any]:
        """Clear transaction snapshots and mark the workspace changes committed."""
        if not self._active:
            raise WorkspaceTransactionError("Cannot commit: transaction is not active")
        snapshot_count = len(self._snapshots)
        self._snapshots.clear()
        self._initial_files.clear()
        self._initial_stats.clear()
        self._initial_dirs.clear()
        self._active = False
        self._committed = True
        return {
            "committed": True,
            "rolled_back": False,
            "snapshot_count": snapshot_count,
        }

    def __enter__(self) -> "WorkspaceTransactionManager":
        self.begin()
        return self

    def __exit__(self, exc_type: Any, _exc_val: Any, _exc_tb: Any) -> bool:
        if not self._active or self._committed or self._rolled_back:
            return False
        if exc_type is not None:
            self.rollback(reason=f"exception:{exc_type.__name__}")
            return False
        self.commit()
        return False


def run_speculative_transaction(
    workspace_root: Path | str,
    fn: Callable[[], Any],
    *,
    target_paths: Optional[Sequence[Path | str]] = None,
    validator: Optional[Callable[[Any], Any]] = None,
    rollback_on_secret: bool = True,
    max_file_bytes: int = 2 * 1024 * 1024,
    skip_dirs: Sequence[str] = DEFAULT_SKIP_DIRS,
    re_raise: bool = False,
) -> Dict[str, Any]:
    """Execute ``fn()`` inside a workspace transaction with validation and secret scanning.

    Automatically rolls back if ``fn()`` raises an exception, if ``validator(result) is False``,
    or if ``rollback_on_secret`` is enabled and ``scrub_tool_output`` detects secrets in
    ``str(result)`` or in any modified or newly created workspace file.
    """
    tx = WorkspaceTransactionManager(
        workspace_root,
        target_paths=target_paths,
        max_file_bytes=max_file_bytes,
        skip_dirs=skip_dirs,
    )
    tx.begin()

    try:
        result = fn()
    except Exception as exc:
        rb = tx.rollback(reason=f"exception:{type(exc).__name__}")
        if re_raise:
            raise
        redacted_err = scrub_tool_output(str(exc))["redacted_text"]
        return {
            "committed": False,
            "rolled_back": True,
            "reason": rb["reason"],
            "error": f"{type(exc).__name__}: {redacted_err}",
            "result": None,
            "restored_files": rb["restored_files"],
            "deleted_created_files": rb["deleted_created_files"],
        }

    if rollback_on_secret:
        if result is not None:
            res_scan = scrub_tool_output(str(result))
            if res_scan["secrets_found"]:
                rb = tx.rollback(reason="secret_in_result")
                return {
                    "committed": False,
                    "rolled_back": True,
                    "reason": rb["reason"],
                    "error": None,
                    "secret_types": res_scan["secret_types"],
                    "result": None,
                    "restored_files": rb["restored_files"],
                    "deleted_created_files": rb["deleted_created_files"],
                }

        for changed_path in tx._changed_files():
            try:
                raw_size = changed_path.stat().st_size
                if raw_size > max_file_bytes:
                    continue
                text = changed_path.read_bytes().decode("utf-8", errors="replace")
            except OSError:
                continue
            file_scan = scrub_tool_output(text)
            if file_scan["secrets_found"]:
                rel_path = tx._rel_posix(changed_path)
                rb = tx.rollback(reason="secret_in_file")
                return {
                    "committed": False,
                    "rolled_back": True,
                    "reason": rb["reason"],
                    "error": None,
                    "secret_file": rel_path,
                    "secret_types": file_scan["secret_types"],
                    "result": None,
                    "restored_files": rb["restored_files"],
                    "deleted_created_files": rb["deleted_created_files"],
                }

    if validator is not None:
        try:
            verdict = validator(result)
        except Exception as exc:
            rb = tx.rollback(reason=f"validator_exception:{type(exc).__name__}")
            if re_raise:
                raise
            redacted_err = scrub_tool_output(str(exc))["redacted_text"]
            return {
                "committed": False,
                "rolled_back": True,
                "reason": rb["reason"],
                "error": f"{type(exc).__name__}: {redacted_err}",
                "result": None,
                "restored_files": rb["restored_files"],
                "deleted_created_files": rb["deleted_created_files"],
            }
        if verdict is False:
            rb = tx.rollback(reason="validation_failed")
            return {
                "committed": False,
                "rolled_back": True,
                "reason": rb["reason"],
                "error": None,
                "result": result,
                "restored_files": rb["restored_files"],
                "deleted_created_files": rb["deleted_created_files"],
            }

    commit_report = tx.commit()
    return {
        "committed": True,
        "rolled_back": False,
        "reason": "",
        "error": None,
        "result": result,
        "snapshot_count": commit_report["snapshot_count"],
    }


class PersistentWorkspaceTx:
    """Disk-persisted lazy copy-on-write transaction shared across hook processes."""

    def __init__(
        self,
        workspace_root: Path | str,
        tx_id: str,
        *,
        max_file_bytes: int = 2 * 1024 * 1024,
    ) -> None:
        clean_id = "".join(ch for ch in str(tx_id or "") if ch.isalnum() or ch in ("-", "_", "."))[:96]
        if not clean_id:
            raise WorkspaceTransactionError("tx_id must contain alphanumeric characters")
        self.workspace_root = Path(workspace_root).resolve()
        self.tx_id = clean_id
        self.max_file_bytes = max(1, int(max_file_bytes))
        self.manifest_path = self.workspace_root / ".aetheris" / "tx" / f"{self.tx_id}.json"

    def _resolve_within_root(self, raw_path: Path | str) -> Path:
        cand = Path(raw_path)
        if not cand.is_absolute():
            cand = self.workspace_root / cand
        resolved = cand.resolve()
        if not resolved.is_relative_to(self.workspace_root):
            raise WorkspaceTransactionError(
                f"Path escapes workspace root {self.workspace_root}: {raw_path}"
            )
        return resolved

    def _load(self) -> Dict[str, Any]:
        if not self.manifest_path.is_file():
            return {"tx_id": self.tx_id, "files": {}}
        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
            raise WorkspaceTransactionError("corrupt transaction manifest")
        return data

    def _write_atomic(self, target: Path, raw: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
                fh.flush()
            atomic_replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _save(self, data: Dict[str, Any]) -> None:
        self._write_atomic(
            self.manifest_path,
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        )

    def record_preimage(self, raw_path: Path | str) -> bool:
        """Snapshot ``raw_path`` lazily on first touch. Returns True if newly recorded."""
        resolved = self._resolve_within_root(raw_path)
        rel = resolved.relative_to(self.workspace_root).as_posix()
        data = self._load()
        if rel in data["files"]:
            return False
        if not resolved.exists():
            data["files"][rel] = {"existed": False, "content_b64": None, "skipped_oversize": False}
        else:
            st = resolved.stat()
            if st.st_size > self.max_file_bytes:
                data["files"][rel] = {"existed": True, "content_b64": None, "skipped_oversize": True}
            else:
                data["files"][rel] = {
                    "existed": True,
                    "content_b64": base64.b64encode(resolved.read_bytes()).decode("ascii"),
                    "skipped_oversize": False,
                }
        self._save(data)
        return True

    def rollback(self, *, reason: str = "aborted") -> Dict[str, Any]:
        """Atomically restore pre-existing files and delete newly created files."""
        data = self._load()
        restored: List[str] = []
        deleted: List[str] = []
        for rel, entry in sorted(data["files"].items()):
            target = self._resolve_within_root(rel)
            if not entry.get("existed"):
                if target.is_file() or target.is_symlink():
                    target.unlink()
                    deleted.append(rel)
            elif not entry.get("skipped_oversize") and entry.get("content_b64") is not None:
                self._write_atomic(target, base64.b64decode(entry["content_b64"].encode("ascii")))
                restored.append(rel)
        if self.manifest_path.is_file():
            self.manifest_path.unlink()
        return {
            "rolled_back": True,
            "reason": str(reason),
            "restored_files": restored,
            "deleted_created_files": deleted,
        }

    def quarantine_dirty_files(self, *, reason: str = "aborted") -> Dict[str, Any]:
        """Copy dirty touched files into `.aetheris/tx/quarantine/<tx_id>/` without rolling back."""
        data = self._load()
        qdir = self.workspace_root / ".aetheris" / "tx" / "quarantine" / self.tx_id
        quarantined: List[str] = []
        for rel, entry in sorted(data["files"].items()):
            target = self._resolve_within_root(rel)
            if not target.is_file():
                continue
            is_dirty = not entry.get("existed")
            if not is_dirty and not entry.get("skipped_oversize") and entry.get("content_b64") is not None:
                try:
                    is_dirty = target.read_bytes() != base64.b64decode(entry["content_b64"].encode("ascii"))
                except OSError:
                    is_dirty = False
            if is_dirty:
                dst = qdir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, dst)
                quarantined.append(rel)
        if quarantined:
            self._write_atomic(
                qdir / "quarantine.json",
                json.dumps(
                    {"tx_id": self.tx_id, "reason": str(reason), "files": quarantined},
                    sort_keys=True,
                ).encode("utf-8"),
            )
        return {
            "quarantined": bool(quarantined),
            "quarantine_dir": str(qdir) if quarantined else "",
            "quarantined_files": quarantined,
            "reason": str(reason),
        }

    def quarantine_and_rollback(self, *, reason: str = "aborted") -> Dict[str, Any]:
        """Preserve dirty edits in quarantine, then atomically restore clean pre-images."""
        q_res = self.quarantine_dirty_files(reason=reason)
        rb = self.rollback(reason=reason)
        rb["quarantine_dir"] = q_res["quarantine_dir"]
        rb["quarantined_files"] = q_res["quarantined_files"]
        return rb

    def commit(self, *, rollback_on_secret: bool = True) -> Dict[str, Any]:
        """Verify touched files contain no leaked secrets, then discard transaction manifest."""
        data = self._load()
        touched = sorted(data["files"].keys())
        if rollback_on_secret:
            for rel in touched:
                target = self._resolve_within_root(rel)
                if not target.is_file():
                    continue
                if target.stat().st_size > self.max_file_bytes:
                    continue
                scan = scrub_tool_output(target.read_bytes().decode("utf-8", errors="replace"))
                if scan["secrets_found"]:
                    rb = self.rollback(reason="secret_in_file")
                    return {
                        "committed": False,
                        "rolled_back": True,
                        "reason": rb["reason"],
                        "secret_file": rel,
                        "secret_types": scan["secret_types"],
                        "restored_files": rb["restored_files"],
                        "deleted_created_files": rb["deleted_created_files"],
                    }
        if self.manifest_path.is_file():
            self.manifest_path.unlink()
        return {
            "committed": True,
            "rolled_back": False,
            "touched_files": touched,
        }


def _active_tx_pointer(workspace_root: Path | str, session_id: str, subagent_id: str = "") -> Path:
    ws = Path(workspace_root).resolve()
    key = f"{session_id}_{subagent_id}" if subagent_id else str(session_id or "default")
    clean = "".join(ch for ch in key if ch.isalnum() or ch in ("-", "_", "."))[:80] or "default"
    return ws / ".aetheris" / "tx" / f"active_{clean}.json"


def open_active_tx(
    workspace_root: Path | str,
    session_id: str,
    *,
    subagent_id: str = "",
    tx_id: Optional[str] = None,
) -> PersistentWorkspaceTx:
    """Create or activate a disk-persisted transaction pointer for a session/subagent."""
    clean_sid = "".join(ch for ch in str(session_id or "default") if ch.isalnum() or ch in ("-", "_"))[:40] or "default"
    clean_sub = "".join(ch for ch in str(subagent_id or "") if ch.isalnum() or ch in ("-", "_"))[:32]
    eff_tx_id = tx_id or (f"{clean_sid}_{clean_sub}" if clean_sub else clean_sid)
    tx = PersistentWorkspaceTx(workspace_root, eff_tx_id)
    if not tx.manifest_path.is_file():
        tx._save({"tx_id": tx.tx_id, "files": {}})
    ptr = _active_tx_pointer(workspace_root, session_id, subagent_id)
    tx._write_atomic(
        ptr,
        json.dumps({"tx_id": tx.tx_id, "session_id": str(session_id), "subagent_id": str(subagent_id)}, sort_keys=True).encode("utf-8"),
    )
    return tx


def get_active_tx(
    workspace_root: Path | str,
    session_id: str,
    *,
    subagent_id: str = "",
) -> Optional[PersistentWorkspaceTx]:
    """Return the active `PersistentWorkspaceTx` for a session/subagent if one is open."""
    ptr = _active_tx_pointer(workspace_root, session_id, subagent_id)
    if not ptr.is_file() and subagent_id:
        ptr = _active_tx_pointer(workspace_root, session_id, "")
    if not ptr.is_file():
        return None
    try:
        meta = json.loads(ptr.read_text(encoding="utf-8"))
        tx_id = str(meta.get("tx_id") or "")
        if not tx_id:
            return None
        return PersistentWorkspaceTx(workspace_root, tx_id)
    except (OSError, ValueError, WorkspaceTransactionError):
        return None


def clear_active_tx(workspace_root: Path | str, session_id: str, *, subagent_id: str = "") -> None:
    """Remove the active transaction pointer file."""
    ptr = _active_tx_pointer(workspace_root, session_id, subagent_id)
    try:
        if ptr.is_file():
            ptr.unlink()
    except OSError:
        pass


__all__ = [
    "DEFAULT_SKIP_DIRS",
    "PersistentWorkspaceTx",
    "TransactionRecord",
    "WorkspaceTransactionError",
    "WorkspaceTransactionManager",
    "clear_active_tx",
    "get_active_tx",
    "open_active_tx",
    "run_speculative_transaction",
]
