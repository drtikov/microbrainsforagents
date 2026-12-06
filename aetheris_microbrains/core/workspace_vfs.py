"""Transactional Copy-on-Write / Worktree Virtual Filesystem (`Mini-OS 9`, pure stdlib).

Provides per-session isolated workspace mounts (`git worktree` when available or
clean overlay directory copies) so concurrent subagents can edit and test files
without clobbering each other's working tree. On ``commit()``, modified/added
files are verified for Python/JSON syntax errors, secret leaks, protected
stateful database writebacks, and base-file optimistic concurrency conflicts
before atomic writeback.

Security boundary note:
  ``TransactionalWorkspaceVFS`` isolates workspace copies and blocks accidental
  writeback of stateful database files (e.g., ``*.db``, ``*.sqlite*``) on
  ``commit()``, but it is NOT an OS-level filesystem confinement boundary by
  itself. To stop a subprocess from directly opening a live database outside the
  mount (e.g., via absolute paths or ``DROP TABLE`` in Python/pytest), keep live
  databases outside the process's writable filesystem view using OS confinement
  (Landlock, Seatbelt, or container read-only bind-mounts) and expose only a
  disposable copy or read-only descriptor inside the sandbox.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple

from .atomic import atomic_replace
from .runtime_paths import file_lock, get_state_dir
from .secrets import scrub_tool_output

_VFS_COMMIT_THREAD_GUARD = threading.Lock()
_VFS_COMMIT_THREAD_LOCKS: Dict[str, threading.Lock] = {}


def _get_thread_commit_lock(key: str) -> threading.Lock:
    """Return an in-process per-workspace lock to pair with cross-process ``file_lock``."""
    with _VFS_COMMIT_THREAD_GUARD:
        lock = _VFS_COMMIT_THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _VFS_COMMIT_THREAD_LOCKS[key] = lock
        return lock


def _has_symlink_component(target: Path, root_dir: Path) -> bool:
    """Return True if ``target`` or any intermediate segment below ``root_dir`` is a symlink."""
    try:
        rel = target.relative_to(root_dir)
    except ValueError:
        return True
    cur = root_dir
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def _is_safe_commit_target(target: Path, root_dir: Path, resolved_root: Path) -> bool:
    """Verify ``target`` contains no symlink path segments under ``root_dir`` and resolves inside ``resolved_root``."""
    return not _has_symlink_component(target, root_dir) and _is_within_root(target, resolved_root)

_DEFAULT_SKIP_DIRS = frozenset({
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "target",
    ".pytest_cache",
})

DEFAULT_PROTECTED_STATEFUL_SUFFIXES = frozenset({
    ".db",
    ".sqlite",
    ".sqlite3",
    ".db-wal",
    ".db-shm",
    ".db-journal",
    ".sqlite-wal",
    ".sqlite-shm",
    ".sqlite-journal",
    ".sqlite3-wal",
    ".sqlite3-shm",
    ".sqlite3-journal",
    ".duckdb",
    ".duckdb.wal",
    ".lmdb",
    ".mdb",
})


def is_protected_stateful_file(rel_posix: str) -> bool:
    """Return True if ``rel_posix`` matches a stateful local database file suffix."""
    low = str(rel_posix or "").strip().lower()
    return any(low.endswith(sfx) for sfx in DEFAULT_PROTECTED_STATEFUL_SUFFIXES)


def _mark_readonly_stateful_copies(root: Path) -> None:
    """Set copied database files inside an isolated mount read-only (0o444)."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in _DEFAULT_SKIP_DIRS]
        cur = Path(dirpath)
        for fname in filenames:
            if not is_protected_stateful_file(fname):
                continue
            fp = cur / fname
            if fp.is_symlink() or not fp.is_file():
                continue
            try:
                os.chmod(fp, 0o444)
            except OSError:
                pass


def _rmtree_force_readonly(func: Any, path: str, _exc_info: Any) -> None:
    try:
        os.chmod(path, 0o700 if os.path.isdir(path) else 0o600)
        func(path)
    except OSError:
        pass


def _safe_slug(session_id: str) -> str:
    raw = str(session_id or "default").strip() or "default"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)[:64] or "default"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_within_root(path: Path, resolved_root: Path) -> bool:
    """Return True iff ``path`` resolves inside ``resolved_root`` (blocks symlink escapes)."""
    try:
        return path.resolve().is_relative_to(resolved_root)
    except (OSError, ValueError):
        return False


def _snapshot_tree(root: Path, *, max_file_bytes: Optional[int] = None) -> Dict[str, str]:
    """Return mapping of POSIX relative path -> SHA-256 hex digest for regular files under ``root``."""
    out: Dict[str, str] = {}
    resolved_root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        dirnames[:] = [d for d in dirnames if d not in _DEFAULT_SKIP_DIRS and not (cur / d).is_symlink()]
        for fname in filenames:
            if fname in _DEFAULT_SKIP_DIRS:
                continue
            fp = cur / fname
            if fp.is_symlink() or not fp.is_file() or not _is_within_root(fp, resolved_root):
                continue
            try:
                rel = fp.relative_to(root).as_posix()
                st = fp.stat()
                if max_file_bytes is not None and st.st_size > max_file_bytes:
                    out[rel] = f"oversize:{st.st_size}:{st.st_mtime_ns}"
                else:
                    out[rel] = _sha256_file(fp)
            except OSError:
                continue
    return out


def _copy_overlay(src_root: Path, dst_root: Path) -> None:
    dst_root.mkdir(parents=True, exist_ok=True)
    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in _DEFAULT_SKIP_DIRS]
        rel_dir = Path(dirpath).relative_to(src_root)
        target_dir = dst_root / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in filenames:
            if fname in _DEFAULT_SKIP_DIRS:
                continue
            src_file = Path(dirpath) / fname
            if src_file.is_symlink() or not src_file.is_file():
                continue
            shutil.copy2(src_file, target_dir / fname)


def _prune_missing_files(src_root: Path, dst_root: Path) -> None:
    """Remove files/dirs from ``dst_root`` (e.g. a detached git worktree) that no longer exist in ``src_root``."""
    for dirpath, dirnames, filenames in os.walk(dst_root, topdown=False, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(dst_root)
        if any(part in _DEFAULT_SKIP_DIRS for part in rel_dir.parts):
            continue
        for fname in filenames:
            if fname in _DEFAULT_SKIP_DIRS:
                continue
            dst_file = cur / fname
            if not (src_root / rel_dir / fname).exists():
                try:
                    dst_file.unlink()
                except OSError:
                    pass
        if cur != dst_root and not (src_root / rel_dir).exists():
            try:
                cur.rmdir()
            except OSError:
                pass


def _check_file_safety(path: Path, rel_posix: str) -> Optional[str]:
    """Check a modified/added file for syntax errors or leaked credentials."""
    try:
        if path.stat().st_size > 4 * 1024 * 1024:
            return None
        raw = path.read_bytes()
    except OSError as exc:
        return f"read_error:{rel_posix}:{exc}"
    if b"\x00" in raw[:4096]:
        return None
    text = raw.decode("utf-8", errors="replace")
    if bool(scrub_tool_output(text).get("secrets_found")):
        return f"secret_leak_detected:{rel_posix}"
    suffix = path.suffix.lower()
    if suffix == ".py":
        try:
            ast.parse(text, filename=rel_posix)
        except SyntaxError as exc:
            return f"python_syntax_error:{rel_posix}:L{exc.lineno}:{exc.msg}"
    elif suffix == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            return f"json_syntax_error:{rel_posix}:L{exc.lineno}:{exc.msg}"
    return None


def _snapshot_text_contents(root: Path, *, max_file_bytes: int = 512 * 1024) -> Dict[str, str]:
    """Capture bounded UTF-8 text contents for 3-way merge base tracking (skips DBs & binary files)."""
    out: Dict[str, str] = {}
    resolved_root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        dirnames[:] = [d for d in dirnames if d not in _DEFAULT_SKIP_DIRS and not (cur / d).is_symlink()]
        for fname in filenames:
            if fname in _DEFAULT_SKIP_DIRS or is_protected_stateful_file(fname):
                continue
            fp = cur / fname
            if fp.is_symlink() or not fp.is_file() or not _is_within_root(fp, resolved_root):
                continue
            try:
                if fp.stat().st_size > max_file_bytes:
                    continue
                raw = fp.read_bytes()
                if b"\x00" in raw[:4096]:
                    continue
                rel = fp.relative_to(root).as_posix()
                out[rel] = raw.decode("utf-8", errors="replace")
            except OSError:
                continue
    return out


def merge_three_way(base_text: str, head_text: str, mount_text: str) -> Tuple[bool, str, List[str]]:
    """Deterministic pure-stdlib line-level 3-way merge using ``difflib.SequenceMatcher``.

    Returns ``(ok, merged_text, conflict_ranges)``. Disjoint edits relative to ``base_text``
    are merged cleanly; overlapping edits or divergent same-point insertions report conflicts.
    """
    base_lines = base_text.replace("\r\n", "\n").splitlines(keepends=True)
    head_lines = head_text.replace("\r\n", "\n").splitlines(keepends=True)
    mount_lines = mount_text.replace("\r\n", "\n").splitlines(keepends=True)

    def _collect_edits(side: List[str], tag_side: str) -> List[Tuple[int, int, List[str], str]]:
        sm = difflib.SequenceMatcher(None, base_lines, side, autojunk=False)
        edits: List[Tuple[int, int, List[str], str]] = []
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op != "equal":
                edits.append((i1, i2, side[j1:j2], tag_side))
        return edits

    e_head = _collect_edits(head_lines, "head")
    e_mount = _collect_edits(mount_lines, "mount")

    # Detect overlaps between head and mount edits
    conflicts: List[str] = []
    for h1, h2, h_rep, _ in e_head:
        for m1, m2, m_rep, _ in e_mount:
            if h1 == h2 and m1 == m2 and h1 == m1:
                if h_rep != m_rep:
                    conflicts.append(f"L{h1 + 1}")
            elif h1 < m2 and m1 < h2:
                conflicts.append(f"L{max(h1, m1) + 1}-L{max(h2, m2)}")
            elif h1 == h2 and m1 <= h1 <= m2:
                conflicts.append(f"L{h1 + 1}")
            elif m1 == m2 and h1 <= m1 <= h2:
                conflicts.append(f"L{m1 + 1}")
    if conflicts:
        return False, "", conflicts

    # Combine disjoint edits (deduplicating identical same-point insertions)
    merged_edits: List[Tuple[int, int, List[str]]] = []
    seen_same_point = set()
    for h1, h2, h_rep, _ in e_head:
        matched_identical = any(
            h1 == h2 == m1 == m2 and h_rep == m_rep for m1, m2, m_rep, _ in e_mount
        )
        if matched_identical:
            seen_same_point.add((h1, h2))
        merged_edits.append((h1, h2, h_rep))
    for m1, m2, m_rep, _ in e_mount:
        if (m1, m2) in seen_same_point:
            continue
        merged_edits.append((m1, m2, m_rep))

    merged_edits.sort(key=lambda e: (e[0], e[1]))
    out_lines: List[str] = []
    cursor = 0
    for i1, i2, rep, in merged_edits:
        if cursor < i1:
            out_lines.extend(base_lines[cursor:i1])
        out_lines.extend(rep)
        cursor = max(cursor, i2)
    if cursor < len(base_lines):
        out_lines.extend(base_lines[cursor:])
    return True, "".join(out_lines), []


@dataclass
class MountedSessionVFS:
    session_id: str
    base_dir: Path
    mount_dir: Path
    strategy: str
    base_hashes: Dict[str, str]
    base_contents: Dict[str, str] = field(default_factory=dict)


def _read_bytes_nofollow(path: Path, resolved_root: Path) -> bytes:
    """Read file bytes in one verified step, refusing symlinks, escapes, and special files (AUD-07)."""
    if path.is_symlink() or not _is_within_root(path, resolved_root):
        raise PermissionError(f"symlink_or_path_escape:{path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"non_regular_file:{path}")
        if not _is_within_root(path, resolved_root):
            raise PermissionError(f"path_escaped_during_open:{path}")
        chunks: List[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


class TransactionalWorkspaceVFS:
    """Per-session isolated worktree / overlay VFS with atomic conflict & security gated commit."""

    def __init__(self, mount_root: Optional[Path | str] = None) -> None:
        self.mount_root = (
            Path(mount_root).resolve()
            if mount_root is not None
            else (get_state_dir() / "vfs_mounts").resolve()
        )
        self._mounts: Dict[str, MountedSessionVFS] = {}

    def _ensure_safe_mount_root(self) -> None:
        if self.mount_root.is_symlink():
            raise ValueError(f"Refusing symlinked VFS mount_root: {self.mount_root}")
        if not self.mount_root.exists():
            self.mount_root.mkdir(parents=True, exist_ok=True)
            if os.name != "nt":
                try:
                    os.chmod(self.mount_root, 0o700)
                except OSError:
                    pass
        if os.name != "nt":
            st = self.mount_root.lstat()
            if hasattr(os, "getuid") and int(st.st_uid) != int(os.getuid()):
                raise PermissionError(f"VFS mount_root owned by wrong UID: {self.mount_root}")
            if (int(st.st_mode) & 0o002) != 0:
                raise PermissionError(f"VFS mount_root must not be world-writable: {self.mount_root}")

    def _manifest_path(self, session_id: str) -> Path:
        return self.mount_root / f".vfs_{_safe_slug(session_id)}.json"

    def _save_manifest(self, rec: MountedSessionVFS) -> None:
        self._ensure_safe_mount_root()
        mp = self._manifest_path(rec.session_id)
        payload = json.dumps({
            "session_id": rec.session_id,
            "base_dir": str(rec.base_dir),
            "mount_dir": str(rec.mount_dir),
            "strategy": rec.strategy,
            "base_hashes": rec.base_hashes,
            "base_contents": rec.base_contents,
        })
        fd, tmp_name = tempfile.mkstemp(prefix=f".{mp.name}.", dir=str(self.mount_root))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
            atomic_replace(tmp_name, mp)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _load_manifest(self, session_id: str) -> Optional[MountedSessionVFS]:
        mp = self._manifest_path(session_id)
        if mp.is_symlink() or not mp.is_file():
            return None
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        try:
            mount_dir = Path(str(data.get("mount_dir") or "")).resolve()
            base_dir = Path(str(data.get("base_dir") or "")).resolve()
            root_resolved = self.mount_root.resolve()
        except Exception:
            return None
        if not mount_dir.is_relative_to(root_resolved):
            return None
        if not mount_dir.is_dir() or not base_dir.is_dir():
            return None
        rec = MountedSessionVFS(
            session_id=str(data.get("session_id") or session_id),
            base_dir=base_dir,
            mount_dir=mount_dir,
            strategy=str(data.get("strategy") or "overlay"),
            base_hashes=dict(data.get("base_hashes") or {}),
            base_contents=dict(data.get("base_contents") or {}),
        )
        self._mounts[rec.session_id] = rec
        return rec

    def mount(
        self,
        session_id: str,
        base_dir: Path | str,
        *,
        strategy: str = "auto",
        readonly_stateful_copies: bool = True,
    ) -> MountedSessionVFS:
        """Mount an isolated workspace copy (or detached git worktree) for ``session_id``."""
        sid = str(session_id or "default").strip() or "default"
        if sid in self._mounts:
            self.abort(sid)
        base = Path(base_dir).resolve()
        if not base.is_dir():
            raise ValueError(f"base_dir is not a directory: {base}")

        self.mount_root.mkdir(parents=True, exist_ok=True)
        mount_dir = Path(tempfile.mkdtemp(prefix=f"vfs_{_safe_slug(sid)}_", dir=str(self.mount_root)))
        base_hashes = _snapshot_tree(base)

        eff_strategy = str(strategy or "auto").strip().lower()
        used_strategy = "overlay"
        if eff_strategy in {"auto", "worktree"} and (base / ".git").exists():
            wt_target = mount_dir / "wt"
            res = subprocess.run(  # aetheris: allow subprocess_call:run -- detached git worktree mount
                ["git", "-C", str(base), "worktree", "add", "--detach", str(wt_target), "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0 and wt_target.is_dir():
                mount_dir = wt_target
                used_strategy = "worktree"
                _copy_overlay(base, mount_dir)
                _prune_missing_files(base, mount_dir)
                base_hashes = _snapshot_tree(base)
            else:
                _copy_overlay(base, mount_dir)
        else:
            _copy_overlay(base, mount_dir)

        if readonly_stateful_copies:
            _mark_readonly_stateful_copies(mount_dir)

        rec = MountedSessionVFS(
            session_id=sid,
            base_dir=base,
            mount_dir=mount_dir,
            strategy=used_strategy,
            base_hashes=base_hashes,
            base_contents=_snapshot_text_contents(base),
        )
        self._mounts[sid] = rec
        self._save_manifest(rec)
        return rec

    def get_mount(self, session_id: str) -> Optional[MountedSessionVFS]:
        sid = str(session_id or "default").strip() or "default"
        rec = self._mounts.get(sid)
        if rec is None:
            rec = self._load_manifest(sid)
        return rec

    def diff_files(self, session_id: str) -> Dict[str, List[str]]:
        """Return ``{added, modified, deleted}`` relative POSIX paths inside ``session_id``'s mount."""
        rec = self.get_mount(session_id)
        if rec is None:
            raise KeyError(f"No active VFS mount for session {session_id!r}")
        cur_hashes = _snapshot_tree(rec.mount_dir)
        added = sorted(p for p in cur_hashes if p not in rec.base_hashes)
        deleted = sorted(
            p for p in rec.base_hashes
            if p not in cur_hashes and not (rec.mount_dir / p).exists()
        )
        modified = sorted(p for p in cur_hashes if p in rec.base_hashes and cur_hashes[p] != rec.base_hashes[p])
        return {"added": added, "modified": modified, "deleted": deleted}

    def snapshot_merkle_root(self, session_id: str) -> str:
        """Compute deterministic SHA-256 Merkle root over the current file tree in ``session_id``'s mount."""
        rec = self.get_mount(session_id)
        if rec is None:
            raise KeyError(f"No active VFS mount for session {session_id!r}")
        hashes = _snapshot_tree(rec.mount_dir)
        h = hashlib.sha256()
        for rel in sorted(hashes):
            h.update(f"{rel}:{hashes[rel]}\n".encode("utf-8"))
        return h.hexdigest()

    def build_confined_sandbox_args(
        self,
        session_id: str,
        *,
        deny_net: bool = True,
        max_mem_mb: Optional[int] = None,
        max_cpu_pct: Optional[int] = None,
    ) -> List[str]:
        """Return ``aetheris-gate sandbox`` flags confining a subprocess to ``session_id``'s VFS mount."""
        rec = self.get_mount(session_id)
        if rec is None:
            raise KeyError(f"No active VFS mount for session {session_id!r}")
        args = ["--cwd", str(rec.mount_dir), "--rw", str(rec.mount_dir), "--strip-secrets"]
        if deny_net:
            args.append("--deny-net")
        if max_mem_mb is not None and int(max_mem_mb) > 0:
            args.extend(["--max-mem-mb", str(int(max_mem_mb))])
        if max_cpu_pct is not None and 1 <= int(max_cpu_pct) <= 100:
            args.extend(["--max-cpu-pct", str(int(max_cpu_pct))])
        return args

    def commit(
        self,
        session_id: str,
        *,
        run_ast_and_secret_check: bool = True,
        check_conflicts: bool = True,
        allow_stateful_writeback: bool = False,
        allow_three_way_merge: bool = False,
    ) -> Dict[str, Any]:
        """Validate changed files, check OCC / 3-way merge conflicts, atomically apply to ``base_dir``, and unmount."""
        rec = self.get_mount(session_id)
        if rec is None:
            raise KeyError(f"No active VFS mount for session {session_id!r}")

        resolved_base = rec.base_dir.resolve()
        base_hash = hashlib.sha256(str(resolved_base).encode("utf-8")).hexdigest()[:16]
        commit_lock_target = self.mount_root / f"commit_{base_hash}"
        with _get_thread_commit_lock(str(resolved_base)), file_lock(commit_lock_target):
            return self._commit_locked(
                session_id,
                resolved_base=resolved_base,
                run_ast_and_secret_check=run_ast_and_secret_check,
                check_conflicts=check_conflicts,
                allow_stateful_writeback=allow_stateful_writeback,
                allow_three_way_merge=allow_three_way_merge,
            )

    def _commit_locked(
        self,
        session_id: str,
        *,
        resolved_base: Path,
        run_ast_and_secret_check: bool,
        check_conflicts: bool,
        allow_stateful_writeback: bool,
        allow_three_way_merge: bool,
    ) -> Dict[str, Any]:
        rec = self.get_mount(session_id)
        if rec is None:
            raise KeyError(f"No active VFS mount for session {session_id!r}")

        diff = self.diff_files(session_id)
        touched = diff["added"] + diff["modified"]

        if not allow_stateful_writeback:
            blocked_stateful = sorted(
                rel for rel in (touched + diff["deleted"])
                if is_protected_stateful_file(rel)
            )
            if blocked_stateful:
                self.abort(session_id)
                return {
                    "committed": False,
                    "reason": f"protected_stateful_file_modification:{blocked_stateful[0]}",
                    "protected_stateful_files": blocked_stateful,
                    "diff": diff,
                }

        if run_ast_and_secret_check:
            for rel in touched:
                err = _check_file_safety(rec.mount_dir / rel, rel)
                if err is not None:
                    self.abort(session_id)
                    return {
                        "committed": False,
                        "reason": err,
                        "diff": diff,
                    }

        merged_overrides: Dict[str, bytes] = {}
        merged_files: List[str] = []
        if check_conflicts:
            now_base = _snapshot_tree(rec.base_dir)
            conflicts: List[str] = []
            for rel in touched + diff["deleted"]:
                orig_h = rec.base_hashes.get(rel)
                cur_h = now_base.get(rel)
                if orig_h != cur_h:
                    if (
                        allow_three_way_merge
                        and rel in rec.base_contents
                        and (rec.base_dir / rel).is_file()
                        and (rec.mount_dir / rel).is_file()
                    ):
                        try:
                            head_text = (rec.base_dir / rel).read_text(encoding="utf-8", errors="replace")
                            mount_text = (rec.mount_dir / rel).read_text(encoding="utf-8", errors="replace")
                            ok_m, merged_txt, _ = merge_three_way(rec.base_contents[rel], head_text, mount_text)
                        except OSError:
                            ok_m, merged_txt = False, ""
                        if ok_m:
                            merged_path = rec.mount_dir / rel
                            merged_bytes = merged_txt.encode("utf-8")
                            if run_ast_and_secret_check:
                                tmp_fd, tmp_chk = tempfile.mkstemp(prefix=".merge_chk_", suffix=merged_path.suffix)
                                try:
                                    with os.fdopen(tmp_fd, "wb") as tfh:
                                        tfh.write(merged_bytes)
                                    m_err = _check_file_safety(Path(tmp_chk), rel)
                                finally:
                                    try:
                                        os.unlink(tmp_chk)
                                    except OSError:
                                        pass
                                if m_err is not None:
                                    self.abort(session_id)
                                    return {
                                        "committed": False,
                                        "reason": f"merged_{m_err}",
                                        "diff": diff,
                                    }
                            merged_overrides[rel] = merged_bytes
                            merged_files.append(rel)
                            continue
                    conflicts.append(rel)
            if conflicts:
                self.abort(session_id)
                return {
                    "committed": False,
                    "reason": "base_conflict",
                    "conflicts": sorted(conflicts),
                    "diff": diff,
                }

        resolved_mount = rec.mount_dir.resolve()
        staged_payloads: List[Tuple[str, Path, bytes]] = []
        for rel in touched:
            src = rec.mount_dir / rel
            dst = rec.base_dir / rel
            if (
                not _is_safe_commit_target(dst, rec.base_dir, resolved_base)
                or _has_symlink_component(src, rec.mount_dir)
            ):
                self.abort(session_id)
                return {
                    "committed": False,
                    "reason": f"symlink_or_path_escape:{rel}",
                    "diff": diff,
                }
            try:
                data = merged_overrides[rel] if rel in merged_overrides else _read_bytes_nofollow(src, resolved_mount)
            except (OSError, PermissionError):
                self.abort(session_id)
                return {
                    "committed": False,
                    "reason": f"symlink_or_path_escape:{rel}",
                    "diff": diff,
                }
            staged_payloads.append((rel, dst, data))

        for rel in diff["deleted"]:
            dst = rec.base_dir / rel
            if not _is_safe_commit_target(dst, rec.base_dir, resolved_base):
                self.abort(session_id)
                return {
                    "committed": False,
                    "reason": f"symlink_or_path_escape:{rel}",
                    "diff": diff,
                }

        for rel, dst, _data in staged_payloads:
            if not _is_safe_commit_target(dst, rec.base_dir, resolved_base):
                self.abort(session_id)
                return {
                    "committed": False,
                    "reason": f"symlink_or_path_escape:{rel}",
                    "diff": diff,
                }

        for rel, dst, data in staged_payloads:
            if not _is_safe_commit_target(dst.parent, rec.base_dir, resolved_base):
                self.abort(session_id)
                return {
                    "committed": False,
                    "reason": f"symlink_or_path_escape:{rel}",
                    "diff": diff,
                }
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not _is_safe_commit_target(dst, rec.base_dir, resolved_base):
                self.abort(session_id)
                return {
                    "committed": False,
                    "reason": f"symlink_or_path_escape:{rel}",
                    "diff": diff,
                }
            fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.vfs.", dir=str(dst.parent))
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                    fh.flush()
                if not _is_safe_commit_target(dst, rec.base_dir, resolved_base):
                    raise PermissionError(f"dst_escaped:{dst}")
                atomic_replace(tmp_name, dst)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

        for rel in diff["deleted"]:
            dst = rec.base_dir / rel
            if _is_safe_commit_target(dst, rec.base_dir, resolved_base) and dst.is_file():
                try:
                    dst.unlink()
                except OSError:
                    pass

        self.abort(session_id)
        return {
            "committed": True,
            "reason": "ok",
            "strategy": rec.strategy,
            "merged_files": merged_files,
            "diff": diff,
        }

    def abort(self, session_id: str) -> bool:
        """Discard and clean up an isolated VFS mount without touching ``base_dir``."""
        sid = str(session_id or "default").strip() or "default"
        rec = self._mounts.pop(sid, None)
        if rec is None:
            rec = self._load_manifest(sid)
            if rec is not None:
                self._mounts.pop(sid, None)
        mp = self._manifest_path(sid)
        if mp.is_file():
            try:
                mp.unlink()
            except OSError:
                pass
        if rec is None:
            return False
        if rec.strategy == "worktree":
            subprocess.run(  # aetheris: allow subprocess_call:run -- remove detached git worktree
                ["git", "-C", str(rec.base_dir), "worktree", "remove", "--force", str(rec.mount_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            cleanup_dir = rec.mount_dir.parent
        else:
            cleanup_dir = rec.mount_dir
        if cleanup_dir.exists():
            try:
                shutil.rmtree(cleanup_dir, onerror=_rmtree_force_readonly)
            except OSError:
                pass
        return True


__all__ = [
    "DEFAULT_PROTECTED_STATEFUL_SUFFIXES",
    "MountedSessionVFS",
    "TransactionalWorkspaceVFS",
    "is_protected_stateful_file",
    "merge_three_way",
]
