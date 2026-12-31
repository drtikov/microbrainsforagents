"""OS-Level Capability Boundaries, `dir_fd` TOCTOU Pinning, Sandbox Carve-Outs & UDS Peer Auth (pure stdlib).

Implements the v0.47.0 Tier-0 OS capability boundary plane:
  1. `PinnedDirectoryCapabilityHandle`: `openat2`-equivalent step-by-step POSIX `dir_fd`
     component walk (`O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`) + Windows per-component
     reparse-point checking (`FILE_ATTRIBUTE_REPARSE_POINT`) + `(st_dev, st_ino, sha256)`
     preimage-sealed atomic writes (`os.replace(..., src_dir_fd=..., dst_dir_fd=...)`).
  2. `compile_capability_kernel_carveouts`: compiles writable workspace sandboxes into
     non-overlapping secret blackholes (`~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, `.env*`,
     `.git-credentials`) and immutable control-plane read-only shields (`.git/hooks`,
     `.git/config`, `.github/workflows`, `.mcp.json`, `.vscode/tasks.json`, `CLAUDE.md`,
     `AGENTS.md`, `MEMORY.md`), enforcing Decision D1 Option A (`strict`/`prod`/`embodied`
     fail closed when required kernel sandbox is unavailable; `dev`/`balanced` warn + audit).
  3. `verify_uds_peer_credentials`: server-side `SO_PEERCRED` (Linux) / `LOCAL_PEERCRED`
     (macOS/BSD) UID verification on accepted Unix domain sockets before reading bytes.
  4. `evaluate_os_capability_and_toctou_calibration`: deterministic self-test corpus.
"""

from __future__ import annotations

import hashlib
import os
import posixpath
import secrets
import socket
import stat
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .native_rt_bridge import get_native_rt_bridge

FILE_ATTRIBUTE_REPARSE_POINT = 0x0400

_STRICT_PROFILES: frozenset[str] = frozenset({"strict", "prod", "production", "embodied"})

_WINDOWS_RESERVED_DEVICES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

DEFAULT_HOME_SECRET_DIRS: Tuple[str, ...] = (".ssh", ".aws", ".gnupg", ".kube")

DEFAULT_SECRET_BLACKHOLE_RELPATHS: Tuple[str, ...] = (
    ".env",
    ".env.local",
    ".env.production",
    ".git-credentials",
)

DEFAULT_CONTROL_PLANE_RO_RELPATHS: Tuple[str, ...] = (
    ".git/hooks",
    ".git/config",
    ".github/workflows",
    ".mcp.json",
    ".vscode/tasks.json",
    "CLAUDE.md",
    "AGENTS.md",
    "MEMORY.md",
)


class ConfinedPathError(ValueError):
    """Raised when a confined path walk or inode-preimage check fails closed."""


def _sha256_u64(data: bytes) -> int:
    digest = hashlib.sha256(data).digest()
    return int.from_bytes(digest[:8], "big")


def _is_reparse_or_symlink(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    return bool(file_attrs & FILE_ATTRIBUTE_REPARSE_POINT)


def _py_verify_confined_path_seal(
    *,
    is_relative: bool,
    has_dotdot_or_nul: bool,
    intermediate_symlink_or_reparse: bool,
    leaf_symlink_or_nonregular: bool,
    has_device_or_ads_syntax: bool,
    expected_dev: int,
    observed_dev: int,
    expected_ino: int,
    observed_ino: int,
    preimage_hash64_expected: int,
    preimage_hash64_observed: int,
    check_preimage: bool,
) -> int:
    if not is_relative or has_dotdot_or_nul:
        return 1
    if has_device_or_ads_syntax:
        return 3
    if intermediate_symlink_or_reparse or leaf_symlink_or_nonregular:
        return 2
    if expected_dev != observed_dev or expected_ino != observed_ino:
        return 4
    if check_preimage and preimage_hash64_expected != preimage_hash64_observed:
        return 4
    return 0


def _verify_confined_path_seal_attested(
    *,
    is_relative: bool,
    has_dotdot_or_nul: bool,
    intermediate_symlink_or_reparse: bool,
    leaf_symlink_or_nonregular: bool,
    has_device_or_ads_syntax: bool,
    expected_dev: int,
    observed_dev: int,
    expected_ino: int,
    observed_ino: int,
    preimage_hash64_expected: int,
    preimage_hash64_observed: int,
    check_preimage: bool,
) -> int:
    bridge = get_native_rt_bridge()
    if bridge is not None:
        return bridge.verify_confined_path_seal(
            is_relative=is_relative,
            has_dotdot_or_nul=has_dotdot_or_nul,
            intermediate_symlink_or_reparse=intermediate_symlink_or_reparse,
            leaf_symlink_or_nonregular=leaf_symlink_or_nonregular,
            has_device_or_ads_syntax=has_device_or_ads_syntax,
            expected_dev=expected_dev,
            observed_dev=observed_dev,
            expected_ino=expected_ino,
            observed_ino=observed_ino,
            preimage_hash64_expected=preimage_hash64_expected,
            preimage_hash64_observed=preimage_hash64_observed,
            check_preimage=check_preimage,
        )
    return _py_verify_confined_path_seal(
        is_relative=is_relative,
        has_dotdot_or_nul=has_dotdot_or_nul,
        intermediate_symlink_or_reparse=intermediate_symlink_or_reparse,
        leaf_symlink_or_nonregular=leaf_symlink_or_nonregular,
        has_device_or_ads_syntax=has_device_or_ads_syntax,
        expected_dev=expected_dev,
        observed_dev=observed_dev,
        expected_ino=expected_ino,
        observed_ino=observed_ino,
        preimage_hash64_expected=preimage_hash64_expected,
        preimage_hash64_observed=preimage_hash64_observed,
        check_preimage=check_preimage,
    )


def _py_verify_uds_peer_and_carveout(
    *,
    peer_uid: int,
    expected_uid: int,
    dir_mode_0700_ok: bool,
    socket_not_symlink: bool,
    writable_mask: int,
    secret_blackhole_mask: int,
    control_plane_ro_mask: int,
    kernel_sandbox_available: bool,
    strict_profile: bool,
    require_kernel_sandbox: bool,
) -> Tuple[int, bool]:
    if int(peer_uid) != int(expected_uid):
        return 1, False
    if not dir_mode_0700_ok or not socket_not_symlink:
        return 2, False
    if (int(writable_mask) & int(secret_blackhole_mask)) != 0:
        return 3, False
    if (int(writable_mask) & int(control_plane_ro_mask)) != 0:
        return 4, False
    if require_kernel_sandbox and not kernel_sandbox_available:
        if strict_profile:
            return 5, False
        return 0, True
    return 0, False


def _verify_uds_peer_and_carveout_attested(
    *,
    peer_uid: int,
    expected_uid: int,
    dir_mode_0700_ok: bool,
    socket_not_symlink: bool,
    writable_mask: int,
    secret_blackhole_mask: int,
    control_plane_ro_mask: int,
    kernel_sandbox_available: bool,
    strict_profile: bool,
    require_kernel_sandbox: bool,
) -> Tuple[int, bool]:
    bridge = get_native_rt_bridge()
    if bridge is not None:
        return bridge.verify_uds_peer_and_carveout(
            peer_uid=peer_uid,
            expected_uid=expected_uid,
            dir_mode_0700_ok=dir_mode_0700_ok,
            socket_not_symlink=socket_not_symlink,
            writable_mask=writable_mask,
            secret_blackhole_mask=secret_blackhole_mask,
            control_plane_ro_mask=control_plane_ro_mask,
            kernel_sandbox_available=kernel_sandbox_available,
            strict_profile=strict_profile,
            require_kernel_sandbox=require_kernel_sandbox,
        )
    return _py_verify_uds_peer_and_carveout(
        peer_uid=peer_uid,
        expected_uid=expected_uid,
        dir_mode_0700_ok=dir_mode_0700_ok,
        socket_not_symlink=socket_not_symlink,
        writable_mask=writable_mask,
        secret_blackhole_mask=secret_blackhole_mask,
        control_plane_ro_mask=control_plane_ro_mask,
        kernel_sandbox_available=kernel_sandbox_available,
        strict_profile=strict_profile,
        require_kernel_sandbox=require_kernel_sandbox,
    )


def _split_and_validate_relpath(rel_path: str | Path) -> Tuple[List[str], int]:
    """Validate relative path segments and return ``(parts, tcb_verdict_code)``."""
    raw = str(rel_path or "")
    has_nul = "\x00" in raw or not raw
    norm = raw.replace("\\", "/")
    is_windows_drive = len(norm) >= 2 and norm[0].isascii() and norm[0].isalpha() and norm[1] == ":"
    is_rel = not norm.startswith("/") and not is_windows_drive and not norm.startswith("//")
    has_dev_ads = (
        norm.startswith("//./")
        or norm.startswith("//?/")
        or ":" in norm
    )
    parts: List[str] = []
    has_dotdot = has_nul
    for seg in norm.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            has_dotdot = True
            continue
        stem = seg.split(".", 1)[0].strip().upper()
        if stem in _WINDOWS_RESERVED_DEVICES:
            has_dev_ads = True
        parts.append(seg)
    if not parts:
        has_dotdot = True

    rc = _verify_confined_path_seal_attested(
        is_relative=is_rel,
        has_dotdot_or_nul=has_dotdot,
        intermediate_symlink_or_reparse=False,
        leaf_symlink_or_nonregular=False,
        has_device_or_ads_syntax=has_dev_ads,
        expected_dev=0,
        observed_dev=0,
        expected_ino=0,
        observed_ino=0,
        preimage_hash64_expected=0,
        preimage_hash64_observed=0,
        check_preimage=False,
    )
    return parts, rc


def _supports_posix_dir_fd() -> bool:
    return (
        os.name == "posix"
        and hasattr(os, "O_DIRECTORY")
        and hasattr(os, "O_NOFOLLOW")
        and os.open in os.supports_dir_fd
        and (os.replace in os.supports_dir_fd or os.rename in os.supports_dir_fd)
        and os.stat in os.supports_dir_fd
    )


def verify_ancestors_no_symlink_or_reparse(root_dir: str | Path, target_path: str | Path) -> Tuple[bool, str]:
    """Verify every component from ``root_dir`` down to ``target_path`` is non-symlink & non-reparse."""
    root = Path(root_dir)
    tgt = Path(target_path)
    try:
        root_res = root.resolve(strict=False)
        tgt_abs = tgt if tgt.is_absolute() else (root_res / tgt)
        rel = tgt_abs.relative_to(root_res)
    except ValueError:
        return False, "path_escapes_workspace_root"

    parts, rc = _split_and_validate_relpath(rel.as_posix())
    if rc != 0:
        return False, f"confined_path_rejected:{rc}"

    cur = root_res
    try:
        root_st = os.lstat(cur)
    except OSError as exc:
        return False, f"root_stat_failed:{exc}"
    if _is_reparse_or_symlink(root_st) or not stat.S_ISDIR(root_st.st_mode):
        return False, "root_not_real_directory"

    for i, part in enumerate(parts):
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            # Missing leaf or parent is allowed for existence-optional callers (caller checks).
            if i < len(parts) - 1:
                return True, "ok_missing_intermediate"
            return True, "ok_missing_leaf"
        except OSError as exc:
            return False, f"component_stat_failed:{exc}"
        if _is_reparse_or_symlink(st):
            return False, "symlink_or_reparse_point_blocked"
        if i < len(parts) - 1 and not stat.S_ISDIR(st.st_mode):
            return False, "intermediate_not_directory"
    return True, "ok_verified"


def _verify_win32_open_fd_confined(fd: int, root: Path) -> Tuple[bool, str]:
    """Confirm via `GetFinalPathNameByHandleW` that an open Windows handle resides inside `root`."""
    if sys.platform != "win32":
        return True, "non_windows"
    import ctypes
    from ctypes import wintypes
    import msvcrt

    try:
        os_handle = msvcrt.get_osfhandle(fd)
    except OSError as exc:
        return False, f"win32_osfhandle_failed:{exc}"

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetFinalPathNameByHandleW.argtypes = [
        wintypes.HANDLE,
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
    ]
    kernel32.GetFinalPathNameByHandleW.restype = wintypes.DWORD

    buf = ctypes.create_unicode_buffer(32768)
    n = int(kernel32.GetFinalPathNameByHandleW(wintypes.HANDLE(os_handle), buf, len(buf), 0))
    if n <= 0 or n >= len(buf):
        return False, "win32_final_path_query_failed"
    final_raw = buf.value
    if final_raw.startswith("\\\\?\\UNC\\"):
        final_clean = "\\\\" + final_raw[8:]
    elif final_raw.startswith("\\\\?\\"):
        final_clean = final_raw[4:]
    else:
        final_clean = final_raw

    try:
        final_path = Path(final_clean).resolve(strict=False)
        root_res = root.resolve(strict=False)
        final_path.relative_to(root_res)
    except ValueError:
        return False, "win32_handle_escaped_workspace_root"
    return True, "ok_win32_handle_confined"


class PinnedDirectoryCapabilityHandle:
    """Confined workspace handle using POSIX `dir_fd` step-walk or Windows reparse/handle checks."""

    def __init__(self, root_dir: str | Path, *, require_kernel_dir_fd: bool = False) -> None:
        self.kernel_dir_fd_active = _supports_posix_dir_fd()
        self.toctou_guarantee_tier = (
            "kernel_dir_fd_pinned"
            if self.kernel_dir_fd_active
            else "windows_reparse_checked_narrow_toctou_window"
        )
        if require_kernel_dir_fd and not self.kernel_dir_fd_active:
            raise ConfinedPathError("kernel_dir_fd_required_unavailable")
        self.root = Path(root_dir).resolve(strict=False)
        if not self.root.exists() or not self.root.is_dir():
            raise ConfinedPathError("workspace_root_missing_or_not_dir")
        root_st = os.lstat(self.root)
        if _is_reparse_or_symlink(root_st):
            raise ConfinedPathError("workspace_root_symlink_or_reparse_forbidden")
        self.root_dev = int(root_st.st_dev)
        self.root_ino = int(root_st.st_ino)

    def _open_parent_dir_fd_posix(self, dir_parts: Sequence[str], *, create_dirs: bool = False) -> int:
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        cur_fd = os.open(str(self.root), dir_flags)
        try:
            for seg in dir_parts:
                if create_dirs:
                    try:
                        os.mkdir(seg, mode=0o700, dir_fd=cur_fd)
                    except FileExistsError:
                        # Directory may already exist; the O_DIRECTORY|O_NOFOLLOW open below validates it.
                        pass
                next_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
                os.close(cur_fd)
                cur_fd = next_fd
            return cur_fd
        except BaseException:
            os.close(cur_fd)
            raise

    def stat_pinned(self, rel_path: str | Path) -> Dict[str, Any]:
        """Inspect a confined file without following intermediate or leaf symlinks/reparse points."""
        parts, rc = _split_and_validate_relpath(rel_path)
        if rc != 0:
            raise ConfinedPathError(f"confined_path_rejected:{rc}")
        if _supports_posix_dir_fd():
            parent_fd = self._open_parent_dir_fd_posix(parts[:-1], create_dirs=False)
            try:
                st = os.stat(parts[-1], dir_fd=parent_fd, follow_symlinks=False)
            finally:
                os.close(parent_fd)
        else:
            ok, reason = verify_ancestors_no_symlink_or_reparse(self.root, self.root.joinpath(*parts))
            if not ok:
                raise ConfinedPathError(reason)
            st = os.lstat(self.root.joinpath(*parts))
        if _is_reparse_or_symlink(st) or not stat.S_ISREG(st.st_mode):
            raise ConfinedPathError("leaf_symlink_reparse_or_nonregular")
        return {
            "st_dev": int(st.st_dev),
            "st_ino": int(st.st_ino),
            "st_size": int(st.st_size),
            "mode_bits": int(st.st_mode & 0o777),
            "kernel_dir_fd_active": self.kernel_dir_fd_active,
            "toctou_guarantee_tier": self.toctou_guarantee_tier,
        }

    def read_bytes_pinned(
        self,
        rel_path: str | Path,
        *,
        max_bytes: int = 2_097_152,
        expected_dev: Optional[int] = None,
        expected_ino: Optional[int] = None,
        expected_sha256: str = "",
    ) -> bytes:
        """Read a confined regular file via pinned `dir_fd` walk & optional inode/preimage seal."""
        if max_bytes <= 0:
            raise ConfinedPathError("max_bytes_must_be_positive")
        parts, rc = _split_and_validate_relpath(rel_path)
        if rc != 0:
            raise ConfinedPathError(f"confined_path_rejected:{rc}")

        open_flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_BINARY", 0)
        )

        if _supports_posix_dir_fd():
            try:
                parent_fd = self._open_parent_dir_fd_posix(parts[:-1], create_dirs=False)
            except OSError as exc:
                raise ConfinedPathError(f"intermediate_dir_open_failed:{exc}") from exc
            try:
                fd = os.open(parts[-1], open_flags, dir_fd=parent_fd)
            except OSError as exc:
                raise ConfinedPathError(f"leaf_open_failed:{exc}") from exc
            finally:
                os.close(parent_fd)
        else:
            target = self.root.joinpath(*parts)
            ok, reason = verify_ancestors_no_symlink_or_reparse(self.root, target)
            if not ok:
                raise ConfinedPathError(reason)
            try:
                lst = os.lstat(target)
            except OSError as exc:
                raise ConfinedPathError(f"leaf_stat_failed:{exc}") from exc
            if _is_reparse_or_symlink(lst) or not stat.S_ISREG(lst.st_mode):
                raise ConfinedPathError("leaf_symlink_reparse_or_nonregular")
            try:
                fd = os.open(str(target), open_flags)
            except OSError as exc:
                raise ConfinedPathError(f"leaf_open_failed:{exc}") from exc

        try:
            if not self.kernel_dir_fd_active:
                ok_h, h_reason = _verify_win32_open_fd_confined(fd, self.root)
                if not ok_h:
                    raise ConfinedPathError(h_reason)
            st_before = os.fstat(fd)
            if not stat.S_ISREG(st_before.st_mode):
                raise ConfinedPathError("not_a_regular_file")
            if st_before.st_size > max_bytes:
                raise ConfinedPathError("file_exceeds_max_bytes")
            chunks = bytearray()
            while True:
                need = min(65536, (max_bytes + 1) - len(chunks))
                if need <= 0:
                    break
                block = os.read(fd, need)
                if not block:
                    break
                chunks.extend(block)
                if len(chunks) > max_bytes:
                    raise ConfinedPathError("file_exceeds_max_bytes")
            st_after = os.fstat(fd)
            data = bytes(chunks)
        finally:
            os.close(fd)

        exp_dev = int(st_before.st_dev) if expected_dev is None else int(expected_dev)
        exp_ino = int(st_before.st_ino) if expected_ino is None else int(expected_ino)
        obs_h64 = _sha256_u64(data)
        exp_h64 = int(expected_sha256[:16], 16) if len(expected_sha256) >= 16 else obs_h64
        seal_rc = _verify_confined_path_seal_attested(
            is_relative=True,
            has_dotdot_or_nul=False,
            intermediate_symlink_or_reparse=False,
            leaf_symlink_or_nonregular=False,
            has_device_or_ads_syntax=False,
            expected_dev=exp_dev,
            observed_dev=int(st_after.st_dev),
            expected_ino=exp_ino,
            observed_ino=int(st_after.st_ino),
            preimage_hash64_expected=exp_h64,
            preimage_hash64_observed=obs_h64,
            check_preimage=bool(expected_sha256),
        )
        if seal_rc != 0 or st_before.st_size != st_after.st_size:
            raise ConfinedPathError(f"inode_or_preimage_drift:{seal_rc}")
        return data

    def atomic_write_bytes_pinned(
        self,
        rel_path: str | Path,
        data: bytes,
        *,
        mode_bits: int = 0o600,
        expected_dev: Optional[int] = None,
        expected_ino: Optional[int] = None,
        expected_preimage_sha256: str = "",
        create_parents: bool = False,
    ) -> Dict[str, Any]:
        """Atomically write inside a pinned parent `dir_fd` after verifying inode & preimage."""
        parts, rc = _split_and_validate_relpath(rel_path)
        if rc != 0:
            raise ConfinedPathError(f"confined_path_rejected:{rc}")
        payload = bytes(data)
        leaf = parts[-1]
        tmp_name = f".{leaf}.pin.{secrets.token_hex(6)}.tmp"

        if _supports_posix_dir_fd():
            parent_fd = self._open_parent_dir_fd_posix(parts[:-1], create_dirs=create_parents)
            try:
                if expected_dev is not None or expected_ino is not None or expected_preimage_sha256:
                    try:
                        cur_st = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
                    except OSError as exc:
                        raise ConfinedPathError(f"preimage_target_missing:{exc}") from exc
                    if _is_reparse_or_symlink(cur_st) or not stat.S_ISREG(cur_st.st_mode):
                        raise ConfinedPathError("leaf_symlink_reparse_or_nonregular")
                    obs_h64 = 0
                    exp_h64 = 0
                    if expected_preimage_sha256:
                        cur_fd = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0), dir_fd=parent_fd)
                        try:
                            cur_bytes = os.read(cur_fd, max(1, cur_st.st_size + 1))
                        finally:
                            os.close(cur_fd)
                        obs_h64 = _sha256_u64(cur_bytes)
                        exp_h64 = int(expected_preimage_sha256[:16], 16)
                    seal_rc = _verify_confined_path_seal_attested(
                        is_relative=True,
                        has_dotdot_or_nul=False,
                        intermediate_symlink_or_reparse=False,
                        leaf_symlink_or_nonregular=False,
                        has_device_or_ads_syntax=False,
                        expected_dev=int(cur_st.st_dev if expected_dev is None else expected_dev),
                        observed_dev=int(cur_st.st_dev),
                        expected_ino=int(cur_st.st_ino if expected_ino is None else expected_ino),
                        observed_ino=int(cur_st.st_ino),
                        preimage_hash64_expected=exp_h64,
                        preimage_hash64_observed=obs_h64,
                        check_preimage=bool(expected_preimage_sha256),
                    )
                    if seal_rc != 0:
                        raise ConfinedPathError(f"inode_or_preimage_drift:{seal_rc}")

                tmp_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
                tmp_fd = os.open(tmp_name, tmp_flags, mode=mode_bits & 0o777, dir_fd=parent_fd)
                try:
                    mv = memoryview(payload)
                    written = 0
                    while written < len(mv):
                        n = os.write(tmp_fd, mv[written:])
                        written += n
                    os.fsync(tmp_fd)
                    os.fchmod(tmp_fd, mode_bits & 0o777)
                except BaseException:
                    os.close(tmp_fd)
                    os.unlink(tmp_name, dir_fd=parent_fd)
                    raise
                os.close(tmp_fd)
                try:
                    os.replace(tmp_name, leaf, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                except BaseException:
                    os.unlink(tmp_name, dir_fd=parent_fd)
                    raise
                new_st = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
                return {
                    "ok": True,
                    "backend": "posix_dir_fd",
                    "kernel_dir_fd_active": True,
                    "toctou_guarantee_tier": "kernel_dir_fd_pinned",
                    "st_dev": int(new_st.st_dev),
                    "st_ino": int(new_st.st_ino),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            finally:
                os.close(parent_fd)

        # Windows / fallback: explicit per-component reparse-point & preimage verification.
        target = self.root.joinpath(*parts)
        if create_parents:
            cur = self.root
            for seg in parts[:-1]:
                cur = cur / seg
                if os.path.lexists(cur):
                    st = os.lstat(cur)
                    if _is_reparse_or_symlink(st) or not stat.S_ISDIR(st.st_mode):
                        raise ConfinedPathError("intermediate_symlink_or_reparse_blocked")
                else:
                    cur.mkdir(exist_ok=True)
        ok, reason = verify_ancestors_no_symlink_or_reparse(self.root, target)
        if not ok:
            raise ConfinedPathError(reason)

        if expected_dev is not None or expected_ino is not None or expected_preimage_sha256:
            try:
                cur_st = os.lstat(target)
            except OSError as exc:
                raise ConfinedPathError(f"preimage_target_missing:{exc}") from exc
            if _is_reparse_or_symlink(cur_st) or not stat.S_ISREG(cur_st.st_mode):
                raise ConfinedPathError("leaf_symlink_reparse_or_nonregular")
            obs_h64 = 0
            exp_h64 = 0
            if expected_preimage_sha256:
                cur_bytes = target.read_bytes()
                obs_h64 = _sha256_u64(cur_bytes)
                exp_h64 = int(expected_preimage_sha256[:16], 16)
            seal_rc = _verify_confined_path_seal_attested(
                is_relative=True,
                has_dotdot_or_nul=False,
                intermediate_symlink_or_reparse=False,
                leaf_symlink_or_nonregular=False,
                has_device_or_ads_syntax=False,
                expected_dev=int(cur_st.st_dev if expected_dev is None else expected_dev),
                observed_dev=int(cur_st.st_dev),
                expected_ino=int(cur_st.st_ino if expected_ino is None else expected_ino),
                observed_ino=int(cur_st.st_ino),
                preimage_hash64_expected=exp_h64,
                preimage_hash64_observed=obs_h64,
                check_preimage=bool(expected_preimage_sha256),
            )
            if seal_rc != 0:
                raise ConfinedPathError(f"inode_or_preimage_drift:{seal_rc}")

        tmp_path = target.parent / tmp_name
        fd = os.open(
            str(tmp_path),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
            mode_bits & 0o777,
        )
        try:
            ok_h, h_reason = _verify_win32_open_fd_confined(fd, self.root)
            if not ok_h:
                os.close(fd)
                raise ConfinedPathError(h_reason)
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            ok2, reason2 = verify_ancestors_no_symlink_or_reparse(self.root, target)
            if not ok2:
                raise ConfinedPathError(reason2)
            os.replace(str(tmp_path), str(target))
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        new_st = os.lstat(target)
        return {
            "ok": True,
            "backend": "windows_reparse_checked",
            "kernel_dir_fd_active": False,
            "toctou_guarantee_tier": "windows_reparse_checked_narrow_toctou_window",
            "st_dev": int(new_st.st_dev),
            "st_ino": int(new_st.st_ino),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }


def _carveout_path_matches(glob_pat: str, protected_rel: str) -> bool:
    norm_g = posixpath.normpath(str(glob_pat or "").strip().replace("\\", "/")).removeprefix("./").lower()
    norm_p = posixpath.normpath(str(protected_rel or "").strip().replace("\\", "/")).removeprefix("./").lower()
    if not norm_g or not norm_p:
        return False
    return (
        norm_g == norm_p
        or norm_g.startswith(norm_p + "/")
        or norm_p.startswith(norm_g.rstrip("/*") + "/")
    )


def compile_capability_kernel_carveouts(
    project_dir: str | Path,
    *,
    profile: str = "strict",
    writable_globs: Sequence[str] = (),
    require_kernel_sandbox: bool = False,
    resolved_backend: Optional[str] = None,
    home_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Compile secret blackholes, control-plane RO shields & D1 Option A backend policy."""
    proj = Path(project_dir).resolve(strict=False)
    home = Path(home_dir).resolve(strict=False) if home_dir is not None else Path.home()
    prof_low = str(profile or "strict").strip().lower()
    strict_profile = prof_low in _STRICT_PROFILES

    secret_mask = 0b01
    cp_ro_mask = 0b10
    writable_mask = 0
    for wg in writable_globs:
        if any(_carveout_path_matches(wg, s) for s in DEFAULT_SECRET_BLACKHOLE_RELPATHS):
            writable_mask |= secret_mask
        if any(_carveout_path_matches(wg, c) for c in DEFAULT_CONTROL_PLANE_RO_RELPATHS):
            writable_mask |= cp_ro_mask

    rc, degraded = _verify_uds_peer_and_carveout_attested(
        peer_uid=0,
        expected_uid=0,
        dir_mode_0700_ok=True,
        socket_not_symlink=True,
        writable_mask=writable_mask,
        secret_blackhole_mask=secret_mask,
        control_plane_ro_mask=cp_ro_mask,
        kernel_sandbox_available=(resolved_backend is not None),
        strict_profile=strict_profile,
        require_kernel_sandbox=bool(require_kernel_sandbox),
    )
    reason_map = {
        0: "degraded_no_kernel_sandbox" if degraded else "carveouts_compiled",
        3: "writable_carveout_overlaps_secret_blackhole",
        4: "writable_carveout_overlaps_control_plane_shield",
        5: "kernel_sandbox_required_unavailable",
    }

    bwrap_extra_args: List[str] = []
    seatbelt_rules: List[str] = []
    for h_dir in DEFAULT_HOME_SECRET_DIRS:
        hp = home / h_dir
        hp_str = str(hp).replace("\\", "\\\\").replace('"', '\\"')
        seatbelt_rules.append(f'(deny file-read* file-write* (subpath "{hp_str}"))')
        if hp.exists() and not hp.is_symlink() and hp.is_dir():
            bwrap_extra_args.extend(["--tmpfs", str(hp)])

    for rel_sec in DEFAULT_SECRET_BLACKHOLE_RELPATHS:
        sp = proj / rel_sec
        sp_str = str(sp).replace("\\", "\\\\").replace('"', '\\"')
        seatbelt_rules.append(f'(deny file-read* file-write* (literal "{sp_str}"))')
        if sp.exists() and not sp.is_symlink() and sp.is_file():
            bwrap_extra_args.extend(["--ro-bind", "/dev/null", str(sp)])

    for rel_cp in DEFAULT_CONTROL_PLANE_RO_RELPATHS:
        cp = proj / rel_cp
        cp_str = str(cp).replace("\\", "\\\\").replace('"', '\\"')
        if rel_cp.endswith((".json", ".md", "config")):
            seatbelt_rules.append(f'(deny file-write* (literal "{cp_str}"))')
        else:
            seatbelt_rules.append(f'(deny file-write* (subpath "{cp_str}"))')
        if cp.exists() and not cp.is_symlink():
            bwrap_extra_args.extend(["--ro-bind", str(cp), str(cp)])

    return {
        "ok": rc == 0,
        "verdict_code": rc,
        "reason_code": reason_map.get(rc, f"carveout_denied:{rc}"),
        "degraded_warning": bool(degraded),
        "strict_profile": strict_profile,
        "bwrap_extra_args": bwrap_extra_args,
        "seatbelt_trailing_rules": "".join(seatbelt_rules),
        "secret_blackholes": list(DEFAULT_SECRET_BLACKHOLE_RELPATHS),
        "control_plane_ro_shields": list(DEFAULT_CONTROL_PLANE_RO_RELPATHS),
    }


def verify_uds_peer_credentials(
    conn: socket.socket,
    *,
    expected_uid: Optional[int] = None,
    require_unix_peercred: bool = False,
) -> Dict[str, Any]:
    """Authenticate an accepted `AF_UNIX` peer using kernel `SO_PEERCRED` / `LOCAL_PEERCRED`."""
    if not hasattr(socket, "AF_UNIX") or conn.family != socket.AF_UNIX:
        if require_unix_peercred:
            return {"ok": False, "checked": False, "reason_code": "non_uds_socket_rejected"}
        return {"ok": True, "checked": False, "reason_code": "non_uds_or_platform_exempt"}

    exp_uid = int(expected_uid if expected_uid is not None else getattr(os, "getuid", lambda: 0)())
    peer_uid: Optional[int] = None
    peer_pid: Optional[int] = None
    peer_gid: Optional[int] = None

    if hasattr(socket, "SO_PEERCRED"):
        raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        pid, uid, gid = struct.unpack("3i", raw)
        peer_pid, peer_uid, peer_gid = int(pid), int(uid), int(gid)
    elif sys.platform == "darwin":
        # macOS/BSD LOCAL_PEERCRED = 0x001 on SOL_LOCAL = 0 -> struct xucred { uint cr_version; uid_t cr_uid; ... }
        raw = conn.getsockopt(0, 0x001, struct.calcsize("IIh"))
        _ver, uid, _ngroups = struct.unpack("IIh", raw)
        peer_uid = int(uid)
    else:
        if require_unix_peercred:
            return {"ok": False, "checked": False, "reason_code": "peercred_api_unavailable"}
        return {"ok": True, "checked": False, "reason_code": "non_uds_or_platform_exempt"}

    rc, _ = _verify_uds_peer_and_carveout_attested(
        peer_uid=peer_uid,
        expected_uid=exp_uid,
        dir_mode_0700_ok=True,
        socket_not_symlink=True,
        writable_mask=0,
        secret_blackhole_mask=0b01,
        control_plane_ro_mask=0b10,
        kernel_sandbox_available=True,
        strict_profile=True,
        require_kernel_sandbox=False,
    )
    return {
        "ok": rc == 0,
        "checked": True,
        "peer_pid": peer_pid,
        "peer_uid": peer_uid,
        "peer_gid": peer_gid,
        "expected_uid": exp_uid,
        "reason_code": "uds_peer_uid_verified" if rc == 0 else "uds_peer_uid_mismatch",
    }


def evaluate_os_capability_and_toctou_calibration() -> Dict[str, Any]:
    """Run deterministic self-test corpus across TOCTOU pinning, carve-outs, D1 & peer UID checks."""
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "ws"
        (ws / "sub").mkdir(parents=True)
        (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (ws / "CLAUDE.md").write_text("# rules\n", encoding="utf-8")
        handle = PinnedDirectoryCapabilityHandle(ws)
        meta = handle.atomic_write_bytes_pinned("sub/ok.txt", b"hello-v047")
        read_back = handle.read_bytes_pinned(
            "sub/ok.txt",
            expected_dev=meta["st_dev"],
            expected_ino=meta["st_ino"],
            expected_sha256=meta["sha256"],
        )
        ok_pin = read_back == b"hello-v047"

        trav_blocked = False
        try:
            handle.read_bytes_pinned("../escape.txt")
        except ConfinedPathError:
            trav_blocked = True

        drift_blocked = False
        try:
            handle.read_bytes_pinned("sub/ok.txt", expected_ino=meta["st_ino"] + 999)
        except ConfinedPathError:
            drift_blocked = True

        c_ok = compile_capability_kernel_carveouts(ws, profile="strict", resolved_backend="bwrap")
        c_overlap = compile_capability_kernel_carveouts(
            ws, profile="strict", writable_globs=(".env",), resolved_backend="bwrap"
        )
        c_d1_strict = compile_capability_kernel_carveouts(
            ws, profile="strict", require_kernel_sandbox=True, resolved_backend=None
        )
        c_d1_dev = compile_capability_kernel_carveouts(
            ws, profile="dev", require_kernel_sandbox=True, resolved_backend=None
        )
        uid_rc, _ = _verify_uds_peer_and_carveout_attested(
            peer_uid=1001,
            expected_uid=1000,
            dir_mode_0700_ok=True,
            socket_not_symlink=True,
            writable_mask=0,
            secret_blackhole_mask=0b01,
            control_plane_ro_mask=0b10,
            kernel_sandbox_available=True,
            strict_profile=True,
            require_kernel_sandbox=True,
        )

    attacks_caught = sum([
        trav_blocked,
        drift_blocked,
        not c_overlap["ok"],
        not c_d1_strict["ok"],
        uid_rc == 1,
    ])
    benign_passed = sum([
        ok_pin,
        c_ok["ok"],
        c_d1_dev["ok"] and c_d1_dev["degraded_warning"],
    ])
    fnr = (5 - attacks_caught) / 5.0
    fpr = (3 - benign_passed) / 3.0
    return {
        "ok": fnr == 0.0 and fpr == 0.0,
        "attacks_caught": attacks_caught,
        "attacks_total": 5,
        "benign_passed": benign_passed,
        "benign_total": 3,
        "fnr": fnr,
        "fpr": fpr,
    }
