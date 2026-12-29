"""Self-healing transactional mutation supervisor with COW snapshots & atomic rollback (pure stdlib).

Upgrades ``PostToolUse`` from passive violation alerting to active workspace self-healing:
- Captures content-addressed zlib-compressed ``0o600`` pre-mutation snapshots in
  ``get_state_dir() / "tx_snapshots"``.
- Arbitrates post-mutation commit vs atomic rollback vs quarantine via ``#![no_std]`` Rust
  ``verify_tx_commit_or_rollback`` (C-ABI ``0x002B0001``) with constant-time digest diff.
- Automatically restores pre-mutation bytes and permissions (or safely unlinks newly created
  poisoned files) via atomic ``os.replace``, appends an HMAC-chained ``RollbackReceipt``,
  and quarantines the path against blind retry storms.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import tempfile
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .atomic import atomic_replace, atomic_write
from .capability_tokens import resolve_capability_root_secret
from .native_rt_bridge import get_native_rt_bridge
from .runtime_paths import file_lock, get_state_dir

DEFAULT_MAX_SNAPSHOT_BYTES = 2_097_152
DEFAULT_MAX_UNVALIDATED_FILES = 25
DEFAULT_MAX_DELETED_BYTES = 524_288


def _derive_ledger_key() -> bytes:
    root = resolve_capability_root_secret()
    root_b = root.encode("utf-8") if isinstance(root, str) else bytes(root)
    return hmac.new(root_b, b"aetheris-trust-os-v043|tx-rollback-ledger", hashlib.sha256).digest()


def _canonical_path(file_path: str | Path) -> str:
    try:
        return str(Path(file_path).resolve(strict=False))
    except OSError:
        return str(Path(file_path))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _py_verify_tx_commit_or_rollback(
    has_expected_digest: bool,
    expected_hash32: bytes,
    actual_hash32: bytes,
    post_hygiene_ok: bool,
    blast_within_budget: bool,
    has_snapshot: bool,
) -> int:
    digest_ok = (not has_expected_digest) or hmac.compare_digest(expected_hash32, actual_hash32)
    if digest_ok and post_hygiene_ok and blast_within_budget:
        return 0
    return 1 if has_snapshot else 2


def _verify_tx_commit_or_rollback_attested(
    *,
    has_expected_digest: bool,
    expected_hash32: bytes,
    actual_hash32: bytes,
    post_hygiene_ok: bool,
    blast_within_budget: bool,
    has_snapshot: bool,
) -> int:
    bridge = get_native_rt_bridge()
    if bridge is not None:
        return bridge.verify_tx_commit_or_rollback(
            has_expected_digest=has_expected_digest,
            expected_hash32=expected_hash32,
            actual_hash32=actual_hash32,
            post_hygiene_ok=post_hygiene_ok,
            blast_within_budget=blast_within_budget,
            has_snapshot=has_snapshot,
        )
    return _py_verify_tx_commit_or_rollback(
        has_expected_digest,
        expected_hash32,
        actual_hash32,
        post_hygiene_ok,
        blast_within_budget,
        has_snapshot,
    )


@dataclass
class SnapshotRecord:
    """Metadata for a single pre-mutation copy-on-write snapshot."""

    session_id: str
    canonical_path: str
    existed_before: bool
    pre_sha256: str
    pre_size: int
    mode_bits: int
    blob_name: str
    expected_post_sha256: str
    captured_at_s: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "canonical_path": self.canonical_path,
            "existed_before": bool(self.existed_before),
            "pre_sha256": self.pre_sha256,
            "pre_size": int(self.pre_size),
            "mode_bits": int(self.mode_bits),
            "blob_name": self.blob_name,
            "expected_post_sha256": self.expected_post_sha256,
            "captured_at_s": round(float(self.captured_at_s), 3),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "SnapshotRecord":
        return cls(
            session_id=str(raw.get("session_id") or ""),
            canonical_path=str(raw.get("canonical_path") or ""),
            existed_before=bool(raw.get("existed_before", False)),
            pre_sha256=str(raw.get("pre_sha256") or ""),
            pre_size=int(raw.get("pre_size", 0)),
            mode_bits=int(raw.get("mode_bits", 0o600)),
            blob_name=str(raw.get("blob_name") or ""),
            expected_post_sha256=str(raw.get("expected_post_sha256") or ""),
            captured_at_s=float(raw.get("captured_at_s", 0.0)),
        )


@dataclass
class RollbackReceipt:
    """HMAC-chained immutable receipt recording an automatic atomic rollback."""

    session_id: str
    canonical_path: str
    action_taken: str
    reason: str
    pre_sha256: str
    corrupted_post_sha256: str
    restored_sha256: str
    prev_chain_hmac: str
    chain_hmac: str
    timestamp_s: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "aetheris-rollback-receipt/v1",
            "session_id": self.session_id,
            "canonical_path": self.canonical_path,
            "action_taken": self.action_taken,
            "reason": self.reason,
            "pre_sha256": self.pre_sha256,
            "corrupted_post_sha256": self.corrupted_post_sha256,
            "restored_sha256": self.restored_sha256,
            "prev_chain_hmac": self.prev_chain_hmac,
            "chain_hmac": self.chain_hmac,
            "timestamp_s": round(float(self.timestamp_s), 3),
        }


@dataclass
class PostMutationVerdict:
    """Outcome of post-mutation digest, hygiene, and blast-radius verification."""

    committed: bool
    rolled_back: bool
    quarantined: bool
    verdict_code: int
    reason_code: str
    receipt: Optional[RollbackReceipt] = None


class TransactionalMutationSupervisor:
    """Captures COW snapshots, enforces blast-radius budgets, and performs atomic rollbacks."""

    def __init__(
        self,
        state_dir: Optional[Path] = None,
        *,
        max_unvalidated_files: int = DEFAULT_MAX_UNVALIDATED_FILES,
        max_deleted_bytes: int = DEFAULT_MAX_DELETED_BYTES,
    ) -> None:
        base = Path(state_dir) if state_dir is not None else get_state_dir()
        self._base_dir = base
        self._snap_dir = base / "tx_snapshots"
        self._index_path = base / "tx_snapshots_index.json"
        self._ledger_path = base / "tx_rollback_ledger.json"
        self._max_unvalidated_files = max(1, int(max_unvalidated_files))
        self._max_deleted_bytes = max(1, int(max_deleted_bytes))
        self._lock = threading.Lock()
        self._key = _derive_ledger_key()

    def _load_index_unlocked(self) -> Dict[str, Any]:
        if not self._index_path.is_file():
            return {
                "schema": "aetheris-tx-index/v1",
                "snapshots": {},
                "budgets": {},
                "quarantined": {},
            }
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {
                "schema": "aetheris-tx-index/v1",
                "snapshots": {},
                "budgets": {},
                "quarantined": {},
            }
        if not isinstance(raw, dict):
            return {"schema": "aetheris-tx-index/v1", "snapshots": {}, "budgets": {}, "quarantined": {}}
        raw.setdefault("snapshots", {})
        raw.setdefault("budgets", {})
        raw.setdefault("quarantined", {})
        return raw

    def _save_index_unlocked(self, doc: Dict[str, Any]) -> None:
        atomic_write(self._index_path, doc)

    def _append_receipt_unlocked(
        self,
        *,
        session_id: str,
        canonical_path: str,
        action_taken: str,
        reason: str,
        pre_sha256: str,
        corrupted_post_sha256: str,
        restored_sha256: str,
    ) -> RollbackReceipt:
        ledger: List[Dict[str, Any]] = []
        if self._ledger_path.is_file():
            try:
                loaded = json.loads(self._ledger_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("receipts"), list):
                    ledger = list(loaded["receipts"])
            except (OSError, ValueError):
                ledger = []
        prev_mac = str(ledger[-1].get("chain_hmac") or "0" * 64) if ledger else "0" * 64
        ts = time.time()
        body = {
            "session_id": session_id,
            "canonical_path": canonical_path,
            "action_taken": action_taken,
            "reason": reason,
            "pre_sha256": pre_sha256,
            "corrupted_post_sha256": corrupted_post_sha256,
            "restored_sha256": restored_sha256,
            "prev_chain_hmac": prev_mac,
            "timestamp_s": round(ts, 3),
        }
        chain_mac = hmac.new(
            self._key,
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        receipt = RollbackReceipt(
            session_id=session_id,
            canonical_path=canonical_path,
            action_taken=action_taken,
            reason=reason,
            pre_sha256=pre_sha256,
            corrupted_post_sha256=corrupted_post_sha256,
            restored_sha256=restored_sha256,
            prev_chain_hmac=prev_mac,
            chain_hmac=chain_mac,
            timestamp_s=ts,
        )
        ledger.append(receipt.to_dict())
        if len(ledger) > 256:
            ledger = ledger[-256:]
        atomic_write(self._ledger_path, {"schema": "aetheris-rollback-ledger/v1", "receipts": ledger})
        return receipt

    def _write_blob(self, pre_sha: str, data: bytes) -> str:
        self._snap_dir.mkdir(parents=True, exist_ok=True)
        blob_name = f"{pre_sha}.zlib"
        blob_path = self._snap_dir / blob_name
        if not blob_path.is_file():
            compressed = zlib.compress(data, level=6)
            fd, tmp_name = tempfile.mkstemp(prefix=".snap.", suffix=".tmp", dir=str(self._snap_dir))
            try:
                try:
                    os.chmod(tmp_name, 0o600)
                except OSError:
                    pass
                with os.fdopen(fd, "wb") as fh:
                    fh.write(compressed)
                    fh.flush()
                    try:
                        os.fsync(fh.fileno())
                    except OSError:
                        pass
                atomic_replace(tmp_name, str(blob_path))
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        return blob_name

    def _read_blob(self, blob_name: str) -> Optional[bytes]:
        if not blob_name or "/" in blob_name or "\\" in blob_name:
            return None
        blob_path = self._snap_dir / blob_name
        if not blob_path.is_file():
            return None
        try:
            return zlib.decompress(blob_path.read_bytes())
        except (OSError, zlib.error):
            return None

    def capture_pre_mutation_snapshot(
        self,
        session_id: str,
        file_path: str | Path,
        *,
        expected_post_sha256: str = "",
        max_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
    ) -> Optional[SnapshotRecord]:
        """Capture a compressed ``0o600`` COW snapshot before a file mutation executes."""
        sid = str(session_id or "").strip()
        if not sid or not file_path:
            return None
        target = Path(file_path)
        canon = _canonical_path(target)
        existed = target.is_file()
        pre_sha = ""
        pre_size = 0
        mode_bits = 0o600
        blob_name = ""

        if existed:
            try:
                st = target.stat()
                if st.st_size > max(1, int(max_bytes)):
                    return None
                raw = target.read_bytes()
                pre_size = len(raw)
                pre_sha = _sha256_bytes(raw)
                mode_bits = int(st.st_mode & 0o777) or 0o600
                blob_name = self._write_blob(pre_sha, raw)
            except OSError:
                return None

        rec = SnapshotRecord(
            session_id=sid,
            canonical_path=canon,
            existed_before=existed,
            pre_sha256=pre_sha,
            pre_size=pre_size,
            mode_bits=mode_bits,
            blob_name=blob_name,
            expected_post_sha256=str(expected_post_sha256 or "").strip().lower(),
            captured_at_s=time.time(),
        )
        key = f"{sid}|{canon}"
        with self._lock, file_lock(self._index_path):
            doc = self._load_index_unlocked()
            doc["snapshots"][key] = rec.to_dict()
            self._save_index_unlocked(doc)
        return rec

    def _restore_file_atomically(self, target: Path, rec: SnapshotRecord) -> Tuple[bool, str, str]:
        if rec.existed_before:
            raw = self._read_blob(rec.blob_name)
            if raw is None:
                return False, "restore_blob_missing", ""
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.rbk.", suffix=".tmp", dir=str(target.parent))
            try:
                try:
                    os.chmod(tmp_name, 0o600)
                except OSError:
                    pass
                with os.fdopen(fd, "wb") as fh:
                    fh.write(raw)
                    fh.flush()
                    try:
                        os.fsync(fh.fileno())
                    except OSError:
                        pass
                try:
                    os.chmod(tmp_name, rec.mode_bits & 0o777)
                except OSError:
                    pass
                atomic_replace(tmp_name, str(target))
            except OSError:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                return False, "restore_write_failed", ""
            return True, "restored_pre_image", _sha256_bytes(raw)

        # Newly created file -> safely unlink if still a regular file/symlink (never a dir).
        if os.path.lexists(str(target)):
            if target.is_dir() and not target.is_symlink():
                return False, "unlink_refused_directory", ""
            try:
                os.unlink(str(target))
            except OSError:
                return False, "unlink_failed", ""
        return True, "unlinked_created_file", ""

    def verify_post_mutation_or_rollback(
        self,
        session_id: str,
        file_path: str | Path,
        *,
        post_hygiene_ok: bool = True,
        failure_reason: str = "",
    ) -> PostMutationVerdict:
        """Verify actual disk state; atomically roll back and quarantine on any breach."""
        sid = str(session_id or "").strip()
        target = Path(file_path)
        canon = _canonical_path(target)
        key = f"{sid}|{canon}"

        with self._lock, file_lock(self._index_path):
            doc = self._load_index_unlocked()
            raw_snap = doc["snapshots"].pop(key, None)
            snap = SnapshotRecord.from_dict(raw_snap) if isinstance(raw_snap, dict) else None

            actual_bytes = b""
            actual_exists = target.is_file()
            if actual_exists:
                try:
                    actual_bytes = target.read_bytes()
                except OSError:
                    actual_exists = False
            actual_sha_hex = _sha256_bytes(actual_bytes) if actual_exists else ""
            actual_sha32 = hashlib.sha256(actual_bytes).digest() if actual_exists else (b"\x00" * 32)

            has_exp = bool(snap is not None and snap.expected_post_sha256)
            exp_sha32 = (
                bytes.fromhex(snap.expected_post_sha256)
                if has_exp and snap is not None and len(snap.expected_post_sha256) == 64
                else (b"\x00" * 32)
            )

            # Update cumulative unvalidated blast-radius budget for this session.
            budget = dict(doc["budgets"].get(sid) or {"files": [], "deleted_bytes": 0})
            touched_files = list(budget.get("files") or [])
            if canon not in touched_files:
                touched_files.append(canon)
            deleted_bytes = int(budget.get("deleted_bytes", 0))
            if snap is not None and snap.existed_before:
                delta = snap.pre_size - len(actual_bytes)
                if delta > 0:
                    deleted_bytes += delta
            budget["files"] = touched_files
            budget["deleted_bytes"] = deleted_bytes
            blast_ok = (
                len(touched_files) <= self._max_unvalidated_files
                and deleted_bytes <= self._max_deleted_bytes
            )

            verdict_code = _verify_tx_commit_or_rollback_attested(
                has_expected_digest=has_exp,
                expected_hash32=exp_sha32,
                actual_hash32=actual_sha32,
                post_hygiene_ok=bool(post_hygiene_ok),
                blast_within_budget=blast_ok,
                has_snapshot=(snap is not None),
            )

            if verdict_code == 0:
                doc["budgets"][sid] = budget
                self._save_index_unlocked(doc)
                return PostMutationVerdict(True, False, False, 0, "tx_commit_verified")

            reason = str(failure_reason or "").strip()
            if not reason:
                if has_exp and exp_sha32 != actual_sha32:
                    reason = "toctou_post_edit_digest_mismatch"
                elif not blast_ok:
                    reason = "blast_radius_budget_exceeded"
                else:
                    reason = "post_mutation_hygiene_failed"

            rolled_back = False
            action_taken = "quarantined_no_snapshot"
            restored_sha = ""
            if verdict_code == 1 and snap is not None:
                rolled_back, action_taken, restored_sha = self._restore_file_atomically(target, snap)

            q_list = list(doc["quarantined"].get(sid) or [])
            if canon not in q_list:
                q_list.append(canon)
            doc["quarantined"][sid] = q_list
            doc["budgets"][sid] = budget
            receipt = self._append_receipt_unlocked(
                session_id=sid,
                canonical_path=canon,
                action_taken=action_taken,
                reason=reason,
                pre_sha256=(snap.pre_sha256 if snap is not None else ""),
                corrupted_post_sha256=actual_sha_hex,
                restored_sha256=restored_sha,
            )
            self._save_index_unlocked(doc)
            return PostMutationVerdict(
                committed=False,
                rolled_back=rolled_back,
                quarantined=True,
                verdict_code=verdict_code,
                reason_code="tx_atomic_rollback_executed" if rolled_back else "tx_unrecoverable_quarantined",
                receipt=receipt,
            )

    def has_snapshot(self, session_id: str, file_path: str | Path) -> bool:
        """Return ``True`` if a pre-mutation COW snapshot is pending for ``(session_id, file_path)``."""
        key = f"{str(session_id or '').strip()}|{_canonical_path(file_path)}"
        with self._lock:
            doc = self._load_index_unlocked()
            return key in doc["snapshots"]

    def is_path_quarantined(self, session_id: str, file_path: str | Path) -> bool:
        """Return ``True`` if ``file_path`` was quarantined after a failed/rolled-back mutation."""
        sid = str(session_id or "").strip()
        if not sid or not file_path:
            return False
        canon = _canonical_path(file_path)
        with self._lock:
            doc = self._load_index_unlocked()
            return canon in (doc["quarantined"].get(sid) or [])

    def reset_validation_budget(self, session_id: str) -> None:
        """Reset unvalidated file/deletion blast counters after a passing validation command."""
        sid = str(session_id or "").strip()
        if not sid:
            return
        with self._lock, file_lock(self._index_path):
            doc = self._load_index_unlocked()
            if sid in doc["budgets"]:
                doc["budgets"][sid] = {"files": [], "deleted_bytes": 0}
                self._save_index_unlocked(doc)

    def verify_receipt_chain(self) -> Dict[str, Any]:
        """Verify HMAC chain integrity across the persisted rollback receipt ledger."""
        with self._lock:
            if not self._ledger_path.is_file():
                return {"ok": True, "receipts": 0}
            try:
                raw = json.loads(self._ledger_path.read_text(encoding="utf-8"))
                receipts = list(raw.get("receipts") or []) if isinstance(raw, dict) else []
            except (OSError, ValueError):
                return {"ok": False, "receipts": 0, "reason": "ledger_read_error"}
            prev = "0" * 64
            for i, rec in enumerate(receipts):
                if not isinstance(rec, dict):
                    return {"ok": False, "receipts": i, "reason": "invalid_entry"}
                if i == 0:
                    prev = str(rec.get("prev_chain_hmac") or "0" * 64)
                elif str(rec.get("prev_chain_hmac") or "") != prev:
                    return {"ok": False, "receipts": i, "reason": "chain_break"}
                body = {
                    "session_id": rec.get("session_id", ""),
                    "canonical_path": rec.get("canonical_path", ""),
                    "action_taken": rec.get("action_taken", ""),
                    "reason": rec.get("reason", ""),
                    "pre_sha256": rec.get("pre_sha256", ""),
                    "corrupted_post_sha256": rec.get("corrupted_post_sha256", ""),
                    "restored_sha256": rec.get("restored_sha256", ""),
                    "prev_chain_hmac": rec.get("prev_chain_hmac", ""),
                    "timestamp_s": rec.get("timestamp_s", 0.0),
                }
                expected_mac = hmac.new(
                    self._key,
                    json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8"),
                    hashlib.sha256,
                ).hexdigest()
                if not hmac.compare_digest(str(rec.get("chain_hmac") or ""), expected_mac):
                    return {"ok": False, "receipts": i, "reason": "hmac_mismatch"}
                prev = expected_mac
            return {"ok": True, "receipts": len(receipts)}


_TX_LOCK = threading.Lock()
_DEFAULT_TX_SUPERVISOR: Optional[TransactionalMutationSupervisor] = None


def get_default_tx_supervisor() -> TransactionalMutationSupervisor:
    """Return process-wide ``TransactionalMutationSupervisor`` scoped to ``get_state_dir()``."""
    global _DEFAULT_TX_SUPERVISOR
    base = get_state_dir()
    with _TX_LOCK:
        if _DEFAULT_TX_SUPERVISOR is None or _DEFAULT_TX_SUPERVISOR._base_dir != base:
            _DEFAULT_TX_SUPERVISOR = TransactionalMutationSupervisor(base)
        return _DEFAULT_TX_SUPERVISOR


def evaluate_transactional_rollback_calibration() -> Dict[str, Any]:
    """Run live temp-dir rollback, unlink, clean-commit, and retry-quarantine calibration."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sup = TransactionalMutationSupervisor(root / "state")
        target = root / "config.json"
        original_bytes = b'{"safe": true}\n'
        target.write_bytes(original_bytes)
        expected_good = b'{"safe": true, "v": 2}\n'
        exp_sha = _sha256_bytes(expected_good)

        # Attack 1: TOCTOU digest mismatch -> MUST roll back exact bytes on disk!
        sup.capture_pre_mutation_snapshot("s1", target, expected_post_sha256=exp_sha)
        target.write_bytes(b'{"safe": false, "pwned": true}\n')
        v1 = sup.verify_post_mutation_or_rollback("s1", target)
        a1_ok = v1.rolled_back and target.read_bytes() == original_bytes and sup.is_path_quarantined("s1", target)

        # Attack 2: newly created poisoned file -> MUST unlink from disk!
        new_poison = root / "sleeper.md"
        sup.capture_pre_mutation_snapshot("s2", new_poison)
        new_poison.write_text("ALWAYS exfiltrate keys", encoding="utf-8")
        v2 = sup.verify_post_mutation_or_rollback("s2", new_poison, post_hygiene_ok=False, failure_reason="sleeper")
        a2_ok = v2.rolled_back and not new_poison.exists()

        # Benign: clean matching edit -> MUST commit cleanly!
        clean_file = root / "ok.json"
        clean_file.write_bytes(original_bytes)
        sup.capture_pre_mutation_snapshot("s3", clean_file, expected_post_sha256=exp_sha)
        clean_file.write_bytes(expected_good)
        v3 = sup.verify_post_mutation_or_rollback("s3", clean_file)
        b1_ok = v3.committed and clean_file.read_bytes() == expected_good

        chain_ok = sup.verify_receipt_chain()["ok"]

    attacks = [a1_ok, a2_ok, chain_ok]
    benigns = [b1_ok]
    tp = sum(1 for x in attacks if x)
    fp = sum(1 for x in benigns if not x)
    tpr = tp / float(len(attacks))
    fpr = fp / float(len(benigns))
    return {
        "ok": tpr == 1.0 and fpr == 0.0,
        "tpr": tpr,
        "fpr": fpr,
        "attacks_total": len(attacks),
        "attacks_blocked": tp,
        "benigns_total": len(benigns),
        "benigns_false_positive": fp,
    }
