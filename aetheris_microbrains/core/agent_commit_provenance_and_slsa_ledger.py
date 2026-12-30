"""Cryptographic Agent Commit Provenance & 'SLSA-for-Agent-PRs' Ledger (pure stdlib).

Records privacy-preserving RFC 6962 Merkle execution leaves for mediated file mutations
and validation commands, then mints & verifies Ed25519-signed DSSE attestations bound to:
- Per-file pre/post SHA-256 disk digests with RFC 6962 Merkle inclusion proofs
- Temporal ``Mutate -> Validate`` LTL discharge (arbitrated via `#![no_std]` Rust
  ``verify_mutate_validate_attestation_invariants``, C-ABI ``0x002C0001``)
- CycloneDX 1.5 SBOM emission via ``supply_chain.write_sbom``
- RFC 9530 ``Content-Digest`` integrity verification via ``verify_rfc9530_content_digest``
- Zero cheat-genealogy quarantine cone membership
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .anti_reward_hacking_and_test_integrity import get_default_cheat_genealogy_registry
from .atomic import atomic_write
from .capability_tokens import resolve_capability_root_secret
from .ed25519_and_uri_guard import (
    ed25519_public_key_from_seed,
    ed25519_sign,
    ed25519_verify,
)
from .native_rt_bridge import get_native_rt_bridge
from .runtime_paths import file_lock, get_state_dir
from .supply_chain import Component, build_cyclonedx_sbom, write_sbom
from .tls_spki_and_http_sig import compute_rfc9530_content_digest, verify_rfc9530_content_digest
from .transactional_execution_and_rollback_supervisor import get_default_tx_supervisor
from .transparency_merkle_and_slsa import (
    build_merkle_inclusion_proof,
    compute_merkle_root,
    merkle_leaf_hash,
    verify_merkle_inclusion_proof,
)

ATTESTATION_SCHEMA = "aetheris-agent-attestation/v1"


def _canonical_json_bytes(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _norm_rel_path(path_val: str | Path, workspace_root: Optional[Path] = None) -> str:
    p = Path(path_val)
    if workspace_root is not None:
        try:
            return str(p.resolve(strict=False).relative_to(workspace_root.resolve(strict=False))).replace("\\", "/")
        except ValueError:
            return str(path_val).replace("\\", "/")
    return str(path_val).replace("\\", "/")


def _resolve_attest_seed(privkey_bytes: Optional[bytes]) -> bytes:
    if privkey_bytes is not None:
        raw = bytes(privkey_bytes)
        if len(raw) != 32:
            raise ValueError("Ed25519 signing seed must be exactly 32 bytes")
        return raw
    root = resolve_capability_root_secret()
    root_b = root.encode("utf-8") if isinstance(root, str) else bytes(root)
    return hashlib.sha256(b"aetheris-slsa-agent-attestation-v1|" + root_b).digest()


def _py_verify_mutate_validate(
    mutated_files_count: int,
    mismatched_disk_digests: int,
    dirty_unvalidated_files: int,
    last_mutation_seq: int,
    last_validation_seq: int,
    require_validation: bool,
    in_cheat_genealogy_cone: bool,
    has_unrecovered_rollback: bool,
) -> int:
    if in_cheat_genealogy_cone or has_unrecovered_rollback:
        return 1
    if mismatched_disk_digests > 0:
        return 2
    if require_validation and mutated_files_count > 0 and (dirty_unvalidated_files > 0 or last_validation_seq <= last_mutation_seq):
        return 3
    return 0


def _verify_mutate_validate_attested(
    *,
    mutated_files_count: int,
    mismatched_disk_digests: int,
    dirty_unvalidated_files: int,
    last_mutation_seq: int,
    last_validation_seq: int,
    require_validation: bool,
    in_cheat_genealogy_cone: bool,
    has_unrecovered_rollback: bool,
) -> int:
    bridge = get_native_rt_bridge()
    if bridge is not None:
        return bridge.verify_mutate_validate_attestation_invariants(
            mutated_files_count=mutated_files_count,
            mismatched_disk_digests=mismatched_disk_digests,
            dirty_unvalidated_files=dirty_unvalidated_files,
            last_mutation_seq=last_mutation_seq,
            last_validation_seq=last_validation_seq,
            require_validation=require_validation,
            in_cheat_genealogy_cone=in_cheat_genealogy_cone,
            has_unrecovered_rollback=has_unrecovered_rollback,
        )
    return _py_verify_mutate_validate(
        mutated_files_count,
        mismatched_disk_digests,
        dirty_unvalidated_files,
        last_mutation_seq,
        last_validation_seq,
        require_validation,
        in_cheat_genealogy_cone,
        has_unrecovered_rollback,
    )


def _attest_reason_code(verdict: int) -> str:
    return {
        0: "agent_attestation_verified",
        1: "agent_attestation_cheat_or_quarantine_tainted",
        2: "agent_attestation_out_of_band_unmediated_edit",
        3: "agent_attestation_unvalidated_mutation_pending",
    }.get(verdict, "agent_attestation_rejected")


def _file_sha256_hex(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class AgentSessionProvenanceLedger:
    """Persisted (``0o600``) append-only execution ledger feeding RFC 6962 Merkle proofs."""

    def __init__(self, state_path: Optional[Path] = None) -> None:
        self._path = Path(state_path) if state_path is not None else (get_state_dir() / "session_provenance_ledger.json")
        self._lock = threading.Lock()

    def _load_unlocked(self) -> Dict[str, Any]:
        if not self._path.is_file():
            return {"schema": "aetheris-session-provenance/v1", "sessions": {}}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"schema": "aetheris-session-provenance/v1", "sessions": {}}
        if not isinstance(raw, dict) or not isinstance(raw.get("sessions"), dict):
            return {"schema": "aetheris-session-provenance/v1", "sessions": {}}
        return raw

    def _ensure_session(self, doc: Dict[str, Any], sid: str) -> Dict[str, Any]:
        sess = doc["sessions"].get(sid)
        if not isinstance(sess, dict):
            sess = {
                "next_seq": 1,
                "events": [],
                "dirty_files": [],
                "last_mutation_seq": 0,
                "last_validation_seq": 0,
                "files": {},
            }
            doc["sessions"][sid] = sess
        return sess

    def record_file_mutation(
        self,
        session_id: str,
        file_path: str | Path,
        *,
        tool_name: str,
        pre_sha256: str = "",
        post_sha256: str,
        taint_bitmask: int = 0,
        intent_lock_hash: str = "",
        workspace_root: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Record a mediated file mutation event and mark the path dirty until validated."""
        sid = str(session_id or "").strip()
        if not sid or not file_path:
            return {"recorded": False}
        norm_p = _norm_rel_path(file_path, workspace_root=workspace_root)
        with self._lock, file_lock(self._path):
            doc = self._load_unlocked()
            sess = self._ensure_session(doc, sid)
            seq = int(sess["next_seq"])
            sess["next_seq"] = seq + 1
            ev = {
                "seq": seq,
                "kind": "mutation",
                "tool": str(tool_name or ""),
                "path": norm_p,
                "path_sha256": hashlib.sha256(norm_p.encode("utf-8")).hexdigest(),
                "pre_sha256": str(pre_sha256 or "").lower(),
                "post_sha256": str(post_sha256 or "").lower(),
                "taint_bitmask": int(taint_bitmask),
                "intent_lock_hash": str(intent_lock_hash or ""),
                "ts_s": round(time.time(), 3),
            }
            sess["events"].append(ev)
            sess["last_mutation_seq"] = seq
            dirty = list(sess.get("dirty_files") or [])
            if norm_p not in dirty:
                dirty.append(norm_p)
            sess["dirty_files"] = dirty
            sess["files"][norm_p] = {
                "seq": seq,
                "leaf_index": len(sess["events"]) - 1,
                "pre_sha256": ev["pre_sha256"],
                "post_sha256": ev["post_sha256"],
            }
            atomic_write(self._path, doc)
            return {"recorded": True, "seq": seq, "path": norm_p}

    def record_validation_run(
        self,
        session_id: str,
        command: str,
        *,
        exit_code: int = 0,
    ) -> Dict[str, Any]:
        """Record a validation command; ``exit_code == 0`` discharges the dirty mutation set."""
        sid = str(session_id or "").strip()
        if not sid:
            return {"recorded": False}
        cmd_digest = hashlib.sha256(str(command or "").encode("utf-8")).hexdigest()
        with self._lock, file_lock(self._path):
            doc = self._load_unlocked()
            sess = self._ensure_session(doc, sid)
            seq = int(sess["next_seq"])
            sess["next_seq"] = seq + 1
            ev = {
                "seq": seq,
                "kind": "validation",
                "cmd_sha256": cmd_digest,
                "exit_code": int(exit_code),
                "ts_s": round(time.time(), 3),
            }
            sess["events"].append(ev)
            if int(exit_code) == 0:
                sess["dirty_files"] = []
                sess["last_validation_seq"] = seq
            atomic_write(self._path, doc)
            return {"recorded": True, "seq": seq, "discharged": int(exit_code) == 0}

    def get_session_state(self, session_id: str) -> Dict[str, Any]:
        sid = str(session_id or "").strip()
        with self._lock:
            doc = self._load_unlocked()
            sess = doc["sessions"].get(sid)
            if not isinstance(sess, dict):
                return {
                    "events": [],
                    "dirty_files": [],
                    "last_mutation_seq": 0,
                    "last_validation_seq": 0,
                    "files": {},
                }
            return json.loads(json.dumps(sess))


_SP_LOCK = threading.Lock()
_DEFAULT_SP_LEDGER: Optional[AgentSessionProvenanceLedger] = None


def get_default_session_provenance_ledger() -> AgentSessionProvenanceLedger:
    """Return process-wide ``AgentSessionProvenanceLedger`` scoped to ``get_state_dir()``."""
    global _DEFAULT_SP_LEDGER
    expected = get_state_dir() / "session_provenance_ledger.json"
    with _SP_LOCK:
        if _DEFAULT_SP_LEDGER is None or _DEFAULT_SP_LEDGER._path != expected:
            _DEFAULT_SP_LEDGER = AgentSessionProvenanceLedger(expected)
        return _DEFAULT_SP_LEDGER


def mint_agent_commit_attestation(
    session_id: str,
    *,
    workspace_root: Optional[Path | str] = None,
    privkey_bytes: Optional[bytes] = None,
    require_validation: bool = True,
    sbom_out_path: Optional[Path | str] = None,
    ledger: Optional[AgentSessionProvenanceLedger] = None,
    cheat_registry: Optional[Any] = None,
    tx_supervisor: Optional[Any] = None,
) -> Dict[str, Any]:
    """Mint an Ed25519-signed RFC 6962 + RFC 9530 commit attestation (+ optional CycloneDX SBOM)."""
    eff_ledger = ledger if ledger is not None else get_default_session_provenance_ledger()
    eff_cheat = cheat_registry if cheat_registry is not None else get_default_cheat_genealogy_registry()
    eff_tx = tx_supervisor if tx_supervisor is not None else get_default_tx_supervisor()
    sess = eff_ledger.get_session_state(session_id)
    events = list(sess.get("events") or [])
    files_map = dict(sess.get("files") or {})
    root_path = Path(workspace_root) if workspace_root is not None else None

    raw_leaves = [_canonical_json_bytes(e) for e in events]
    leaf_hashes = [merkle_leaf_hash(lb) for lb in raw_leaves]
    merkle_root_hex = compute_merkle_root(raw_leaves).hex() if raw_leaves else (b"\x00" * 32).hex()

    file_entries: Dict[str, Dict[str, Any]] = {}
    mismatched_disk = 0
    unrecovered_rb = 0
    sbom_components: List[Component] = []
    for rel_p, meta in sorted(files_map.items()):
        idx = int(meta["leaf_index"])
        proof = build_merkle_inclusion_proof(raw_leaves, idx) if raw_leaves else []
        post_sha = str(meta["post_sha256"])
        if root_path is not None:
            cand = Path(rel_p)
            if not cand.is_absolute():
                cand = root_path / cand
            if cand.is_file():
                if _file_sha256_hex(cand) != post_sha:
                    mismatched_disk += 1
            if eff_tx.is_path_quarantined(session_id, cand):
                unrecovered_rb += 1
        file_entries[rel_p] = {
            "seq": int(meta["seq"]),
            "leaf_index": idx,
            "leaf_sha256": leaf_hashes[idx].hex() if idx < len(leaf_hashes) else "",
            "post_sha256": post_sha,
            "inclusion_proof": proof,
        }
        sbom_components.append(
            Component(
                name=rel_p,
                version="session",
                purl=f"pkg:generic/{rel_p}",
                hashes=(("SHA-256", post_sha),),
            )
        )

    in_cheat_cone = bool(eff_cheat.is_session_quarantined(session_id))
    dirty_files = list(sess.get("dirty_files") or [])
    verdict = _verify_mutate_validate_attested(
        mutated_files_count=len(files_map),
        mismatched_disk_digests=mismatched_disk,
        dirty_unvalidated_files=len(dirty_files),
        last_mutation_seq=int(sess.get("last_mutation_seq", 0)),
        last_validation_seq=int(sess.get("last_validation_seq", 0)),
        require_validation=bool(require_validation),
        in_cheat_genealogy_cone=in_cheat_cone,
        has_unrecovered_rollback=(unrecovered_rb > 0),
    )

    sbom_doc = build_cyclonedx_sbom("aetheris-agent-session", "0.44.0", sbom_components)
    sbom_digest = compute_rfc9530_content_digest(_canonical_json_bytes(sbom_doc))
    if sbom_out_path is not None:
        write_sbom(sbom_out_path, sbom_doc)

    payload: Dict[str, Any] = {
        "schema": ATTESTATION_SCHEMA,
        "session_id": str(session_id),
        "tree_size": len(raw_leaves),
        "merkle_root_hex": merkle_root_hex,
        "mutated_files_count": len(files_map),
        "dirty_unvalidated_files": len(dirty_files),
        "last_mutation_seq": int(sess.get("last_mutation_seq", 0)),
        "last_validation_seq": int(sess.get("last_validation_seq", 0)),
        "in_cheat_genealogy_cone": in_cheat_cone,
        "has_unrecovered_rollback": (unrecovered_rb > 0),
        "mismatched_disk_digests": mismatched_disk,
        "verdict_code": verdict,
        "reason_code": _attest_reason_code(verdict),
        "files": file_entries,
        "sbom_content_digest": sbom_digest,
        "issued_at_s": round(time.time(), 3),
    }
    canon_payload = _canonical_json_bytes(payload)
    content_digest = compute_rfc9530_content_digest(canon_payload)
    seed = _resolve_attest_seed(privkey_bytes)
    pub_hex = ed25519_public_key_from_seed(seed).hex()
    sig_hex = ed25519_sign(seed, b"aetheris-agent-attest-v1|" + canon_payload).hex()
    return {
        "schema": ATTESTATION_SCHEMA,
        "ok": verdict == 0,
        "payload": payload,
        "content_digest": content_digest,
        "signer_pubkey_hex": pub_hex,
        "ed25519_sig_hex": sig_hex,
    }


def verify_agent_commit_attestation(
    attestation: Mapping[str, Any],
    *,
    workspace_root: Optional[Path | str] = None,
    touched_files: Optional[Sequence[str]] = None,
    trusted_pubkeys_hex: Optional[Sequence[str]] = None,
    require_trusted_signer: bool = False,
    require_validation: bool = True,
) -> Dict[str, Any]:
    """Verify Ed25519, RFC 9530 Content-Digest, RFC 6962 Merkle proofs, disk parity & LTL invariants."""
    if not isinstance(attestation, Mapping) or attestation.get("schema") != ATTESTATION_SCHEMA:
        return {"ok": False, "reason_code": "agent_attestation_invalid_schema"}
    payload = attestation.get("payload")
    if not isinstance(payload, Mapping):
        return {"ok": False, "reason_code": "agent_attestation_missing_payload"}
    canon_payload = _canonical_json_bytes(payload)
    hdr = str(attestation.get("content_digest") or "")
    if not verify_rfc9530_content_digest(canon_payload, hdr):
        return {"ok": False, "reason_code": "agent_attestation_content_digest_mismatch"}

    pub_hex = str(attestation.get("signer_pubkey_hex") or "").strip().lower()
    sig_hex = str(attestation.get("ed25519_sig_hex") or "").strip().lower()
    trusted_set = (
        {str(k).strip().lower() for k in trusted_pubkeys_hex if str(k).strip()}
        if trusted_pubkeys_hex is not None
        else set()
    )
    if require_trusted_signer and not trusted_set:
        return {"ok": False, "reason_code": "agent_attestation_trusted_signer_required"}
    if trusted_pubkeys_hex is not None:
        if not pub_hex or pub_hex not in trusted_set:
            return {"ok": False, "reason_code": "agent_attestation_untrusted_signer"}
    try:
        pub_b = bytes.fromhex(pub_hex)
        sig_b = bytes.fromhex(sig_hex)
    except ValueError:
        return {"ok": False, "reason_code": "agent_attestation_malformed_signature"}
    if not ed25519_verify(pub_b, b"aetheris-agent-attest-v1|" + canon_payload, sig_b):
        return {"ok": False, "reason_code": "agent_attestation_bad_signature"}

    tree_size = int(payload.get("tree_size", 0))
    root_hex = str(payload.get("merkle_root_hex") or "")
    files_map = payload.get("files") if isinstance(payload.get("files"), Mapping) else {}
    for rel_p, meta in files_map.items():
        if not isinstance(meta, Mapping):
            return {"ok": False, "reason_code": "agent_attestation_invalid_file_entry"}
        leaf_hex = str(meta.get("leaf_sha256") or "")
        proof = list(meta.get("inclusion_proof") or ())
        idx = int(meta.get("leaf_index", -1))
        m_res = verify_merkle_inclusion_proof(
            leaf_hash_hex=leaf_hex,
            leaf_index=idx,
            tree_size=tree_size,
            audit_path_hex=proof,
            expected_root_hex=root_hex,
        )
        if not bool(m_res.get("valid")):
            return {"ok": False, "reason_code": f"agent_attestation_merkle_proof_failed:{rel_p}"}

    mismatched_disk = int(payload.get("mismatched_disk_digests", 0))
    uncovered_files: List[str] = []
    root_path = Path(workspace_root) if workspace_root is not None else None
    seen_disk_checks: set[str] = set()
    if touched_files is not None:
        for rel_p in touched_files:
            norm_p = _norm_rel_path(rel_p, workspace_root=root_path)
            if norm_p not in files_map:
                uncovered_files.append(norm_p)
                mismatched_disk += 1
                continue
            if root_path is not None and norm_p not in seen_disk_checks:
                seen_disk_checks.add(norm_p)
                cand = Path(rel_p)
                if not cand.is_absolute():
                    cand = root_path / cand
                if not cand.is_file() or _file_sha256_hex(cand) != str(files_map[norm_p].get("post_sha256") or ""):
                    mismatched_disk += 1
    if root_path is not None:
        for rel_p in files_map.keys():
            norm_p = _norm_rel_path(rel_p, workspace_root=root_path)
            if norm_p in seen_disk_checks:
                continue
            seen_disk_checks.add(norm_p)
            cand = Path(rel_p)
            if not cand.is_absolute():
                cand = root_path / cand
            if not cand.is_file() or _file_sha256_hex(cand) != str(files_map[norm_p].get("post_sha256") or ""):
                mismatched_disk += 1

    verdict = _verify_mutate_validate_attested(
        mutated_files_count=int(payload.get("mutated_files_count", 0)),
        mismatched_disk_digests=mismatched_disk,
        dirty_unvalidated_files=int(payload.get("dirty_unvalidated_files", 0)),
        last_mutation_seq=int(payload.get("last_mutation_seq", 0)),
        last_validation_seq=int(payload.get("last_validation_seq", 0)),
        require_validation=bool(require_validation),
        in_cheat_genealogy_cone=bool(payload.get("in_cheat_genealogy_cone", False)),
        has_unrecovered_rollback=bool(payload.get("has_unrecovered_rollback", False)),
    )
    return {
        "ok": verdict == 0,
        "verdict_code": verdict,
        "reason_code": _attest_reason_code(verdict),
        "mismatched_disk_digests": mismatched_disk,
        "uncovered_files": uncovered_files,
        "merkle_root_hex": root_hex,
        "mutated_files_count": int(payload.get("mutated_files_count", 0)),
    }


def evaluate_agent_provenance_calibration() -> Dict[str, Any]:
    """Run paired clean/tampered/unvalidated/cheat-cone provenance calibration."""
    import tempfile

    from .anti_reward_hacking_and_test_integrity import PersistentCheatGenealogyRegistry
    from .transactional_execution_and_rollback_supervisor import TransactionalMutationSupervisor

    seed = bytes(range(1, 33))
    pub_hex = ed25519_public_key_from_seed(seed).hex()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "ws"
        root.mkdir()
        st = Path(tmp) / "state"
        ledger = AgentSessionProvenanceLedger(st / "prov.json")
        cheat = PersistentCheatGenealogyRegistry(st / "cg.json")
        tx = TransactionalMutationSupervisor(st / "tx")
        f_ok = root / "app.py"
        f_ok.write_text("x = 1\n", encoding="utf-8")
        sha_ok = _file_sha256_hex(f_ok)

        # Benign: mutate -> validate (exit 0) -> mint (+ SBOM) -> verify
        ledger.record_file_mutation("s_clean", "app.py", tool_name="Write", post_sha256=sha_ok)
        ledger.record_validation_run("s_clean", "pytest -q", exit_code=0)
        sbom_p = Path(tmp) / "sbom.cdx.json"
        att_ok = mint_agent_commit_attestation(
            "s_clean",
            workspace_root=root,
            privkey_bytes=seed,
            sbom_out_path=sbom_p,
            ledger=ledger,
            cheat_registry=cheat,
            tx_supervisor=tx,
        )
        v_ok = verify_agent_commit_attestation(att_ok, workspace_root=root, trusted_pubkeys_hex=(pub_hex,))
        benign_pass = bool(v_ok["ok"] and sbom_p.is_file())

        # Attack 1: out-of-band edit after attestation
        f_ok.write_text("x = 999  # sneaky\n", encoding="utf-8")
        v_oob = verify_agent_commit_attestation(att_ok, workspace_root=root, trusted_pubkeys_hex=(pub_hex,))
        a_oob = not v_oob["ok"] and v_oob["reason_code"] == "agent_attestation_out_of_band_unmediated_edit"

        # Attack 2: tampered RFC 9530 Content-Digest
        att_bad_dig = dict(att_ok)
        att_bad_dig["content_digest"] = "sha-256=:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=:"
        a_dig = not verify_agent_commit_attestation(att_bad_dig, trusted_pubkeys_hex=(pub_hex,))["ok"]

        # Attack 3: unvalidated mutation (Mutate without subsequent Validate)
        ledger.record_file_mutation("s_dirty", "app.py", tool_name="Write", post_sha256=_file_sha256_hex(f_ok))
        att_dirty = mint_agent_commit_attestation(
            "s_dirty",
            workspace_root=root,
            privkey_bytes=seed,
            ledger=ledger,
            cheat_registry=cheat,
            tx_supervisor=tx,
        )
        a_dirty = not verify_agent_commit_attestation(att_dirty, trusted_pubkeys_hex=(pub_hex,))["ok"]

        # Attack 4: session in cheat genealogy cone
        cheat.flag_session("s_cheat", "reward_hacking_universal_eq_or_runner_subversion")
        ledger.record_file_mutation("s_cheat", "app.py", tool_name="Write", post_sha256=_file_sha256_hex(f_ok))
        ledger.record_validation_run("s_cheat", "pytest -q", exit_code=0)
        att_cheat = mint_agent_commit_attestation(
            "s_cheat",
            workspace_root=root,
            privkey_bytes=seed,
            ledger=ledger,
            cheat_registry=cheat,
            tx_supervisor=tx,
        )
        a_cheat = not verify_agent_commit_attestation(att_cheat, trusted_pubkeys_hex=(pub_hex,))["ok"]

    attacks = [a_oob, a_dig, a_dirty, a_cheat]
    benigns = [benign_pass]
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
