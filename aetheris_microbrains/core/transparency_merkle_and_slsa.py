"""RFC 6962 / RFC 9162 Merkle Transparency, C2SP Signed Checkpoints & SLSA v1.0 DSSE Provenance.

Pure Python stdlib module (zero third-party deps, zero bare `assert`).
Delegates SHA-256 Merkle inclusion root reconstruction to `#![no_std]` Rust
(`aetheris-rt-core` C-ABI `0x00290001`) when compiled, with bit-identical Python fallback.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .atomic import atomic_replace
from .ed25519_and_uri_guard import (
    ed25519_public_key_from_seed,
    ed25519_sign,
    ed25519_verify,
)
from .native_rt_bridge import get_native_rt_bridge
from .runtime_paths import file_lock

IN_TOTO_DSSE_PAYLOAD_TYPE = "application/vnd.in-toto+json"
IN_TOTO_STATEMENT_V1 = "https://in-toto.io/Statement/v1"
SLSA_PROVENANCE_V1 = "https://slsa.dev/provenance/v1"


# ---------------------------------------------------------------------------
# 1. RFC 6962 / RFC 9162 SHA-256 Merkle Tree Primitives
# ---------------------------------------------------------------------------

def merkle_leaf_hash(leaf_data: bytes) -> bytes:
    """RFC 6962 §2.1 domain-separated leaf hash: `SHA-256(0x00 || leaf_data)`."""
    return hashlib.sha256(b"\x00" + bytes(leaf_data)).digest()


def merkle_node_hash(left32: bytes, right32: bytes) -> bytes:
    """RFC 6962 §2.1 domain-separated node hash: `SHA-256(0x01 || left || right)`."""
    if len(left32) != 32 or len(right32) != 32:
        raise ValueError("merkle_node_hash requires 32-byte inputs")
    return hashlib.sha256(b"\x01" + bytes(left32) + bytes(right32)).digest()


def _largest_pow2_lt(n: int) -> int:
    k = 1
    while (k << 1) < n:
        k <<= 1
    return k


def _mth(leaf_hashes: Sequence[bytes]) -> bytes:
    n = len(leaf_hashes)
    if n == 0:
        return hashlib.sha256(b"").digest()
    if n == 1:
        return bytes(leaf_hashes[0])
    k = _largest_pow2_lt(n)
    return merkle_node_hash(_mth(leaf_hashes[:k]), _mth(leaf_hashes[k:]))


def compute_merkle_root(leaves: Sequence[bytes]) -> bytes:
    """Compute the RFC 6962 Merkle Tree Hash over raw leaf payloads."""
    return _mth([merkle_leaf_hash(d) for d in leaves])


def build_merkle_inclusion_proof(leaves: Sequence[bytes], leaf_index: int) -> List[str]:
    """Build RFC 6962 / RFC 9162 audit path (hex strings) for `leaves[leaf_index]`."""
    n = len(leaves)
    if n == 0 or leaf_index < 0 or leaf_index >= n:
        raise ValueError("leaf_index out of bounds")
    hashes = [merkle_leaf_hash(d) for d in leaves]
    out: List[bytes] = []

    def _path(m: int, nodes: Sequence[bytes]) -> None:
        sz = len(nodes)
        if sz <= 1:
            return
        k = _largest_pow2_lt(sz)
        if m < k:
            _path(m, nodes[:k])
            out.append(_mth(nodes[k:]))
        else:
            _path(m - k, nodes[k:])
            out.append(_mth(nodes[:k]))

    _path(leaf_index, hashes)
    return [h.hex() for h in out]


def build_merkle_consistency_proof(
    leaves: Sequence[bytes], first_size: int, second_size: Optional[int] = None
) -> List[str]:
    """Build RFC 6962 §2.1.2 `SUBPROOF(m, D[0:n], true)` consistency proof (hex strings)."""
    n = len(leaves) if second_size is None else int(second_size)
    m = int(first_size)
    if m <= 0 or n <= 0 or m > n or n > len(leaves):
        raise ValueError("invalid consistency proof tree sizes")
    if m == n:
        return []
    hashes = [merkle_leaf_hash(d) for d in leaves[:n]]
    out: List[bytes] = []

    def _subproof(mm: int, nodes: Sequence[bytes], b: bool) -> None:
        nn = len(nodes)
        if mm == nn:
            if not b:
                out.append(_mth(nodes))
            return
        k = _largest_pow2_lt(nn)
        if mm <= k:
            _subproof(mm, nodes[:k], b)
            out.append(_mth(nodes[k:]))
        else:
            _subproof(mm - k, nodes[k:], False)
            out.append(_mth(nodes[:k]))

    _subproof(m, hashes, True)
    return [h.hex() for h in out]


def _verify_inclusion_py(
    leaf_hash32: bytes, leaf_index: int, tree_size: int, proof_nodes: Sequence[bytes], root32: bytes
) -> bool:
    if tree_size <= 0 or leaf_index < 0 or leaf_index >= tree_size or len(proof_nodes) > 64:
        return False
    fn = leaf_index
    sn = tree_size - 1
    r = leaf_hash32
    for p in proof_nodes:
        if sn == 0:
            return False
        if (fn & 1) == 1 or fn == sn:
            r = merkle_node_hash(p, r)
            while (fn & 1) == 0 and fn != 0:
                fn >>= 1
                sn >>= 1
        else:
            r = merkle_node_hash(r, p)
        fn >>= 1
        sn >>= 1
    return sn == 0 and fn == 0 and hmac.compare_digest(r, root32)


def verify_merkle_inclusion_proof(
    *,
    leaf_data: Optional[bytes] = None,
    leaf_hash_hex: Optional[str] = None,
    leaf_index: int,
    tree_size: int,
    audit_path_hex: Sequence[str],
    expected_root_hex: str,
) -> Dict[str, Any]:
    """Verify an RFC 6962 / RFC 9162 Merkle inclusion proof against `expected_root_hex`."""
    try:
        if leaf_hash_hex is not None:
            lh = bytes.fromhex(str(leaf_hash_hex).strip())
        elif leaf_data is not None:
            lh = merkle_leaf_hash(bytes(leaf_data))
        else:
            return {"valid": False, "reason_code": "merkle_missing_leaf", "native_invoked": False}
        root = bytes.fromhex(str(expected_root_hex).strip())
        nodes = [bytes.fromhex(str(p).strip()) for p in audit_path_hex]
    except ValueError:
        return {"valid": False, "reason_code": "merkle_invalid_hex", "native_invoked": False}
    if len(lh) != 32 or len(root) != 32 or any(len(n) != 32 for n in nodes):
        return {"valid": False, "reason_code": "merkle_invalid_digest_length", "native_invoked": False}

    bridge = get_native_rt_bridge()
    native_invoked = False
    if bridge is not None:
        nat = bridge.verify_rfc6962_inclusion_root32(lh, int(leaf_index), int(tree_size), nodes, root)
        if nat is not None:
            native_invoked = True
            valid = bool(nat)
        else:
            valid = _verify_inclusion_py(lh, int(leaf_index), int(tree_size), nodes, root)
    else:
        valid = _verify_inclusion_py(lh, int(leaf_index), int(tree_size), nodes, root)
    return {
        "valid": valid,
        "reason_code": "ok" if valid else "merkle_inclusion_proof_invalid",
        "native_invoked": native_invoked,
    }


def verify_merkle_consistency_proof(
    *,
    first_size: int,
    second_size: int,
    first_root_hex: str,
    second_root_hex: str,
    consistency_path_hex: Sequence[str],
) -> Dict[str, Any]:
    """Verify RFC 9162 §2.1.4.2 append-only Merkle tree consistency (anti-equivocation)."""
    m = int(first_size)
    n = int(second_size)
    try:
        first_root = bytes.fromhex(str(first_root_hex).strip())
        second_root = bytes.fromhex(str(second_root_hex).strip())
        path = [bytes.fromhex(str(p).strip()) for p in consistency_path_hex]
    except ValueError:
        return {"valid": False, "reason_code": "merkle_invalid_hex"}
    if len(first_root) != 32 or len(second_root) != 32 or any(len(p) != 32 for p in path):
        return {"valid": False, "reason_code": "merkle_invalid_digest_length"}
    if m <= 0 or m > n:
        return {"valid": False, "reason_code": "transparency_log_equivocation_detected"}
    if m == n:
        ok = (not path) and hmac.compare_digest(first_root, second_root)
        return {"valid": ok, "reason_code": "ok" if ok else "transparency_log_equivocation_detected"}
    if not path:
        return {"valid": False, "reason_code": "transparency_log_equivocation_detected"}

    # Exact RFC 9162 §2.1.4.2 algorithm.
    fn = m - 1
    sn = n - 1
    p_list = list(path)
    if (m & (m - 1)) == 0:
        p_list.insert(0, first_root)
    while (fn & 1) == 1:
        fn >>= 1
        sn >>= 1
    fr = p_list[0]
    sr = p_list[0]
    for c in p_list[1:]:
        if sn == 0:
            return {"valid": False, "reason_code": "transparency_log_equivocation_detected"}
        if (fn & 1) == 1 or fn == sn:
            fr = merkle_node_hash(c, fr)
            sr = merkle_node_hash(c, sr)
            while (fn & 1) == 0 and fn != 0:
                fn >>= 1
                sn >>= 1
        else:
            sr = merkle_node_hash(sr, c)
        fn >>= 1
        sn >>= 1
    ok = (
        fn == 0
        and sn == 0
        and hmac.compare_digest(fr, first_root)
        and hmac.compare_digest(sr, second_root)
    )
    return {"valid": ok, "reason_code": "ok" if ok else "transparency_log_equivocation_detected"}


# ---------------------------------------------------------------------------
# 2. C2SP Signed Checkpoint & Anti-Equivocation Ledger
# ---------------------------------------------------------------------------

def format_and_sign_c2sp_checkpoint(
    *,
    origin: str,
    tree_size: int,
    root_hash32: bytes,
    signer_name: str,
    seed32: bytes,
) -> str:
    """Format and Ed25519-sign a C2SP `tlog-checkpoint` note."""
    if len(root_hash32) != 32 or len(seed32) != 32:
        raise ValueError("root_hash32 and seed32 must be 32 bytes")
    if "\n" in origin or "\n" in signer_name or " " in signer_name:
        raise ValueError("invalid checkpoint origin or signer_name")
    root_b64 = base64.b64encode(root_hash32).decode("ascii")
    body = f"{origin}\n{int(tree_size)}\n{root_b64}\n".encode("utf-8")
    sig = ed25519_sign(seed32, body)
    sig_b64 = base64.b64encode(sig).decode("ascii")
    return body.decode("utf-8") + f"\n\u2014 {signer_name} {sig_b64}\n"


def verify_c2sp_checkpoint(
    checkpoint_text: str,
    *,
    trusted_pubkey32: bytes,
    expected_origin: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify a C2SP `tlog-checkpoint` Ed25519 note fail-closed."""
    if len(trusted_pubkey32) != 32:
        return {"valid": False, "reason_code": "checkpoint_invalid_pubkey"}
    raw = str(checkpoint_text or "")
    if "\n\n" not in raw:
        return {"valid": False, "reason_code": "checkpoint_malformed"}
    body_part, sig_part = raw.split("\n\n", 1)
    body_bytes = (body_part + "\n").encode("utf-8")
    lines = body_part.split("\n")
    if len(lines) < 3:
        return {"valid": False, "reason_code": "checkpoint_malformed_body"}
    origin, size_str, root_b64 = lines[0], lines[1], lines[2]
    if expected_origin is not None and not hmac.compare_digest(origin, str(expected_origin)):
        return {"valid": False, "reason_code": "checkpoint_origin_mismatch"}
    if not size_str.isdigit():
        return {"valid": False, "reason_code": "checkpoint_invalid_tree_size"}
    try:
        root_bytes = base64.b64decode(root_b64.encode("ascii"), validate=True)
    except Exception:
        return {"valid": False, "reason_code": "checkpoint_invalid_root_b64"}
    if len(root_bytes) != 32:
        return {"valid": False, "reason_code": "checkpoint_invalid_root_len"}

    sig_line = sig_part.strip().split("\n", 1)[0]
    if not sig_line.startswith("\u2014 "):
        return {"valid": False, "reason_code": "checkpoint_missing_signature"}
    toks = sig_line[2:].strip().split(" ", 1)
    if len(toks) != 2:
        return {"valid": False, "reason_code": "checkpoint_malformed_signature"}
    signer_name, sig_b64 = toks
    try:
        sig_bytes = base64.b64decode(sig_b64.encode("ascii"), validate=True)
    except Exception:
        return {"valid": False, "reason_code": "checkpoint_invalid_sig_b64"}
    if len(sig_bytes) != 64 or not ed25519_verify(trusted_pubkey32, body_bytes, sig_bytes):
        return {"valid": False, "reason_code": "checkpoint_signature_invalid"}

    return {
        "valid": True,
        "reason_code": "ok",
        "origin": origin,
        "tree_size": int(size_str),
        "root_hex": root_bytes.hex(),
        "signer_name": signer_name,
    }


class TransparencyCheckpointLedger:
    """Persistent anti-rollback & anti-equivocation store for verified C2SP checkpoints."""

    def __init__(self, persist_path: Optional[Path | str] = None) -> None:
        self.persist_path = Path(persist_path) if persist_path is not None else None
        self._lock = threading.Lock()
        self._heads: Dict[str, Tuple[int, str]] = {}
        if self.persist_path is not None:
            self._load_unlocked()

    def _load_unlocked(self) -> None:
        if self.persist_path is None or not self.persist_path.is_file():
            return
        try:
            data = json.loads(self.persist_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return
        heads = data.get("heads") if isinstance(data, dict) else None
        if isinstance(heads, dict):
            self._heads = {
                str(k): (int(v[0]), str(v[1]))
                for k, v in heads.items()
                if isinstance(v, (list, tuple)) and len(v) == 2
            }

    def _save_unlocked(self) -> None:
        if self.persist_path is None:
            return
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "heads": {k: [v[0], v[1]] for k, v in self._heads.items()}}
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.persist_path.name}.",
            suffix=".tmp",
            dir=str(self.persist_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
                fh.flush()
            if os.name != "nt":
                os.chmod(tmp_name, 0o600)
            atomic_replace(tmp_name, self.persist_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def observe_and_verify(
        self,
        *,
        origin: str,
        tree_size: int,
        root_hex: str,
        consistency_path_hex: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Accept checkpoint only if strictly consistent with previously observed head."""
        def _apply() -> Dict[str, Any]:
            prev = self._heads.get(origin)
            if prev is None:
                self._heads[origin] = (int(tree_size), str(root_hex).lower())
                return {"valid": True, "reason_code": "ok"}
            old_size, old_root = prev
            new_size, new_root = int(tree_size), str(root_hex).lower()
            if new_size < old_size:
                return {"valid": False, "reason_code": "checkpoint_rollback_detected"}
            if new_size == old_size:
                if not hmac.compare_digest(old_root, new_root):
                    return {"valid": False, "reason_code": "transparency_split_view_equivocation"}
                return {"valid": True, "reason_code": "ok"}
            if consistency_path_hex is None:
                return {"valid": False, "reason_code": "checkpoint_missing_consistency_proof"}
            c_res = verify_merkle_consistency_proof(
                first_size=old_size,
                second_size=new_size,
                first_root_hex=old_root,
                second_root_hex=new_root,
                consistency_path_hex=consistency_path_hex,
            )
            if not c_res["valid"]:
                return {"valid": False, "reason_code": "transparency_split_view_equivocation"}
            self._heads[origin] = (new_size, new_root)
            return {"valid": True, "reason_code": "ok"}

        with self._lock:
            if self.persist_path is not None:
                with file_lock(self.persist_path):
                    self._load_unlocked()
                    res = _apply()
                    if res["valid"]:
                        self._save_unlocked()
                    return res
            return _apply()


def verify_transparency_receipt(
    receipt: Mapping[str, Any],
    *,
    expected_leaf_data: bytes,
    trusted_log_pubkey32: Optional[bytes] = None,
    expected_origin: Optional[str] = None,
    ledger: Optional[TransparencyCheckpointLedger] = None,
    require_signed_checkpoint: bool = False,
) -> Dict[str, Any]:
    """Verify combined RFC 6962 inclusion proof + optional/required signed C2SP checkpoint."""
    if not isinstance(receipt, Mapping):
        return {"valid": False, "reason_code": "transparency_receipt_malformed"}
    leaf_index = int(receipt.get("leaf_index", -1))
    tree_size = int(receipt.get("tree_size", 0))
    audit_path = receipt.get("audit_path_hex") or ()
    root_hex = str(receipt.get("root_hex") or "").strip().lower()
    checkpoint = receipt.get("checkpoint")
    if require_signed_checkpoint and (checkpoint is None or trusted_log_pubkey32 is None):
        return {"valid": False, "reason_code": "transparency_signed_checkpoint_required"}
    if checkpoint is not None and trusted_log_pubkey32 is not None:
        cp_res = verify_c2sp_checkpoint(
            str(checkpoint),
            trusted_pubkey32=trusted_log_pubkey32,
            expected_origin=expected_origin,
        )
        if not cp_res["valid"]:
            return cp_res
        if cp_res["tree_size"] != tree_size or not hmac.compare_digest(cp_res["root_hex"], root_hex):
            return {"valid": False, "reason_code": "checkpoint_root_mismatch"}
        if ledger is not None:
            l_res = ledger.observe_and_verify(
                origin=cp_res["origin"],
                tree_size=cp_res["tree_size"],
                root_hex=cp_res["root_hex"],
                consistency_path_hex=receipt.get("consistency_path_hex"),
            )
            if not l_res["valid"]:
                return l_res
    inc = verify_merkle_inclusion_proof(
        leaf_data=expected_leaf_data,
        leaf_index=leaf_index,
        tree_size=tree_size,
        audit_path_hex=audit_path,
        expected_root_hex=root_hex,
    )
    return inc


# ---------------------------------------------------------------------------
# 3. in-toto / DSSE SLSA v1.0 Provenance Verification
# ---------------------------------------------------------------------------

def _dsse_pae(payload_type: str, payload: bytes) -> bytes:
    pt = payload_type.encode("utf-8")
    return b"DSSEv1 " + str(len(pt)).encode("ascii") + b" " + pt + b" " + str(len(payload)).encode("ascii") + b" " + payload


def mint_slsa_v1_provenance_dsse(
    *,
    subject_name: str,
    subject_sha256_hex: str,
    builder_id: str,
    source_repo: str,
    seed32: bytes,
    build_type: str = "https://github.com/slsa-framework/slsa-github-generator",
) -> Dict[str, Any]:
    """Mint a signed DSSE in-toto Statement v1 / SLSA v1.0 provenance envelope."""
    statement = {
        "_type": IN_TOTO_STATEMENT_V1,
        "subject": [{"name": str(subject_name), "digest": {"sha256": str(subject_sha256_hex).lower()}}],
        "predicateType": SLSA_PROVENANCE_V1,
        "predicate": {
            "buildDefinition": {
                "buildType": str(build_type),
                "externalParameters": {"repository": str(source_repo)},
            },
            "runDetails": {
                "builder": {"id": str(builder_id)},
            },
        },
    }
    raw_body = json.dumps(statement, sort_keys=True, separators=(",", ":")).encode("utf-8")
    pae = _dsse_pae(IN_TOTO_DSSE_PAYLOAD_TYPE, raw_body)
    sig = ed25519_sign(seed32, pae)
    keyid = hashlib.sha256(ed25519_public_key_from_seed(seed32)).hexdigest()[:16]
    return {
        "payloadType": IN_TOTO_DSSE_PAYLOAD_TYPE,
        "payload": base64.b64encode(raw_body).decode("ascii"),
        "signatures": [{"keyid": keyid, "sig": base64.b64encode(sig).decode("ascii")}],
    }


def verify_slsa_v1_provenance_dsse(
    envelope: Mapping[str, Any],
    *,
    trusted_pubkey32: bytes,
    expected_sha256_hex: str,
    allowed_builders: Sequence[str],
    expected_source_repo: Optional[str] = None,
    transparency_receipt: Optional[Mapping[str, Any]] = None,
    trusted_log_pubkey32: Optional[bytes] = None,
    require_signed_checkpoint: bool = False,
) -> Dict[str, Any]:
    """Verify DSSE in-toto / SLSA v1.0 provenance, builder ID, subject hash & optional Merkle receipt."""
    if not isinstance(envelope, Mapping):
        return {"valid": False, "reason_code": "slsa_envelope_malformed"}
    pt = str(envelope.get("payloadType") or "")
    if pt != IN_TOTO_DSSE_PAYLOAD_TYPE:
        return {"valid": False, "reason_code": "slsa_invalid_payload_type"}
    try:
        raw_body = base64.b64decode(str(envelope.get("payload") or "").encode("ascii"), validate=True)
    except Exception:
        return {"valid": False, "reason_code": "slsa_invalid_payload_b64"}
    sigs = envelope.get("signatures")
    if not isinstance(sigs, list) or not sigs:
        return {"valid": False, "reason_code": "slsa_missing_signature"}
    pae = _dsse_pae(pt, raw_body)
    sig_ok = False
    for entry in sigs:
        if not isinstance(entry, Mapping):
            continue
        try:
            sb = base64.b64decode(str(entry.get("sig") or "").encode("ascii"), validate=True)
        except (ValueError, TypeError):
            sb = b""
        if len(sb) == 64 and ed25519_verify(trusted_pubkey32, pae, sb):
            sig_ok = True
            break
    if not sig_ok:
        return {"valid": False, "reason_code": "slsa_signature_invalid"}

    try:
        stmt = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return {"valid": False, "reason_code": "slsa_statement_invalid_json"}
    if stmt.get("_type") != IN_TOTO_STATEMENT_V1 or stmt.get("predicateType") != SLSA_PROVENANCE_V1:
        return {"valid": False, "reason_code": "slsa_invalid_statement_type"}

    want_hex = str(expected_sha256_hex or "").strip().lower()
    subjects = stmt.get("subject") or ()
    subj_match = any(
        isinstance(s, Mapping)
        and isinstance(s.get("digest"), Mapping)
        and hmac.compare_digest(str(s["digest"].get("sha256") or "").lower(), want_hex)
        for s in subjects
    )
    if not subj_match:
        return {"valid": False, "reason_code": "slsa_subject_digest_mismatch"}

    pred = stmt.get("predicate") or {}
    builder_id = str(((pred.get("runDetails") or {}).get("builder") or {}).get("id") or "")
    if builder_id not in {str(b) for b in allowed_builders}:
        return {"valid": False, "reason_code": "slsa_untrusted_builder"}

    if expected_source_repo is not None:
        got_repo = str(((pred.get("buildDefinition") or {}).get("externalParameters") or {}).get("repository") or "")
        if not hmac.compare_digest(got_repo, str(expected_source_repo)):
            return {"valid": False, "reason_code": "slsa_source_repo_mismatch"}

    if transparency_receipt is not None:
        tr = verify_transparency_receipt(
            transparency_receipt,
            expected_leaf_data=raw_body,
            trusted_log_pubkey32=trusted_log_pubkey32,
            require_signed_checkpoint=require_signed_checkpoint,
        )
        if not tr["valid"]:
            return tr

    return {"valid": True, "reason_code": "ok", "builder_id": builder_id}
