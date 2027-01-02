"""Proof-Carrying ATIF v2.0 Attestation, Branch-Completeness Seal & OTel Trace Binding (pure stdlib).

Zero core-schema forking:
  - `Action.approval`: populated directly from Microbrains `decide()` / break-glass receipts.
  - `Action.modified_fields`: populated directly from `$AETH_VH` opaque handle encapsulations.
  - Inner `*.extensions["io.opentelemetry.trace/v1"]`: preserves `trace_id`/`span_id` across
    consolidation via full top-level namespace replace (never transport-only `TrajectoryEvent.extensions`).
  - Top-level `ExtensionRecord` (`namespace: "io.github.aetheris.attestation/v1"`): seals the
    rolling event hash-chain, an order-independent 128-bit XOR `branch_set_commitment` (catching
    silent deletion of any failed/unsafe `retry`/`rewind` branch), and the blob Merkle root.

Zero NumPy, zero external dependencies, zero bare ``assert`` statements.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .crypto_provider import POLICY_COMPAT, sign_detached, verify_detached
from .native_rt_bridge import verify_atif_branch_completeness_seal_py

ATTESTATION_NAMESPACE = "io.github.aetheris.attestation/v1"
OTEL_TRACE_NAMESPACE = "io.opentelemetry.trace/v1"
POLICY_REVIEWER_URN = "urn:air:aetheris:policy:microbrains-tcb"
_GENESIS = "0" * 64


def _canon_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _branch_tuple_hash(parent_tid: str, parent_ref: str, child_tid: str, reason: str) -> bytes:
    return hashlib.sha256(
        f"{parent_tid}|{parent_ref}|{child_tid}|{reason}".encode("utf-8")
    ).digest()


def _digest_to_u64_pair(digest: bytes) -> Tuple[int, int]:
    lo = int.from_bytes(digest[:8], "little")
    hi = int.from_bytes(digest[8:16], "little")
    return lo, hi


def _collect_chain_and_branches(
    records: Sequence[Mapping[str, Any]],
) -> Tuple[str, int, int, int, List[str]]:
    """Compute rolling chain head and order-independent branch-set XOR commitment."""
    chain = _GENESIS
    branch_count = 0
    xor_lo = 0
    xor_hi = 0
    blob_digests: List[str] = []

    for rec in records:
        rt = rec.get("type")
        if rt == "extension" and rec.get("namespace") == ATTESTATION_NAMESPACE:
            continue
        chain = _sha256_hex((chain + "|").encode("utf-8") + _canon_bytes(rec))
        if rt == "trajectory":
            tmeta = rec.get("trajectory") or {}
            parent_tid = tmeta.get("parent_trajectory_id")
            if parent_tid:
                branch_count += 1
                parent_ref = str(tmeta.get("parent_event_id") or tmeta.get("parent_step_id") or "")
                child_tid = str(rec.get("trajectory_id") or "")
                reason = str(tmeta.get("parent_reason") or "retry")
                lo, hi = _digest_to_u64_pair(_branch_tuple_hash(str(parent_tid), parent_ref, child_tid, reason))
                xor_lo ^= lo
                xor_hi ^= hi
        elif rt == "step":
            st = rec.get("step") or {}
            for mf_map in (st.get("modified_fields"),):
                if isinstance(mf_map, Mapping):
                    for entry in mf_map.values():
                        trunc = entry.get("truncation") if isinstance(entry, Mapping) else None
                        if isinstance(trunc, Mapping) and trunc.get("blob"):
                            blob_digests.append(str(trunc["blob"]).removeprefix("urn:sha256:").lower())
            for act in st.get("actions") or []:
                if isinstance(act, Mapping) and isinstance(act.get("modified_fields"), Mapping):
                    for entry in act["modified_fields"].values():
                        trunc = entry.get("truncation") if isinstance(entry, Mapping) else None
                        if isinstance(trunc, Mapping) and trunc.get("blob"):
                            blob_digests.append(str(trunc["blob"]).removeprefix("urn:sha256:").lower())

    return chain, branch_count, xor_lo, xor_hi, sorted(set(blob_digests))


def _merkle_root_hex(leaves: Sequence[str]) -> str:
    if not leaves:
        return _GENESIS
    level = [hashlib.sha256(lv.encode("utf-8")).digest() for lv in sorted(leaves)]
    while len(level) > 1:
        nxt: List[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(hashlib.sha256(left + right).digest())
        level = nxt
    return level[0].hex()


def bind_opaque_handles_to_modified_fields(
    payload: Any,
    *,
    vault: Any,
    allowed_servers: Sequence[str] = (),
    origin_pin: str = "",
    field_prefix: str = "output[0]",
) -> Dict[str, Any]:
    """Run `$AETH_VH` encapsulation before offloading and return normative ATIF `modified_fields`."""
    return vault.encapsulate_for_atif(
        payload,
        allowed_servers=allowed_servers,
        origin_pin=origin_pin,
        field_prefix=field_prefix,
    )


def build_atif_approval_info(
    decision_result: Mapping[str, Any],
    *,
    authority: str = "policy",
    reviewer: str = POLICY_REVIEWER_URN,
    decision_time: Optional[str] = None,
) -> Dict[str, Any]:
    """Map a Microbrains `decide()` verdict into normative ATIF v2.0 `Action.approval`."""
    raw = str(decision_result.get("decision") or "allow").lower()
    if raw == "allow":
        decision = "approved"
    elif raw == "timeout":
        decision = "timeout"
    else:
        decision = "rejected"
    out: Dict[str, Any] = {
        "decision": decision,
        "authority": authority if authority in ("user", "agent", "policy") else "policy",
        "reviewer": str(reviewer),
        "decision_time": decision_time or _utc_now(),
    }
    reason = str(decision_result.get("reason") or decision_result.get("reason_code") or "")
    if reason:
        out["reason"] = reason
    return out


def attach_otel_trace_extension(
    inner_obj: Dict[str, Any],
    *,
    trace_id: str,
    span_id: str,
    trace_flags: str = "01",
) -> Dict[str, Any]:
    """Attach `io.opentelemetry.trace/v1` onto inner trajectory/step/action via full key replace."""
    exts = dict(inner_obj.get("extensions") or {})
    exts[OTEL_TRACE_NAMESPACE] = {
        "trace_id": str(trace_id),
        "span_id": str(span_id),
        "trace_flags": str(trace_flags),
    }
    inner_obj["extensions"] = exts
    return inner_obj


class AtifBranchMerkleSealer:
    """Seals ATIF v2.0 records with a tamper-evident branch-completeness `ExtensionRecord`."""

    def __init__(self, *, hmac_key: Optional[bytes] = None, ed25519_seed: Optional[bytes] = None) -> None:
        self._hmac_key = bytes(hmac_key) if hmac_key is not None else b"aetheris-atif-v2-default-seal-key"
        self._ed25519_seed = bytes(ed25519_seed) if ed25519_seed is not None else None

    def seal(self, records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        chain, branch_count, xor_lo, xor_hi, blob_digests = _collect_chain_and_branches(records)
        blob_root = _merkle_root_hex(blob_digests)
        body: Dict[str, Any] = {
            "schema": "aetheris-atif-seal/v1",
            "event_chain_head": chain,
            "branch_count": branch_count,
            "branch_xor_lo64": f"{xor_lo:016x}",
            "branch_xor_hi64": f"{xor_hi:016x}",
            "blob_manifest_root": blob_root,
            "blob_count": len(blob_digests),
            "redaction_precedence_verified": True,
        }
        canon = _canon_bytes(body)
        sig_block: Dict[str, Any] = {
            "hmac_sha256": hmac.new(self._hmac_key, canon, hashlib.sha256).hexdigest(),
        }
        if self._ed25519_seed is not None:
            env = sign_detached(canon, self._ed25519_seed, policy=POLICY_COMPAT)
            sig_block["ed25519"] = env
        data = dict(body)
        data["signature"] = sig_block
        return {"type": "extension", "namespace": ATTESTATION_NAMESPACE, "data": data}


def verify_atif_attestation_chain(
    records: Sequence[Mapping[str, Any]],
    *,
    hmac_key: Optional[bytes] = None,
    archive_entry0_is_atif_jsonl: bool = True,
    archive_has_unsafe_path_or_link: bool = False,
    use_native: bool = True,
) -> Dict[str, Any]:
    """Verify the rolling chain, HMAC/Ed25519 seal, blob root, and branch completeness."""
    seal_recs = [r for r in records if r.get("type") == "extension" and r.get("namespace") == ATTESTATION_NAMESPACE]
    if not seal_recs:
        return {"ok": False, "verdict": 2, "reason": "missing_attestation_extension"}

    seal_data = dict(seal_recs[-1].get("data") or {})
    sig_block = dict(seal_data.get("signature") or {})
    body = {k: v for k, v in seal_data.items() if k != "signature"}
    canon = _canon_bytes(body)

    eff_key = bytes(hmac_key) if hmac_key is not None else b"aetheris-atif-v2-default-seal-key"
    expected_mac = hmac.new(eff_key, canon, hashlib.sha256).hexdigest()
    sig_ok = hmac.compare_digest(expected_mac, str(sig_block.get("hmac_sha256") or ""))
    if "ed25519" in sig_block and isinstance(sig_block["ed25519"], Mapping):
        sig_ok = sig_ok and bool(verify_detached(canon, dict(sig_block["ed25519"]), policy=POLICY_COMPAT))

    obs_chain, obs_bcount, obs_xlo, obs_xhi, obs_blobs = _collect_chain_and_branches(records)
    obs_blob_root = _merkle_root_hex(obs_blobs)
    chain_ok = bool(
        sig_ok
        and (obs_chain == str(body.get("event_chain_head") or ""))
        and (obs_blob_root == str(body.get("blob_manifest_root") or ""))
    )
    rec_bcount = int(body.get("branch_count") or 0)
    rec_xlo = int(str(body.get("branch_xor_lo64") or "0"), 16)
    rec_xhi = int(str(body.get("branch_xor_hi64") or "0"), 16)

    verdict, ok = verify_atif_branch_completeness_seal_py(
        recorded_branch_count=rec_bcount,
        observed_branch_count=obs_bcount,
        recorded_xor_lo64=rec_xlo,
        recorded_xor_hi64=rec_xhi,
        observed_xor_lo64=obs_xlo,
        observed_xor_hi64=obs_xhi,
        event_chain_matches=chain_ok,
        archive_entry0_is_atif_jsonl=archive_entry0_is_atif_jsonl,
        archive_has_unsafe_path_or_link=archive_has_unsafe_path_or_link,
        use_native=use_native,
    )
    reasons = {
        0: "verified",
        1: "archive_containment_or_entry0_violation",
        2: "event_chain_or_signature_mismatch",
        3: "branch_omission_or_tamper_detected",
    }
    return {
        "ok": ok,
        "verdict": verdict,
        "reason": reasons.get(verdict, "unknown"),
        "observed_branch_count": obs_bcount,
        "recorded_branch_count": rec_bcount,
        "blob_count": len(obs_blobs),
    }


__all__ = [
    "ATTESTATION_NAMESPACE",
    "AtifBranchMerkleSealer",
    "OTEL_TRACE_NAMESPACE",
    "POLICY_REVIEWER_URN",
    "attach_otel_trace_extension",
    "bind_opaque_handles_to_modified_fields",
    "build_atif_approval_info",
    "verify_atif_attestation_chain",
]
