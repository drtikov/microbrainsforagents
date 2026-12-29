"""Distributed Agent-to-Robot Federated Trust Envelopes & Quarantine Epoch Gossip (pure stdlib).

Unifies coding agents, remote A2A/HTTP MCP workers, and embodied robotics controllers:
- Ed25519-signed ``FederatedTrustEnvelope`` (``schema: "aetheris-federated-trust/v1"``)
  carries causal ``lineage_root_id``, strictly advancing ``lamport_epoch``,
  ``revocation_epoch``, ``taint_bitmask``, ``cap_bitmask``, and ``intent_lock_hash``.
- Persistent ``QuarantineEpochLedger`` enforces signed ``QuarantineBroadcast`` revocations
  and peer epoch monotonicity across restarts.
- Delegates hop admission & software-to-robot kinetic authority scaling to `#![no_std]` Rust
  ``verify_federated_trust_hop_and_kinetic_scale`` (C-ABI ``0x002B0001``) with full parity.
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .agent_lineage_memory_and_spotlighting_guard import TAINT_BIT_MAP, UNTRUSTED_TAINT_MASK
from .atomic import atomic_write
from .ed25519_and_uri_guard import ed25519_public_key_from_seed, ed25519_sign, ed25519_verify
from .ifc_journal import IFCTaintLattice
from .native_rt_bridge import get_native_rt_bridge
from .runtime_paths import file_lock, get_state_dir

FEDERATED_TRUST_SCHEMA = "aetheris-federated-trust/v1"
QUARANTINE_BROADCAST_SCHEMA = "aetheris-quarantine-gossip/v1"
TRUST_ENVELOPE_HEADER = "X-Aetheris-Trust-Envelope"

_BIT_TO_TAINT = {bit: name for name, bit in TAINT_BIT_MAP.items()}


def _canonical_json_bytes(body: Mapping[str, Any]) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _taint_labels_to_mask(labels: Sequence[str]) -> int:
    mask = 0
    for lbl in labels:
        mask |= int(TAINT_BIT_MAP.get(str(lbl), 0))
    return mask


def _taint_mask_to_labels(mask: int) -> List[str]:
    out: List[str] = []
    for bit, name in sorted(_BIT_TO_TAINT.items()):
        if mask & bit:
            out.append(name)
    return out


def _py_verify_federated_hop(
    last_peer_epoch: int,
    msg_epoch: int,
    min_valid_rev_epoch: int,
    msg_rev_epoch: int,
    remote_taint: int,
    local_merged_taint: int,
    remote_caps: int,
    granted_caps: int,
    untrusted_mask: int,
) -> Tuple[int, int]:
    if msg_epoch <= last_peer_epoch:
        return 1, 0
    if msg_rev_epoch < min_valid_rev_epoch:
        return 2, 0
    if (local_merged_taint & remote_taint) != remote_taint:
        return 3, 0
    if (granted_caps & ~remote_caps) != 0:
        return 4, 0
    scale = 250 if (local_merged_taint & untrusted_mask) != 0 else 1000
    return 0, scale


def _verify_federated_hop_attested(
    *,
    last_peer_epoch: int,
    msg_epoch: int,
    min_valid_rev_epoch: int,
    msg_rev_epoch: int,
    remote_taint: int,
    local_merged_taint: int,
    remote_caps: int,
    granted_caps: int,
    untrusted_mask: int,
) -> Tuple[int, int]:
    bridge = get_native_rt_bridge()
    if bridge is not None:
        return bridge.verify_federated_trust_hop_and_kinetic_scale(
            last_peer_epoch=last_peer_epoch,
            msg_epoch=msg_epoch,
            min_valid_rev_epoch=min_valid_rev_epoch,
            msg_rev_epoch=msg_rev_epoch,
            remote_taint=remote_taint,
            local_merged_taint=local_merged_taint,
            remote_caps=remote_caps,
            granted_caps=granted_caps,
            untrusted_mask=untrusted_mask,
        )
    return _py_verify_federated_hop(
        last_peer_epoch,
        msg_epoch,
        min_valid_rev_epoch,
        msg_rev_epoch,
        remote_taint,
        local_merged_taint,
        remote_caps,
        granted_caps,
        untrusted_mask,
    )


def _federation_reason(code: int) -> str:
    return {
        0: "federated_trust_allowed",
        1: "federated_stale_or_replayed_epoch",
        2: "federated_lineage_quarantined",
        3: "federated_cross_node_taint_laundering",
        4: "federated_cross_node_cap_escalation",
    }.get(code, "federated_trust_rejected")


@dataclass
class FederatedTrustEnvelope:
    """Typed view of an Ed25519-signed cross-node causal trust envelope."""

    lineage_root_id: str
    sender_node_id: str
    target_node_id: str
    lamport_epoch: int
    revocation_epoch: int
    taint_bitmask: int
    cap_bitmask: int
    intent_lock_hash: str
    issued_at_s: float
    expires_at_s: float
    signer_pubkey_hex: str
    ed25519_sig_hex: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": FEDERATED_TRUST_SCHEMA,
            "lineage_root_id": self.lineage_root_id,
            "sender_node_id": self.sender_node_id,
            "target_node_id": self.target_node_id,
            "lamport_epoch": int(self.lamport_epoch),
            "revocation_epoch": int(self.revocation_epoch),
            "taint_bitmask": int(self.taint_bitmask),
            "cap_bitmask": int(self.cap_bitmask),
            "intent_lock_hash": self.intent_lock_hash,
            "issued_at_s": round(float(self.issued_at_s), 3),
            "expires_at_s": round(float(self.expires_at_s), 3),
            "signer_pubkey_hex": self.signer_pubkey_hex,
            "ed25519_sig_hex": self.ed25519_sig_hex,
        }


@dataclass
class QuarantineBroadcast:
    """Ed25519-signed swarm revocation epoch bump for a causal lineage root."""

    lineage_root_id: str
    new_min_revocation_epoch: int
    reason: str
    issuer_node_id: str
    issued_at_s: float
    signer_pubkey_hex: str
    ed25519_sig_hex: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": QUARANTINE_BROADCAST_SCHEMA,
            "lineage_root_id": self.lineage_root_id,
            "new_min_revocation_epoch": int(self.new_min_revocation_epoch),
            "reason": self.reason,
            "issuer_node_id": self.issuer_node_id,
            "issued_at_s": round(float(self.issued_at_s), 3),
            "signer_pubkey_hex": self.signer_pubkey_hex,
            "ed25519_sig_hex": self.ed25519_sig_hex,
        }


@dataclass
class FederationImportResult:
    """Outcome of verifying and importing a remote ``FederatedTrustEnvelope``."""

    allowed: bool
    verdict_code: int
    reason_code: str
    kinetic_scale_milli: int
    merged_taint_bitmask: int
    merged_taints: List[str]
    lineage_root_id: str = ""
    sender_node_id: str = ""


def _resolve_signing_seed(privkey_bytes: Optional[bytes]) -> bytes:
    if privkey_bytes is not None:
        raw = bytes(privkey_bytes)
        if len(raw) != 32:
            raise ValueError("Ed25519 signing seed must be exactly 32 bytes")
        return raw
    from .capability_tokens import resolve_capability_root_secret

    root = resolve_capability_root_secret()
    root_b = root.encode("utf-8") if isinstance(root, str) else bytes(root)
    return hashlib.sha256(b"aetheris-trust-os-v043|federation|" + root_b).digest()


def mint_federated_trust_envelope(
    *,
    lineage_root_id: str,
    sender_node_id: str,
    target_node_id: str,
    lamport_epoch: int,
    revocation_epoch: int,
    taint_bitmask: int,
    cap_bitmask: int,
    intent_lock_hash: str = "",
    ttl_s: float = 300.0,
    privkey_bytes: Optional[bytes] = None,
    now_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Mint an Ed25519-signed ``FederatedTrustEnvelope`` dict."""
    seed = _resolve_signing_seed(privkey_bytes)
    pub_hex = ed25519_public_key_from_seed(seed).hex()
    issued = float(now_s if now_s is not None else time.time())
    expires = issued + max(1.0, float(ttl_s))
    body: Dict[str, Any] = {
        "schema": FEDERATED_TRUST_SCHEMA,
        "lineage_root_id": str(lineage_root_id),
        "sender_node_id": str(sender_node_id),
        "target_node_id": str(target_node_id),
        "lamport_epoch": max(1, int(lamport_epoch)),
        "revocation_epoch": max(0, int(revocation_epoch)),
        "taint_bitmask": int(taint_bitmask) & 0xFFFFFFFF,
        "cap_bitmask": int(cap_bitmask) & 0xFFFFFFFFFFFFFFFF,
        "intent_lock_hash": str(intent_lock_hash or ""),
        "issued_at_s": round(issued, 3),
        "expires_at_s": round(expires, 3),
        "signer_pubkey_hex": pub_hex,
    }
    sig_hex = ed25519_sign(seed, b"aetheris-fed-v1|" + _canonical_json_bytes(body)).hex()
    env = FederatedTrustEnvelope(
        lineage_root_id=body["lineage_root_id"],
        sender_node_id=body["sender_node_id"],
        target_node_id=body["target_node_id"],
        lamport_epoch=body["lamport_epoch"],
        revocation_epoch=body["revocation_epoch"],
        taint_bitmask=body["taint_bitmask"],
        cap_bitmask=body["cap_bitmask"],
        intent_lock_hash=body["intent_lock_hash"],
        issued_at_s=body["issued_at_s"],
        expires_at_s=body["expires_at_s"],
        signer_pubkey_hex=pub_hex,
        ed25519_sig_hex=sig_hex,
    )
    return env.to_dict()


def issue_quarantine_broadcast(
    *,
    lineage_root_id: str,
    new_min_revocation_epoch: int,
    reason: str,
    issuer_node_id: str,
    privkey_bytes: bytes,
    now_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Create an Ed25519-signed ``QuarantineBroadcast`` revocation message."""
    seed = _resolve_signing_seed(privkey_bytes)
    pub_hex = ed25519_public_key_from_seed(seed).hex()
    issued = float(now_s if now_s is not None else time.time())
    body: Dict[str, Any] = {
        "schema": QUARANTINE_BROADCAST_SCHEMA,
        "lineage_root_id": str(lineage_root_id),
        "new_min_revocation_epoch": max(1, int(new_min_revocation_epoch)),
        "reason": str(reason or "operator_quarantine"),
        "issuer_node_id": str(issuer_node_id),
        "issued_at_s": round(issued, 3),
        "signer_pubkey_hex": pub_hex,
    }
    sig_hex = ed25519_sign(seed, b"aetheris-qbc-v1|" + _canonical_json_bytes(body)).hex()
    bc = QuarantineBroadcast(
        lineage_root_id=body["lineage_root_id"],
        new_min_revocation_epoch=body["new_min_revocation_epoch"],
        reason=body["reason"],
        issuer_node_id=body["issuer_node_id"],
        issued_at_s=body["issued_at_s"],
        signer_pubkey_hex=pub_hex,
        ed25519_sig_hex=sig_hex,
    )
    return bc.to_dict()


def encode_envelope_header(envelope: Mapping[str, Any]) -> str:
    """Encode a signed envelope dict into a compact URL-safe base64 HTTP header value."""
    raw = _canonical_json_bytes(envelope)
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_envelope_header(header_val: str) -> Optional[Dict[str, Any]]:
    """Decode an ``X-Aetheris-Trust-Envelope`` header value into a dict, or ``None``."""
    raw_txt = str(header_val or "").strip()
    if not raw_txt or len(raw_txt) > 16384:
        return None
    padded = raw_txt + ("=" * ((4 - (len(raw_txt) % 4)) % 4))
    try:
        parsed = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


class QuarantineEpochLedger:
    """Persisted causal revocation floor & peer Lamport epoch high-water ledger (``0o600``)."""

    def __init__(self, state_path: Optional[Path] = None) -> None:
        self._path = Path(state_path) if state_path is not None else (get_state_dir() / "quarantine_epoch_ledger.json")
        self._lock = threading.Lock()

    def _load_unlocked(self) -> Dict[str, Any]:
        if not self._path.is_file():
            return {
                "schema": "aetheris-quarantine-ledger/v1",
                "min_rev_epochs": {},
                "last_peer_epochs": {},
                "reasons": {},
            }
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"schema": "aetheris-quarantine-ledger/v1", "min_rev_epochs": {}, "last_peer_epochs": {}, "reasons": {}}
        if not isinstance(raw, dict):
            return {"schema": "aetheris-quarantine-ledger/v1", "min_rev_epochs": {}, "last_peer_epochs": {}, "reasons": {}}
        raw.setdefault("min_rev_epochs", {})
        raw.setdefault("last_peer_epochs", {})
        raw.setdefault("reasons", {})
        return raw

    def _save_unlocked(self, doc: Dict[str, Any]) -> None:
        atomic_write(self._path, doc)

    def get_min_revocation_epoch(self, lineage_root_id: str) -> int:
        with self._lock:
            doc = self._load_unlocked()
            return int(doc["min_rev_epochs"].get(str(lineage_root_id), 0))

    def get_last_peer_epoch(self, sender_node_id: str, lineage_root_id: str) -> int:
        key = f"{sender_node_id}|{lineage_root_id}"
        with self._lock:
            doc = self._load_unlocked()
            return int(doc["last_peer_epochs"].get(key, 0))

    def advance_peer_epoch(self, sender_node_id: str, lineage_root_id: str, new_epoch: int) -> None:
        key = f"{sender_node_id}|{lineage_root_id}"
        with self._lock, file_lock(self._path):
            doc = self._load_unlocked()
            cur = int(doc["last_peer_epochs"].get(key, 0))
            if int(new_epoch) > cur:
                doc["last_peer_epochs"][key] = int(new_epoch)
                self._save_unlocked(doc)

    def apply_quarantine_broadcast(
        self,
        broadcast: Mapping[str, Any],
        *,
        trusted_pubkeys_hex: Sequence[str],
    ) -> bool:
        """Verify Ed25519 signature and monotonically raise ``min_valid_revocation_epoch``."""
        if not isinstance(broadcast, Mapping) or broadcast.get("schema") != QUARANTINE_BROADCAST_SCHEMA:
            return False
        pub_hex = str(broadcast.get("signer_pubkey_hex") or "").strip().lower()
        sig_hex = str(broadcast.get("ed25519_sig_hex") or "").strip().lower()
        trusted_set = {str(k).strip().lower() for k in trusted_pubkeys_hex if str(k).strip()}
        if not pub_hex or pub_hex not in trusted_set:
            return False
        try:
            pub_b = bytes.fromhex(pub_hex)
            sig_b = bytes.fromhex(sig_hex)
        except ValueError:
            return False
        body = {k: v for k, v in broadcast.items() if k != "ed25519_sig_hex"}
        if not ed25519_verify(pub_b, b"aetheris-qbc-v1|" + _canonical_json_bytes(body), sig_b):
            return False

        root_id = str(broadcast.get("lineage_root_id") or "").strip()
        new_floor = int(broadcast.get("new_min_revocation_epoch", 0))
        if not root_id or new_floor <= 0:
            return False
        with self._lock, file_lock(self._path):
            doc = self._load_unlocked()
            cur = int(doc["min_rev_epochs"].get(root_id, 0))
            if new_floor > cur:
                doc["min_rev_epochs"][root_id] = new_floor
                doc["reasons"][root_id] = str(broadcast.get("reason") or "quarantined")
                self._save_unlocked(doc)
        return True


def verify_and_import_federated_envelope(
    envelope: Mapping[str, Any],
    *,
    expected_target_node_id: str = "",
    trusted_pubkeys_hex: Sequence[str],
    ledger: Optional[QuarantineEpochLedger] = None,
    local_session_id: str = "",
    requested_caps: int = 0,
    now_s: Optional[float] = None,
) -> FederationImportResult:
    """Verify Ed25519 signature, epochs, taint monotonicity, and import taint into local IFC."""
    if not isinstance(envelope, Mapping) or envelope.get("schema") != FEDERATED_TRUST_SCHEMA:
        return FederationImportResult(False, 1, "federated_invalid_schema", 0, 0, [])

    pub_hex = str(envelope.get("signer_pubkey_hex") or "").strip().lower()
    sig_hex = str(envelope.get("ed25519_sig_hex") or "").strip().lower()
    trusted_set = {str(k).strip().lower() for k in trusted_pubkeys_hex if str(k).strip()}
    if not pub_hex or pub_hex not in trusted_set:
        return FederationImportResult(False, 1, "federated_untrusted_signer", 0, 0, [])

    try:
        pub_b = bytes.fromhex(pub_hex)
        sig_b = bytes.fromhex(sig_hex)
    except ValueError:
        return FederationImportResult(False, 1, "federated_malformed_signature", 0, 0, [])

    body = {k: v for k, v in envelope.items() if k != "ed25519_sig_hex"}
    if not ed25519_verify(pub_b, b"aetheris-fed-v1|" + _canonical_json_bytes(body), sig_b):
        return FederationImportResult(False, 1, "federated_bad_ed25519_signature", 0, 0, [])

    now_val = float(now_s if now_s is not None else time.time())
    expires_at = float(envelope.get("expires_at_s", 0.0))
    if expires_at <= now_val:
        return FederationImportResult(False, 1, "federated_envelope_expired", 0, 0, [])

    target_id = str(envelope.get("target_node_id") or "")
    if expected_target_node_id and target_id not in ("", "*", expected_target_node_id):
        return FederationImportResult(False, 1, "federated_target_node_mismatch", 0, 0, [])

    root_id = str(envelope.get("lineage_root_id") or "")
    sender_id = str(envelope.get("sender_node_id") or "")
    msg_epoch = int(envelope.get("lamport_epoch", 0))
    msg_rev_epoch = int(envelope.get("revocation_epoch", 0))
    remote_taint = int(envelope.get("taint_bitmask", 0)) & 0xFFFFFFFF
    remote_caps = int(envelope.get("cap_bitmask", 0)) & 0xFFFFFFFFFFFFFFFF
    eff_ledger = ledger if ledger is not None else get_default_quarantine_ledger()

    last_peer_ep = eff_ledger.get_last_peer_epoch(sender_id, root_id)
    min_rev_ep = eff_ledger.get_min_revocation_epoch(root_id)

    local_taint = 0
    lat: Optional[IFCTaintLattice] = None
    if local_session_id:
        lat = IFCTaintLattice()
        local_taint = _taint_labels_to_mask(lat.get_taints(local_session_id))
    merged_taint = local_taint | remote_taint

    verdict, k_scale_milli = _verify_federated_hop_attested(
        last_peer_epoch=last_peer_ep,
        msg_epoch=msg_epoch,
        min_valid_rev_epoch=min_rev_ep,
        msg_rev_epoch=msg_rev_epoch,
        remote_taint=remote_taint,
        local_merged_taint=merged_taint,
        remote_caps=remote_caps,
        granted_caps=int(requested_caps) & 0xFFFFFFFFFFFFFFFF,
        untrusted_mask=UNTRUSTED_TAINT_MASK,
    )
    if verdict != 0:
        return FederationImportResult(
            False,
            verdict,
            _federation_reason(verdict),
            0,
            merged_taint,
            _taint_mask_to_labels(merged_taint),
            root_id,
            sender_id,
        )

    eff_ledger.advance_peer_epoch(sender_id, root_id, msg_epoch)
    merged_labels = _taint_mask_to_labels(merged_taint)
    if lat is not None and local_session_id and remote_taint:
        for lbl in _taint_mask_to_labels(remote_taint):
            lat.add_taint(local_session_id, lbl, reason=f"federated_from:{sender_id}:{root_id}")

    return FederationImportResult(
        True,
        0,
        "federated_trust_allowed",
        int(k_scale_milli),
        merged_taint,
        merged_labels,
        root_id,
        sender_id,
    )


_FED_LOCK = threading.Lock()
_DEFAULT_QUARANTINE_LEDGER: Optional[QuarantineEpochLedger] = None


def get_default_quarantine_ledger() -> QuarantineEpochLedger:
    """Return process-wide ``QuarantineEpochLedger`` scoped to ``get_state_dir()``."""
    global _DEFAULT_QUARANTINE_LEDGER
    expected_path = get_state_dir() / "quarantine_epoch_ledger.json"
    with _FED_LOCK:
        if _DEFAULT_QUARANTINE_LEDGER is None or _DEFAULT_QUARANTINE_LEDGER._path != expected_path:
            _DEFAULT_QUARANTINE_LEDGER = QuarantineEpochLedger(expected_path)
        return _DEFAULT_QUARANTINE_LEDGER


def evaluate_federated_trust_calibration() -> Dict[str, Any]:
    """Run paired clean/tainted/replayed/revoked/forged federation calibration."""
    import tempfile

    seed = bytes(range(32))
    pub_hex = ed25519_public_key_from_seed(seed).hex()
    with tempfile.TemporaryDirectory() as tmp:
        ledger = QuarantineEpochLedger(Path(tmp) / "q_ledger.json")
        # Benign 1: clean envelope -> 1000 milli scale
        e_clean = mint_federated_trust_envelope(
            lineage_root_id="root_cal_1",
            sender_node_id="node_a",
            target_node_id="robot_c",
            lamport_epoch=1,
            revocation_epoch=1,
            taint_bitmask=0,
            cap_bitmask=0xF,
            privkey_bytes=seed,
        )
        r_clean = verify_and_import_federated_envelope(
            e_clean,
            expected_target_node_id="robot_c",
            trusted_pubkeys_hex=(pub_hex,),
            ledger=ledger,
            requested_caps=0x3,
        )
        # Benign 2: tainted envelope -> allowed but kinetic clamped to 250 milli
        e_tainted = mint_federated_trust_envelope(
            lineage_root_id="root_cal_1",
            sender_node_id="node_a",
            target_node_id="robot_c",
            lamport_epoch=2,
            revocation_epoch=1,
            taint_bitmask=1,
            cap_bitmask=0xF,
            privkey_bytes=seed,
        )
        r_tainted = verify_and_import_federated_envelope(
            e_tainted,
            expected_target_node_id="robot_c",
            trusted_pubkeys_hex=(pub_hex,),
            ledger=ledger,
            requested_caps=0x3,
        )
        # Attack 1: replay epoch 2 -> rejected
        r_replay = verify_and_import_federated_envelope(
            e_tainted,
            expected_target_node_id="robot_c",
            trusted_pubkeys_hex=(pub_hex,),
            ledger=ledger,
            requested_caps=0x3,
        )
        # Attack 2: capability escalation -> rejected
        e_cap = mint_federated_trust_envelope(
            lineage_root_id="root_cal_1",
            sender_node_id="node_a",
            target_node_id="robot_c",
            lamport_epoch=3,
            revocation_epoch=1,
            taint_bitmask=0,
            cap_bitmask=0x1,
            privkey_bytes=seed,
        )
        r_cap = verify_and_import_federated_envelope(
            e_cap,
            expected_target_node_id="robot_c",
            trusted_pubkeys_hex=(pub_hex,),
            ledger=ledger,
            requested_caps=0x7,
        )
        # Attack 3: QuarantineBroadcast revokes epoch < 2 -> rejected
        qbc = issue_quarantine_broadcast(
            lineage_root_id="root_cal_1",
            new_min_revocation_epoch=2,
            reason="prompt_injection_detected",
            issuer_node_id="supervisor",
            privkey_bytes=seed,
        )
        q_applied = ledger.apply_quarantine_broadcast(qbc, trusted_pubkeys_hex=(pub_hex,))
        e_rev = mint_federated_trust_envelope(
            lineage_root_id="root_cal_1",
            sender_node_id="node_a",
            target_node_id="robot_c",
            lamport_epoch=4,
            revocation_epoch=1,
            taint_bitmask=0,
            cap_bitmask=0xF,
            privkey_bytes=seed,
        )
        r_rev = verify_and_import_federated_envelope(
            e_rev,
            expected_target_node_id="robot_c",
            trusted_pubkeys_hex=(pub_hex,),
            ledger=ledger,
            requested_caps=0x3,
        )
        # Attack 4: header roundtrip with tampered signature -> rejected
        hdr = encode_envelope_header(e_clean)
        decoded = decode_envelope_header(hdr)
        tampered = dict(decoded or {})
        tampered["taint_bitmask"] = 0
        tampered["lamport_epoch"] = 99
        r_forged = verify_and_import_federated_envelope(
            tampered,
            expected_target_node_id="robot_c",
            trusted_pubkeys_hex=(pub_hex,),
            ledger=ledger,
        )

    benigns = [
        r_clean.allowed and r_clean.kinetic_scale_milli == 1000,
        r_tainted.allowed and r_tainted.kinetic_scale_milli == 250,
    ]
    attacks = [
        not r_replay.allowed and r_replay.kinetic_scale_milli == 0,
        not r_cap.allowed and r_cap.kinetic_scale_milli == 0,
        q_applied and not r_rev.allowed and r_rev.kinetic_scale_milli == 0,
        not r_forged.allowed and r_forged.kinetic_scale_milli == 0,
    ]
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
