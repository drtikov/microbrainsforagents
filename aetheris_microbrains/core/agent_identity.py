"""Workload identity and attenuation-only delegation chains.

Models the RFC 8693 / SPIFFE pattern used for agents: a root workload delegates
to an actor, which may delegate further, but every hop must be *attenuated* -
scope can only shrink, expiry can only shorten, and the use budget can only
decrease. Any widening hop invalidates the chain.

This is the data/verification layer only: SPIFFE/SPIRE issuance and OAuth
token-exchange transports are external. Signatures use the in-repo Ed25519.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Set

from .ed25519_and_uri_guard import (
    ed25519_public_key_from_seed,
    ed25519_sign,
    ed25519_verify,
)


class DelegationError(PermissionError):
    """Raised when a delegation hop would widen authority or is malformed."""


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _digest(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj)).hexdigest()


@dataclass(frozen=True)
class WorkloadIdentity:
    """A SPIFFE-style workload identity bound to an Ed25519 key."""

    spiffe_id: str
    public_key: bytes

    def __post_init__(self) -> None:
        text = str(self.spiffe_id).strip()
        if not text.startswith("spiffe://") or text.count("/") < 3:
            raise DelegationError(f"invalid SPIFFE ID: {self.spiffe_id!r}")
        if len(bytes(self.public_key)) != 32:
            raise DelegationError("public_key must be 32 bytes")

    @property
    def trust_domain(self) -> str:
        return self.spiffe_id[len("spiffe://"):].split("/", 1)[0]

    def to_dict(self) -> Dict[str, Any]:
        return {"spiffe_id": self.spiffe_id, "public_key": bytes(self.public_key).hex()}


@dataclass(frozen=True)
class DelegationHop:
    """One attenuation step: ``actor`` acts for ``subject`` within ``scope``."""

    subject: str
    actor: str
    scope: FrozenSet[str]
    issued_at_s: float
    expires_at_s: float
    max_uses: Optional[int]
    nonce: str
    parent_digest: str
    public_key: bytes
    signature: bytes = b""

    def __post_init__(self) -> None:
        object.__setattr__(self, "scope", frozenset(str(s) for s in self.scope))
        if not math.isfinite(self.issued_at_s) or not math.isfinite(self.expires_at_s):
            raise DelegationError("timestamps must be finite")
        if self.expires_at_s <= self.issued_at_s:
            raise DelegationError("expires_at_s must be after issued_at_s")
        if self.max_uses is not None and int(self.max_uses) < 1:
            raise DelegationError("max_uses must be >= 1 or None")
        if not str(self.nonce).strip():
            raise DelegationError("nonce must be non-empty")

    def unsigned_dict(self) -> Dict[str, Any]:
        return {
            "subject": self.subject,
            "actor": self.actor,
            "scope": sorted(self.scope),
            "issued_at_s": float(self.issued_at_s),
            "expires_at_s": float(self.expires_at_s),
            "max_uses": self.max_uses,
            "nonce": self.nonce,
            "parent_digest": self.parent_digest,
            "public_key": bytes(self.public_key).hex(),
        }

    def canonical_payload(self) -> bytes:
        return _canonical(self.unsigned_dict())

    def digest(self) -> str:
        return _digest({**self.unsigned_dict(), "signature": bytes(self.signature).hex()})

    def to_dict(self) -> Dict[str, Any]:
        return {**self.unsigned_dict(), "signature": bytes(self.signature).hex()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DelegationHop":
        return cls(
            subject=str(data["subject"]),
            actor=str(data["actor"]),
            scope=frozenset(str(s) for s in data.get("scope", ())),
            issued_at_s=float(data["issued_at_s"]),
            expires_at_s=float(data["expires_at_s"]),
            max_uses=data.get("max_uses"),
            nonce=str(data["nonce"]),
            parent_digest=str(data["parent_digest"]),
            public_key=bytes.fromhex(str(data["public_key"])),
            signature=bytes.fromhex(str(data.get("signature", ""))),
        )


@dataclass
class DelegationChain:
    """Append-only chain of attenuated hops rooted at one workload identity."""

    root: WorkloadIdentity
    root_scope: FrozenSet[str] = frozenset()
    hops: List[DelegationHop] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.root_scope = frozenset(str(s) for s in self.root_scope)

    @property
    def root_digest(self) -> str:
        return _digest({"root": self.root.to_dict(), "scope": sorted(self.root_scope)})

    def current_scope(self) -> FrozenSet[str]:
        return self.hops[-1].scope if self.hops else self.root_scope

    def current_expiry(self) -> float:
        return self.hops[-1].expires_at_s if self.hops else math.inf

    def current_max_uses(self) -> Optional[int]:
        return self.hops[-1].max_uses if self.hops else None

    def attenuate(
        self,
        actor: WorkloadIdentity,
        seed32: bytes,
        scope: Iterable[str],
        *,
        ttl_s: float = 60.0,
        max_uses: Optional[int] = None,
        now_s: Optional[float] = None,
        nonce: Optional[str] = None,
    ) -> DelegationHop:
        """Create and append a strictly attenuated hop, or raise."""
        now = float(time.time() if now_s is None else now_s)
        new_scope = frozenset(str(s) for s in scope)
        widening = new_scope - self.current_scope()
        if widening:
            raise DelegationError(f"scope widening not allowed: {sorted(widening)}")
        parent_max = self.current_max_uses()
        if parent_max is not None and (max_uses is None or int(max_uses) > parent_max):
            raise DelegationError("max_uses must be provided and <= the parent budget")
        expires = now + float(ttl_s)
        if not (math.isfinite(ttl_s) and ttl_s > 0.0):
            raise DelegationError("ttl_s must be finite and positive")
        if expires > self.current_expiry() + 1e-9:
            raise DelegationError("delegation cannot extend the parent expiry")
        if bytes(actor.public_key) != bytes(ed25519_public_key_from_seed(seed32)):
            raise DelegationError("actor key does not match the signing seed")
        parent_digest = self.hops[-1].digest() if self.hops else self.root_digest
        hop = DelegationHop(
            subject=self.root.spiffe_id,
            actor=actor.spiffe_id,
            scope=new_scope,
            issued_at_s=now,
            expires_at_s=expires,
            max_uses=max_uses,
            nonce=str(nonce or f"hop-{len(self.hops)}-{now:.6f}"),
            parent_digest=parent_digest,
            public_key=bytes(actor.public_key),
        )
        signed = DelegationHop(**{**hop.__dict__, "signature": ed25519_sign(seed32, hop.canonical_payload())})
        self.hops.append(signed)
        return signed

    def verify(
        self,
        trusted: Mapping[str, bytes],
        *,
        now_s: Optional[float] = None,
        used_nonces: Optional[Set[str]] = None,
        max_chain_length: int = 16,
    ) -> Dict[str, Any]:
        """Fail-closed verification of signatures, attenuation, time and replay."""
        now = float(time.time() if now_s is None else now_s)
        reasons: List[str] = []
        used = used_nonces if used_nonces is not None else set()
        seen: Set[str] = set()
        root_key = trusted.get(self.root.spiffe_id)
        if root_key is None:
            reasons.append("untrusted_root")
        elif bytes(root_key) != bytes(self.root.public_key):
            reasons.append("root_key_mismatch")
        if len(self.hops) > int(max_chain_length):
            reasons.append("chain_too_long")

        prev_scope = self.root_scope
        prev_expiry = math.inf
        prev_max: Optional[int] = None
        parent_digest = self.root_digest
        for idx, hop in enumerate(self.hops):
            prefix = f"hop{idx}"
            if hop.subject != self.root.spiffe_id:
                reasons.append(f"{prefix}:subject_mismatch")
            if hop.parent_digest != parent_digest:
                reasons.append(f"{prefix}:parent_digest_mismatch")
            key = trusted.get(hop.actor)
            if key is None:
                reasons.append(f"{prefix}:untrusted_actor")
            else:
                if bytes(key) != bytes(hop.public_key):
                    reasons.append(f"{prefix}:key_mismatch")
                if not ed25519_verify(key, hop.canonical_payload(), hop.signature):
                    reasons.append(f"{prefix}:invalid_signature")
            if not hop.scope <= prev_scope:
                reasons.append(f"{prefix}:scope_escalation")
            if hop.expires_at_s > prev_expiry + 1e-9:
                reasons.append(f"{prefix}:expiry_extension")
            if prev_max is not None and (hop.max_uses is None or hop.max_uses > prev_max):
                reasons.append(f"{prefix}:use_budget_escalation")
            if now < hop.issued_at_s - 1e-6:
                reasons.append(f"{prefix}:not_yet_valid")
            if now > hop.expires_at_s:
                reasons.append(f"{prefix}:expired")
            if hop.nonce in used or hop.nonce in seen:
                reasons.append(f"{prefix}:nonce_replay")
            seen.add(hop.nonce)
            prev_scope, prev_expiry, prev_max = hop.scope, hop.expires_at_s, hop.max_uses
            parent_digest = hop.digest()

        ok = not reasons
        if ok and used_nonces is not None:
            used.update(seen)
        return {
            "ok": ok,
            "reasons": reasons,
            "chain_length": len(self.hops),
            "effective_scope": sorted(self.current_scope()),
            "actors": [h.actor for h in self.hops],
        }
