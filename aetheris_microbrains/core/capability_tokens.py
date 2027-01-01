"""Macaroon-style HMAC-SHA256 capability tokens and subagent taint propagation.

Pure Python standard-library implementation providing:
- Cryptographically chained capability caveats (`CapabilityCaveat`, `CapabilityToken`)
- Root minting with HMAC-SHA256 (`mint_root_capability`)
- Non-interactive monotonic attenuation without the root secret (`attenuate_capability`)
- Constant-time chain verification & monotonic intersection authorization
  (`verify_capability_and_authorize`)
- Cross-agent session taint propagation (`propagate_subagent_taint`) for
  `SessionSecurityState`
"""

from __future__ import annotations

import fnmatch
import hashlib
import hmac
import json
import math
import posixpath
import secrets
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

ENROLLED_EFFECT_AUDIENCE = "aetheris:enrolled-effect/v1"


def _coerce_str_tuple(value: Optional[Iterable[str]], field_name: str) -> Optional[Tuple[str, ...]]:
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{field_name} must be an iterable of strings or None, not {type(value).__name__}")
    return tuple(str(item) for item in value)


def _coerce_geofence_polytope(
    value: Optional[Iterable[Any]],
) -> Optional[Tuple[Tuple[Tuple[float, ...], float], ...]]:
    if value is None:
        return None
    halfspaces: List[Tuple[Tuple[float, ...], float]] = []
    for item in value:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("each geofence_polytope halfspace must be a (normal, offset) pair")
        normal_raw, offset_raw = item
        if isinstance(normal_raw, (str, bytes)) or not isinstance(normal_raw, Iterable):
            raise TypeError("geofence_polytope halfspace normal must be an iterable of numbers")
        normal = tuple(float(coord) for coord in normal_raw)
        if not normal:
            raise ValueError("geofence_polytope halfspace normal must not be empty")
        halfspaces.append((normal, float(offset_raw)))
    return tuple(halfspaces)


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


_EPHEMERAL_FALLBACK_ROOT_SECRET = secrets.token_hex(32)


def resolve_capability_root_secret(
    env_var: str = "AETHERIS_CAPABILITY_SECRET",
    *,
    auto_provision: bool = True,
) -> str:
    """Resolve the capability-token HMAC root secret without any predictable hardcoded fallback.

    Resolution order:
      1. Non-empty ``env_var`` (default ``AETHERIS_CAPABILITY_SECRET``).
      2. Official alias ``AETHERIS_CAPABILITY_ROOT_SECRET`` (when using default ``env_var``).
      3. Per-installation 32-byte random hex secret persisted ``0o600`` in ``get_state_dir()``.
      4. Per-process CSPRNG ephemeral secret if state dir cannot be created/written.
    """
    import os
    import tempfile

    env_val = str(os.environ.get(env_var) or "").strip()
    if env_val:
        return env_val
    if env_var == "AETHERIS_CAPABILITY_SECRET":
        alias_val = str(os.environ.get("AETHERIS_CAPABILITY_ROOT_SECRET") or "").strip()
        if alias_val:
            return alias_val
    if not auto_provision:
        raise RuntimeError(f"{env_var} is required when auto_provision=False")

    try:
        from .atomic import atomic_replace
        from .runtime_paths import file_lock, get_state_dir

        secret_path = get_state_dir() / "capability_root_secret"
        with file_lock(secret_path):
            if secret_path.is_file():
                existing = secret_path.read_text(encoding="utf-8").strip()
                if len(existing) >= 32:
                    return existing
            generated = secrets.token_hex(32)
            secret_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".cap_secret.", dir=str(secret_path.parent))
            try:
                try:
                    os.chmod(tmp_name, 0o600)
                except OSError:
                    pass
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(generated + "\n")
                    fh.flush()
                    try:
                        os.fsync(fh.fileno())
                    except OSError:
                        pass
                atomic_replace(tmp_name, secret_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
            try:
                os.chmod(secret_path, 0o600)
            except OSError:
                pass
            return generated
    except Exception:
        return _EPHEMERAL_FALLBACK_ROOT_SECRET


def _secret_to_bytes(root_secret: Union[bytes, str]) -> bytes:
    if isinstance(root_secret, (bytes, bytearray)):
        raw = bytes(root_secret)
    elif isinstance(root_secret, str):
        raw = root_secret.encode("utf-8")
    else:
        raise TypeError(f"root_secret must be bytes or str, got {type(root_secret).__name__}")
    if not raw:
        raise ValueError("root_secret must not be empty")
    return raw


def _header_bytes(token_id: str, subject: str, issued_at: float) -> bytes:
    return _canonical_json_bytes(
        {
            "token_id": str(token_id),
            "subject": str(subject),
            "issued_at": float(issued_at),
        }
    )


def _chain_hmac(key: bytes, data: bytes) -> bytes:
    return hmac.new(key, data, hashlib.sha256).digest()


def _normalize_path(path: str) -> str:
    raw = str(path).strip().replace("\\", "/")
    if not raw:
        return ""
    norm = posixpath.normpath(raw)
    if norm.startswith("./"):
        norm = norm[2:]
    return norm


def _match_glob(norm_path: str, pattern: str) -> bool:
    norm_pat = _normalize_path(pattern)
    if not norm_pat:
        return False
    if fnmatch.fnmatchcase(norm_path, norm_pat):
        return True
    if "/**/" in norm_pat:
        collapsed = norm_pat.replace("/**/", "/")
        if fnmatch.fnmatchcase(norm_path, collapsed):
            return True
    if norm_pat.endswith("/**"):
        prefix = norm_pat[:-3]
        if norm_path == prefix or norm_path.startswith(prefix + "/"):
            return True
    return False


def _match_pattern(value: str, pattern: str) -> bool:
    pat = str(pattern).strip()
    if not pat:
        return False
    return fnmatch.fnmatchcase(value, pat)


def _match_tool(clean_tool: str, pattern: str) -> bool:
    pat = str(pattern).strip().lower()
    if not pat:
        return False
    return fnmatch.fnmatchcase(clean_tool, pat)


def _normalize_domain(domain: str) -> str:
    return str(domain).strip().lower().rstrip(".")


def _match_domain(clean_domain: str, pattern: str) -> bool:
    pat = _normalize_domain(pattern)
    if not pat or not clean_domain:
        return False
    if pat.startswith("*."):
        suffix = pat[1:]
        return clean_domain.endswith(suffix) and len(clean_domain) > len(suffix)
    return fnmatch.fnmatchcase(clean_domain, pat)


@dataclass(frozen=True)
class CapabilityCaveat:
    """Single immutable attenuation caveat in a capability token chain."""

    allowed_tools: Optional[Tuple[str, ...]] = None
    read_globs: Optional[Tuple[str, ...]] = None
    write_globs: Optional[Tuple[str, ...]] = None
    allow_shell: Optional[bool] = None
    allowed_secrets: Optional[Tuple[str, ...]] = None
    allowed_domains: Optional[Tuple[str, ...]] = None
    expires_at: Optional[float] = None
    subagent_id: Optional[str] = None
    depth_remaining: Optional[int] = None
    max_linear_vel_mps: Optional[float] = None
    max_kinetic_energy_j: Optional[float] = None
    max_contact_force_n: Optional[float] = None
    allowed_actuators: Optional[Tuple[str, ...]] = None
    geofence_polytope: Optional[Tuple[Tuple[Tuple[float, ...], float], ...]] = None
    sealed_taints: Optional[Tuple[str, ...]] = None
    allowed_labels: Optional[Tuple[str, ...]] = None
    single_use: Optional[bool] = None
    max_amount_usd: Optional[float] = None
    bound_payee: Optional[str] = None
    bound_idempotency_key: Optional[str] = None
    policy_version: Optional[str] = None
    audience: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed_tools", _coerce_str_tuple(self.allowed_tools, "allowed_tools"))
        object.__setattr__(self, "read_globs", _coerce_str_tuple(self.read_globs, "read_globs"))
        object.__setattr__(self, "write_globs", _coerce_str_tuple(self.write_globs, "write_globs"))
        object.__setattr__(self, "allowed_secrets", _coerce_str_tuple(self.allowed_secrets, "allowed_secrets"))
        object.__setattr__(self, "allowed_domains", _coerce_str_tuple(self.allowed_domains, "allowed_domains"))
        if self.allow_shell is not None:
            object.__setattr__(self, "allow_shell", bool(self.allow_shell))
        if self.expires_at is not None:
            object.__setattr__(self, "expires_at", float(self.expires_at))
        if self.subagent_id is not None:
            object.__setattr__(self, "subagent_id", str(self.subagent_id))
        if self.depth_remaining is not None:
            object.__setattr__(self, "depth_remaining", int(self.depth_remaining))
        if self.max_linear_vel_mps is not None:
            object.__setattr__(self, "max_linear_vel_mps", float(self.max_linear_vel_mps))
        if self.max_kinetic_energy_j is not None:
            object.__setattr__(self, "max_kinetic_energy_j", float(self.max_kinetic_energy_j))
        if self.max_contact_force_n is not None:
            object.__setattr__(self, "max_contact_force_n", float(self.max_contact_force_n))
        object.__setattr__(self, "allowed_actuators", _coerce_str_tuple(self.allowed_actuators, "allowed_actuators"))
        object.__setattr__(self, "geofence_polytope", _coerce_geofence_polytope(self.geofence_polytope))
        raw_taints = _coerce_str_tuple(self.sealed_taints, "sealed_taints")
        if raw_taints is not None:
            norm_taints = tuple(dict.fromkeys(str(t).strip().upper() for t in raw_taints if str(t).strip()))
            object.__setattr__(self, "sealed_taints", norm_taints)
        else:
            object.__setattr__(self, "sealed_taints", None)
        object.__setattr__(self, "allowed_labels", _coerce_str_tuple(self.allowed_labels, "allowed_labels"))
        if self.single_use is not None:
            object.__setattr__(self, "single_use", bool(self.single_use))
        if self.max_amount_usd is not None:
            if isinstance(self.max_amount_usd, bool) or not isinstance(self.max_amount_usd, (int, float)):
                raise ValueError("max_amount_usd must be a finite non-negative number")
            max_amt = float(self.max_amount_usd)
            if not math.isfinite(max_amt) or max_amt < 0.0:
                raise ValueError("max_amount_usd must be a finite non-negative number")
            object.__setattr__(self, "max_amount_usd", max_amt)
        if self.bound_payee is not None:
            norm_payee = str(self.bound_payee).strip().lower()
            if not norm_payee:
                raise ValueError("bound_payee must not be empty")
            object.__setattr__(self, "bound_payee", norm_payee)
        if self.bound_idempotency_key is not None:
            norm_idem = str(self.bound_idempotency_key).strip()
            if not norm_idem:
                raise ValueError("bound_idempotency_key must not be empty")
            object.__setattr__(self, "bound_idempotency_key", norm_idem)
        if self.policy_version is not None:
            norm_pv = str(self.policy_version).strip()
            if not norm_pv:
                raise ValueError("policy_version must not be empty")
            object.__setattr__(self, "policy_version", norm_pv)
        if self.audience is not None:
            norm_aud = str(self.audience).strip()
            if not norm_aud:
                raise ValueError("audience must not be empty")
            object.__setattr__(self, "audience", norm_aud)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize caveat into a deterministic JSON-compatible mapping."""
        data: Dict[str, Any] = {
            "allowed_tools": list(self.allowed_tools) if self.allowed_tools is not None else None,
            "read_globs": list(self.read_globs) if self.read_globs is not None else None,
            "write_globs": list(self.write_globs) if self.write_globs is not None else None,
            "allow_shell": self.allow_shell,
            "allowed_secrets": list(self.allowed_secrets) if self.allowed_secrets is not None else None,
            "allowed_domains": list(self.allowed_domains) if self.allowed_domains is not None else None,
            "expires_at": self.expires_at,
            "subagent_id": self.subagent_id,
            "depth_remaining": self.depth_remaining,
        }
        # Omit unset physical safety keys so non-physical caveats preserve byte-identical hashes.
        if self.max_linear_vel_mps is not None:
            data["max_linear_vel_mps"] = self.max_linear_vel_mps
        if self.max_kinetic_energy_j is not None:
            data["max_kinetic_energy_j"] = self.max_kinetic_energy_j
        if self.max_contact_force_n is not None:
            data["max_contact_force_n"] = self.max_contact_force_n
        if self.allowed_actuators is not None:
            data["allowed_actuators"] = list(self.allowed_actuators)
        if self.geofence_polytope is not None:
            data["geofence_polytope"] = [[list(normal), offset] for normal, offset in self.geofence_polytope]
        if self.sealed_taints is not None:
            data["sealed_taints"] = list(self.sealed_taints)
        if self.allowed_labels is not None:
            # Omitted when unset so existing caveat hashes stay byte-identical.
            data["allowed_labels"] = list(self.allowed_labels)
        if self.single_use is not None:
            data["single_use"] = self.single_use
        if self.max_amount_usd is not None:
            data["max_amount_usd"] = self.max_amount_usd
        if self.bound_payee is not None:
            data["bound_payee"] = self.bound_payee
        if self.bound_idempotency_key is not None:
            data["bound_idempotency_key"] = self.bound_idempotency_key
        if self.policy_version is not None:
            data["policy_version"] = self.policy_version
        if self.audience is not None:
            data["audience"] = self.audience
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CapabilityCaveat":
        """Deserialize a caveat from a mapping produced by ``to_dict``."""
        return cls(
            allowed_tools=tuple(data["allowed_tools"]) if data.get("allowed_tools") is not None else None,
            read_globs=tuple(data["read_globs"]) if data.get("read_globs") is not None else None,
            write_globs=tuple(data["write_globs"]) if data.get("write_globs") is not None else None,
            allow_shell=data.get("allow_shell"),
            allowed_secrets=tuple(data["allowed_secrets"]) if data.get("allowed_secrets") is not None else None,
            allowed_domains=tuple(data["allowed_domains"]) if data.get("allowed_domains") is not None else None,
            expires_at=data.get("expires_at"),
            subagent_id=data.get("subagent_id"),
            depth_remaining=data.get("depth_remaining"),
            max_linear_vel_mps=data.get("max_linear_vel_mps"),
            max_kinetic_energy_j=data.get("max_kinetic_energy_j"),
            max_contact_force_n=data.get("max_contact_force_n"),
            allowed_actuators=tuple(data["allowed_actuators"]) if data.get("allowed_actuators") is not None else None,
            geofence_polytope=data.get("geofence_polytope"),
            sealed_taints=tuple(data["sealed_taints"]) if data.get("sealed_taints") is not None else None,
            allowed_labels=tuple(data["allowed_labels"]) if data.get("allowed_labels") is not None else None,
            single_use=data.get("single_use"),
            max_amount_usd=data.get("max_amount_usd"),
            bound_payee=data.get("bound_payee"),
            bound_idempotency_key=data.get("bound_idempotency_key"),
            policy_version=data.get("policy_version"),
            audience=data.get("audience"),
        )


@dataclass
class CapabilityToken:
    """Macaroon-style HMAC-SHA256 chained capability token."""

    token_id: str
    subject: str
    issued_at: float
    caveats: Tuple[CapabilityCaveat, ...]
    signature: str

    def __post_init__(self) -> None:
        self.token_id = str(self.token_id)
        self.subject = str(self.subject)
        self.issued_at = float(self.issued_at)
        self.caveats = tuple(
            cav if isinstance(cav, CapabilityCaveat) else CapabilityCaveat.from_dict(cav)
            for cav in self.caveats
        )
        self.signature = str(self.signature).lower()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize token and its caveat chain to a JSON-compatible dictionary."""
        return {
            "token_id": self.token_id,
            "subject": self.subject,
            "issued_at": self.issued_at,
            "caveats": [cav.to_dict() for cav in self.caveats],
            "signature": self.signature,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CapabilityToken":
        """Deserialize a token from a mapping produced by ``to_dict``."""
        raw_caveats = data.get("caveats") or ()
        return cls(
            token_id=str(data["token_id"]),
            subject=str(data["subject"]),
            issued_at=float(data["issued_at"]),
            caveats=tuple(CapabilityCaveat.from_dict(c) for c in raw_caveats),
            signature=str(data["signature"]),
        )


def _revocation_store_path():
    from .runtime_paths import get_state_dir

    return get_state_dir() / "capability_revocations.json"


def revoke_capability_token(token_id: str, *, reason: str = "revoked") -> Dict[str, Any]:
    """Persistently revoke a capability token ID in the Pure-Python fallback store."""
    import os
    import tempfile
    from .atomic import atomic_read, atomic_replace
    from .runtime_paths import file_lock

    tid = str(token_id or "").strip()
    if not tid:
        raise ValueError("token_id must not be empty")
    path = _revocation_store_path()
    with file_lock(path):
        data = atomic_read(path, default={})
        if not isinstance(data, dict):
            data = {}
        revoked = dict(data.get("revoked_ids") if isinstance(data.get("revoked_ids"), dict) else {})
        revoked[tid] = {"reason": str(reason or "revoked"), "revoked_at": round(time.time(), 6)}
        min_issued_at = float(data.get("min_issued_at") or 0.0)
        if len(revoked) > 16384:
            # Keep most recent revocations and advance min_issued_at so evicted tokens never resurrect
            oldest = sorted(revoked.items(), key=lambda kv: float((kv[1] or {}).get("revoked_at", 0.0)))
            evicted = oldest[:-16384]
            if evicted:
                max_evicted_ts = max(float((v or {}).get("revoked_at", 0.0)) for _, v in evicted)
                min_issued_at = max(min_issued_at, max_evicted_ts)
            revoked = dict(oldest[-16384:])
        payload = {
            "version": 1,
            "min_issued_at": min_issued_at,
            "revoked_ids": revoked,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".cap_rev.", dir=str(path.parent))
        try:
            try:
                os.chmod(tmp_name, 0o600)
            except OSError:
                pass
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
                fh.flush()
            atomic_replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    _REVOCATION_READ_CACHE.clear()
    return {"ok": True, "token_id": tid, "revoked_count": len(revoked)}


def _consume_single_use_token(token_id: str, *, reason: str = "single_use_consumed") -> Optional[str]:
    """Atomically burn a single-use token ID on first authorization.

    Returns ``None`` when newly consumed, or a denial reason string if the token
    was already consumed/revoked or the store is corrupted.
    """
    import os
    import tempfile
    from .atomic import atomic_read, atomic_replace
    from .runtime_paths import file_lock

    tid = str(token_id or "").strip()
    if not tid:
        return "invalid_token_id"
    path = _revocation_store_path()
    with file_lock(path):
        data = atomic_read(path, default={})
        if not isinstance(data, dict):
            return "revocation_store_corrupted"
        raw_revoked = data.get("revoked_ids")
        revoked = dict(raw_revoked if isinstance(raw_revoked, dict) else {})
        if tid in revoked:
            return "token_already_consumed"
        revoked[tid] = {"reason": str(reason or "single_use_consumed"), "revoked_at": round(time.time(), 6)}
        min_issued_at = float(data.get("min_issued_at") or 0.0)
        if len(revoked) > 16384:
            oldest = sorted(revoked.items(), key=lambda kv: float((kv[1] or {}).get("revoked_at", 0.0)))
            evicted = oldest[:-16384]
            if evicted:
                max_evicted_ts = max(float((v or {}).get("revoked_at", 0.0)) for _, v in evicted)
                min_issued_at = max(min_issued_at, max_evicted_ts)
            revoked = dict(oldest[-16384:])
        payload = {
            "version": 1,
            "min_issued_at": min_issued_at,
            "revoked_ids": revoked,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".cap_rev.", dir=str(path.parent))
        try:
            try:
                os.chmod(tmp_name, 0o600)
            except OSError:
                pass
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
                fh.flush()
            atomic_replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    _REVOCATION_READ_CACHE.clear()
    return None


def bump_capability_revocation_epoch(min_issued_at: Optional[float] = None) -> Dict[str, Any]:
    """Invalidate all tokens issued strictly before ``min_issued_at`` (default: now)."""
    import os
    import tempfile
    from .atomic import atomic_read, atomic_replace
    from .runtime_paths import file_lock

    cutoff = float(time.time() if min_issued_at is None else min_issued_at)
    path = _revocation_store_path()
    with file_lock(path):
        data = atomic_read(path, default={})
        if not isinstance(data, dict):
            data = {}
        cur_min = float(data.get("min_issued_at") or 0.0)
        new_min = max(cur_min, cutoff)
        payload = {
            "version": 1,
            "min_issued_at": new_min,
            "revoked_ids": dict(data.get("revoked_ids") if isinstance(data.get("revoked_ids"), dict) else {}),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".cap_rev.", dir=str(path.parent))
        try:
            try:
                os.chmod(tmp_name, 0o600)
            except OSError:
                pass
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
                fh.flush()
            atomic_replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    _REVOCATION_READ_CACHE.clear()
    return {"ok": True, "min_issued_at": new_min}


class RevocationMode(str, Enum):
    """How quickly a revocation must be observed by an authorization check."""

    IMMEDIATE = "immediate"      # consult the store on every check
    BOUNDED_DELAY = "bounded_delay"  # cached for at most max_delay_s
    NEXT_CHECK = "next_check"    # adapter decides; the library treats it as immediate


@dataclass(frozen=True)
class RevocationPolicy:
    """Explicit revocation freshness contract (per deployment, not per adapter)."""

    mode: RevocationMode = RevocationMode.IMMEDIATE
    max_delay_s: float = 0.0

    def __post_init__(self) -> None:
        mode = RevocationMode(self.mode)
        object.__setattr__(self, "mode", mode)
        if not math.isfinite(float(self.max_delay_s)) or float(self.max_delay_s) < 0.0:
            raise ValueError("max_delay_s must be finite and non-negative")
        if mode is RevocationMode.BOUNDED_DELAY and float(self.max_delay_s) <= 0.0:
            raise ValueError("bounded_delay requires max_delay_s > 0")

    def cache_ttl_s(self) -> float:
        if self.mode is RevocationMode.BOUNDED_DELAY:
            return float(self.max_delay_s)
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {"mode": self.mode.value, "max_delay_s": self.max_delay_s}


_REVOCATION_READ_CACHE: Dict[str, Tuple[float, Optional[str]]] = {}


def _check_capability_revocation_for(
    token: "CapabilityToken",
    policy: Optional[RevocationPolicy],
    now: float,
    *,
    allow_2pcec_co_commit_burn: bool = False,
) -> Optional[str]:
    """Revocation check honoring the configured freshness policy."""
    ttl = 0.0 if policy is None else policy.cache_ttl_s()
    if ttl <= 0.0 or allow_2pcec_co_commit_burn:
        return _check_capability_revocation(
            token, allow_2pcec_co_commit_burn=allow_2pcec_co_commit_burn
        )
    cached = _REVOCATION_READ_CACHE.get(token.token_id)
    if cached is not None and 0.0 <= (now - cached[0]) < ttl:
        return cached[1]
    reason = _check_capability_revocation(
        token, allow_2pcec_co_commit_burn=allow_2pcec_co_commit_burn
    )
    _REVOCATION_READ_CACHE[token.token_id] = (float(now), reason)
    return reason


def _check_capability_revocation(
    token: "CapabilityToken",
    *,
    allow_2pcec_co_commit_burn: bool = False,
) -> Optional[str]:
    path = _revocation_store_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return "revocation_store_corrupted"
    if not isinstance(data, dict):
        return "revocation_store_corrupted"
    min_issued_at = float(data.get("min_issued_at") or 0.0)
    if min_issued_at > 0.0 and float(token.issued_at) < min_issued_at:
        return "token_epoch_revoked"
    revoked_ids = data.get("revoked_ids")
    if isinstance(revoked_ids, Mapping) and token.token_id in revoked_ids:
        entry = revoked_ids.get(token.token_id)
        if (
            allow_2pcec_co_commit_burn
            and isinstance(entry, Mapping)
            and entry.get("reason") == "2pcec_co_commit"
        ):
            return None
        return "token_revoked"
    return None


def mint_root_capability(
    root_secret: Union[bytes, str],
    *,
    subject: str,
    caveat: Optional[CapabilityCaveat] = None,
    now: Optional[float] = None,
    default_ttl_sec: Optional[float] = 86400.0,
    allow_non_expiring: bool = False,
) -> CapabilityToken:
    """Mint a root capability token signed with ``root_secret`` (attaching a default TTL in real-time mode)."""
    clean_subject = str(subject or "").strip()
    if not clean_subject:
        raise ValueError("subject must not be empty")
    secret_bytes = _secret_to_bytes(root_secret)
    issued_at = float(time.time() if now is None else now)
    token_id = secrets.token_hex(16)

    eff_caveat = caveat
    if (
        now is None
        and not allow_non_expiring
        and default_ttl_sec is not None
        and (eff_caveat is None or eff_caveat.expires_at is None)
    ):
        ttl = float(default_ttl_sec)
        if not math.isfinite(ttl) or ttl <= 0.0:
            raise ValueError("default_ttl_sec must be positive finite when set")
        if eff_caveat is None:
            eff_caveat = CapabilityCaveat(expires_at=issued_at + ttl)
        else:
            d = eff_caveat.to_dict()
            d["expires_at"] = issued_at + ttl
            eff_caveat = CapabilityCaveat.from_dict(d)

    sig = _chain_hmac(secret_bytes, _header_bytes(token_id, clean_subject, issued_at))
    caveats: Tuple[CapabilityCaveat, ...] = ()
    if eff_caveat is not None:
        if not isinstance(eff_caveat, CapabilityCaveat):
            raise TypeError("caveat must be a CapabilityCaveat or None")
        sig = _chain_hmac(sig, _canonical_json_bytes(eff_caveat.to_dict()))
        caveats = (eff_caveat,)

    return CapabilityToken(
        token_id=token_id,
        subject=clean_subject,
        issued_at=issued_at,
        caveats=caveats,
        signature=sig.hex(),
    )


def attenuate_capability(token: CapabilityToken, caveat: CapabilityCaveat) -> CapabilityToken:
    """Non-interactively attenuate ``token`` with an additional ``caveat``.

    Uses ``new_sig = HMAC-SHA256(bytes.fromhex(token.signature), canonical_caveat_json)``
    without needing ``root_secret``. Verification evaluates all caveats in sequence
    as a monotonic intersection, so appending caveats can only narrow authority
    and stripping/modifying any caveat invalidates the HMAC chain.
    """
    if not isinstance(token, CapabilityToken):
        raise TypeError("token must be a CapabilityToken")
    if not isinstance(caveat, CapabilityCaveat):
        raise TypeError("caveat must be a CapabilityCaveat")
    try:
        prev_sig = bytes.fromhex(token.signature)
    except ValueError as exc:
        raise ValueError("token.signature must be valid hex") from exc
    if len(prev_sig) != 32:
        raise ValueError("token.signature must decode to 32 bytes (SHA-256 HMAC)")

    next_sig = _chain_hmac(prev_sig, _canonical_json_bytes(caveat.to_dict())).hex()
    return CapabilityToken(
        token_id=token.token_id,
        subject=token.subject,
        issued_at=token.issued_at,
        caveats=token.caveats + (caveat,),
        signature=next_sig,
    )


def _auth_result(
    authorized: bool,
    reason: str,
    subject: str,
    chain_depth: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "authorized": authorized,
        "decision": "allow" if authorized else "deny",
        "reason": reason,
        "subject": subject,
        "chain_depth": chain_depth,
    }
    if extra is not None:
        result.update(extra)
    return result


def _verify_hmac_chain(
    token: CapabilityToken,
    root_secret: Union[bytes, str],
) -> Optional[Dict[str, Any]]:
    if not isinstance(token, CapabilityToken):
        return _auth_result(False, "invalid_token_type", "", 0)

    subject = token.subject
    chain_depth = len(token.caveats)

    try:
        secret_bytes = _secret_to_bytes(root_secret)
    except (TypeError, ValueError):
        return _auth_result(False, "invalid_root_secret", subject, chain_depth)

    try:
        provided_sig = bytes.fromhex(token.signature)
    except ValueError:
        return _auth_result(False, "invalid_signature_format", subject, chain_depth)

    if len(provided_sig) != 32:
        return _auth_result(False, "invalid_signature_length", subject, chain_depth)

    expected_sig = _chain_hmac(secret_bytes, _header_bytes(token.token_id, token.subject, token.issued_at))
    for cav in token.caveats:
        expected_sig = _chain_hmac(expected_sig, _canonical_json_bytes(cav.to_dict()))

    if not hmac.compare_digest(expected_sig, provided_sig):
        return _auth_result(False, "invalid_hmac_signature", subject, chain_depth)
    return None


def _advance_chain_metadata(
    cav: CapabilityCaveat,
    idx: int,
    current_time: float,
    effective_depth: Optional[int],
    pinned_subagent: Optional[str],
    effective_expires_at: Optional[float],
    subject: str,
    chain_depth: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[int], Optional[str], Optional[float]]:
    if idx > 0 and effective_depth is not None:
        effective_depth -= 1
        if effective_depth < 0:
            return _auth_result(False, "delegation_depth_exceeded", subject, chain_depth), effective_depth, pinned_subagent, effective_expires_at

    if cav.depth_remaining is not None:
        if cav.depth_remaining < 0:
            return _auth_result(False, "delegation_depth_exceeded", subject, chain_depth), effective_depth, pinned_subagent, effective_expires_at
        effective_depth = (
            cav.depth_remaining
            if effective_depth is None
            else min(effective_depth, cav.depth_remaining)
        )

    if cav.subagent_id is not None:
        if not cav.subagent_id.strip():
            return _auth_result(False, "invalid_subagent_id", subject, chain_depth), effective_depth, pinned_subagent, effective_expires_at
        if pinned_subagent is None:
            pinned_subagent = cav.subagent_id
        elif pinned_subagent != cav.subagent_id:
            return _auth_result(False, "subagent_id_conflict", subject, chain_depth), effective_depth, pinned_subagent, effective_expires_at

    if cav.expires_at is not None:
        effective_expires_at = (
            cav.expires_at
            if effective_expires_at is None
            else min(effective_expires_at, cav.expires_at)
        )
        if current_time > effective_expires_at:
            return _auth_result(False, "token_expired", subject, chain_depth), effective_depth, pinned_subagent, effective_expires_at

    return None, effective_depth, pinned_subagent, effective_expires_at


def check_capability_data_labels(
    token: "CapabilityToken",
    data_labels: Optional[Sequence[str]],
) -> Optional[str]:
    """Return a denial reason when requested data labels exceed ``allowed_labels``.

    Every caveat that declares ``allowed_labels`` is an upper bound; the
    requested labels must fit in all of them (monotonic intersection).
    """
    if data_labels is None:
        return None
    requested = {str(label).strip().upper() for label in data_labels if str(label).strip()}
    if not requested:
        return None
    for caveat in token.caveats:
        if caveat.allowed_labels is None:
            continue
        permitted = {str(label).strip().upper() for label in caveat.allowed_labels}
        offending = sorted(requested - permitted)
        if offending:
            return f"data_label_not_permitted:{','.join(offending)}"
    return None


def verify_capability_and_authorize(
    token: CapabilityToken,
    root_secret: Union[bytes, str],
    *,
    tool_name: str,
    path: Optional[str] = None,
    is_write: bool = False,
    is_shell: bool = False,
    secret_handle: Optional[str] = None,
    domain: Optional[str] = None,
    now: Optional[float] = None,
    require_expiry: bool = False,
    revocation_policy: Optional[RevocationPolicy] = None,
    data_labels: Optional[Sequence[str]] = None,
    amount_usd: Optional[float] = None,
    payee: Optional[str] = None,
    idempotency_key: Optional[str] = None,
    consume_single_use: bool = True,
    allow_2pcec_co_commit_burn: bool = False,
    enrolled_token_checker: Optional[Callable[[str], bool]] = None,
) -> Dict[str, Any]:
    """Verify HMAC chain integrity and authorize a requested action against all caveats.

    ``revocation_policy`` makes revocation freshness an explicit deployment
    decision; the default (``None``) is an immediate store check.
    """
    hmac_err = _verify_hmac_chain(token, root_secret)
    if hmac_err is not None:
        return hmac_err

    subject = token.subject
    chain_depth = len(token.caveats)
    current_time = float(time.time() if now is None else now)

    rev_reason = _check_capability_revocation_for(
        token,
        revocation_policy,
        current_time,
        allow_2pcec_co_commit_burn=allow_2pcec_co_commit_burn,
    )
    if rev_reason is not None:
        return _auth_result(False, rev_reason, subject, chain_depth)

    label_reason = check_capability_data_labels(token, data_labels)
    if label_reason is not None:
        return _auth_result(False, label_reason, subject, chain_depth)

    clean_tool = str(tool_name or "").strip().lower()
    if not clean_tool:
        return _auth_result(False, "missing_tool_name", subject, chain_depth)
    norm_path = _normalize_path(path) if path is not None else None
    clean_secret = str(secret_handle).strip() if secret_handle is not None else None
    clean_domain = _normalize_domain(domain) if domain is not None else None

    effective_depth: Optional[int] = None
    pinned_subagent: Optional[str] = None
    effective_expires_at: Optional[float] = None
    is_single_use: bool = False
    pinned_payee: Optional[str] = None
    pinned_idempotency_key: Optional[str] = None
    pinned_policy_version: Optional[str] = None
    pinned_audience: Optional[str] = None

    for idx, cav in enumerate(token.caveats):
        meta_err, effective_depth, pinned_subagent, effective_expires_at = _advance_chain_metadata(
            cav,
            idx,
            current_time,
            effective_depth,
            pinned_subagent,
            effective_expires_at,
            subject,
            chain_depth,
        )
        if meta_err is not None:
            return meta_err

        if cav.allowed_tools is not None:
            if not any(_match_tool(clean_tool, pat) for pat in cav.allowed_tools):
                return _auth_result(False, f"tool_not_allowed:{clean_tool}", subject, chain_depth)

        if is_shell and cav.allow_shell is False:
            return _auth_result(False, "shell_not_allowed", subject, chain_depth)

        if is_write and cav.write_globs is not None:
            if not norm_path:
                return _auth_result(False, "write_path_required", subject, chain_depth)
            if not any(_match_glob(norm_path, pat) for pat in cav.write_globs):
                return _auth_result(False, f"write_path_not_allowed:{norm_path}", subject, chain_depth)

        if not is_write and cav.read_globs is not None:
            is_fs_read_tool = any(
                kw in clean_tool
                for kw in ("read", "view", "cat", "open", "grep", "search", "find", "glob", "list", "stat", "ls")
            )
            if norm_path is not None or is_fs_read_tool:
                if not norm_path or not any(_match_glob(norm_path, pat) for pat in cav.read_globs):
                    return _auth_result(
                        False,
                        f"read_path_not_allowed:{norm_path}" if norm_path else "read_path_required",
                        subject,
                        chain_depth,
                    )

        if clean_secret is not None and cav.allowed_secrets is not None:
            if not any(_match_pattern(clean_secret, pat) for pat in cav.allowed_secrets):
                return _auth_result(False, f"secret_not_allowed:{clean_secret}", subject, chain_depth)

        if clean_domain is not None and cav.allowed_domains is not None:
            if not any(_match_domain(clean_domain, pat) for pat in cav.allowed_domains):
                return _auth_result(False, f"domain_not_allowed:{clean_domain}", subject, chain_depth)

        if cav.single_use is True:
            is_single_use = True

        if cav.max_amount_usd is not None:
            if amount_usd is None:
                return _auth_result(False, "amount_required", subject, chain_depth)
            validated_amount = _validate_non_negative_finite(amount_usd, "amount_usd")
            if validated_amount is None:
                return _auth_result(False, "invalid_amount", subject, chain_depth)
            if validated_amount > cav.max_amount_usd:
                return _auth_result(
                    False,
                    f"amount_exceeds_cap:{validated_amount}>{cav.max_amount_usd}",
                    subject,
                    chain_depth,
                )

        if cav.bound_payee is not None:
            if pinned_payee is not None and pinned_payee != cav.bound_payee:
                return _auth_result(False, "payee_conflict", subject, chain_depth)
            pinned_payee = cav.bound_payee
            clean_payee = str(payee).strip().lower() if payee is not None else ""
            if not clean_payee:
                return _auth_result(False, "payee_required", subject, chain_depth)
            if clean_payee != cav.bound_payee:
                return _auth_result(False, f"payee_mismatch:{clean_payee}", subject, chain_depth)

        if cav.bound_idempotency_key is not None:
            if pinned_idempotency_key is not None and pinned_idempotency_key != cav.bound_idempotency_key:
                return _auth_result(False, "idempotency_key_conflict", subject, chain_depth)
            pinned_idempotency_key = cav.bound_idempotency_key
            clean_idem = str(idempotency_key).strip() if idempotency_key is not None else ""
            if not clean_idem:
                return _auth_result(False, "idempotency_key_required", subject, chain_depth)
            if clean_idem != cav.bound_idempotency_key:
                return _auth_result(False, "idempotency_key_mismatch", subject, chain_depth)

        if cav.policy_version is not None:
            if pinned_policy_version is not None and pinned_policy_version != cav.policy_version:
                return _auth_result(False, "policy_version_conflict", subject, chain_depth)
            pinned_policy_version = cav.policy_version

        if cav.audience is not None:
            if pinned_audience is not None and pinned_audience != cav.audience:
                return _auth_result(False, "audience_conflict", subject, chain_depth)
            pinned_audience = cav.audience

    if require_expiry and effective_expires_at is None:
        return _auth_result(False, "token_expiry_required", subject, chain_depth)

    if pinned_audience == ENROLLED_EFFECT_AUDIENCE and not allow_2pcec_co_commit_burn:
        if enrolled_token_checker is None:
            return _auth_result(False, "enrolled_audience_requires_registry_check", subject, chain_depth)
        if not enrolled_token_checker(token.token_id):
            return _auth_result(False, "token_already_consumed", subject, chain_depth)

    if is_single_use and consume_single_use and pinned_audience != ENROLLED_EFFECT_AUDIENCE:
        consume_err = _consume_single_use_token(token.token_id)
        if consume_err is not None:
            return _auth_result(False, consume_err, subject, chain_depth)

    extra: Dict[str, Any] = {}
    if is_single_use:
        extra["single_use_consumed"] = bool(consume_single_use)
    if pinned_policy_version is not None:
        extra["policy_version"] = pinned_policy_version
    if pinned_audience is not None:
        extra["audience"] = pinned_audience
    if pinned_payee is not None:
        extra["payee"] = pinned_payee
    if pinned_idempotency_key is not None:
        extra["idempotency_key"] = pinned_idempotency_key

    return _auth_result(True, "authorized", subject, chain_depth, extra=extra or None)


def _validate_non_negative_finite(value: Any, name: str) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        return None
    return num


def authorize_physical_action(
    token: CapabilityToken,
    root_secret: Union[bytes, str],
    position: Optional[Iterable[float]] = None,
    linear_vel_mps: Optional[float] = None,
    kinetic_energy_j: Optional[float] = None,
    contact_force_n: Optional[float] = None,
    actuator: Optional[str] = None,
    now: Optional[float] = None,
    waypoints: Optional[Iterable[Iterable[float]]] = None,
) -> Dict[str, Any]:
    """Verify HMAC chain and enforce monotonic intersection of physical safety caveats."""
    hmac_err = _verify_hmac_chain(token, root_secret)
    if hmac_err is not None:
        return hmac_err

    subject = token.subject
    chain_depth = len(token.caveats)
    current_time = float(time.time() if now is None else now)
    if not math.isfinite(current_time):
        return _auth_result(False, "invalid_timestamp", subject, chain_depth)

    req_vel: Optional[float] = None
    if linear_vel_mps is not None:
        req_vel = _validate_non_negative_finite(linear_vel_mps, "linear_vel_mps")
        if req_vel is None:
            return _auth_result(False, "invalid_linear_vel", subject, chain_depth)

    req_ke: Optional[float] = None
    if kinetic_energy_j is not None:
        req_ke = _validate_non_negative_finite(kinetic_energy_j, "kinetic_energy_j")
        if req_ke is None:
            return _auth_result(False, "invalid_kinetic_energy", subject, chain_depth)

    req_force: Optional[float] = None
    if contact_force_n is not None:
        req_force = _validate_non_negative_finite(contact_force_n, "contact_force_n")
        if req_force is None:
            return _auth_result(False, "invalid_contact_force", subject, chain_depth)

    req_pos: Optional[Tuple[float, ...]] = None
    if position is not None:
        if isinstance(position, (str, bytes)) or not isinstance(position, Iterable):
            return _auth_result(False, "invalid_position", subject, chain_depth)
        try:
            req_pos = tuple(float(coord) for coord in position)
        except (TypeError, ValueError):
            return _auth_result(False, "invalid_position", subject, chain_depth)
        if not req_pos or any(not math.isfinite(c) for c in req_pos):
            return _auth_result(False, "invalid_position", subject, chain_depth)

    clean_actuator: Optional[str] = None
    if actuator is not None:
        clean_actuator = str(actuator).strip()
        if not clean_actuator:
            return _auth_result(False, "invalid_actuator", subject, chain_depth)

    effective_depth: Optional[int] = None
    pinned_subagent: Optional[str] = None
    effective_expires_at: Optional[float] = None

    effective_max_vel: Optional[float] = None
    effective_max_ke: Optional[float] = None
    effective_max_force: Optional[float] = None
    effective_actuators: Optional[set[str]] = None
    halfspace_count = 0

    for idx, cav in enumerate(token.caveats):
        meta_err, effective_depth, pinned_subagent, effective_expires_at = _advance_chain_metadata(
            cav,
            idx,
            current_time,
            effective_depth,
            pinned_subagent,
            effective_expires_at,
            subject,
            chain_depth,
        )
        if meta_err is not None:
            return meta_err

        if cav.max_linear_vel_mps is not None:
            bound = _validate_non_negative_finite(cav.max_linear_vel_mps, "max_linear_vel_mps")
            if bound is None:
                return _auth_result(False, "invalid_caveat_linear_vel", subject, chain_depth)
            effective_max_vel = bound if effective_max_vel is None else min(effective_max_vel, bound)

        if cav.max_kinetic_energy_j is not None:
            bound = _validate_non_negative_finite(cav.max_kinetic_energy_j, "max_kinetic_energy_j")
            if bound is None:
                return _auth_result(False, "invalid_caveat_kinetic_energy", subject, chain_depth)
            effective_max_ke = bound if effective_max_ke is None else min(effective_max_ke, bound)

        if cav.max_contact_force_n is not None:
            bound = _validate_non_negative_finite(cav.max_contact_force_n, "max_contact_force_n")
            if bound is None:
                return _auth_result(False, "invalid_caveat_contact_force", subject, chain_depth)
            effective_max_force = bound if effective_max_force is None else min(effective_max_force, bound)

        if cav.allowed_actuators is not None:
            cav_acts = {str(a).strip() for a in cav.allowed_actuators if str(a).strip()}
            effective_actuators = cav_acts if effective_actuators is None else (effective_actuators & cav_acts)

        if cav.geofence_polytope is not None:
            halfspace_count += len(cav.geofence_polytope)

    effective_limits = {
        "max_linear_vel_mps": effective_max_vel,
        "max_kinetic_energy_j": effective_max_ke,
        "max_contact_force_n": effective_max_force,
        "allowed_actuators": sorted(effective_actuators) if effective_actuators is not None else None,
        "geofence_halfspaces": halfspace_count,
    }
    extra = {"effective_limits": effective_limits}

    if effective_max_vel is not None and req_vel is not None and req_vel > effective_max_vel:
        return _auth_result(False, "linear_vel_exceeded", subject, chain_depth, extra)

    if effective_max_ke is not None and req_ke is not None and req_ke > effective_max_ke:
        return _auth_result(False, "kinetic_energy_exceeded", subject, chain_depth, extra)

    if effective_max_force is not None and req_force is not None and req_force > effective_max_force:
        return _auth_result(False, "contact_force_exceeded", subject, chain_depth, extra)

    if effective_actuators is not None and clean_actuator is not None:
        if not any(_match_pattern(clean_actuator, pat) for pat in effective_actuators):
            return _auth_result(False, f"actuator_not_allowed:{clean_actuator}", subject, chain_depth, extra)

    fence_points: List[Tuple[float, ...]] = []
    if req_pos is not None:
        fence_points.append(req_pos)
    if waypoints is not None:
        if isinstance(waypoints, (str, bytes)) or not isinstance(waypoints, Iterable):
            return _auth_result(False, "invalid_position", subject, chain_depth)
        for wp in waypoints:
            if isinstance(wp, (str, bytes)) or not isinstance(wp, Iterable):
                return _auth_result(False, "invalid_position", subject, chain_depth)
            try:
                wp_tup = tuple(float(coord) for coord in wp)
            except (TypeError, ValueError):
                return _auth_result(False, "invalid_position", subject, chain_depth)
            if not wp_tup or any(not math.isfinite(c) for c in wp_tup):
                return _auth_result(False, "invalid_position", subject, chain_depth)
            fence_points.append(wp_tup)

    if fence_points:
        for cav in token.caveats:
            if cav.geofence_polytope is None:
                continue
            for pt in fence_points:
                for normal, offset in cav.geofence_polytope:
                    if not math.isfinite(offset) or any(not math.isfinite(a) for a in normal):
                        return _auth_result(False, "invalid_geofence_polytope", subject, chain_depth, extra)
                    if len(normal) != len(pt):
                        return _auth_result(False, "geofence_dimension_mismatch", subject, chain_depth, extra)
                    dot = sum(a * p for a, p in zip(normal, pt))
                    if dot > offset + 1e-12:
                        return _auth_result(False, "geofence_violation", subject, chain_depth, extra)

    return _auth_result(True, "authorized", subject, chain_depth, extra)


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def propagate_subagent_taint(
    parent_state: Any,
    child_state: Any,
    *,
    subagent_label: str = "subagent",
) -> Dict[str, Any]:
    """Merge taint flags, events, and artifacts from ``child_state`` into ``parent_state``.

    Preserves ``integrity`` (e.g. ``"untrusted"``) and ``confidentiality``
    (e.g. ``"secret"``) on propagated artifacts, updates ``parent_state``'s
    lethal-trifecta flags, calls ``parent_state.save()`` if available, and
    returns merged counts and resulting taint status.
    """
    if parent_state is None or child_state is None:
        raise ValueError("parent_state and child_state must not be None")

    label = str(subagent_label or "subagent").strip()[:40] or "subagent"
    event_prefix = f"subagent:{label}:"

    child_untrusted = bool(_get_field(child_state, "untrusted_external_ingested", False))
    child_sensitive = bool(_get_field(child_state, "sensitive_local_read", False))
    child_injection = bool(_get_field(child_state, "prompt_injection_seen", False))
    child_corrupted = bool(_get_field(child_state, "corrupted", False))

    child_events = list(_get_field(child_state, "taint_events", []) or [])
    child_artifacts = list(_get_field(child_state, "taint_artifacts", []) or [])

    for art in child_artifacts:
        if not isinstance(art, Mapping):
            continue
        if art.get("integrity") == "untrusted":
            child_untrusted = True
        if art.get("confidentiality") == "secret":
            child_sensitive = True

    parent_state.untrusted_external_ingested = bool(
        getattr(parent_state, "untrusted_external_ingested", False) or child_untrusted
    )
    parent_state.sensitive_local_read = bool(
        getattr(parent_state, "sensitive_local_read", False) or child_sensitive
    )
    parent_state.prompt_injection_seen = bool(
        getattr(parent_state, "prompt_injection_seen", False) or child_injection
    )
    if child_corrupted:
        parent_state.corrupted = True

    existing_events: List[str] = [str(ev) for ev in (getattr(parent_state, "taint_events", None) or []) if ev]
    seen_events = set(existing_events)
    merged_events_count = 0
    for raw_ev in child_events:
        ev_str = str(raw_ev or "").strip()
        if not ev_str:
            continue
        tagged = ev_str if ev_str.startswith(event_prefix) else f"{event_prefix}{ev_str}"
        if tagged not in seen_events:
            seen_events.add(tagged)
            existing_events.append(tagged)
            merged_events_count += 1
    parent_state.taint_events = existing_events[-20:]

    existing_artifacts: List[Dict[str, Any]] = [
        dict(a) for a in (getattr(parent_state, "taint_artifacts", None) or []) if isinstance(a, Mapping)
    ]
    seen_artifacts = {
        (a.get("source"), a.get("tool"), a.get("integrity"), a.get("confidentiality"))
        for a in existing_artifacts
    }
    merged_artifacts_count = 0
    for raw_art in child_artifacts:
        if not isinstance(raw_art, Mapping):
            continue
        art_copy = dict(raw_art)
        art_copy.setdefault("subagent", label)
        key = (
            art_copy.get("source"),
            art_copy.get("tool"),
            art_copy.get("integrity"),
            art_copy.get("confidentiality"),
        )
        if key not in seen_artifacts:
            seen_artifacts.add(key)
            existing_artifacts.append(art_copy)
            merged_artifacts_count += 1
    parent_state.taint_artifacts = existing_artifacts[-50:]

    save_fn = getattr(parent_state, "save", None)
    if callable(save_fn):
        save_fn()

    return {
        "subagent_label": label,
        "merged_events": merged_events_count,
        "merged_artifacts": merged_artifacts_count,
        "total_events": len(parent_state.taint_events),
        "total_artifacts": len(parent_state.taint_artifacts),
        "untrusted_external_ingested": bool(parent_state.untrusted_external_ingested),
        "sensitive_local_read": bool(parent_state.sensitive_local_read),
        "prompt_injection_seen": bool(parent_state.prompt_injection_seen),
        "corrupted": bool(getattr(parent_state, "corrupted", False)),
    }


def extract_effective_taints(token: CapabilityToken) -> Tuple[str, ...]:
    """Return deduplicated append-only union of ``sealed_taints`` across a capability caveat chain."""
    if not isinstance(token, CapabilityToken):
        return ()
    seen: Dict[str, None] = {}
    for cav in token.caveats:
        if cav.sealed_taints:
            for lbl in cav.sealed_taints:
                clean = str(lbl or "").strip().upper()
                if clean and clean not in seen:
                    seen[clean] = None
    return tuple(seen.keys())
