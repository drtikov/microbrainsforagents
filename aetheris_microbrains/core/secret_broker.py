"""Out-of-Band Secret Vault Broker for Aetheris MCP Gateway (stdlib-only, network-free).

Ensures raw API tokens and credentials stay in an operator-managed vault outside
the LLM's context window:
  1. The agent passes opaque handles (`$SECRET:<NAME>` or `{{aetheris_secret:<NAME>}}`).
  2. The broker enforces per-server and per-tool authorization scopes before resolution.
  3. Resolved secret values are injected ONLY into the outbound downstream call payload
     and stripped (raw, base64, and URL-encoded forms) from any returned response text.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote as _url_quote

from .atomic import atomic_replace
from .runtime_paths import file_lock, get_state_dir

_LOG = logging.getLogger(__name__)

_VAULT_ENVELOPE_VERSION = 2
_VAULT_PBKDF2_ITERATIONS = 200_000


def _vault_keystream_xor(key: bytes, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    offset = 0
    blk = 0
    while offset < len(data):
        pad = hashlib.sha256(key + b":vault-ctr:" + nonce + blk.to_bytes(4, "big")).digest()
        n = min(len(pad), len(data) - offset)
        for i in range(n):
            out[offset + i] = data[offset + i] ^ pad[i]
        offset += n
        blk += 1
    return bytes(out)

_SECRET_HANDLE_RE = re.compile(
    r"\$SECRET:([A-Za-z_][A-Za-z0-9_]*)|\{\{aetheris_secret:([A-Za-z_][A-Za-z0-9_]*)\}\}"
)


@dataclass
class SecretSpec:
    """Vault entry binding a secret handle name to a static value or env var + scope."""

    name: str
    value: Optional[str] = None
    env_var: Optional[str] = None
    allowed_servers: Tuple[str, ...] = ()
    allowed_tools: Tuple[str, ...] = ()

    def resolve_value(self) -> Optional[str]:
        if self.value is not None and str(self.value) != "":
            return str(self.value)
        if self.env_var:
            val = os.environ.get(str(self.env_var))
            if val:
                return val
        return None


def _atomic_write_json(target: Path, data: Dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            fh.flush()
        if os.name != "nt":
            try:
                os.chmod(tmp_name, 0o600)
            except OSError:
                pass
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class SecretBroker:
    """Scoped out-of-band credential resolver & response scrubber for MCP Gateway."""

    def __init__(
        self,
        vault_path: Optional[Path | str] = None,
        bindings: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.vault_path = Path(vault_path) if vault_path is not None else (get_state_dir() / "secret_vault.json")
        self._specs: Dict[str, SecretSpec] = {}
        self._vault_salt: Optional[bytes] = None
        self._kdf_cache: Optional[Tuple[str, bytes, bytes]] = None
        self.schema_warnings: List[str] = []
        self._load_vault()
        if bindings:
            for k, cfg in bindings.items():
                if isinstance(cfg, dict):
                    self.register_spec(
                        k,
                        value=cfg.get("value"),
                        env_var=cfg.get("env_var"),
                        allowed_servers=cfg.get("allowed_servers") or (),
                        allowed_tools=cfg.get("allowed_tools") or (),
                    )

    def _get_or_create_vault_salt(self) -> bytes:
        if self._vault_salt is not None and len(self._vault_salt) >= 16:
            return self._vault_salt
        if self.vault_path.is_file():
            try:
                raw = json.loads(self.vault_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("vault_salt"), str):
                    salt_b = bytes.fromhex(raw["vault_salt"].strip())
                    if len(salt_b) >= 16:
                        self._vault_salt = salt_b
                        return salt_b
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                _LOG.warning("Failed to load vault salt from %s (%s); rotating salt.", self.vault_path, exc)
        self._vault_salt = secrets.token_bytes(16)
        return self._vault_salt

    def _get_or_create_vault_key(self, *, envelope_version: int = _VAULT_ENVELOPE_VERSION) -> bytes:
        env_key = str(os.environ.get("AETHERIS_VAULT_KEY") or "").strip()
        if env_key:
            if int(envelope_version) >= 2:
                salt = self._get_or_create_vault_salt()
                cache = self._kdf_cache
                if cache is not None and cache[0] == env_key and cache[1] == salt:
                    return cache[2]
                derived = hashlib.pbkdf2_hmac(
                    "sha256",
                    env_key.encode("utf-8"),
                    salt,
                    _VAULT_PBKDF2_ITERATIONS,
                )
                self._kdf_cache = (env_key, salt, derived)
                return derived
            return hashlib.sha256(env_key.encode("utf-8")).digest()
        key_path = self.vault_path.parent / ".vault_master.key"
        with file_lock(key_path):
            if key_path.is_file():
                raw_hex = key_path.read_text(encoding="utf-8").strip()
                if len(raw_hex) >= 32:
                    try:
                        return bytes.fromhex(raw_hex)[:32] if len(raw_hex) >= 64 else hashlib.sha256(raw_hex.encode("utf-8")).digest()
                    except ValueError:
                        return hashlib.sha256(raw_hex.encode("utf-8")).digest()
            raw_key = secrets.token_bytes(32)
            key_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".vault_key.", dir=str(key_path.parent))
            try:
                try:
                    os.chmod(tmp_name, 0o600)
                except OSError:
                    pass
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(raw_key.hex() + "\n")
                    fh.flush()
                atomic_replace(tmp_name, key_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
            try:
                os.chmod(key_path, 0o600)
            except OSError:
                pass
            return raw_key

    def _encrypt_value(self, plaintext: str) -> Dict[str, Any]:
        key = self._get_or_create_vault_key(envelope_version=_VAULT_ENVELOPE_VERSION)
        nonce = secrets.token_bytes(16)
        ct = _vault_keystream_xor(key, nonce, plaintext.encode("utf-8"))
        tag = hmac.new(key, nonce + ct, hashlib.sha256).hexdigest()
        return {
            "v": _VAULT_ENVELOPE_VERSION,
            "kdf": "pbkdf2-sha256" if os.environ.get("AETHERIS_VAULT_KEY") else "master-key",
            "nonce": nonce.hex(),
            "ct": ct.hex(),
            "tag": tag,
        }

    def _decrypt_value(self, env: Dict[str, Any]) -> Optional[str]:
        try:
            env_ver = int(env.get("v") or 1)
            key = self._get_or_create_vault_key(envelope_version=env_ver)
            nonce = bytes.fromhex(str(env.get("nonce") or ""))
            ct = bytes.fromhex(str(env.get("ct") or ""))
            tag = str(env.get("tag") or "")
            expected_tag = hmac.new(key, nonce + ct, hashlib.sha256).hexdigest()
            if not tag or not hmac.compare_digest(tag, expected_tag):
                return None
            return _vault_keystream_xor(key, nonce, ct).decode("utf-8")
        except Exception:
            return None

    def _load_vault(self) -> None:
        if not self.vault_path.is_file():
            return
        try:
            raw = json.loads(self.vault_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.schema_warnings.append(f"vault_json_parse_error:{type(exc).__name__}")
            return
        if not isinstance(raw, dict):
            self.schema_warnings.append("vault_schema_not_object")
            return
        if isinstance(raw.get("vault_salt"), str):
            try:
                sb = bytes.fromhex(raw["vault_salt"].strip())
                if len(sb) >= 16:
                    self._vault_salt = sb
            except ValueError:
                self.schema_warnings.append("vault_invalid_salt_hex")
        if "secrets" in raw:
            entries = raw.get("secrets")
            if not isinstance(entries, dict):
                self.schema_warnings.append("vault_secrets_field_not_object")
                return
        elif any(k in raw for k in ("version", "vault_salt")):
            self.schema_warnings.append("vault_envelope_missing_secrets_object")
            return
        else:
            entries = {
                k: v
                for k, v in raw.items()
                if isinstance(v, dict)
                and any(f in v for f in ("value", "value_enc", "env_var", "allowed_servers", "allowed_tools"))
            }
        for k, cfg in entries.items():
            if not isinstance(cfg, dict):
                self.schema_warnings.append(f"vault_invalid_entry:{k}")
                continue
            val = cfg.get("value")
            if val is None and isinstance(cfg.get("value_enc"), dict):
                val = self._decrypt_value(cfg["value_enc"])
            self.register_spec(
                k,
                value=val,
                env_var=cfg.get("env_var"),
                allowed_servers=cfg.get("allowed_servers") or (),
                allowed_tools=cfg.get("allowed_tools") or (),
            )

    def register_spec(
        self,
        name: str,
        *,
        value: Optional[str] = None,
        env_var: Optional[str] = None,
        allowed_servers: Sequence[str] = (),
        allowed_tools: Sequence[str] = (),
    ) -> None:
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("secret name must be non-empty")
        self._specs[clean_name] = SecretSpec(
            name=clean_name,
            value=str(value) if value is not None else None,
            env_var=str(env_var) if env_var else None,
            allowed_servers=tuple(str(s).strip().lower() for s in allowed_servers if str(s).strip()),
            allowed_tools=tuple(str(t).strip().lower() for t in allowed_tools if str(t).strip()),
        )

    def save_secret(
        self,
        name: str,
        value: str,
        *,
        allowed_servers: Sequence[str] = (),
        allowed_tools: Sequence[str] = (),
        env_var: Optional[str] = None,
    ) -> None:
        """Persist a secret handle specification atomically with owner-only permissions."""
        self.register_spec(
            name,
            value=value,
            env_var=env_var,
            allowed_servers=allowed_servers,
            allowed_tools=allowed_tools,
        )
        with file_lock(self.vault_path):
            salt_hex = self._get_or_create_vault_salt().hex()
            payload: Dict[str, Any] = {"version": 2, "vault_salt": salt_hex, "secrets": {}}
            if self.vault_path.is_file():
                try:
                    cur = json.loads(self.vault_path.read_text(encoding="utf-8"))
                    if isinstance(cur, dict) and isinstance(cur.get("secrets"), dict):
                        payload["secrets"] = dict(cur["secrets"])
                except (OSError, json.JSONDecodeError, ValueError) as exc:
                    _LOG.warning("Failed to load existing secrets from %s (%s); reinitializing vault.", self.vault_path, exc)
            spec = self._specs[str(name).strip()]
            rec: Dict[str, Any] = {
                "allowed_servers": list(spec.allowed_servers),
                "allowed_tools": list(spec.allowed_tools),
            }
            if spec.value is not None:
                rec["value_enc"] = self._encrypt_value(spec.value)
            if spec.env_var is not None:
                rec["env_var"] = spec.env_var
            payload["secrets"][spec.name] = rec
            _atomic_write_json(self.vault_path, payload)

    def list_unscoped_secrets(self) -> List[str]:
        """Return secret handle names registered without both server and tool scopes."""
        return sorted(
            spec.name
            for spec in self._specs.values()
            if not spec.allowed_servers or not spec.allowed_tools
        )

    @classmethod
    def find_handles(cls, obj: Any) -> List[str]:
        """Extract unique secret handle names referenced anywhere inside `obj`."""
        found: List[str] = []

        def _walk(node: Any) -> None:
            if isinstance(node, str):
                for m in _SECRET_HANDLE_RE.finditer(node):
                    hname = m.group(1) or m.group(2)
                    if hname and hname not in found:
                        found.append(hname)
            elif isinstance(node, dict):
                for v in node.values():
                    _walk(v)
            elif isinstance(node, (list, tuple)):
                for item in node:
                    _walk(item)

        _walk(obj)
        return found

    def resolve_for_call(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Validate scope and substitute `$SECRET:<NAME>` handles for downstream execution."""
        srv_low = str(server_name or "").strip().lower()
        tool_low = str(tool_name or "").strip().lower()
        args_obj = arguments if isinstance(arguments, dict) else {}
        hdr_obj = headers if isinstance(headers, dict) else {}

        handles = self.find_handles(args_obj) + [
            h for h in self.find_handles(hdr_obj) if h not in self.find_handles(args_obj)
        ]
        resolved_values: Dict[str, str] = {}
        for hname in handles:
            spec = self._specs.get(hname)
            if spec is None:
                return {
                    "ok": False,
                    "reason_code": "mcp_proxy_unknown_secret_handle",
                    "label": f"Unknown secret handle: {hname}",
                }
            if not spec.allowed_servers or ("*" not in spec.allowed_servers and srv_low not in spec.allowed_servers):
                return {
                    "ok": False,
                    "reason_code": "mcp_proxy_secret_scope_violation",
                    "label": (
                        f"Secret handle {hname} has no allowed_servers scope configured (pass '*' explicitly to allow all)"
                        if not spec.allowed_servers
                        else f"Secret handle {hname} is not authorized for server '{server_name}'"
                    ),
                }
            if not spec.allowed_tools or ("*" not in spec.allowed_tools and tool_low not in spec.allowed_tools):
                return {
                    "ok": False,
                    "reason_code": "mcp_proxy_secret_scope_violation",
                    "label": (
                        f"Secret handle {hname} has no allowed_tools scope configured (pass '*' explicitly to allow all)"
                        if not spec.allowed_tools
                        else f"Secret handle {hname} is not authorized for tool '{server_name}:{tool_name}'"
                    ),
                }
            secret_val = spec.resolve_value()
            if secret_val is None:
                return {
                    "ok": False,
                    "reason_code": "mcp_proxy_unknown_secret_handle",
                    "label": f"Secret handle {hname} has no bound value",
                }
            resolved_values[hname] = secret_val

        def _subst(node: Any) -> Any:
            if isinstance(node, str):
                return _SECRET_HANDLE_RE.sub(
                    lambda m: resolved_values.get(m.group(1) or m.group(2), m.group(0)),
                    node,
                )
            if isinstance(node, dict):
                return {k: _subst(v) for k, v in node.items()}
            if isinstance(node, list):
                return [_subst(item) for item in node]
            return node

        return {
            "ok": True,
            "arguments": _subst(args_obj),
            "headers": _subst(hdr_obj) if headers is not None else None,
            "resolved_handles": list(resolved_values.keys()),
            "_resolved_values": list(resolved_values.values()),
        }

    def scrub_known_secrets(self, text: str) -> Tuple[str, int]:
        """Strip raw, base64, and URL-encoded occurrences of active vault values from `text`."""
        out = str(text or "")
        if not out:
            return out, 0
        hits = 0
        for spec in self._specs.values():
            val = spec.resolve_value()
            if not val or len(val) < 4:
                continue
            b64 = base64.b64encode(val.encode("utf-8")).decode("ascii")
            url_enc = _url_quote(val, safe="")
            for variant in (val, b64, url_enc):
                if variant and len(variant) >= 4 and variant in out:
                    cnt = out.count(variant)
                    out = out.replace(variant, "[REDACTED_VAULT_SECRET]")
                    hits += cnt
        return out, hits
