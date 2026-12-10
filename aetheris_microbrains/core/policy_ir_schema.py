"""Typed, canonically serialized schema for the single-source Policy IR.

``policy_ir.json`` is consumed by Python and by the Rust build script. This
module gives it an explicit typed form: required fields, unique non-empty
string lists, semantic version parsing, cross-field consistency checks and a
canonical serialization with a stable SHA-256 digest.

The schema is additive: unknown top-level keys are preserved so newer IR files
remain loadable, while known keys are strictly validated (fail closed).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

_LIST_KEYS = (
    "supported_hosts",
    "control_plane_segments",
    "protected_exact_basenames",
    "protected_patterns",
)
_EXTENSION_KEYS = ("control_plane_segments", "protected_exact_basenames")
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


class PolicyIRSchemaError(ValueError):
    """The Policy IR is malformed or internally inconsistent."""


def _string_list(data: Mapping[str, Any], key: str) -> Tuple[str, ...]:
    raw = data.get(key)
    if not isinstance(raw, list) or not raw:
        raise PolicyIRSchemaError(f"{key} must be a non-empty list")
    out = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise PolicyIRSchemaError(f"{key} entries must be non-empty strings")
        out.append(item)
    if len(set(out)) != len(out):
        raise PolicyIRSchemaError(f"{key} contains duplicate entries")
    return tuple(out)


def parse_version(version: str) -> Tuple[int, int, int]:
    match = _VERSION_RE.match(str(version).strip())
    if not match:
        raise PolicyIRSchemaError(f"version must be semantic (major.minor.patch), got {version!r}")
    return tuple(int(p) for p in match.groups())  # type: ignore[return-value]


@dataclass(frozen=True)
class PolicyIRSchema:
    """Validated typed view of the Policy IR."""

    version: str
    supported_hosts: Tuple[str, ...]
    control_plane_segments: Tuple[str, ...]
    protected_exact_basenames: Tuple[str, ...]
    protected_patterns: Tuple[str, ...]
    rust_superset_extensions: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    extra: Tuple[Tuple[str, Any], ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PolicyIRSchema":
        if not isinstance(data, Mapping):
            raise PolicyIRSchemaError("Policy IR must be a mapping")
        version = data.get("version")
        if not isinstance(version, str):
            raise PolicyIRSchemaError("version must be a string")
        parse_version(version)
        lists = {key: _string_list(data, key) for key in _LIST_KEYS}
        extensions_raw = data.get("rust_superset_extensions") or {}
        if not isinstance(extensions_raw, Mapping):
            raise PolicyIRSchemaError("rust_superset_extensions must be a mapping")
        extensions = []
        for key, values in extensions_raw.items():
            if key not in _EXTENSION_KEYS:
                raise PolicyIRSchemaError(f"unknown rust_superset_extensions key: {key!r}")
            if not isinstance(values, list) or not all(isinstance(v, str) and v for v in values):
                raise PolicyIRSchemaError(f"rust_superset_extensions.{key} must be a list of non-empty strings")
            overlap = set(values) & set(lists[key])
            if overlap:
                raise PolicyIRSchemaError(f"rust_superset_extensions.{key} duplicates base entries: {sorted(overlap)}")
            extensions.append((str(key), tuple(values)))
        known = {"version", *_LIST_KEYS, "rust_superset_extensions"}
        extra = tuple((k, data[k]) for k in sorted(data) if k not in known)
        return cls(
            version=version,
            supported_hosts=lists["supported_hosts"],
            control_plane_segments=lists["control_plane_segments"],
            protected_exact_basenames=lists["protected_exact_basenames"],
            protected_patterns=lists["protected_patterns"],
            rust_superset_extensions=tuple(extensions),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "version": self.version,
            "supported_hosts": list(self.supported_hosts),
            "control_plane_segments": list(self.control_plane_segments),
            "protected_exact_basenames": list(self.protected_exact_basenames),
            "protected_patterns": list(self.protected_patterns),
        }
        if self.rust_superset_extensions:
            out["rust_superset_extensions"] = {k: list(v) for k, v in self.rust_superset_extensions}
        out.update({k: v for k, v in self.extra})
        return out

    def canonical(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")

    def digest(self) -> str:
        return hashlib.sha256(self.canonical()).hexdigest()

    def is_compatible(self, required: str = "0.9.0") -> bool:
        """Same major version and at least the required minor/patch."""
        cur = parse_version(self.version)
        req = parse_version(required)
        return cur[0] == req[0] and cur >= req

    def check_consistency(self, *, hosts: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        problems: list = []
        if hosts is not None:
            missing = sorted(set(str(h) for h in hosts) - set(self.supported_hosts))
            if missing:
                problems.append(f"hosts_missing_from_ir:{','.join(missing)}")
        for seg in self.control_plane_segments:
            norm = seg.replace("\\", "/")
            if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm) or ".." in norm.split("/"):
                problems.append(f"control_plane_segment_not_relative:{seg}")
        for base in self.protected_exact_basenames:
            if "/" in base or "\\" in base:
                problems.append(f"protected_basename_contains_separator:{base}")
        for pattern in self.protected_patterns:
            if not pattern.strip():
                problems.append("empty_protected_pattern")
        return {
            "ok": not problems,
            "problems": problems,
            "version": self.version,
            "digest": self.digest(),
        }


def validate_policy_ir(path: Optional[Path] = None) -> PolicyIRSchema:
    """Load and validate the shipped Policy IR (fail closed)."""
    target = Path(path) if path is not None else Path(__file__).resolve().with_name("policy_ir.json")
    return PolicyIRSchema.from_dict(json.loads(target.read_text(encoding="utf-8")))
