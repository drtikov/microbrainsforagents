"""Explicit runtime-isolation providers, separate from policy enforcement.

Policy enforcement answers *what is allowed*; isolation answers *what the
process is physically able to do*.  The governance core stays
platform-independent by depending only on this interface, and a deployment
declares the isolation capabilities it requires instead of assuming that a
policy decision equals containment.

Providers are selected fail-closed: no available provider satisfying every
required capability means an error, never a silent downgrade.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Optional, Protocol, Sequence, runtime_checkable

ISOLATION_CAPABILITIES = frozenset({
    "filesystem_containment",
    "network_denial",
    "process_restriction",
    "ipc_restriction",
    "user_namespace",
    "seccomp",
    "landlock",
    "job_object",
})


class IsolationSelectionError(PermissionError):
    """No available isolation provider satisfies the declared requirement."""


@dataclass(frozen=True)
class IsolationCapabilities:
    names: FrozenSet[str] = frozenset()

    def __post_init__(self) -> None:
        normalized = frozenset(str(n) for n in self.names)
        unknown = normalized - ISOLATION_CAPABILITIES
        if unknown:
            raise ValueError(f"unknown isolation capabilities: {sorted(unknown)}")
        object.__setattr__(self, "names", normalized)

    def has(self, name: str) -> bool:
        return str(name) in self.names

    def missing(self, required: Sequence[str]) -> FrozenSet[str]:
        return frozenset(str(r) for r in required) - self.names

    def to_dict(self) -> Dict[str, Any]:
        return {"capabilities": sorted(self.names)}


@runtime_checkable
class IsolationProvider(Protocol):
    name: str

    def available(self) -> bool: ...

    def capabilities(self) -> IsolationCapabilities: ...

    def describe(self) -> Dict[str, Any]: ...


@dataclass
class NullIsolationProvider:
    """Explicitly unisolated - only acceptable when nothing is required."""

    name: str = "none"

    def available(self) -> bool:
        return True

    def capabilities(self) -> IsolationCapabilities:
        return IsolationCapabilities()

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "available": True, "capabilities": [],
                "note": "explicitly unisolated; policy enforcement only"}


@dataclass
class OsSandboxProvider:
    """Wraps the existing OS sandbox command builder (Landlock/seccomp/Job Objects/bwrap/seatbelt)."""

    mode: str = "auto"
    project_dir: Optional[str] = None
    deny_net: bool = False
    name: str = "os_sandbox"

    def wrap(self, command: str) -> Optional[str]:
        from .os_sandbox import build_os_sandbox_command

        return build_os_sandbox_command(
            command, self.mode, self.project_dir, deny_net=self.deny_net,
        )

    def available(self) -> bool:
        return self.wrap("true") is not None

    def capabilities(self) -> IsolationCapabilities:
        if not self.available():
            return IsolationCapabilities()
        caps = {"filesystem_containment"}
        if self.deny_net:
            caps.add("network_denial")
        if sys.platform == "win32":
            caps.add("job_object")
        elif sys.platform.startswith("linux"):
            caps |= {"seccomp", "landlock", "process_restriction", "user_namespace"}
        elif sys.platform == "darwin":
            caps.add("process_restriction")
        return IsolationCapabilities(frozenset(caps))

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "available": self.available(),
            "mode": self.mode,
            "deny_net": self.deny_net,
            "capabilities": sorted(self.capabilities().names),
        }


def select_provider(providers: Sequence[IsolationProvider], required: Sequence[str]) -> IsolationProvider:
    """First available provider satisfying every required capability (or raise)."""
    req = frozenset(str(r) for r in required)
    unknown = req - ISOLATION_CAPABILITIES
    if unknown:
        raise ValueError(f"unknown isolation capabilities: {sorted(unknown)}")
    for provider in providers:
        if provider.available() and not provider.capabilities().missing(req):
            return provider
    raise IsolationSelectionError(
        f"no available isolation provider satisfies {sorted(req)}; refusing to run unisolated"
    )


def isolation_report(provider: IsolationProvider, required: Sequence[str]) -> Dict[str, Any]:
    caps = provider.capabilities()
    missing = caps.missing(required)
    return {
        "provider": provider.name,
        "available": provider.available(),
        "required": sorted(str(r) for r in required),
        "capabilities": sorted(caps.names),
        "missing": sorted(missing),
        "satisfied": not missing,
        "describe": provider.describe(),
    }


__all__ = [
    "ISOLATION_CAPABILITIES",
    "IsolationCapabilities",
    "IsolationProvider",
    "IsolationSelectionError",
    "NullIsolationProvider",
    "OsSandboxProvider",
    "isolation_report",
    "select_provider",
]
