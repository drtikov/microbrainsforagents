"""Host-owned v8 contracts. No bearer credentials enter the mission log."""

from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class Grant:
    tenant: str
    subject: str
    audience: str
    tools: tuple[str, ...]
    targets: tuple[str, ...]
    labels: tuple[str, ...]
    expiry: float
    revision: str
    uses: int = 1
    byte_limit: int = 65536
    generation: int = 1

    def __post_init__(self):
        if not all(
            type(x) is str and x.strip()
            for x in (self.tenant, self.subject, self.audience, self.revision)
        ):
            raise ValueError("invalid identity")
        for field in ("tools", "targets", "labels"):
            values = getattr(self, field)
            if (
                type(values) not in (tuple, list)
                or not values
                or not all(type(x) is str and x for x in values)
            ):
                raise ValueError("invalid scope")
            object.__setattr__(self, field, tuple(values))
        if not math.isfinite(self.expiry) or any(
            type(n) is not int or n < 1
            for n in (self.uses, self.byte_limit, self.generation)
        ):
            raise ValueError("invalid budget")

    def contains(self, child):
        return (
            all(
                getattr(self, k) == getattr(child, k)
                for k in ("tenant", "audience", "revision", "generation")
            )
            and all(
                set(getattr(child, k)) <= set(getattr(self, k))
                for k in ("tools", "targets", "labels")
            )
            and all(
                getattr(child, k) <= getattr(self, k)
                for k in ("expiry", "uses", "byte_limit")
            )
        )

    def record(self):
        return asdict(self)


def decide(grant, request, now):
    if (
        type(request["size"]) is not int
        or request["size"] < 0
        or type(request["generation"]) is not int
    ):
        return "invalid_request"
    if now >= grant.expiry:
        return "expired"
    for field in ("tenant", "subject", "revision", "generation", "audience"):
        if request[field] != getattr(grant, field):
            return field + "_mismatch"
    if request["tool"] not in grant.tools:
        return "tool_denied"
    if request["target"] not in grant.targets:
        return "target_denied"
    if not request["labels"] or not set(request["labels"]) <= set(grant.labels):
        return "flow_denied"
    if request["size"] > grant.byte_limit:
        return "byte_limit"
    return "allow"
