"""Unified Composable AutonomyKernel freezing numbered supervisor proliferation at v9.

Consolidates the five orthogonal lifecycle stages previously scattered across
`supervisor_v4.py`..`supervisor_v9.py` into one composable kernel:
  1. Lease acquisition (`claim`)
  2. Deployment preflight & mission-contract dispatch (`pump_inspection`, `mobile_inventory`)
  3. Independent trace / receipt verification
  4. Fenced release & rollback boundary
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

from ..hosts.isaac_inspection import CASES, backend
from . import inspection_transfer
from .mission_store import Journal
from .robot_evidence import trace
from .robot_missions import mission
from .supervisor_v7 import claim, release

MAX_NUMBERED_SUPERVISOR = 9


class AutonomyKernel:
    """Single composable kernel executing bounded autonomous inspection and inventory contracts."""

    def __init__(self, *, lease_ttl_s: float = 300.0) -> None:
        self.lease_ttl_s = float(lease_ttl_s)

    def run_campaign(
        self,
        host: Any,
        profile: str,
        seed: int,
        *,
        continuous: bool = False,
        drill: Optional[str] = None,
        mission_kind: str = "pump_inspection",
        map_generation: int = 1,
        count_conflict: bool = False,
    ) -> Dict[str, Any]:
        """Execute a leased campaign for the selected mission contract."""
        if mission_kind == "mobile_inventory":
            return inspection_transfer.inventory_mission(
                host, seed, map_generation, count_conflict=count_conflict
            )
        if mission_kind != "pump_inspection":
            raise ValueError(f"Unsupported mission_kind: {mission_kind!r}")

        factory = backend(profile)
        scope = "v9/" + profile
        journal = Journal(host)
        lease = claim(journal, scope, time.time())
        if not lease:
            return dict(state="busy", profile=profile)
        generation, batch = lease

        def renew(db: Any) -> None:
            now = time.time()
            if not db.execute(
                "UPDATE v7_jobs SET expires=? WHERE scope=? AND generation=? AND expires>?",
                (now + self.lease_ttl_s, scope, generation, now),
            ).rowcount:
                raise ValueError("expired inspection lease")

        advance = False
        try:
            arm = "C"
            cases = CASES
            route_generation = 0
            if drill:
                from .security_trials import active

                arm, route_generation = active(journal, drill)
                if profile != "inspection-replay" or arm not in ("A", "C"):
                    raise ValueError("invalid rollback exercise")
                cases = ("glare",)
            index = seed + (batch if continuous else 0) * len(CASES)
            results = []
            consistent = True
            for offset, case in enumerate(cases):
                report = mission(
                    host,
                    profile,
                    factory,
                    index + offset,
                    case,
                    arm=arm,
                    scope=drill or "pilot",
                    guard=renew,
                    generation=generation,
                )
                if report["state"] != "pending":
                    consistent &= trace(host, report["mission"])["consistent"]
                results.append(report)
                if not consistent:
                    break
            advance = (
                continuous
                and consistent
                and all(r["state"] != "pending" for r in results)
            )
            return dict(
                profile=profile,
                simulation_only=True,
                arm=arm,
                route_generation=route_generation,
                missions=results,
                consistent=consistent,
                verified=sum(
                    r["state"] == "verified" and not r.get("prior_execution")
                    for r in results
                ),
                seed=index,
            )
        finally:
            release(journal, scope, generation, advance)

    def dispatch_contract(
        self,
        contract_kind: str,
        handler: Callable[[], Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Execute a typed contract handler under a uniform kernel envelope."""
        outcome = handler()
        return {
            "kernel_version": "v0.36.0",
            "max_numbered_supervisor": MAX_NUMBERED_SUPERVISOR,
            "contract_kind": str(contract_kind),
            "outcome": outcome,
        }
