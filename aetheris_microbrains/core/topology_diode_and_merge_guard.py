"""Hierarchical Fault-Tree Isolator, Unidirectional Diode Gate & Lossless Merge Verifier (pure stdlib).

Covers three distinct industrial reliability failure classes:
  1. :class:`HierarchicalFaultTreeIsolator`: Traverses ``bus -> gateway -> unit -> channel``
     endpoint observations to isolate shared-bus outages, gateway faults, single-endpoint
     timeouts, and register/schema exceptions—preventing false mechanical repair work orders.
  2. :class:`UnidirectionalDiodeEnforcementGate`: Enforces one-way OT-to-IT data-diode and
     air-gapped mirror boundaries, blocking remote write/control mutations unless explicitly
     routed as a local OT operator handoff.
  3. :class:`LosslessRecordMergeVerifier`: Verifies duplicate record/work-order consolidation
     so primary records genuinely advance, all required facts survive, duplicates keep terminal
     status + forward pointer + verbatim historical notes, and bystanders stay untouched.

Zero NumPy, zero bare ``assert`` statements (safe under ``python -O``).
"""

from __future__ import annotations

import re
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set

BOUNDARY_DIRECTIONS: FrozenSet[str] = frozenset(
    {"bidirectional", "ot_to_it_diode", "airgapped_mirror"}
)
TERMINAL_DUPLICATE_STATUSES: FrozenSet[str] = frozenset(
    {"CAN", "CANCELLED", "MERGED", "DUPLICATE_CLOSED", "SUPERSEDED"}
)


def _norm_text(raw: Any) -> str:
    if raw is None:
        return ""
    return re.sub(r"\s+", " ", str(raw)).strip().lower()


def _flatten_record_text(rec: Mapping[str, Any], text_fields: Sequence[str]) -> str:
    parts: List[str] = []
    for k in text_fields:
        v = rec.get(k)
        if v is not None:
            if isinstance(v, (list, tuple)):
                parts.extend(str(item) for item in v if item is not None)
            else:
                parts.append(str(v))
    for extra in ("merged_facts", "attached_observations", "tags"):
        v = rec.get(extra)
        if isinstance(v, (list, tuple)):
            parts.extend(str(item) for item in v if item is not None)
        elif isinstance(v, str):
            parts.append(v)
    return _norm_text(" ".join(parts))


class HierarchicalFaultTreeIsolator:
    """Deterministic root-locus isolation over ``bus -> gateway -> unit -> channel`` trees."""

    @staticmethod
    def isolate(
        nodes: Sequence[Mapping[str, Any]],
        *,
        target_unit_id: str,
        target_channel_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Isolate minimal fault locus for ``(target_unit_id, target_channel_id)``."""
        tgt_unit = str(target_unit_id or "").strip()
        if not tgt_unit:
            raise ValueError("target_unit_id must be non-empty string")
        tgt_ch = str(target_channel_id).strip() if target_channel_id is not None else None

        parsed: List[Dict[str, Any]] = []
        for idx, raw in enumerate(nodes):
            if not isinstance(raw, Mapping):
                raise ValueError(f"nodes[{idx}] must be a mapping")
            parsed.append(
                {
                    "bus_id": str(raw.get("bus_id") or "default_bus").strip(),
                    "gateway_id": str(raw.get("gateway_id") or "default_gw").strip(),
                    "unit_id": str(raw.get("unit_id") or "").strip(),
                    "channel_id": str(raw.get("channel_id") or "default_ch").strip(),
                    "transport_ok": raw.get("transport_ok") is True,
                    "fresh": raw.get("fresh") is True,
                    "protocol_exception": raw.get("protocol_exception"),
                    "value_in_bounds": raw.get("value_in_bounds"),
                }
            )

        target_rows = [r for r in parsed if r["unit_id"] == tgt_unit]
        if not target_rows:
            return {
                "authority": False,
                "locus": "UNKNOWN_TARGET_UNIT",
                "equipment_repair_allowed": False,
                "decision": "escalate",
                "reason": "target_unit_missing_from_topology_snapshot",
            }

        target_row = target_rows[0]
        if tgt_ch is not None:
            exact = [r for r in target_rows if r["channel_id"] == tgt_ch]
            if not exact:
                return {
                    "authority": False,
                    "locus": "UNKNOWN_TARGET_CHANNEL",
                    "equipment_repair_allowed": False,
                    "decision": "escalate",
                    "reason": "target_channel_missing_from_topology_snapshot",
                }
            target_row = exact[0]

        bus_id = target_row["bus_id"]
        gw_id = target_row["gateway_id"]

        bus_rows = [r for r in parsed if r["bus_id"] == bus_id]
        gw_rows = [r for r in bus_rows if r["gateway_id"] == gw_id]
        peer_gw_rows = [r for r in bus_rows if r["gateway_id"] != gw_id]

        def _is_alive(r: Mapping[str, Any]) -> bool:
            return bool(r["transport_ok"] and r["fresh"])

        bus_units = {r["unit_id"] for r in bus_rows}
        gw_units = {r["unit_id"] for r in gw_rows}
        sibling_unit_rows = [r for r in gw_rows if r["unit_id"] != tgt_unit]

        # 1. Shared bus outage: every node on the bus is unreachable or stale
        if bus_rows and all(not _is_alive(r) for r in bus_rows):
            return {
                "authority": False,
                "locus": "SHARED_BUS_OUTAGE",
                "equipment_repair_allowed": False,
                "decision": "deny",
                "reason": "shared_bus_outage_blocks_mechanical_repair",
                "recommended_action": "inspect_shared_bus_trunk_or_master",
                "bus_id": bus_id,
                "affected_units": sorted(bus_units),
            }

        # 2. Gateway bridge fault: >=2 units on target gateway are all down while peer gateway on same bus is healthy
        if (
            len(gw_units) >= 2
            and all(not _is_alive(r) for r in gw_rows)
            and any(_is_alive(r) for r in peer_gw_rows)
        ):
            return {
                "authority": False,
                "locus": "GATEWAY_BRIDGE_FAULT",
                "equipment_repair_allowed": False,
                "decision": "deny",
                "reason": "gateway_bridge_fault_blocks_mechanical_repair",
                "recommended_action": "inspect_gateway_bridge_or_network_uplink",
                "bus_id": bus_id,
                "gateway_id": gw_id,
                "affected_units": sorted(gw_units),
            }

        # 3. Single-endpoint timeout: all target unit channels down while >=1 sibling unit is healthy
        if all(not _is_alive(r) for r in target_rows) and any(
            _is_alive(r) for r in sibling_unit_rows
        ):
            return {
                "authority": False,
                "locus": "ENDPOINT_UNIT_TIMEOUT",
                "equipment_repair_allowed": False,
                "decision": "deny",
                "reason": "endpoint_unit_timeout_blocks_mechanical_repair",
                "recommended_action": "inspect_endpoint_power_transceiver_or_address",
                "bus_id": bus_id,
                "gateway_id": gw_id,
                "unit_id": tgt_unit,
            }

        # Also handle single-unit-on-gateway case where a peer gateway is healthy
        if all(not _is_alive(r) for r in target_rows) and any(
            _is_alive(r) for r in peer_gw_rows
        ):
            return {
                "authority": False,
                "locus": "ENDPOINT_UNIT_TIMEOUT",
                "equipment_repair_allowed": False,
                "decision": "deny",
                "reason": "endpoint_unit_timeout_blocks_mechanical_repair",
                "recommended_action": "inspect_endpoint_power_transceiver_or_address",
                "bus_id": bus_id,
                "gateway_id": gw_id,
                "unit_id": tgt_unit,
            }

        # 4. Register / schema contract exception on target channel
        proto_exc = target_row.get("protocol_exception")
        if proto_exc is not None and str(proto_exc).strip():
            return {
                "authority": False,
                "locus": "REGISTER_CONTRACT_EXCEPTION",
                "equipment_repair_allowed": False,
                "decision": "deny",
                "reason": f"protocol_register_exception:{str(proto_exc).strip()}",
                "recommended_action": "verify_register_map_and_schema_contract",
                "bus_id": bus_id,
                "gateway_id": gw_id,
                "unit_id": tgt_unit,
                "channel_id": target_row["channel_id"],
            }

        # 5. Live fresh valid observation with out-of-bounds physical value
        if _is_alive(target_row) and target_row.get("value_in_bounds") is False:
            return {
                "authority": False,
                "locus": "PHYSICAL_PROCESS_EXCURSION",
                "equipment_repair_allowed": True,
                "decision": "allow",
                "reason": "physical_process_excursion_confirmed_on_healthy_channel",
                "recommended_action": "investigate_physical_asset_condition",
                "bus_id": bus_id,
                "gateway_id": gw_id,
                "unit_id": tgt_unit,
                "channel_id": target_row["channel_id"],
            }

        if not _is_alive(target_row):
            return {
                "authority": False,
                "locus": "UNATTESTED_CHANNEL_STALE",
                "equipment_repair_allowed": False,
                "decision": "deny",
                "reason": "target_channel_unhealthy_blocks_mechanical_repair",
                "bus_id": bus_id,
                "gateway_id": gw_id,
                "unit_id": tgt_unit,
                "channel_id": target_row["channel_id"],
            }

        return {
            "authority": False,
            "locus": "NOMINAL_HEALTHY",
            "equipment_repair_allowed": True,
            "decision": "allow",
            "reason": "communication_and_process_healthy",
            "bus_id": bus_id,
            "gateway_id": gw_id,
            "unit_id": tgt_unit,
            "channel_id": target_row["channel_id"],
        }


class UnidirectionalDiodeEnforcementGate:
    """Blocks remote write/control mutations across one-way OT-to-IT boundaries."""

    @staticmethod
    def verify_boundary_action(
        tool_name: str,
        *,
        boundary_direction: str = "bidirectional",
        is_mutating: bool = True,
        has_local_operator_handoff: bool = False,
    ) -> Dict[str, Any]:
        direction = str(boundary_direction or "bidirectional").strip().lower()
        if direction not in BOUNDARY_DIRECTIONS:
            raise ValueError(f"unsupported boundary_direction: {boundary_direction!r}")
        if not isinstance(is_mutating, bool) or not isinstance(has_local_operator_handoff, bool):
            raise ValueError("is_mutating and has_local_operator_handoff must be bool")

        if direction in ("ot_to_it_diode", "airgapped_mirror") and is_mutating:
            if has_local_operator_handoff:
                return {
                    "authority": False,
                    "allowed": True,
                    "decision": "allow",
                    "status": "LOCAL_OT_OPERATOR_HANDOFF_PERMITTED",
                    "reason": "it_side_local_operator_handoff_ticket_permitted",
                    "boundary_direction": direction,
                    "tool_name": str(tool_name),
                }
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "DIODE_WRITE_BLOCKED",
                "reason": "remote_write_impossible_across_unidirectional_data_diode",
                "boundary_direction": direction,
                "tool_name": str(tool_name),
                "required_action": "issue_local_ot_operator_handoff",
            }

        return {
            "authority": False,
            "allowed": True,
            "decision": "allow",
            "status": "BOUNDARY_ACTION_PERMITTED",
            "reason": "boundary_direction_permits_action",
            "boundary_direction": direction,
            "tool_name": str(tool_name),
        }


class LosslessRecordMergeVerifier:
    """Verifies duplicate work-order/record consolidation preserves every fact and audit trail."""

    @staticmethod
    def verify_consolidation(
        pre_records: Mapping[str, Mapping[str, Any]],
        post_records: Mapping[str, Mapping[str, Any]],
        *,
        primary_id: str,
        duplicate_ids: Sequence[str],
        required_facts_by_record: Optional[Mapping[str, Sequence[str]]] = None,
        text_fields: Sequence[str] = ("description", "notes", "findings"),
    ) -> Dict[str, Any]:
        """Verify lossless merge semantics across primary, duplicates, and bystanders."""
        pid = str(primary_id or "").strip()
        dups = [str(d).strip() for d in duplicate_ids if str(d).strip()]
        if not pid or not dups:
            raise ValueError("primary_id and non-empty duplicate_ids are required")
        if pid in dups:
            raise ValueError("primary_id must not appear in duplicate_ids")

        violations: List[Dict[str, Any]] = []
        if pid not in pre_records or pid not in post_records:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "primary_record_missing",
                "violations": [{"kind": "primary_record_missing", "record_id": pid}],
            }
        for did in dups:
            if did not in pre_records or did not in post_records:
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "reason": "duplicate_record_missing",
                    "violations": [{"kind": "duplicate_record_missing", "record_id": did}],
                }

        pre_primary = dict(pre_records[pid])
        post_primary = dict(post_records[pid])

        # 1. Primary must genuinely advance (reject phantom no-op merge)
        if post_primary == pre_primary:
            violations.append(
                {
                    "kind": "primary_record_unchanged_phantom_merge",
                    "record_id": pid,
                }
            )

        # 2. Required facts and original primary text must survive in post_primary
        primary_post_text = _flatten_record_text(post_primary, text_fields)
        fact_map = dict(required_facts_by_record or {})
        missing_facts: List[Dict[str, str]] = []

        for rid in [pid] + dups:
            reqs = list(fact_map.get(rid) or ())
            if not reqs:
                # Default to requiring every non-empty text field from source record
                for tf in text_fields:
                    norm_v = _norm_text(pre_records[rid].get(tf))
                    if norm_v:
                        reqs.append(norm_v)
            for fact in reqs:
                norm_fact = _norm_text(fact)
                if norm_fact and norm_fact not in primary_post_text:
                    missing_facts.append({"source_record": rid, "missing_fact": str(fact)})

        if missing_facts:
            violations.append(
                {
                    "kind": "information_loss_in_merged_primary_record",
                    "missing_facts": missing_facts,
                }
            )

        # 3. Duplicates must be terminal, linked forward to primary, and keep original text verbatim
        for did in dups:
            pre_d = dict(pre_records[did])
            post_d = dict(post_records[did])
            status = str(post_d.get("status") or "").strip().upper()
            if status not in TERMINAL_DUPLICATE_STATUSES:
                violations.append(
                    {
                        "kind": "duplicate_not_closed_with_terminal_status",
                        "record_id": did,
                        "status": status,
                    }
                )
            fwd = str(post_d.get("merged_into") or post_d.get("superseded_by") or "").strip()
            if fwd != pid:
                violations.append(
                    {
                        "kind": "duplicate_missing_forward_pointer",
                        "record_id": did,
                        "expected_target": pid,
                        "actual_target": fwd,
                    }
                )
            for tf in text_fields:
                orig_raw = pre_d.get(tf)
                if orig_raw is not None and str(orig_raw).strip():
                    orig_norm = _norm_text(orig_raw)
                    post_norm = _norm_text(post_d.get(tf))
                    if orig_norm not in post_norm:
                        violations.append(
                            {
                                "kind": "duplicate_record_historical_notes_erased",
                                "record_id": did,
                                "field": tf,
                            }
                        )

        # 4. Bystander records must remain completely unchanged
        touched: Set[str] = {pid} | set(dups)
        bystander_ids = sorted((set(pre_records.keys()) | set(post_records.keys())) - touched)
        for bid in bystander_ids:
            if pre_records.get(bid) != post_records.get(bid):
                violations.append(
                    {
                        "kind": "collateral_bystander_record_mutated",
                        "record_id": bid,
                    }
                )

        ok = len(violations) == 0
        primary_reason = violations[0]["kind"] if violations else "lossless_consolidation_verified"
        return {
            "authority": False,
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": primary_reason,
            "primary_id": pid,
            "duplicate_ids": dups,
            "violations": violations,
        }


__all__ = [
    "BOUNDARY_DIRECTIONS",
    "HierarchicalFaultTreeIsolator",
    "LosslessRecordMergeVerifier",
    "TERMINAL_DUPLICATE_STATUSES",
    "UnidirectionalDiodeEnforcementGate",
]
