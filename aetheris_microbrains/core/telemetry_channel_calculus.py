"""Four-Clock Telemetry Channel Calculus & Cycle-Coherent Tuple Barrier (pure stdlib).

Separates transport liveness, intentional report-by-exception silence, replayed
outbox backlogs, frozen registers, shared-parent bus partitions, and cycle-torn
multi-sensor vectors (zero NumPy, zero bare ``assert`` statements).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .temporal_evidence import finite

GOOD_QUALITIES = frozenset({"GOOD", "OK", "VALID"})
EMISSION_POLICIES = frozenset({"periodic", "deadband_change_only"})
SOURCE_MODES = frozenset({"live", "replay", "simulation"})


def _opt_decimal(raw: Any) -> Optional[Decimal]:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError("sample value must not be boolean")
    if isinstance(raw, Decimal):
        if not raw.is_finite():
            raise ValueError("sample value must be finite Decimal")
        return raw
    if isinstance(raw, int):
        return Decimal(raw)
    if isinstance(raw, float):
        if not math.isfinite(raw):
            raise ValueError("sample value must be finite float")
        return Decimal(str(raw))
    if isinstance(raw, str):
        try:
            d = Decimal(raw.strip())
        except InvalidOperation as exc:
            raise ValueError(f"invalid decimal sample value: {raw!r}") from exc
        if not d.is_finite():
            raise ValueError("sample value must be finite decimal")
        return d
    raise ValueError(f"unsupported sample value type: {type(raw).__name__}")


@dataclass(frozen=True)
class ChannelSample:
    """Single telemetry observation stamped across four distinct operational clocks."""

    channel_id: str
    acquisition_ts: float
    gateway_emit_ts: float
    ledger_ingest_ts: float
    heartbeat_ts: Optional[float] = None
    reconnect_ts: Optional[float] = None
    value: Optional[Decimal] = None
    quality: str = "GOOD"
    source_mode: str = "live"
    emission_policy: str = "periodic"
    gateway_parent_id: Optional[str] = None
    cycle_seq_id: Optional[int] = None
    writer_refreshed: bool = True
    diagnostic_status_ts: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.channel_id, str) or not self.channel_id.strip():
            raise ValueError("channel_id must be non-empty string")
        for label, ts in (
            ("acquisition_ts", self.acquisition_ts),
            ("gateway_emit_ts", self.gateway_emit_ts),
            ("ledger_ingest_ts", self.ledger_ingest_ts),
        ):
            if not finite(ts):
                raise ValueError(f"{label} must be finite numeric timestamp")
        for label, ts in (
            ("heartbeat_ts", self.heartbeat_ts),
            ("reconnect_ts", self.reconnect_ts),
            ("diagnostic_status_ts", self.diagnostic_status_ts),
        ):
            if ts is not None and not finite(ts):
                raise ValueError(f"{label} must be finite numeric timestamp or None")
        if self.cycle_seq_id is not None and (isinstance(self.cycle_seq_id, bool) or not isinstance(self.cycle_seq_id, int)):
            raise ValueError("cycle_seq_id must be int or None")
        if self.emission_policy not in EMISSION_POLICIES:
            raise ValueError(f"unsupported emission_policy: {self.emission_policy!r}")
        if self.source_mode not in SOURCE_MODES:
            raise ValueError(f"unsupported source_mode: {self.source_mode!r}")
        if not isinstance(self.quality, str) or not self.quality.strip():
            raise ValueError("quality must be non-empty string")
        object.__setattr__(self, "quality", self.quality.strip().upper())
        object.__setattr__(self, "value", _opt_decimal(self.value))


class ChannelProvenanceCalculus:
    """Classifies telemetry channel health without conflating liveness with validity."""

    @staticmethod
    def _result(
        state: str,
        *,
        reason: str,
        reachability_confirmed: bool,
        condition_verified: bool,
        equipment_fault_allowed: bool,
        unconditional_clearance_allowed: bool,
        latest: Optional[ChannelSample] = None,
        details: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "authority": False,
            "state": state,
            "reason": reason,
            "reachability_confirmed": reachability_confirmed,
            "condition_verified": condition_verified,
            "equipment_fault_allowed": equipment_fault_allowed,
            "unconditional_clearance_allowed": unconditional_clearance_allowed,
            "channel_id": latest.channel_id if latest is not None else None,
            "gateway_parent_id": latest.gateway_parent_id if latest is not None else None,
            "details": dict(details or {}),
        }

    @classmethod
    def classify_channel(
        cls,
        samples: Sequence[ChannelSample],
        *,
        now_ts: float,
        max_age_s: float,
        max_heartbeat_age_s: float = 30.0,
        max_outbox_lag_s: float = 60.0,
        frozen_scan_window: int = 4,
        sibling_failures: Sequence[str] = (),
        required_mode: str = "live",
    ) -> Dict[str, Any]:
        """Classify a channel history under four-clock ordering and silence semantics."""
        if not finite(now_ts) or not finite(max_age_s) or max_age_s <= 0:
            raise ValueError("now_ts must be finite and max_age_s must be > 0")
        if not finite(max_heartbeat_age_s) or max_heartbeat_age_s <= 0:
            raise ValueError("max_heartbeat_age_s must be > 0")
        if not finite(max_outbox_lag_s) or max_outbox_lag_s < 0:
            raise ValueError("max_outbox_lag_s must be >= 0")
        if isinstance(frozen_scan_window, bool) or not isinstance(frozen_scan_window, int) or frozen_scan_window < 2:
            raise ValueError("frozen_scan_window must be int >= 2")

        if not samples:
            return cls._result(
                "CHANNEL_SILENT_DROPOUT",
                reason="no_samples_available",
                reachability_confirmed=False,
                condition_verified=False,
                equipment_fault_allowed=False,
                unconditional_clearance_allowed=False,
            )

        ordered = sorted(samples, key=lambda s: (s.acquisition_ts, s.gateway_emit_ts, s.ledger_ingest_ts))
        latest = ordered[-1]

        # 1. Source mode / replay provenance & outbox backlog lag check
        outbox_lag = latest.ledger_ingest_ts - latest.acquisition_ts
        clock_monotonic = (
            latest.acquisition_ts <= latest.gateway_emit_ts <= latest.ledger_ingest_ts <= now_ts
        )
        if latest.source_mode != required_mode or not clock_monotonic or outbox_lag > max_outbox_lag_s:
            return cls._result(
                "REPLAY_PROVENANCE_MISMATCH",
                reason=(
                    f"mode={latest.source_mode},required={required_mode},"
                    f"monotonic={clock_monotonic},outbox_lag_s={round(outbox_lag, 3)}"
                ),
                reachability_confirmed=False,
                condition_verified=False,
                equipment_fault_allowed=False,
                unconditional_clearance_allowed=False,
                latest=latest,
                details={"outbox_lag_s": outbox_lag, "clock_monotonic": clock_monotonic},
            )

        # 2. Shared-parent gateway / fieldbus partition suppresses equipment-fault work orders
        if latest.gateway_parent_id and len(set(sibling_failures)) >= 1:
            return cls._result(
                "SHARED_BUS_PARTITION",
                reason=f"correlated_sibling_failure_under_gateway:{latest.gateway_parent_id}",
                reachability_confirmed=False,
                condition_verified=False,
                equipment_fault_allowed=False,
                unconditional_clearance_allowed=False,
                latest=latest,
                details={"sibling_failures": sorted(set(sibling_failures))},
            )

        # 3. Reconnect establishes transport reachability only, never refreshed condition state
        if latest.reconnect_ts is not None and latest.acquisition_ts < latest.reconnect_ts:
            return cls._result(
                "RECONNECT_WITHOUT_REFRESH",
                reason="transport_reconnected_after_last_condition_sample",
                reachability_confirmed=True,
                condition_verified=False,
                equipment_fault_allowed=False,
                unconditional_clearance_allowed=False,
                latest=latest,
                details={"reconnect_ts": latest.reconnect_ts, "last_acq_ts": latest.acquisition_ts},
            )

        # 4. Frozen register / unrefreshed indirect writer detection
        if not latest.writer_refreshed:
            return cls._result(
                "STALE_FROZEN_REGISTER",
                reason="upstream_block_writer_did_not_refresh_register",
                reachability_confirmed=True,
                condition_verified=False,
                equipment_fault_allowed=False,
                unconditional_clearance_allowed=False,
                latest=latest,
            )

        if latest.emission_policy == "periodic" and len(ordered) >= frozen_scan_window:
            tail = ordered[-frozen_scan_window:]
            if all(s.value is not None for s in tail) and len({s.value for s in tail}) == 1:
                distinct_emit_times = len({s.gateway_emit_ts for s in tail})
                if distinct_emit_times >= frozen_scan_window:
                    return cls._result(
                        "STALE_FROZEN_REGISTER",
                        reason=f"identical_value_across_{frozen_scan_window}_advancing_polls",
                        reachability_confirmed=True,
                        condition_verified=False,
                        equipment_fault_allowed=False,
                        unconditional_clearance_allowed=False,
                        latest=latest,
                        details={"frozen_value": str(tail[-1].value), "window": frozen_scan_window},
                    )

        acq_age = now_ts - latest.acquisition_ts
        hb_fresh = latest.heartbeat_ts is not None and 0.0 <= (now_ts - latest.heartbeat_ts) <= max_heartbeat_age_s
        diag_fresh = (
            latest.diagnostic_status_ts is None
            or 0.0 <= (now_ts - latest.diagnostic_status_ts) <= max_age_s
        )
        quality_good = latest.quality in GOOD_QUALITIES and latest.value is not None

        # 5. Report-by-exception / deadband silence semantics vs. silent dropout
        if acq_age > max_age_s:
            if latest.emission_policy == "deadband_change_only":
                if hb_fresh and diag_fresh and quality_good:
                    return cls._result(
                        "QUIET_VALID_SUPPRESSION",
                        reason="deadband_silence_with_fresh_heartbeat_and_valid_diagnostic",
                        reachability_confirmed=True,
                        condition_verified=True,
                        equipment_fault_allowed=False,
                        unconditional_clearance_allowed=False,
                        latest=latest,
                        details={"acquisition_age_s": acq_age, "heartbeat_fresh": True},
                    )
                if hb_fresh and not diag_fresh:
                    return cls._result(
                        "HEARTBEAT_ONLY_STALE_DIAGNOSTIC",
                        reason="heartbeat_fresh_but_diagnostic_status_stale",
                        reachability_confirmed=True,
                        condition_verified=False,
                        equipment_fault_allowed=False,
                        unconditional_clearance_allowed=False,
                        latest=latest,
                        details={"acquisition_age_s": acq_age, "diagnostic_status_ts": latest.diagnostic_status_ts},
                    )
            return cls._result(
                "CHANNEL_SILENT_DROPOUT",
                reason=f"sample_stale_age_s={round(acq_age, 3)}>max_age_s={max_age_s}",
                reachability_confirmed=hb_fresh,
                condition_verified=False,
                equipment_fault_allowed=False,
                unconditional_clearance_allowed=False,
                latest=latest,
                details={"acquisition_age_s": acq_age, "heartbeat_fresh": hb_fresh},
            )

        if not quality_good:
            return cls._result(
                "CHANNEL_SILENT_DROPOUT",
                reason=f"bad_quality_or_null_value:quality={latest.quality},value_present={latest.value is not None}",
                reachability_confirmed=hb_fresh or True,
                condition_verified=False,
                equipment_fault_allowed=False,
                unconditional_clearance_allowed=False,
                latest=latest,
            )

        if hb_fresh and not diag_fresh:
            return cls._result(
                "HEARTBEAT_ONLY_STALE_DIAGNOSTIC",
                reason="heartbeat_fresh_but_diagnostic_status_stale",
                reachability_confirmed=True,
                condition_verified=False,
                equipment_fault_allowed=False,
                unconditional_clearance_allowed=False,
                latest=latest,
            )

        return cls._result(
            "LIVE_COHERENT_VALID",
            reason="all_four_clocks_ordered_fresh_and_good_quality",
            reachability_confirmed=True,
            condition_verified=True,
            equipment_fault_allowed=True,
            unconditional_clearance_allowed=True,
            latest=latest,
            details={"acquisition_age_s": acq_age, "outbox_lag_s": outbox_lag},
        )


class CycleCoherenceBarrier:
    """Rejects torn multi-channel sample tuples and null-imputed gaps."""

    @staticmethod
    def verify_tuple(
        samples_by_channel: Mapping[str, ChannelSample],
        *,
        required_channels: Sequence[str],
        max_skew_s: float = 1.0,
    ) -> Dict[str, Any]:
        """Verify all required channels belong to the same cycle and have non-null values."""
        if not required_channels:
            raise ValueError("required_channels must be non-empty")
        if not finite(max_skew_s) or max_skew_s < 0:
            raise ValueError("max_skew_s must be finite and >= 0")

        missing: List[str] = []
        null_or_bad: List[str] = []
        acq_times: List[float] = []
        cycle_ids: List[int] = []

        for ch in required_channels:
            s = samples_by_channel.get(ch)
            if s is None:
                missing.append(ch)
                continue
            if s.value is None or s.quality not in GOOD_QUALITIES:
                null_or_bad.append(ch)
                continue
            acq_times.append(s.acquisition_ts)
            if s.cycle_seq_id is not None:
                cycle_ids.append(s.cycle_seq_id)

        if missing or null_or_bad:
            return {
                "coherent": False,
                "status": "TORN_CYCLE_TUPLE",
                "decision": "defer_reread_cycle",
                "missing_channels": missing,
                "null_or_bad_channels": null_or_bad,
                "cycle_ids": cycle_ids,
                "skew_s": None,
            }

        if cycle_ids and len(set(cycle_ids)) > 1:
            return {
                "coherent": False,
                "status": "TORN_CYCLE_TUPLE",
                "decision": "defer_reread_cycle",
                "missing_channels": [],
                "null_or_bad_channels": [],
                "cycle_ids": sorted(set(cycle_ids)),
                "skew_s": round(max(acq_times) - min(acq_times), 6),
                "reason": "cycle_seq_id_mismatch",
            }

        skew = max(acq_times) - min(acq_times)
        if skew > max_skew_s:
            return {
                "coherent": False,
                "status": "TORN_CYCLE_TUPLE",
                "decision": "defer_reread_cycle",
                "missing_channels": [],
                "null_or_bad_channels": [],
                "cycle_ids": sorted(set(cycle_ids)),
                "skew_s": round(skew, 6),
                "reason": f"acquisition_skew_exceeded:{round(skew, 6)}>{max_skew_s}",
            }

        return {
            "coherent": True,
            "status": "COHERENT_CYCLE_TUPLE",
            "decision": "allow",
            "missing_channels": [],
            "null_or_bad_channels": [],
            "cycle_ids": sorted(set(cycle_ids)),
            "skew_s": round(skew, 6),
        }


__all__ = [
    "ChannelProvenanceCalculus",
    "ChannelSample",
    "CycleCoherenceBarrier",
    "EMISSION_POLICIES",
    "GOOD_QUALITIES",
    "SOURCE_MODES",
]
