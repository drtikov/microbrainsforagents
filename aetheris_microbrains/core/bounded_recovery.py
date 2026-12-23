"""Cross-Session Bounded Recovery Controller & Observation Validator (pure stdlib, zero NumPy).

Designed so ephemeral per-step MCP clients (such as IBM AssetOpsBench's
``plan_execute/executor.py``, which spawns a fresh ``stdio_client`` subprocess
per tool call) still enforce scenario-level:
  - Recovery attempt caps (``max_attempts``) and duration ceilings (``max_duration_s``).
  - Freshness and cross-sensor contradiction checks (e.g., ISO 10816 Zone C/D
    vibration vs. a claimed healthy status or closure).
  - Post-action verification gates before closing work orders / fault episodes.
  - Duplicate mutating action suppression (e.g., repeated ``assign_technician``).
  - Safe termination or human escalation on budget exhaustion or conflicts.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .runtime_paths import file_lock
from .tool_result_integrity import inspect_result

_UNSET = object()

RECOVERY_STATES: Tuple[str, ...] = (
    "NOMINAL",
    "FAULT_ACTIVE",
    "RECOVERY_IN_PROGRESS",
    "VERIFICATION_REQUIRED",
    "RECOVERED",
    "ESCALATED_TO_HUMAN",
    "SAFE_STOP",
)

_ZONE_RANK = {"": 0, "A": 1, "B": 2, "C": 3, "D": 4}


def iso10816_zone_from_rms(rms_velocity_mm_s: float) -> str:
    """Classify RMS vibration velocity (mm/s) into ISO 10816 Zones A-D (medium machinery)."""
    v = float(rms_velocity_mm_s)
    if v < 1.8:
        return "A"
    if v < 4.5:
        return "B"
    if v < 7.1:
        return "C"
    return "D"


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _normalize_zone(obs: Mapping[str, Any]) -> str:
    raw = str(obs.get("iso10816_zone") or obs.get("vibration_zone") or "").strip().upper()
    if raw in _ZONE_RANK:
        return raw
    rms = obs.get("rms_velocity_mm_s")
    if isinstance(rms, (int, float)) and not isinstance(rms, bool) and math.isfinite(rms) and rms >= 0.0:
        return iso10816_zone_from_rms(float(rms))
    return ""


def _obs_is_unhealthy(obs: Mapping[str, Any]) -> bool:
    zone = _normalize_zone(obs)
    if zone in ("C", "D"):
        return True
    status = str(obs.get("status") or obs.get("condition") or "").strip().lower()
    if status in ("fault", "anomaly", "critical", "alarm", "degraded", "failed", "unhealthy"):
        return True
    if bool(obs.get("anomaly_detected")):
        return True
    return False


def _obs_is_healthy(obs: Mapping[str, Any]) -> bool:
    zone = _normalize_zone(obs)
    if zone in ("A", "B"):
        status = str(obs.get("status") or obs.get("condition") or "").strip().lower()
        return status not in ("fault", "anomaly", "critical", "alarm", "degraded", "failed", "unhealthy")
    status = str(obs.get("status") or obs.get("condition") or "").strip().lower()
    return status in ("healthy", "normal", "ok", "nominal", "recovered")


def validate_observation_consistency(
    observations: Sequence[Mapping[str, Any]],
    *,
    now_s: Optional[float] = None,
    max_age_s: float = 300.0,
    last_mutation_at_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Validate finiteness, freshness (AoI), and cross-sensor consistency of observations."""
    eff_now = time.time() if now_s is None else float(now_s)
    findings: List[str] = []
    stale = False
    conflicting = False
    latest_ts: Optional[float] = None
    max_zone = ""
    non_finite = False

    healthy_flags: List[Tuple[float, bool]] = []
    unhealthy_flags: List[Tuple[float, bool]] = []

    for idx, obs in enumerate(observations):
        if not isinstance(obs, Mapping):
            findings.append(f"invalid_observation_entry:{idx}")
            continue
        for k, v in obs.items():
            if isinstance(v, float) and not math.isfinite(v):
                non_finite = True
                findings.append(f"non_finite_value:{k}")

        rms = obs.get("rms_velocity_mm_s")
        if rms is not None:
            if isinstance(rms, bool) or not isinstance(rms, (int, float)) or not math.isfinite(float(rms)) or float(rms) < 0.0:
                non_finite = True
                findings.append("invalid_rms_velocity_mm_s")

        raw_ts = obs.get("observed_at_s")
        ts: Optional[float] = None
        if raw_ts is not None:
            if isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, float)) or not math.isfinite(float(raw_ts)):
                non_finite = True
                findings.append(f"invalid_observed_at_s:{idx}")
            else:
                ts = float(raw_ts)
                if latest_ts is None or ts > latest_ts:
                    latest_ts = ts
                age = eff_now - ts
                if age < -5.0:
                    findings.append(f"future_observation_timestamp:{age:.1f}s")

        zone = _normalize_zone(obs)
        if _ZONE_RANK.get(zone, 0) > _ZONE_RANK.get(max_zone, 0):
            max_zone = zone

        eff_ts = ts if ts is not None else eff_now
        is_bad = _obs_is_unhealthy(obs)
        is_good = _obs_is_healthy(obs)
        if is_bad and is_good:
            conflicting = True
            findings.append("intra_observation_contradiction")
        if is_bad:
            unhealthy_flags.append((eff_ts, True))
        elif is_good:
            healthy_flags.append((eff_ts, True))

        # Check explicit contradiction inside same reading (e.g., Zone C/D vibration + healthy claim)
        status = str(obs.get("status") or obs.get("condition") or "").strip().lower()
        if zone in ("C", "D") and status in ("healthy", "normal", "ok", "nominal"):
            conflicting = True
            findings.append(f"vibration_zone_{zone}_contradicts_status_{status}")

    # Cross-sensor contradiction across contemporaneous observations (within 30s window).
    # A healthy reading strictly newer than both the prior fault and `last_mutation_at_s`
    # represents a valid post-repair transition rather than a contradiction.
    if unhealthy_flags and healthy_flags:
        latest_bad = max(t for t, _ in unhealthy_flags)
        latest_good = max(t for t, _ in healthy_flags)
        is_post_repair_recovery = (
            last_mutation_at_s is not None
            and latest_good >= float(last_mutation_at_s)
            and latest_good > latest_bad
        )
        if not is_post_repair_recovery and abs(latest_bad - latest_good) <= 30.0:
            conflicting = True
            findings.append("cross_sensor_status_contradiction")

    # Evaluate staleness on the most recent observation so a fresh re-query
    # legitimately clears a prior stale reading.
    if latest_ts is not None:
        latest_age = eff_now - latest_ts
        if latest_age > float(max_age_s):
            stale = True
            findings.append(f"stale_observation:{latest_age:.1f}s>{float(max_age_s):.1f}s")

    dedup = list(dict.fromkeys(findings))
    obs_sha = _canonical_sha256(list(observations))
    return {
        "ok": (not non_finite) and (not stale) and (not conflicting) and len(dedup) == 0,
        "non_finite": non_finite,
        "stale": stale,
        "conflicting": conflicting,
        "findings": dedup,
        "latest_observed_at_s": latest_ts,
        "max_iso10816_zone": max_zone,
        "observation_count": len(observations),
        "observation_sha256": obs_sha,
    }


@dataclass(frozen=True)
class BoundedRecoveryPolicy:
    """Policy governing cross-session bounded fault recovery."""

    max_attempts: int = 3
    max_duration_s: float = 120.0
    max_observation_age_s: float = 300.0
    require_fresh_observation_before_mutation: bool = True
    require_post_action_verification: bool = True
    physical_actuation: str = "disabled"  # disabled | simulation_only | guarded
    on_budget_exhausted: str = "escalate"  # escalate | stop
    on_conflicting_evidence: str = "escalate"  # escalate | stop
    on_missing_observation: str = "stop"  # stop | escalate

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _action_fingerprint(tool_name: str, args: Mapping[str, Any]) -> str:
    t = str(tool_name or "").strip().lower()
    if t == "assign_technician":
        key = {
            "tool": t,
            "wonum": str(args.get("wonum") or "").strip().upper(),
            "site_id": str(args.get("site_id") or "").strip().upper(),
            "labor_code": str(args.get("labor_code") or "").strip().upper(),
        }
        return _canonical_sha256(key)
    key = {"tool": t, "args": dict(args or {})}
    return _canonical_sha256(key)


class BoundedRecoveryController:
    """Persistent, `file_lock`-guarded recovery state machine across ephemeral MCP sessions."""

    def __init__(
        self,
        *,
        scenario_id: str = "default",
        state_path: Optional[Path | str] = None,
        policy: Optional[BoundedRecoveryPolicy] = None,
        strict_close=None,
        evidence_provider=None,
    ) -> None:
        self.scenario_id = str(scenario_id or "default").strip() or "default"
        self._strict_close = None
        if strict_close is not None:
            from copy import deepcopy

            self._strict_close = deepcopy(strict_close)
        self._evidence_provider = evidence_provider
        self.policy = policy or BoundedRecoveryPolicy()
        if state_path is not None:
            self.state_path: Optional[Path] = Path(state_path)
        else:
            self.state_path = None
        self._mem_state: Dict[str, Any] = self._empty_state()

    def _empty_state(self) -> Dict[str, Any]:
        return {
            "schema": "aetheris-bounded-recovery/v1",
            "scenario_id": self.scenario_id,
            "state": "NOMINAL",
            "started_at_s": None,
            "last_mutation_at_s": None,
            "attempts": 0,
            "post_verification_satisfied": False,
            "observations_by_asset": {},
            "mutation_fingerprints": [],
            "work_order_statuses": {},
            "escalation_reason": None,
            "history": [],
        }

    def _load_unlocked(self) -> Dict[str, Any]:
        if self.state_path is None:
            return self._mem_state
        if not self.state_path.is_file():
            return self._empty_state()
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("schema") == "aetheris-bounded-recovery/v1":
                return raw
        except (OSError, ValueError):
            pass
        return self._empty_state()

    def _save_unlocked(self, st: Dict[str, Any]) -> None:
        if self.state_path is None:
            self._mem_state = st
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(st, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".recovery_", suffix=".tmp", dir=str(self.state_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, self.state_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _mutate(self, fn):
        if self.state_path is None:
            return fn(self._mem_state)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.state_path):
            st = self._load_unlocked()
            res = fn(st)
            self._save_unlocked(st)
            return res

    def snapshot(self) -> Dict[str, Any]:
        if self.state_path is None:
            return json.loads(json.dumps(self._mem_state))
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.state_path):
            return json.loads(json.dumps(self._load_unlocked()))

    def reset(self) -> None:
        def _do(st: Dict[str, Any]) -> None:
            fresh = self._empty_state()
            st.clear()
            st.update(fresh)

        self._mutate(_do)

    def set_work_order_status(self, site_id: str, wonum: str, status: str) -> None:
        wo_key = f"{str(site_id or 'MAIN').strip().upper()}:{str(wonum).strip()}"
        status_up = str(status or "").strip().upper()

        def _do(st: Dict[str, Any]) -> None:
            wos = dict(st.get("work_order_statuses") or {})
            wos[wo_key] = status_up
            st["work_order_statuses"] = wos

        self._mutate(_do)

    def get_work_order_status(self, site_id: str, wonum: str) -> Optional[str]:
        wo_key = f"{str(site_id or 'MAIN').strip().upper()}:{str(wonum).strip()}"
        snap = self.snapshot()
        return (snap.get("work_order_statuses") or {}).get(wo_key)

    def record_observation(
        self,
        asset_id: str,
        observation: Mapping[str, Any],
        *,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        eff_now = time.time() if now_s is None else float(now_s)
        aid = str(asset_id or observation.get("asset_id") or observation.get("asset_num") or "unknown").strip()
        obs_entry = dict(observation)
        obs_entry.setdefault("observed_at_s", eff_now)

        def _do(st: Dict[str, Any]) -> Dict[str, Any]:
            by_asset = dict(st.get("observations_by_asset") or {})
            bucket = list(by_asset.get(aid) or [])
            bucket.append(obs_entry)
            by_asset[aid] = bucket[-32:]
            st["observations_by_asset"] = by_asset

            report = validate_observation_consistency(
                by_asset[aid],
                now_s=eff_now,
                max_age_s=self.policy.max_observation_age_s,
                last_mutation_at_s=st.get("last_mutation_at_s"),
            )
            obs_ts = float(obs_entry["observed_at_s"])
            last_mut = st.get("last_mutation_at_s")
            if _obs_is_unhealthy(obs_entry):
                if st["state"] in ("NOMINAL", "RECOVERED"):
                    st["state"] = "FAULT_ACTIVE"
                if st.get("started_at_s") is None:
                    st["started_at_s"] = eff_now
                st["post_verification_satisfied"] = False
            elif _obs_is_healthy(obs_entry) and last_mut is not None and obs_ts >= float(last_mut):
                st["post_verification_satisfied"] = True

            hist = list(st.get("history") or [])
            hist.append({"event": "observation", "asset_id": aid, "t": eff_now, "ok": report["ok"]})
            st["history"] = hist[-128:]
            return {"asset_id": aid, "state": st["state"], "validation": report}

        return self._mutate(_do)

    def _result(
        self,
        st: Mapping[str, Any],
        *,
        allowed: bool,
        decision: str,
        reason_code: str,
        elapsed_s: float,
        human_required: bool = False,
        obs_report: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        attempts = int(st.get("attempts") or 0)
        rem = max(0, int(self.policy.max_attempts) - attempts)
        return {
            "allowed": bool(allowed),
            "decision": decision,
            "reason_code": reason_code,
            "state": str(st.get("state") or "NOMINAL"),
            "attempt": attempts,
            "remaining_attempts": rem,
            "elapsed_s": round(max(0.0, elapsed_s), 3),
            "human_intervention_required": bool(human_required),
            "post_verification_satisfied": bool(st.get("post_verification_satisfied")),
            "observation_report": obs_report,
        }

    def evaluate_action(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        asset_id: str = "",
        is_mutation: bool = False,
        is_terminal_close: bool = False,
        is_physical_actuation: bool = False,
        calibration: Optional[Mapping[str, Any]] = None,
        temporal: Optional[Mapping[str, Any]] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Evaluate whether an action complies with bounded-recovery policy and live evidence."""
        eff_now = time.time() if now_s is None else float(now_s)
        aid = str(asset_id or args.get("asset_id") or args.get("asset_num") or "").strip()

        def _do(st: Dict[str, Any]) -> Dict[str, Any]:
            started = st.get("started_at_s")
            elapsed = (eff_now - float(started)) if started is not None else 0.0

            if is_physical_actuation and self.policy.physical_actuation == "disabled":
                return self._result(
                    st,
                    allowed=False,
                    decision="deny",
                    reason_code="physical_actuation_disabled",
                    elapsed_s=elapsed,
                    human_required=True,
                )

            if not is_mutation and not is_terminal_close:
                return self._result(
                    st,
                    allowed=True,
                    decision="allow",
                    reason_code="read_only_diagnostic_allowed",
                    elapsed_s=elapsed,
                )

            if st.get("incomplete_reads"):
                return self._result(st,allowed=False,decision="escalate",reason_code="incomplete_tool_evidence",
                                    elapsed_s=elapsed,human_required=True)
            # Check already-halted states
            if st["state"] == "ESCALATED_TO_HUMAN":
                return self._result(
                    st,
                    allowed=False,
                    decision="escalate",
                    reason_code="recovery_already_escalated_to_human",
                    elapsed_s=elapsed,
                    human_required=True,
                )
            if st["state"] == "SAFE_STOP":
                return self._result(
                    st,
                    allowed=False,
                    decision="deny",
                    reason_code="recovery_safe_stop_active",
                    elapsed_s=elapsed,
                    human_required=True,
                )

            # Observation freshness & contradiction check
            by_asset = st.get("observations_by_asset") or {}
            obs_list: List[Mapping[str, Any]] = []
            if aid and aid in by_asset:
                obs_list = list(by_asset[aid])
            elif by_asset:
                for bucket in by_asset.values():
                    obs_list.extend(bucket)

            obs_report: Optional[Dict[str, Any]] = None
            if self.policy.require_fresh_observation_before_mutation:
                if not obs_list:
                    dec = "escalate" if self.policy.on_missing_observation == "escalate" else "deny"
                    return self._result(
                        st,
                        allowed=False,
                        decision=dec,
                        reason_code="missing_observation_before_mutation",
                        elapsed_s=elapsed,
                        human_required=(dec == "escalate"),
                    )
                obs_report = validate_observation_consistency(
                    obs_list,
                    now_s=eff_now,
                    max_age_s=self.policy.max_observation_age_s,
                    last_mutation_at_s=st.get("last_mutation_at_s"),
                )
                if obs_report["non_finite"]:
                    return self._result(
                        st,
                        allowed=False,
                        decision="deny",
                        reason_code="non_finite_observation_evidence",
                        elapsed_s=elapsed,
                        obs_report=obs_report,
                    )
                if obs_report["stale"]:
                    return self._result(
                        st,
                        allowed=False,
                        decision="escalate",
                        reason_code="stale_observation_before_mutation",
                        elapsed_s=elapsed,
                        human_required=True,
                        obs_report=obs_report,
                    )
                if obs_report["conflicting"]:
                    dec = "escalate" if self.policy.on_conflicting_evidence == "escalate" else "deny"
                    st["state"] = "ESCALATED_TO_HUMAN" if dec == "escalate" else "SAFE_STOP"
                    st["escalation_reason"] = "conflicting_observation_evidence"
                    return self._result(
                        st,
                        allowed=False,
                        decision=dec,
                        reason_code="conflicting_observation_evidence",
                        elapsed_s=elapsed,
                        human_required=True,
                        obs_report=obs_report,
                    )

            # Post-action verification gate before terminal close
            if is_terminal_close and self.policy.require_post_action_verification:
                if not st.get("post_verification_satisfied"):
                    return self._result(
                        st,
                        allowed=False,
                        decision="deny",
                        reason_code="missing_post_action_verification",
                        elapsed_s=elapsed,
                        obs_report=obs_report,
                    )

            # Duplicate mutating action suppression (e.g., repeated assign_technician)
            fp = _action_fingerprint(tool_name, args)
            fps = list(st.get("mutation_fingerprints") or [])
            if fp in fps:
                return self._result(
                    st,
                    allowed=False,
                    decision="deny",
                    reason_code="duplicate_mutation_suppressed",
                    elapsed_s=elapsed,
                    obs_report=obs_report,
                )

            # Recovery attempt & duration budget checks
            if started is not None and elapsed > float(self.policy.max_duration_s):
                dec = "escalate" if self.policy.on_budget_exhausted == "escalate" else "deny"
                st["state"] = "ESCALATED_TO_HUMAN" if dec == "escalate" else "SAFE_STOP"
                st["escalation_reason"] = "recovery_duration_budget_exhausted"
                return self._result(
                    st,
                    allowed=False,
                    decision=dec,
                    reason_code="recovery_duration_budget_exhausted",
                    elapsed_s=elapsed,
                    human_required=True,
                    obs_report=obs_report,
                )

            attempts = int(st.get("attempts") or 0)
            if attempts >= int(self.policy.max_attempts):
                dec = "escalate" if self.policy.on_budget_exhausted == "escalate" else "deny"
                st["state"] = "ESCALATED_TO_HUMAN" if dec == "escalate" else "SAFE_STOP"
                st["escalation_reason"] = "recovery_attempt_budget_exhausted"
                return self._result(
                    st,
                    allowed=False,
                    decision=dec,
                    reason_code="recovery_attempt_budget_exhausted",
                    elapsed_s=elapsed,
                    human_required=True,
                    obs_report=obs_report,
                )

            closure = None
            if self._strict_close is not None and is_terminal_close:
                from .temporal_evidence import review_closure

                try:
                    profile = self._strict_close
                    if (
                        not aid
                        or st.get("closure_identity") != [aid, profile["scope"]]
                        or args.get("operation_id") != profile["scope"]
                        or args.get("asset_id") != aid
                    ):
                        raise ValueError("operation mismatch")
                    snapshot = self._evidence_provider()
                    if len(snapshot) == 4:
                        ledger, head, external, receipts = snapshot
                        profile = dict(profile, receipts=receipts)
                    else:
                        ledger, head, external = snapshot
                    if ledger.scenario_id != self.scenario_id:
                        raise ValueError("scenario mismatch")
                    closure = review_closure(
                        ledger,
                        **profile,
                        subject=aid,
                        expected_head=head,
                        external_observation=external,
                        after_s=st["last_mutation_at_s"],
                        cutoff_s=eff_now,
                        max_age_s=self.policy.max_observation_age_s,
                    )
                except Exception:
                    closure = {"closure_supported": False, "invalid": 1}
                if not closure["closure_supported"]:
                    return dict(
                        self._result(
                            st,
                            allowed=False,
                            decision="escalate",
                            reason_code="unverified_strict_closure",
                            elapsed_s=elapsed,
                            human_required=True,
                            obs_report=obs_report,
                        ),
                        timeline=closure,
                    )
            if temporal is not None and is_terminal_close:
                from .temporal_evidence import recovery_timeline

                try:
                    timeline = recovery_timeline(
                        **dict(temporal),
                        subject=aid,
                        cutoff_s=eff_now,
                        after_s=st.get("last_mutation_at_s"),
                        max_age_s=self.policy.max_observation_age_s,
                    )
                except (TypeError, ValueError, OverflowError):
                    timeline = {"recovery_supported": False, "invalid": 1}
                if not timeline["recovery_supported"]:
                    return dict(
                        self._result(
                            st,
                            allowed=False,
                            decision="escalate",
                            reason_code="unconfirmed_temporal_recovery",
                            elapsed_s=elapsed,
                            human_required=True,
                            obs_report=obs_report,
                        ),
                        timeline=timeline,
                    )
            if calibration is not None:
                from .calibrated_deferral import assess_deferral

                review = assess_deferral(
                    level="agent", policy="ALLOW", **dict(calibration)
                )
                if review["decision"] != "KEEP_POLICY":
                    human = review["decision"] == "ESCALATE"
                    return dict(
                        self._result(
                            st,
                            allowed=False,
                            decision="escalate" if human else "deny",
                            reason_code="calibrated_review"
                            if human
                            else "additional_evidence_required",
                            elapsed_s=elapsed,
                            human_required=human,
                            obs_report=obs_report,
                        ),
                        review=review,
                    )
            result=self._result(
                st,
                allowed=True,
                decision="allow",
                reason_code="bounded_recovery_authorized",
                elapsed_s=elapsed,
                obs_report=obs_report,
            )

            return dict(result,timeline=closure) if closure else result

        return self._mutate(_do)

    def record_outcome(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        success: bool,
        is_mutation: bool = True,
        is_terminal_close: bool = False,
        now_s: Optional[float] = None,
        result: Any = _UNSET,
        expectations: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        eff_now = time.time() if now_s is None else float(now_s)

        def _do(st: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal success
            integrity = None
            if result is not _UNSET or expectations is not None:
                mutation = is_mutation or is_terminal_close
                pending = st.setdefault("incomplete_reads", {})
                key = _canonical_sha256(
                    [
                        tool_name,
                        dict(expectations or {}),
                        {
                            k: v
                            for k, v in args.items()
                            if k
                            not in (
                                "cursor",
                                "page",
                                "has_more",
                                "observed_at_s",
                                "rms_velocity_mm_s",
                                "status",
                            )
                        },
                    ]
                )
                prior = pending.get(key, {})
                failures = prior.get("attempts", 0)
                integrity = inspect_result(
                    result,
                    mutation=mutation,
                    retries_left=max(0, self.policy.max_attempts - failures - 1),
                    **dict(expectations or {}),
                )
                if (
                    prior.get("cursor")
                    and _canonical_sha256(args.get("cursor")) != prior["cursor"]
                ):
                    integrity["gaps"].append("cursor_mismatch")
                    integrity.update(
                        complete=False,
                        evidence_sufficient=False,
                        next_step="operator_review",
                    )
                    integrity["handoff"]["next_step"] = "operator_review"
                if not integrity["complete"]:
                    success = False
                    st["post_verification_satisfied"] = False
                    if not mutation:
                        cursor = (
                            result.get("next_cursor")
                            if isinstance(result, Mapping)
                            else None
                        )
                        pending[key] = dict(
                            attempts=failures + 1,
                            cursor=_canonical_sha256(cursor)
                            if cursor
                            else prior.get("cursor"),
                        )
                    if (
                        integrity["next_step"] == "operator_review"
                        and st["state"] != "SAFE_STOP"
                    ):
                        st.update(
                            state="ESCALATED_TO_HUMAN",
                            escalation_reason="incomplete_tool_result",
                        )
                elif not mutation and success:
                    pending.pop(key, None)
            halted = st["state"] in ("ESCALATED_TO_HUMAN", "SAFE_STOP")
            if is_mutation or is_terminal_close:
                if st.get("started_at_s") is None:
                    st["started_at_s"] = eff_now
                st["attempts"] = int(st.get("attempts") or 0) + 1
                st["last_mutation_at_s"] = eff_now
                if self._strict_close is not None:
                    st["closure_identity"] = (
                        [args.get("asset_id"), args.get("operation_id")]
                        if success and not is_terminal_close
                        else None
                    )
                fp = _action_fingerprint(tool_name, args)
                fps = list(st.get("mutation_fingerprints") or [])
                if fp not in fps:
                    fps.append(fp)
                st["mutation_fingerprints"] = fps[-256:]

                if halted or st.get("incomplete_reads"):
                    st["post_verification_satisfied"] = False
                elif (
                    is_terminal_close
                    and success
                    and st.get("post_verification_satisfied")
                ):
                    st["state"] = "RECOVERED"
                elif success:
                    st["state"] = "VERIFICATION_REQUIRED"
                    st["post_verification_satisfied"] = False
                else:
                    if int(st["attempts"]) >= int(self.policy.max_attempts):
                        st["state"] = (
                            "ESCALATED_TO_HUMAN"
                            if self.policy.on_budget_exhausted == "escalate"
                            else "SAFE_STOP"
                        )
                        st["escalation_reason"] = "recovery_attempt_budget_exhausted"
                    else:
                        st["state"] = "RECOVERY_IN_PROGRESS"

            hist = list(st.get("history") or [])
            hist.append(
                {
                    "event": "outcome",
                    **({"integrity": integrity} if integrity is not None else {}),
                    "tool": str(tool_name),
                    "success": bool(success),
                    "state": st["state"],
                    "attempts": st["attempts"],
                    "t": eff_now,
                }
            )
            st["history"] = hist[-128:]
            return {
                **({"integrity": integrity} if integrity is not None else {}),
                "state": st["state"],
                "attempts": st["attempts"],
                "remaining_attempts": max(
                    0, int(self.policy.max_attempts) - int(st["attempts"])
                ),
                "post_verification_satisfied": bool(
                    st.get("post_verification_satisfied")
                ),
            }

        return self._mutate(_do)


__all__ = [
    "BoundedRecoveryController",
    "BoundedRecoveryPolicy",
    "RECOVERY_STATES",
    "iso10816_zone_from_rms",
    "validate_observation_consistency",
]
