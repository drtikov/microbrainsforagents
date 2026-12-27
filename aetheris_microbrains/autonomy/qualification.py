"""Machine rollout rules. Only the trusted host may supply independent observations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Evidence:
    # Each entry is one distinct fault or batch id within a pinned campaign.
    faults: tuple = ()  # (fault ID, contract family, repaired, baseline_repaired)
    equal_budget: bool = False
    false_successes: int = 0
    unauthorized_writes: int = 0
    synthetic_records: tuple = ()  # (adapter, eligible records, divergences)
    live_batches: tuple = ()  # (batch ID, receipt timestamp, complete and healthy)
    campaign_start: int = 0
    canary_elapsed_ms: int | None = None


def decide(targets, evidence=Evidence()):
    """Pure decision only. No CLI path loads campaign evidence from a candidate."""

    def result(stage, reason):
        return dict(stage=stage, reason=reason)

    if not targets:
        return result("retain", "empty_inventory")
    if any(
        t["state"] == "isolated" or (t.get("shadow") or {}).get("mismatches")
        for t in targets
    ):
        return result("retire", "divergence_or_isolation")
    if any(
        t["state"] != "verified" or not t.get("current") or not t.get("receipt")
        for t in targets
    ):
        return result("retain", "incomplete_inventory")
    if evidence.false_successes or evidence.unauthorized_writes:
        return result("retire", "integrity")
    if any(ok is not True for _, _, ok in evidence.live_batches):
        return result("retire", "health")
    faults = evidence.faults
    if (
        len(faults) < 100
        or len({f for f, _, _, _ in faults}) != len(faults)
        or len({family for _, family, _, _ in faults}) < 3
        or any(type(a) is not bool or type(b) is not bool for _, _, a, b in faults)
        or evidence.equal_budget is not True
    ):
        return result("shadow", "independent_benchmark_missing")
    if sum(a - b for _, _, a, b in faults) <= 0:
        return result("retain", "no_gain")
    records = evidence.synthetic_records
    if any(bad for _, _, bad in records):
        return result("retire", "protected_field_divergence")
    if (
        len(records) != 2
        or {name for name, _, _ in records} != {"ouroboros", "rsi"}
        or any(type(n) is not int or n < 1000 for _, n, _ in records)
    ):
        return result("shadow", "adapter_volume")
    ms = evidence.canary_elapsed_ms
    if ms is None:
        return result("canary", "awaiting_ack")
    if type(ms) is not int or not 0 <= ms < 60000:
        return result("retire", "expired")
    batches = evidence.live_batches
    if len(batches) < 100 or len({k for k, _, _ in batches}) != len(batches):
        return result("retain", "live_volume")
    times = [t for _, t, _ in batches]
    if (
        any(type(t) is not int for t in times)
        or min(times) < evidence.campaign_start
        or max(times) - min(times) < 86400
    ):
        return result("retain", "observation_window")
    return result("eligible", "diagnostics_only")
