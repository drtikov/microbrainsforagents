# Decisions, tool integrity and evidence

These standard-library APIs separate permission to act, completeness of the response and evidence for a claim. They neither invoke an external evaluator nor dispatch a retry.

## Route uncertainty

```python
import aetheris_microbrains as mb

advice = mb.assess_deferral(
    level="agent", policy="ALLOW", evidence_complete=True,
    calibration_id="example-only", samples=200, failures=0, retries_left=1,
    loss={"proceed": (0, 100), "collect": (3, 8), "review": (6, 6)},
)
```

Each pair gives losses for a correct and an incorrect proposal in the same units. The numbers are illustrative. Supply independently labeled outcomes for a fixed decision cohort and version. Do not mix task families or count repeated seeds as independent. The calibration ID is caller-supplied provenance. The API does not authenticate the cohort or fit a model.

For up to 1,000 observations the estimator reuses the one-sided binomial bound. Larger samples use a conservative Hoeffding bound. It compares losses at the upper error bound. Missing evidence leads to data collection within the supplied budget or review. A critical ensemble result can be passed as `ensemble`. Abstention or rejection prevents proceeding. KEEP_POLICY preserves an existing permission. Binding denials and stops take precedence.

Agent decisions route to an operator, evaluator uncertainty to a second evaluator, and ground-truth conflicts to independent review. These are routing recommendations. The host chooses and authenticates a reviewer. Pass the calibration arguments without level or policy to `BoundedRecoveryController.evaluate_action(calibration=...)` to tighten an otherwise permitted mutation. Ordinary calls retain existing policy.

## Inspect actual outputs

```python
from aetheris_microbrains.core.tool_result_integrity import score_handoff

report = mb.inspect_result(
    {"items": list(range(10)), "has_more": True},
    expected_count=100, retries_left=1,
)
assert report["completeness_score"] == 0.1
assert not report["complete"]
handoff = score_handoff(report, report["handoff"])
assert handoff["score"] == 1
```

The count ratio measures row coverage only. Unknown totals yield null. A complete handoff can describe an incomplete task. Handoff scoring checks missing facts, the next step and whether verification is needed before repeating. The caller supplies required fields, expected service names, steps and counts. Use an explicit contract for each tool. The library cannot detect an omitted field that nobody declared.

Pass the actual response as `result` and the contract as `expectations` to `record_outcome`. Incomplete reads block mutations while permitting diagnostic reads. The controller stores cursor digests and retry counts across restarts. A wrong cursor, exhausted read budget or incomplete mutation requires review. The host remains responsible for combining pages, checking distinct identities and respecting the retry recommendation. The industrial runner uses the returned observation and records the integrity report in the deployment ledger.

## Verify individual claims

```python
from aetheris_microbrains.core.deployment_evidence import DeploymentEvidenceLedger

ledger = DeploymentEvidenceLedger(scenario_id="example")
identity = dict(subject="arm-1", scope="episode-1", revision="r1")
ledger.record(
    step_index=1, server="sensor", tool_name="read_position",
    raw_arguments={}, policy_decision="ALLOW", reason_code="read",
    forwarded=True, timestamp_s=10,
    observation=dict(identity, kind="measured_position", value=[1, 0, 0],
                     units="m", observed_at_s=10, complete=True),
)
head = ledger.verify_chain()["head_hash"]
claim = dict(identity, predicate="position_reached", target=[1, 0, 0],
             units="m", tolerance=0.01)
report = ledger.verify_claims(
    [claim], expected_head=head, now_s=11, max_age_s=2,
    trusted_sources={"position_reached": [("sensor", "read_position")]},
)
assert report["all_verified"]
```

In production pin the expected head independently before review. Source identities must come from an authenticated host. A matching chain cannot establish that the producer was truthful. Keep external observations out of the trusted source set.

| Predicate | Required observation and comparison |
|---|---|
| tests_passed | Complete test_report, expected count and explicit pass/fail results |
| position_reached | measured_position with matching units and a 3D target tolerance |
| repair_verified | post_repair_check with matching check_id and boolean passed |
| measurement_in_range | measurement with matching metric, units and inclusive min/max |

Use `after_s` to require evidence strictly after a particular operation. Reports cite event hashes for supporting and contradicting observations. Missing, stale, mismatched or untrusted evidence is unsupported. Conflicting evidence requires independent review. The verifier evaluates structured claims supplied by the host. It cannot infer whether a free-text report omitted a material claim.
