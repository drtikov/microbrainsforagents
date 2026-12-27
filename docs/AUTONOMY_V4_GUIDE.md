# Predictive scheduling worker

The v4 supervisor runs the [local v3 delivery workflow](AUTONOMY_V3_GUIDE.md)
and evaluates alternative inspection orders. Use one supervisor per private
state directory. The Blackbox dependency requires Pydantic 2.6 or later.
The continuous command handles discovery, fitting, evaluation, deployment
and withdrawal automatically.

```sh
aetheris autonomy supervisor-v4 --once --json
aetheris autonomy supervisor-v4 --json
```

Producer inboxes and the Python admission contract follow v3. Direct callers
use `Host.submit(..., origin="live", defer=True)` with a trusted source epoch
and consecutive offsets. Let the supervisor perform the sweep. Synchronous
admissions reconcile immediately and bypass scheduling.

## Inspect a running installation

```sh
aetheris autonomy opportunities --json
aetheris autonomy specialists --json
aetheris autonomy replay-decision --id DECISION_ID --offline
aetheris autonomy outcomes --json
```

Use an episode ID from `recent_decisions` in the one-pass report or from
the durable episode feed. Replay checks stored dispatch order, receipt
presence and the applicable model decision. Use v3 `replay-effect` for a
fresh comparison against the log and index. The specialists report includes
the strategy, stage, holdout results, required sample size per arm and most
recent transition reason. An empty list is normal during cold start.

## Automatic decisions

* Each eligible queue contains 2–32 pending live deliveries from one
  producer, all younger than five seconds. The worker records the incumbent
  order before dispatch. Overlapping arrivals, retries, incomplete observations
  or disagreement with the actual inspection order invalidate an episode.
  An incomplete experimental episode retires its route. V3 still handles
  every delivery and accounts for failures outside the learning population.
* The factory needs 100 independent batch groups after epoch deduplication,
  at least 30 late confirmations across 20 episodes and three hourly buckets.
  It considers up to 512 recent episodes. One experiment owns the worker
  at a time. Training runs only when the delivery queue is idle.
* The first half of the chronological sample fits inspection costs and
  delay probabilities. The next quarter selects among deadline order,
  shortest service first, smoothed frequencies and regularized logistic
  regression. The final quarter tests the frozen choice. A learned model
  must improve both forecast error against the base rate and replayed
  misses against the fixed rules. A failed trial keeps the incumbent.
* Models use child count, age and position. Both fitted predictors compile
  to bounded probability tables. The host checks a 256 KiB artifact limit
  and a two-millisecond proposal budget. Only one adjacent exchange is
  permitted. The worker rechecks the queue, artifact and authority before
  applying a changed order.
* At least 20 shadow episodes and a replay gain are required. Live
  intervention requires an expanded v3 campaign with at least 97 hours
  remaining. One verified canary exchange precedes random assignment of
  entire queues to incumbent and candidate in equal proportions.
* The field evaluation requires at least 100 episodes per arm, a
  variance-based sample floor and at least 24 hours of observations.
  It checks relative and absolute improvements, a one-sided bootstrap
  bound, p95 delivery latency and mean inspection time. A further day
  of follow-up requires independent v3 audits. Serving reserves about
  10% of eligible queues for baseline monitoring. A higher observed miss
  rate after at least 20 samples per arm in the most recent 512 serving
  episodes triggers withdrawal.

## Evidence and boundaries

The [architecture](AUTONOMY_V4.md) describes the longer-term design.
This pilot stores numeric artifacts and assignments in the private SQLite
ledger. Fitting and field scoring use separate local interpreter processes
with the host account's permissions. The worker measures elapsed inspection
time as a cost proxy. Its statistical checks apply to eligible batches,
with independence approximated by producer epochs. The five-second objective
starts at admission. Time waiting in an upstream producer is outside that
measurement.

The pilot covers local inspection order. Consumer retry timing, intake
control and additional drift predictors are future contracts. Tests use
disposable ledgers, generated training histories and a simulated field clock.
Actual workload benefit requires the live qualification path.
