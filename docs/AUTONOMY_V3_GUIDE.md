# Autonomous recovery for private recorder runs

This implements the local recorder pilot in the [v3 design](AUTONOMY_V3.md).
The worker decides, repairs, checks and withdraws a route without prompts.
It requires the Blackbox integration with Pydantic 2. Try the disposable
fault injection first. It writes only inside a temporary directory.

```sh
aetheris autonomy recover-demo --json
aetheris autonomy supervisor-v3 --once --json
aetheris autonomy supervisor-v3 --json
```

Continuous mode sweeps up to 32 jobs, checks the producer inbox, sweeps
again after admission, evaluates both scopes, publishes transitions and
sleeps two seconds between passes. A service manager can restart the process.
Use `autonomy reconcile --once` or `autonomy campaign --once` to run a
single phase. Use `autonomy replay-effect --id DELIVERY_ID --offline`
to check an existing receipt with read-only database connections. A mismatch
returns a nonzero exit status. IDs in the disposable demo expire on exit.

## Producer contract

Integrate at the trusted host boundary. Existing file importers keep their
original behavior. The worker discovers admitted deliveries in the private
ledger under the state directory at `autonomy/v3`. It never scans arbitrary
workspaces for databases to edit.

The supervisor creates `inbox/{ouroboros,rsi}/{live,replay,synthetic}`
under the v3 directory. A trusted producer can atomically rename a complete
JSON array to `<epoch>.json` in the corresponding directory. Use one unique
epoch per batch, 1 to 16 records, at most 1 MiB per file and 65,536 serialized
characters per record. The array position is the offset. The supervisor reads
one file per scope and origin per pass. It changes the suffix to
`.accepted`, `.invalid` or `.conflict`. Acceptance records admission only.
Storage errors leave the input for retry. Keep inbox and archived files
private because they contain original payloads. The inbox is a trusted
local transport. No network listener or remote command executor is installed.

For example, a producer can publish the following array as
`inbox/ouroboros/replay/session-01.json` in the v3 directory.

```json
[{"type":"task_eval","duration_sec":2},{"type":"task_eval","duration_sec":3}]
```

```python
from aetheris_microbrains.autonomy.deliveries import Host

host = Host()
delivery = host.submit(
    "ouroboros", "replay-session-1", 0,
    {"type": "task_eval", "duration_sec": 2},
    origin="replay", defer=True,
)
host.sweep()
print(host.status(delivery["id"]))
print(host.replay(delivery["id"]))
```

Use distinct immutable epochs per stream. Supply zero-based, consecutive
integer offsets for live streams. The host must establish origin and epoch
independently of event payloads. The API trusts its caller. An untrusted
client must never have direct access to this API or the state directory.
The only destination is local. The supported profiles are Ouroboros
`task_eval` and RSI attempt start, end and settled evidence records.
Every delivery gets its own closed recorder run. Set `defer=True` to
leave verification to the supervisor. The default verifies synchronously.

Repeated offers are logged. An identical delivery reuses the same child IDs
and never repeats an upstream action. A changed payload or origin for the
same identity quarantines the delivery. Equal content at different offsets
remains separate work.

## Outcomes and recovery

The worker checks the checkpoint, event chain, child identities, referenced
blobs, completed run, schema and all six indexed fields. Only one missing
child row is repairable. A durable reservation precedes a conditional SQLite
insert. The destination transaction also records a single-use writer fence.
A separate Python process opens SQLite read-only and checks the full
projection and per-child queries before acknowledging the receipt. No log
entry is rewritten. The ledger records a receipt only after exact read-back.

| Outcome | Meaning |
|---|---|
| confirmed | The projection was already complete |
| recovered | The worker inserted one row and checked it |
| confirmed_after_restart | An earlier reservation exists and the row is now present |
| isolated | The current live route disallows the repair |
| unknown_effect | The append, prior write or remaining budget cannot be established |
| quarantined | Evidence conflicts or verification failed |
| unavailable | Storage retries were exhausted |

The initial limits are 30 seconds from admission, three inspections and
one reserved write. A crash before a reserved insert can leave the outcome
unknown. The worker never spends a second write to settle that ambiguity.
Monotonic and persisted wall times must agree within two seconds. A clock
discontinuity withdraws campaign authority.
The implementation assumes cooperative local writers and a private filesystem.

## Qualification and rollback

Each producer has a separate route. Source and policy changes covered by the
manifest start a different comparison. Replay and synthetic runs can exercise
recovery immediately. Live runs start with inspection only.

1. Each cycle takes up to four confirmed live or replay fixtures per scope. The first
   100 distinct input fingerprints form the comparison. A deterministic
   assignment selects a missing row, conflicting row or intact unacknowledged
   index. Two disposable copies run inspection and recovery respectively.
   A fresh query checks the result and the log checkpoint. A trial error
   retires the route. All three groups, at least five percentage points of
   paired gain and a positive one-sided Hoeffding lower bound are required.
2. Shadow requires 1,000 distinct confirmed input fingerprints. Live,
   replay and synthetic inputs qualify for this comparison. Only subsequent
   live traffic can count toward field probation.
3. Only the first live canary can repair. Its receipt and a second observation
   must arrive within a 60-second stage. Expansion requires 100 distinct
   live probation batches with confirmed deliveries and follow-up checks spanning at
   least 24 hours. Any live offset gap detected during evaluation, terminal
   verification failure or later receipt disagreement retires the campaign.
   Each evaluation revisits up to four live candidate receipts.
4. Each other stage has its own seven-day window. Expiry returns the
   scope to inspection only. Retained and retired campaigns stay closed for
   that manifest. Missing evidence cannot trigger promotion.

## Querying a running worker

```sh
aetheris autonomy outcomes --json
aetheris autonomy read-effect --id DELIVERY_ID --json
aetheris autonomy read-effect --id DELIVERY_ID --allow-stale --json
```

The first command groups delivery results, attempts, elapsed seconds and
redeliveries by scope and origin. The second requires a matching consumer
receipt. The third allows a verified log scan if the projection is unavailable.
The response carries the route generation and, for stale results, the log
checkpoint. A changed log or quarantined delivery cannot supply stale rows.
The supervisor publishes numbered JSON transitions under `feed/`. Subscribers
deduplicate by sequence. Publication resumes from a durable cursor.

## Scheduling experiment

The worker fits median inspection time by child count on 100 distinct
single-attempt non-live inputs. It compares predicted shortest-first order
against arrival order on the next 100 in ten groups. The median reduction
in total completion time must reach 20% and no group may regress by more
than 5%. Until the route expands, deterministic ordering stays active.
The scheduler can only reorder non-urgent work within the same producer and
priority class. It cannot grant a write. This is a queue replay estimate
and does not demonstrate a real workload speedup.

## Scope of evidence

Distinct fingerprints cannot establish statistical independence or identify
all near-duplicates. The bound is a pilot decision rule conditional on
independent fixtures. Source checks cover admitted offsets, with no external
watermark proving a complete stream. Read-back establishes local index
visibility only. This pilot does not attest external consumers or control
remote services. The tests exercise disposable
storage and injected transitions. They provide no field qualification or
formal guarantee of crash consistency. The closed-loop transition test
reduces cohort sizes and advances both test clocks. The separate
[finite model](../spec/autonomy_v3_model.py) explores a single private run
under two workers and explicit lock and commit assumptions.
