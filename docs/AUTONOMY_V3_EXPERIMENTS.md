# Autonomous recovery v3 · Baseline experiments

[Proposed architecture](AUTONOMY_V3.md) · [Code snapshot 78084e7](https://github.com/drtikov/microbrainsforagents/commit/78084e79a246e6b5f5b790836f37ebb49f12eb82)

These are local observations from Windows and CPython 3.10.6. Run each Python block in its own process at the repository root with the Blackbox extra installed. Both use temporary directories. The experiments exercised the committed v2 code. No production service, persistent installation or real user records were involved.

## 1. Follow an import through the existing counters

I wrote five synthetic `task_eval` records once and imported the same file three times, each time into a new real [Recorder](../aetheris_microbrains/blackbox/recorder.py). A fourth import used a test sink that raises an exception on every write. The source contained durations of zero, three, null, 0.125 and one absent value.

| Import | Events reported this import | Cumulative batches | Cumulative matches | Cumulative exclusions | Cumulative mismatches |
|---|---:|---:|---:|---:|---:|
| Initial | 5 | 1 | 3 | 2 | 0 |
| Replay 1 | 5 | 2 | 6 | 4 | 0 |
| Replay 2 | 5 | 3 | 9 | 6 | 0 |
| All recorder calls fail | 0 | 4 | 12 | 8 | 0 |

The fourth report listed five skips. The first three imports intentionally created three outputs. Nothing in this test establishes three independent upstream deliveries. A generated recorder run ID distinguishes the destinations but cannot identify the original producer delivery.

The [Ouroboros adapter](../aetheris_microbrains/blackbox/adapters/ouroboros.py) compares the selected field before calling `report.record`. It catches handler failures per input line. [ReportBuilder](../aetheris_microbrains/blackbox/adapters/base.py) finishes the shadow batch when building the report. [Shadow.compare](../aetheris_microbrains/autonomy/discovery.py) matches the two integers and the null omission, excludes the fractional value and excludes the absent field. These counters describe projection behavior correctly. Treating them as delivery receipts would misclassify the failed run.

## 2. Check what the release rule knows

The last part of the same script separately invokes [the pure decision function](../aetheris_microbrains/autonomy/qualification.py). It supplies an artificial evidence object meeting the numerical thresholds with one candidate success, zero baseline successes and 99 paired failures.

| Input | Observed result |
|---|---|
| Ordinary sweep over the verified Ouroboros target | `shadow / independent_benchmark_missing` |
| Ordinary sweep over the verified RSI target | `shadow / independent_benchmark_missing` |
| Direct decision on Ouroboros with the synthetic evidence | `eligible / diagnostics_only` |
| Direct decision on RSI with the same evidence | `eligible / diagnostics_only` |
| Ordinary sweep over verified Ouroboros plus one unsupported contract | `retain / incomplete_inventory` |

The rule accepts a strictly positive paired net gain. It has no target-specific campaign identity, uncertainty requirement or independent observation channel in this call. The same object can therefore describe two different candidate sets. The bundled supervisor calls the function with default evidence and exposes no candidate-supplied evidence loader. **No live promotion occurred.** The experiment identifies design work needed before a future implementation connects that rule to an actuator.

### Reproduce experiments 1 and 2

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import json, os, sys
from aetheris_microbrains.autonomy.contracts import Contract
from aetheris_microbrains.autonomy.supervisor import Supervisor
from aetheris_microbrains.autonomy.discovery import sweep
from aetheris_microbrains.blackbox.adapters.ouroboros import OuroborosAdapter
from aetheris_microbrains.blackbox.recorder import Recorder
from aetheris_microbrains.autonomy.qualification import Evidence, decide

print(sys.version.split()[0])
with TemporaryDirectory() as d:
    root = Path(d)
    os.environ['AETHERIS_STATE_DIR'] = str(root / 'state')
    os.environ['AETHERIS_AUTONOMY_SHADOW'] = '1'
    (root / 'logs').mkdir()
    rows = [dict(type='task_eval', duration_sec=v) for v in (0, 3, None, 0.125)]
    rows.append(dict(type='task_eval'))
    path = root / 'logs' / 'events.jsonl'
    path.write_text(''.join(json.dumps(r) + chr(10) for r in rows), encoding='utf8')
    service = Supervisor()
    c = Contract('shadow/ouroboros', 'ouroboros', 'native/1', 'canonical')
    for replay in range(3):
        with Recorder.open(root / str(replay)) as sink:
            report = OuroborosAdapter().import_run(root, sink)
        s = service.status(c)['shadow']
        print(report.events, s['batches'], s['matched'], s['excluded'], s['mismatches'])
    class Unavailable:
        def record(self, *args, **kwargs):
            raise OSError('synthetic sink outage')

    failed = OuroborosAdapter().import_run(root, Unavailable())
    counter = service.status(c)['shadow']
    print(failed.events, failed.skipped, counter['batches'], counter['matched'], counter['excluded'])
    a = sweep(service, [c])
    other = Contract('shadow/rsi', 'rsi', 'native/1', 'canonical')
    b = sweep(service, [other])
    print(a['rollout'], b['rollout'])
    e = Evidence(
        faults=tuple((i, i % 3, i == 0, False) for i in range(100)),
        equal_budget=True,
        synthetic_records=(('rsi', 1000, 0), ('ouroboros', 1000, 0)),
        canary_elapsed_ms=100,
        live_batches=tuple((i, 900*i, True) for i in range(100)),
    )
    print(decide(a['targets'], e), decide(b['targets'], e))
    print(sweep(service, [c, Contract('x', 'unknown', 'v0', '')])['rollout'])
```

## 3. Recover a specific interrupted write

[Recorder.record](../aetheris_microbrains/blackbox/recorder.py) appends a sealed event to the log and then adds a row to the SQLite index. I injected an exception at the second step in a disposable run. I then used the event already in the log to reconstruct the missing row, repeated that operation and compared the log bytes.

| Stage inside the open run | Verified log events | Indexed events | Log bytes unchanged since interruption |
|---|---:|---:|---|
| After opening | 1 | 1 | — |
| After forced index failure | 2 | 1 | Baseline |
| After reconstruction | 2 | 2 | Yes |
| After repeated reconstruction | 2 | 2 | Yes |

The first entry is the recorder's run-start event. Closing the context adds a run-end event after the observations. The injected failure models a Python exception between operations. It does not simulate power loss, concurrent writers, lost storage or host compromise.

The fixture uses the existing [Index.add_event](../aetheris_microbrains/blackbox/store.py) on a known missing row in a disposable database. That helper uses replacement semantics. V3 must use an insert-only operation with explicit checks for conflicting rows. Identical counts alone cannot establish equivalence. The proposed verifier compares the exact fields of each row, the log prefix and its trusted terminal identity.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from aetheris_microbrains.blackbox.recorder import Recorder
from aetheris_microbrains.blackbox.events import EventKind

with TemporaryDirectory() as d:
    with Recorder.open(Path(d)) as sink:
        def counts():
            return sink.log.verify(), sink.index.stats()['events']
        print('initial', counts())
        with patch.object(sink.index, 'add_event', side_effect=OSError('synthetic outage')):
            try:
                sink.record(EventKind.NOTE, {'fixture': 1})
            except OSError:
                print('interrupted', counts())
        events = list(sink.log.iter_events())
        assert len(events) == 2 and events[1].verify()
        before = sink.log.path.read_bytes()
        sink.index.add_event(events[1])
        print('restored', counts(), before == sink.log.path.read_bytes())
        sink.index.add_event(events[1])
        print('repeated', counts(), before == sink.log.path.read_bytes())
```

## What these observations justify

The system can distinguish successful comparison from committed delivery and can recover a specific derived-data failure without repeating the original operation. These tests establish feasibility for a narrow pilot. They do not measure incident prevalence, real-world repair accuracy, the reliability of automatic release decisions or the number of projects that would benefit.
