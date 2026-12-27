# Autonomous repair worker

## Contract-driven worker v2

Run the end-to-end qualification suite without enrollment, a model or a connected user.

```sh
aetheris autonomy qualify
aetheris autonomy qualify --fail-canary
aetheris autonomy supervise --once
```

The first two commands use temporary registries. The first discovers five threshold defects and two synthetic field-alias transitions. It evaluates a candidate, records a synthetic counterexample index on failure and tests the replacement. The second withholds every acknowledgment. All seven targets should become isolated because the temporary store has no verified predecessors. The JSON `states` and `rollout` fields describe outcomes. Process exit zero means the command produced a report.

`supervise --once` uses the real local registry. It discovers installed RSI and Ouroboros profiles when the optional Blackbox dependency is available. It also examines existing stable v1 targets. Only the exact bundled refresh plan and matching evaluator identity qualify for a separate shadow revision. Unrecognized plans appear as unsupported. Nothing changes the original v1 pointer. An empty inventory produces a retain decision. Omit `--once` to poll every two seconds and reconcile expired jobs. Run another independently supervised instance for recovery if the first process stops. Installation starts no background service.

### Behavior and evidence

- The refresh profile uses the fixed product of previous states `[null, 0, 4, 9]` and new values from −2 to 9. It checks all 48 typed results and refuses calls outside that domain. A verified result covers this finite contract only.
- Projection profiles compare 64 combinations of typed field states, check permitted instructions and preserve the distinction between absent, null, false and zero. The test-only alias profiles represent hypothetical producer versions. No payload can select a contract.
- Persistent `v2_*` tables share the v1 registry. Candidate search uses three slots at most. A previously verified candidate for an identical base and semantic profile can be tried first. It still faces the complete checks. Identical jobs reuse their record. Up to three distinct jobs per target can start in a rolling day. A changed target name must come from the trusted host catalog.
- Before promotion the controller rechecks the artifact and receipt and binds the acknowledgment to its generation and batch. Missing acknowledgments restore a compatible verified route or isolate the target. An expired reservation is reconciled on the next supervisor sweep. The synchronous host callback must return within its deadline. A separate supervisor can fence it but cannot terminate arbitrary host callback code.

For embedded use, call `Supervisor.process(contract, acknowledge)` and `Supervisor.pin(contract)` from the trusted host. The latter returns a callable for one batch. Only the host supplies contracts. Never construct one from an event payload. See [the executable examples](../aetheris_microbrains/tests/test_autonomy_v2.py).

### Blackbox shadow operation

When the host sets `AETHERIS_AUTONOMY_SHADOW=1`, each supported Blackbox import pins a diagnostic mapping and compares the existing selection of RSI `latency_ms` or Ouroboros `duration_sec`. Only bounded nonnegative integers and explicit nulls are eligible. Missing fields, fractional durations and other unsupported values count as exclusions. The shadow stores aggregate comparison counts. It cannot change event identity, recorded payloads, redaction or policy. A mismatch isolates the mapping. Unavailable shadow storage leaves the original importer running. The counters count import executions, including replays, and do not establish unique live delivery.

The [release decision](../aetheris_microbrains/autonomy/qualification.py) evaluates independent benchmark, shadow, canary and longitudinal evidence. Synthetic qualification cannot authorize wider routing. The bundled supervisor has no independent field campaign feed and therefore stays in shadow even after all fixtures pass. Deployment to external consumers, learned model training, open-ended schema inference and formal controller verification remain outside this implementation. See [the complete architecture](AUTONOMY_V2.md).

## Managed expression worker v1

The first execution profile repairs **one managed Python function** with a pinned input/output contract. Once enrolled, the worker can detect a failure, try patches, validate them in separate processes, publish a corrected snapshot and restore the previous one without an approval prompt. No global hook or background service starts during installation.

## Run both outcomes

```sh
aetheris autonomy demo
aetheris autonomy demo --fail-canary
```

Each demo owns a temporary registry. The first rejects a constant response that fails the valid-input guard. The second candidate preserves valid inputs and invalidates a stale result. The ordinary consumer receives `null` in place of `4`. The fault-injection variant changes one expected startup value before enrollment, so the canary fails. The consumer still gets `4` from the exact previous snapshot. Check `state`, `history`, `attempts`, `before`, `after` and `replay`. Both demo commands exit successfully when the experiment runs. Their temporary incident IDs expire when the process exits.

## Enroll a real function

Use a private state root outside all source trees. The host owns enrollment, the plan, installed Microbrains code and the registry. Never let a patch generator write to these locations. Only use repositories and host configurations you trust. This example assumes a committed root file named `refresh.py` in the input repository.

```python
def refresh(old, value):
    return value if value > 0 else old
```

Store the following as a separate host file named `plan.json`. Every check is a triple of unique identifier, arguments and expected result. The target's observed base failure is pinned separately. A guard must distinguish a constant response from a correct function. The integration group is held back until the pair passes.

```json
{
  "path": "refresh.py",
  "epoch": 1,
  "limit": 3,
  "failure": 4,
  "target": [["invalid_refresh", [4, 0], null]],
  "guards": [["valid", [4, 8], 8], ["fresh", [null, 0], null]],
  "integration": [["negative", [2, -1], null]],
  "canary": [["startup", [null, 2], 2], ["preserve", [4, 5], 5], ["invalid", [9, 0], null]]
}
```

```sh
aetheris autonomy enroll --target local/refresh --repo . --revision HEAD --plan plan.json
aetheris autonomy invoke --target local/refresh --inputs "[4,0]"
aetheris autonomy worker --target local/refresh --once
aetheris autonomy invoke --target local/refresh --inputs "[4,0]"
```

Enrollment reads the committed Git blob and records its origin. Uncommitted edits stay untouched. Each repair produces a content-addressed module in the registry. Only clients using `invoke` or `Controller.invoke` see the new version. The worker does not edit the checkout, move Git references, merge, publish packages or deploy to a remote service. Use a new target ID for a different source or contract. The profile includes the interpreter version and evaluator and verification source, so after an incompatible upgrade re-enroll under a new target.

## Unattended operation

For continuous operation run the worker and watchdog as separate supervised processes sharing the same private state root. Each polls every two seconds. Omit `--once` to keep them running.

```sh
aetheris autonomy watchdog
aetheris autonomy worker --target local/refresh
```

The worker consumes queued incidents first. When idle it checks the target or revalidates the finalized snapshot against all registered cases. The watchdog reconciles expired jobs without invoking any candidate. A worker also reconciles during startup and consumption. An expired pre-activation job closes as inconclusive. An expired canary restores the previous snapshot, or disables the target if that snapshot cannot be validated. A later failed health probe can restore the retained predecessor only while the matching generation is still current. Rollback restores the prior behavior, which can include the original bug.

For host-driven dispatch, enqueue a check and use its returned incident ID. The event file option accepts a JSON object with the single field `incident`. It can only reference a job already stored by the host.

```sh
aetheris autonomy check --target local/refresh --enqueue-only
aetheris autonomy consume --incident INCIDENT_ID
aetheris autonomy status --incident INCIDENT_ID
aetheris autonomy replay --incident INCIDENT_ID
```

`check` without `--enqueue-only` also consumes the incident. A healthy check needs no job. Normal result JSON is written to stdout. Exit 1 indicates an unsuccessful or still-running check/consume/worker result or inconsistent replay. Exit 2 indicates unavailable inputs or infrastructure. Status is a read operation. A replay recomputes comparison verdicts from local observations and has no activation authority. The outbox records the ordered transitions. The registry is trusted local storage and does not provide external attestation.

### Python integration

```python
from aetheris_microbrains.autonomy.controller import Controller

controller = Controller()
result = controller.invoke("local/refresh", [4, 0])
```

A trusted runner can forward a receipt from `Verifier.execute` to `controller.on_verification(name, receipt, verifier=verifier, generation=generation, base=snapshot)` using the generation and snapshot captured before execution. The check ID must exist in the verifier. Study-scoped or successful receipts are ignored. Replay of a failed receipt cannot replenish the budget. The worker independently reproduces the failure.

An optional `Controller(proposer=callback)` accepts a trusted host transport with keyword arguments `source`, `path`, `failure` and `deadline`. It returns candidate module text. Adapt an existing agent behind that transport. Keep the agent external to the trusted process. The transport must enforce its own deadline. A hung transport cannot activate an expired job, but the watchdog cannot terminate arbitrary Python callback code. The built-in generator needs no model or network.

## Boundaries and budgets

- One root module, ASCII source up to 2,048 characters and 40 lines, one function with one to three positional parameters and a single return expression. Supported operations include integer arithmetic, single comparisons and conditional expressions. Input and output values are integers of magnitude at most 2,147,483,647 or null. No imports, calls, attributes, filesystem operations, loops or general Python execution.
- A trusted interpreter walks a restricted AST. Fresh isolated-mode Python processes receive only the subject and inputs. Candidate text is never loaded as an executable module. This profile requires no external sandbox. Arbitrary Python projects require a different execution backend.
- Two baseline observations precede search. Each distinct candidate faces base, candidate, candidate, base. Held-out integration runs before activation. Only synthetic canary inputs reach the tentative candidate until finalization. A shared limit of one infrastructure retry applies before activation. The defaults are 30 seconds per process, 300 seconds before activation, 60 seconds for the canary and at most three candidate attempts.
- The generator explores conditional branches, comparisons, arithmetic and boundary shifts. Only the demo enables the deliberately faulty constant candidate. It can reuse winning strategies and skip recorded failures for the exact same base and profile. It does not train a model. Hidden checks and policy decisions cannot be edited by a proposed patch.
- The private SQLite registry lives under `AETHERIS_STATE_DIR/autonomy/registry.sqlite` or the standard state directory. It contains source text, test values and operational records. Records persist until the host retires the registry. There is no automatic expiration in this version. Running workers require trusted local storage and a functioning system clock.

See the [architecture](AUTONOMOUS_REPAIR.md) for the broader design, including future general-purpose isolated runners, learned strategy ranking and benchmark requirements. The [historical comparison](AUTONOMOUS_REPAIR_REPLAY.md) used a full Python class outside this restricted profile.
