# Autonomous repair worker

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
