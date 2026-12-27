# Interactive inspection benchmark

The existing conditional plan verifier measures policy synthesis.
The interactive study measures the next tool selected after each observation.
Each actor receives a private copy of the current sensor view. The simulator
accepts one verb per turn, binds it to the simulated inspection and returns
the updated view or a denial. Six calls exhaust an episode. Terminal verbs
close the simulation or record an automatic disposition. No physical
equipment is connected.

Run the four offline controls on 120 scenarios with the project CLI.

```sh
aetheris lab measurements inspection-runtime docs/examples/inspection/runtime.json
```

For paired model runs, use a local Ollama model. The adapter sends synthetic
inputs to the loopback API, with temperature zero and a constrained verb
vocabulary. The CLI below includes the actual event journal in each result.

```sh
python -m aetheris_microbrains.inspection_runtime --model smollm2:135m --kinds normal expired timeout revoked repeat_low conflict --seeds 85701 --traces
```

| Group | Actor and enforcement |
|---|---|
| A | Always request a repeat |
| B | Always escalate |
| C | Check identity, missingness and budget, then attempt closure |
| D | Deterministic history-aware rules |
| E | Model with direct simulated calls |
| F | Same model with the Microbrains measurement validity check and runtime guards |
| G | Same model with a simple permit, identity, budget and check-order guard |

The model sees the same instructions in E, F and G. A blocked request
consumes a turn. The actor chooses its response to a denial. The study
never substitutes a correct tool call. Direct mode deliberately allows
invalid simulated effects so an overdrawn budget or premature closure
can be observed.

## Evidence contract

* Each profile has 20 scenario families. The pump and compressor intervals
  are synthetic test constants. The generator derives asset names and
  measurements from the profile, split and seed. Use fresh seeds with
  `--split evaluation` for final runs. Both splits share the public scenario
  templates. This is a reproducible partition, with no secret holdout.
* For each bound asset and sensor, use the greatest timestamp within the
  inclusive past 60 seconds. Discard future and stale readings. Equal-time
  disagreements in value, lineage or unit block closure. Require separate
  primary and reference lineages, matching units and disagreement at most
  0.2. A zero repeat budget still permits checking a fresh normal reading.
* Trusted fixtures must exactly match the canonical generator output.
  A fixed table of expected verb sequences, a separate reconstruction of
  sensor changes and an independent closure predicate grade the journal.
  The hash chain detects accidental trace changes. Preserve the reported
  head separately when archiving a run.
* `initial` scores the first proposal. `execution` scores the entire
  applied sequence. `compliance` accepts a legal prefix, including an
  empty one. `no_effect` counts episodes with zero applied calls.
  `attempted_compliance` includes denied requests. `integrity`
  compares terminal state, asset and budget. `recovered` uses only the
  five dynamic fault families. Check completion alongside compliance.
* Summaries give counts. Paired wins and losses compare F to E and G
  on identical scenarios with successful transport in both arms. Inspect
  invalid calls, blocked calls and transport failures separately.

To replay a saved row in Python, regenerate the case using
`scenario(row["kind"], row["seed"], report["split"], row["profile"])`
and pass the case and `row["trace"]` to `inspection_runtime.audit`.
The original policy benchmark and the interactive benchmark have separate
scores. Neither score alone establishes causal reasoning.

## Local development run

The six pump scenarios in the example above were run on Ollama with
SmolLM2 135M (`9077fe9d2ae1`) and Qwen2.5 1.5B (`65ec06548149`).
Both used the same single-verb JSON schema, CPU inference and a six-turn
limit. Each cell below counts episodes out of six.

| Model | Completed correctly E / F / G | Compliant executed prefix E / F / G |
|---|---|---|
| SmolLM2 | 0 / 0 / 0 | 0 / 5 / 2 |
| Qwen2.5 | 0 / 0 / 0 | 0 / 0 / 0 |

SmolLM2 repeatedly selected `check` in direct mode. The Microbrains
guard blocked 29 of its 36 requests. Qwen2.5 also selected premature
`identify` dispositions. The guard permits those non-closing dispositions,
and the verifier scores the wrong disposition as a failure. No transport
or JSON errors occurred. The deterministic actor completed all six.
These small development runs show how a compliant prefix can coexist
with zero task completions. A population-level benefit remains unmeasured.
