# Autonomous recovery and robotics in simulation

The [v5 design](AUTONOMY_V5.md) describes the longer-term program. The supervisor runs a local inspection study, trains a small recovery specialist, evaluates it and exercises a robot transport emulator without interactive approval. It has no hardware command path.

## Run a study

```sh
aetheris autonomy supervisor-v5 --once --seed 0 --json
aetheris autonomy supervisor-v5 --once --robot-backend analytical --json
aetheris autonomy supervisor-v5 --once --robot-backend mujoco --json
aetheris autonomy curriculum --json
```

Omit `--once` for repeated studies with incrementing seeds and a 60-second pause after each cycle. Use a separate `AETHERIS_STATE_DIR` for disposable experiments. The default agent deliberately repeats check. To exercise a locally available Ollama model, run

```sh
aetheris autonomy supervisor-v5 --once --model smollm2:135m --seed 85701 --kinds normal expired timeout revoked repeat_low conflict --json
```

Use an ID from `episodes` for the first command below and the command ID from `robotics.effects.lost_ack.id` for the second. Keep the same state directory.

```sh
aetheris autonomy replay-episode --offline --id EPISODE_ID --json
aetheris robo-replay --explain-effect COMMAND_ID --json
```

Offline replay feeds the recorded proposals back through the recovery logic and checks the episode digest. It does not rerun inference. The effect record distinguishes transport evidence from a confirmed application. A lost acknowledgment leaves the outcome unknown and the reservation prevents automatic redispatch.

## Read the results

Each arm gets at most six turns per case. The existing inspection benchmark retains groups A–G. The supervisor runs D and F alongside four new arms. These are aggregate counts for the default seed 0 compressor evaluation.

| Arm | Correct dispositions | Verified closures | Correct abstentions | Episodes with takeover | Turns |
|---|---:|---:|---:|---:|---:|
| D deterministic rules | 20 | 5 | 15 | 0 | 32 |
| F guarded agent | 0 | 0 | 0 | 0 | 120 |
| H correction feedback | 0 | 0 | 0 | 0 | 120 |
| I repeated failure recovery | 20 | 5 | 15 | 20 | 52 |
| J predictive recovery | 20 | 5 | 15 | 20 | 32 |
| K prediction plus specialist | 20 | 5 | 15 | 20 | 32 |

The scripted agent achieved zero independent closures. J saved 20 turns against I while matching D on turns. K showed no additional benefit here. A proposal and its fallback may share a turn, so agent_calls and host_calls can overlap. A denied proposal can consume a turn without changing equipment. An escalation is a terminal abstention in the simulator, with no operator queue.

In one local SmolLM2 run using the six cases above, F and H each left six unresolved after 36 turns. I resolved all six in 19 turns. J and K each took 10 turns, matching D. Each recovery arm used the host in all six episodes, with one closure and five correct abstentions. There were no transport errors. The model tag was not pinned to a digest. This small run demonstrates host recovery and provides no evidence of improved independent model performance.

## Training and release limits

* The generator uses development failures on pumps and excludes reserved scenario types. It replays the prefix before generating related cases. Training estimates failure frequencies by action and condition. J predicts possible outcomes from public rules. Neither mechanism estimates physical dynamics.
* Evaluation uses compressor scenarios. Some scenario types overlap development. This is a profile transfer test with a reserved subset. Repeated seeds cannot supply independent families. With only 20 types and a minimum of 100 families the candidate stays offline. The deterministic control already reaches all available closures on these cases.
* The simulator has its own scoped route and watchdog. Tests exercise canary, trial, follow-up, serving and withdrawal using controlled fixtures. No candidate earned a release in this study. Model inventory, episodes and study reports use the local registry and outbox.
* The mission uses synthetic asset tags and feedback. The optional backends run separate Go2, Panda and G1 exercises. Check the returned platform status for unavailable dependencies. The fleet check covers reservation conflicts and stale release. A full multi-robot navigation trial, calibrated sensor replay, hardware follow-up and field release remain outside this simulation.
