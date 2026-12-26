# Runtime wiring audit

This review covers the 0.34.0 working tree based on commit `3af995f`. It combines static import analysis, inspection of placeholder and constant returns, package checks, and executable regression tests. Static reachability includes public imports, console scripts, maintenance scripts and module entry points. It does not measure frequency of use.

## What changed

| Area | Finding | Correction |
| --- | --- | --- |
| Model loading | An accelerator reference could stand in for missing weights. The server could grow a model during a normal lookup. | Discovery checks registry pairs. Loading uses the revision-aware loader and respects retirement, aliases and cache capacity. New model creation requires explicit opt-in. |
| Intent classification | The server ignored `top_k` and could return a reserved token as an intent. | The bundled model supplies ranked alternative labels. Abstention and unavailable models use explicitly marked keyword fallbacks. |
| Telemetry | The dashboard had no production event writer. Missing outcomes defaulted to correct predictions. | Intent requests record latency, source and available model measurements without prompt text. Coverage requires both a known pass flag and a verified outcome. Calibration error requires a confidence and an outcome. Unavailable gauges are omitted. |
| DSH | Offline validation dropped strict checks. Local scoring truncated the input before ranking. | The client and service use the same AST checks and ranking. Set `MICROBRAIN_FALLBACK_CPU=0` to prevent local retries after transport failures. |
| Calibration | Interpolated quantiles differed from the specified finite-sample rank. A failed recalibration could retain an earlier threshold. | Shared order-statistic selection, explicit data origin and invalidation on empty or invalid risk windows. Small windows still return a capped estimate with the guarantee flag false. |
| Weight editing | A seeded random direction replaced a promised SVD calculation. Lens listing used a missing attribute. Candidate probes temporarily modified live weights. | The tool uses the selected matrix's leading right singular vector, lists registered lenses and probes a separate router instance. The router checks shapes and finite values and publishes archives atomically. |
| Diagnostics | An inaccessible global plugin could abort local checks. The installer only exercised the hook route. | Doctor reports unreadable locations and handles malformed daemon state. The OpenHands self-test exercises both the hook and adapter. |

## Reachability

| Classification | Before | After |
| --- | ---: | ---: |
| Reachable | 424 | 438 |
| Test-only | 14 | 0 |
| Demo-only | 0 | 0 |
| No importer | 4 | 4 |
| Imported only by unreachable modules | 15 | 15 |

The four research roots are `concentric_spiral_dag`, `neural_decompiler`, `wsp_liquid_router` and `wsp_sleep_consolidation`. Their dependencies include `core.autotelic_void_explorer`. The 19 modules remain isolated from enforcement. The regression test in `tests/test_dead_modules_lint.py` checks the test-only count and the boundary of the research group.

The scan of 473 non-test Python package files found 26 empty method bodies. Of these, 24 declare protocols and two declare abstract workspace operations. The separate `NotImplementedError` sites define base methods for dynamics, barriers and sampling planners. The static dashboard at `/demo/dashboard`, synthetic replay faults, installer fixtures and mock ROS hardware retain their distinct test or demonstration roles.

## Reproduce the checks

Run these commands from the repository root with the applicable optional dependencies installed.

```sh
python scripts/dead_modules_lint.py --include-experimental
python scripts/check_bundled_models.py
python scripts/check_tcb_boundary.py
python scripts/sync_docs_counts.py
python -m aetheris_microbrains.cli verify-core --strict
python -m aetheris_microbrains.cli verify-domains --strict --conformance
python -m aetheris_microbrains.cli install openhands --self-test
python -m aetheris_microbrains.mcp_server --check
python -m pytest aetheris_microbrains/tests -q
cargo test --manifest-path rust/aetheris-rt-core/Cargo.toml
cargo test --manifest-path rust/aetheris-gate/Cargo.toml
cargo build --release --target wasm32-unknown-unknown --lib --manifest-path rust/aetheris-gate/Cargo.toml
node --test wasm-sdk/test_wasm_sdk.mjs
```

Use `aetheris doctor --hardware --json` to inspect accelerator detection. Use `aetheris world benchmark --size 10 --episodes 3 --steps 40 --seed 0` for a local toy-environment comparison with disjoint training and evaluation seeds. The Gym adapter is available from `aetheris_microbrains.world.adapters`. Active inference is accessible through `ActiveInferenceCluster` and `run_active_inference_simulation` on the Python package.

The router tool exposes `probe_patch` for synthetic route comparisons and `diagnose_trace` for supplied feature sequences. Generated probes, initialized lenses and identifier-based string encodings cannot establish real workload accuracy. Keep backups of local model state. Incompatible archives now raise errors so operators can inspect them before replacing them.

## Local results

The Windows Python 3.10 run completed in four groups with 2,441 passes and 16 skips. Seven skipped cases need Linux bubblewrap, one needs Unix sockets, three need GPU hardware, two need an Ouroboros checkout, and three need NIR or ONNX packages. The OpenHands check used the compatibility adapter because the SDK was unavailable. The Codex installer passed its self-test in a temporary project. The repository has no active Codex hook installation.

The two Rust crates passed 80 tests combined and Clippy passed for both native targets. All eight WASM SDK tests passed. The standalone C++ controller test passed with static linking on Windows. The ROS 2 host adapter and physical hardware were outside this run.

A clean Python wheel passed the repository's inventory check for 84 bundled assets. All 13 console entry points and 441 public exports resolved in the extracted wheel. The server loaded 41 distinct models under 45 names including aliases. The domain checks passed 49 cases and the conformance check covered 72 domains.

## Limits

Older telemetry files may contain historical defaults indistinguishable from explicit labels. The change leaves those records and existing calibration artifacts untouched. Field claims require independently verified outcomes and appropriate calibration data. The local checks do not certify physical equipment, external host installations or the absence of vulnerabilities.
