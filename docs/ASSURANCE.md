# Assurance implementation and validation

Use the [generated scope table](KANI_CURRENT.md) to identify the property, input domain, unwind bound and exclusions of each harness. The [baseline review](KANI_SCOPE.md) records historical results for a different revision. Changes to a harness invalidate its earlier execution evidence.

## Reproduce the checks

Run from the repository root. The Kani runner targets Linux.

```sh
python3 scripts/sync_docs_counts.py
python3 -m pytest -q aetheris_microbrains/tests/test_kani_evidence.py
cargo test --manifest-path rust/aetheris-rt-core/Cargo.toml
python3 scripts/check_kani_controls.py
RUSTFLAGS="--cfg loom" cargo test --release --locked --manifest-path rust/slot-model/Cargo.toml -- --nocapture
cargo run --release --example measure_cbf --manifest-path rust/aetheris-rt-core/Cargo.toml
python3 scripts/kani_ci.py matrix all
python3 scripts/kani_ci.py run fast
python3 scripts/kani_ci.py check fast
```

Update [the catalog](../spec/kani_claims.json) with each new property and run `python3 scripts/sync_docs_counts.py --write`. Review the generated diff. The inventory checks names and named cover goals against Rust source. Reviewers must check the meaning of assertions and exclusions. The native controls substitute concrete defaults and check that selected deliberately broken implementations fail. They cannot establish symbolic reachability.

## Release evidence

Push CI selects the fast set. Nightly runs the entire catalog in independent jobs, including the fast set. Each worker saves combined output to `kani.log` and metadata to `result.json`. The process deadlines are 25 minutes for the fast batch and 80 minutes per nightly job. The outer jobs reserve time for upload. A cancelled runner may lose its artifact. Missing evidence prevents acceptance.

For a release, download all nightly artifacts for one commit and attempt into separate subdirectories of `kani-evidence/`. Run `python3 scripts/kani_ci.py check all` at that checkout with matching GitHub run ID and attempt environment variables. A partial rerun mixing attempts requires a fresh full run. Reconciliation checks the selected names, command, source and configuration digest, raw log digest, completed checks and required witnesses. Inspect counterexamples, unreachable checks, failed unwind assertions and timeouts before publishing results. Preserve the artifacts with the release. A timeout leaves the claim unresolved. Record any narrower replacement as a new scope.

The implementation was exercised on Windows without Kani. The Linux proof results and CI runtime budget still need validation. Do not copy the historical success count into a new release.

## In-process slot migration

The Rust slot holds atomic bytes and a private sequence. Use `current_seq()` for observation. Use `new()` for constant initialization. `with_initial` now requires runtime initialization. Handle zero from `write` or `None` from `write_slice` as a failed publication. A zero sequence on a successful read identifies the initial frame.

A writer reserves an even sequence with compare-and-exchange, writes bytes while the sequence is odd and publishes at the next even store. In the sequentially consistent order, two equal even observations bracket a copy with no intervening publication or reservation because sequences never repeat. At the final even value retire the slot after quiescence. A stalled writer can keep the slot odd. A reader attempts at least once, returns `None` on exhaustion and preserves the previous output. Callers must decide how to handle stale data.

Loom instruments the same algorithm with two-byte frames. With a preemption bound of two, the local run explored 336 schedules for one reader, 12,786 for two readers and 5,995 for competing writers. A separate model starts one publication before exhaustion. These checks cover bounded schedules. Independent memory-model review and target contention measurements remain open.

ASMB v1 retains its separate byte format. Rust callers must keep mappings alive and enforce exclusive access for mutation across all processes and FFI callers. Respect pointer length and alignment requirements before constructing references. Never cast wire storage to the in-process slot. The Loom result does not cover external mappings.

## Projection measurements

The release example runs the flat 64-coordinate solver against 128 signed axis constraints, starting at all twos with a four-iteration cap. It validates every output coordinate and counts Rust allocator calls around each invocation. One Windows x86-64 run measured 150.6 µs cold, 89.1 µs warm median, 116.9 µs p95 and 339.9 µs maximum across 1,000 warm calls. The warm range was 253.1 µs. No warm call exceeded 1 ms and the counter observed zero allocations across 1,001 calls.

These figures describe a single host workload. Measure stack high-water usage, allocation, latency and deadline misses on the intended board under load before making deployment claims. Worst-case timing, general convergence and continuous plant invariance require separate arguments. Native C and WASM tests exercise wrapper behavior. Python parity remains test evidence.
