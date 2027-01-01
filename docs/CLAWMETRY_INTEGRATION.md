# ClawMetry Integration & Verifiable Telemetry (`v0.59.0`)

Aetheris Microbrains integrates out-of-the-box with free, vanilla `pip install clawmetry` (`http://127.0.0.1:8900`, loopback fallback `:4318`, zero `clawmetry[otel]` protobuf extra required).

## Quickstart

```bash
aetheris clawmetry enable              # Auto-discover ClawMetry + verify hook coexistence
aetheris clawmetry status              # Inspect reachability, outbox lag, and stream tip hash
aetheris clawmetry sync                # Flush pending OTLP/JSON /v1/traces + /v1/logs batches
aetheris clawmetry sync --export-ocsf findings.jsonl --export-evidence-pack ./pack
aetheris clawmetry verify-stream --offline
aetheris clawmetry disable             # Stop live streaming; foreign hooks stay intact
```

## Key Guarantees

1. **Zero-Extra OTLP/JSON (`/v1/traces` + `/v1/logs`)**: Emits `gen_ai.conversation.id`, `session.id`, and `openclaw.session_id` with pre-egress DLP secret scrubbing (`redact_secrets`) and HTTP `503 Retry-After` circuit-breaker backoff.
2. **Hook-Command-Granularity Coexistence (`hook_coexistence.py`)**: Never deletes foreign hooks (ClawMetry, GitKraken `gk`, numbat, or user hooks) in either `separate` or `merged` `{matcher, hooks}` shapes. Orders Aetheris **first** in `PreToolUse` so `<2ms` deterministic blocks veto before ClawMetry phone/dashboard prompts fire, and **last** in `PostToolUse`. Use `aetheris uninstall <host>` for lossless removal.
3. **Proof-Carrying Telemetry (`telemetry-attestation/1`)**: Assigns monotonic `(stream_epoch, stream_seq)` inside SQLite WAL `clawmetry_telemetry.sqlite`, links SHA-256 hashes from `0 * 64`, tracks explicit `dropped_total`, and supports Ed25519-signed `telemetry-checkpoint/1` offline verification.
4. **Approval-Bound Escalation (`approval-envelope/1`)**: Opt-in `--clawmetry-escalate` computes bit-exact `clawmetry/approval_binding.py` `v1:<sha256>` digests plus target-file preimage SHA-256, policy epoch, IFC taint mask, expiry, and single-use nonce CAS — blocking Wait-Window TOCTOU swaps, taint escalation, replay, and hard-veto overrides via `#![no_std]` Rust/Kani/WASM and `spec/ApprovalBoundObservability.tla`.
5. **Physical AI (`/asimov`) & Security Evidence**: Projects `physical-witness/2` + MCAP v0 digests into `clawmetry.robotics.v1` JSONL journals (`CLAWMETRY_ROBOTICS_DIR`), wraps `TaskGate` with CBF slack and `max_sends = 1`, and exports `OCSF 1.8.0` (`class_uid: 2004`) and `clawmetry-evidence-pack/v1` with optional Ed25519 receipts.
