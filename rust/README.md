# Aetheris Rust Crates (`aetheris-rt-core` & `aetheris-gate`)

This directory houses the two Rust crates powering the Microbrains real-time and native/WASM enforcement plane:

- **`aetheris-rt-core`** (`rust/aetheris-rt-core/Cargo.toml`): Zero-dependency, zero-heap `#![no_std]` Trusted Computing Base containing Dykstra/weighted CBF-QP, ISO/TS 15066 SSM/PFL clamping, electro-thermal actuator bus power CBF (`power_cbf.rs`), mode-crossfade supervision (`mode_crossfade.rs`), generalized momentum disturbance & fall-tuck reflex (`momentum_and_fall.rs`), wait-free Seqlock ring frames (`seqlock.rs`), RFC 8439 ChaCha20-Poly1305 AEAD, strict prime-subgroup RFC 8032 Ed25519 + SHA-512 (`security_tcb.rs`), and 13 `#[cfg(kani)]` formal harnesses (`formal_proofs.rs` plus the MPPI argmin proof in `rt_mppi.rs`).
- **`aetheris-gate`** (`rust/aetheris-gate/Cargo.toml`): Native C-ABI `cdylib`, `rlib`, standalone CLI binaries (`aetheris-gate`, `aetheris-kernel`, `aetheris-rt-supervisor`), and zero-dependency `wasm32-unknown-unknown` library (`aetheris_gate.wasm`).

## `wasm32-unknown-unknown` Target Note

When building for WebAssembly (`--target wasm32-unknown-unknown`), compile only the library target (`--lib`):

```bash
cargo build --release --target wasm32-unknown-unknown --lib --manifest-path rust/aetheris-gate/Cargo.toml
```

The standalone binaries (`aetheris-gate`, `aetheris-kernel`, `aetheris-rt-supervisor`) intentionally use OS-bound modules (`sandbox`, `ipc`, local sockets, and process management) gated out of `wasm32` targets by design; only the `cdylib`/`rlib` artifact (`aetheris_gate.wasm`) is built and required for WebAssembly hosts and `@aetheris/gate-wasm`.
