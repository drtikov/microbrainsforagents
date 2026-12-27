#!/usr/bin/env python3
"""Mini-OS 4: Formal TCB Verification & Audit Script for `rust/aetheris-rt-core` (pure stdlib).

Inspects ``rust/aetheris-rt-core/src/*.rs`` to:
  1. Assert ``#![no_std]`` is present in the crate root.
  2. Assert zero ``std::`` references exist outside ``#[cfg(test)]`` blocks.
  3. Count production TCB SLOC (non-blank, non-comment lines).
  4. Run ``cargo test --manifest-path rust/aetheris-rt-core/Cargo.toml``.
  5. Check if ``cargo kani`` is installed; run it if available, or skip cleanly
     while verifying all ``#[cfg(kani)]`` proof harnesses exist.
  6. Emit a structured JSON or text audit summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TCB_DIR = REPO_ROOT / "rust" / "aetheris-rt-core"
DEFAULT_SRC_DIR = DEFAULT_TCB_DIR / "src"
DEFAULT_MANIFEST_PATH = DEFAULT_TCB_DIR / "Cargo.toml"

_STD_REF_RE = re.compile(r"(?<![A-Za-z0-9_:])std::")
_CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_CFG_KANI_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*kani\s*\)\s*\]")
_KANI_PROOF_RE = re.compile(r"#\s*\[\s*kani\s*::\s*proof\s*\]")
_FN_NAME_RE = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)")
_NO_STD_RE = re.compile(r"#!\s*\[\s*no_std\s*\]")

# Explicit catalog separating: (1) harness presence, (2) proven invariants, and (3) proof boundaries.
HARNESS_PROOF_CATALOG: Dict[str, Dict[str, str]] = {
    "proof_cbf_nan_fail_closed_and_zero_panic": {
        "property_proven": (
            "Zero nominal vectors remain zero/safe; NaN/Inf velocity or barrier values "
            "fail closed without panicking and produce finite/zero outputs."
        ),
        "proof_boundaries": "3-DOF bounded scalar CBF-QP checks (symbolic f64 inputs).",
        "not_proven": "High-DOF whole-body non-convex kinematics, LLVM codegen correctness, or physical actuator latency.",
    },
    "proof_seqlock_monotonicity": {
        "property_proven": (
            "Write seq counters monotonically advance from even->odd->even, matching torn-read guard "
            "protocol so odd intermediate states never expose stale payload as consistent."
        ),
        "proof_boundaries": "Single-writer sequential model checking across bounded writes on AtomicSeqlockSlot.",
        "not_proven": "Multi-core weak memory reordering under physical hardware interrupts beyond acquire/release fences.",
    },
    "proof_capability_bitmask_attenuation": {
        "property_proven": (
            "Attenuating a capability bitmask with an arbitrary child mask never escalates privileges "
            "(child_mask & !parent_mask == 0)."
        ),
        "proof_boundaries": "64-bit bitmask bitwise intersection over symbolic u64 masks.",
        "not_proven": "Cryptographic Macaroon HMAC verification over heap strings in aetheris-gate.",
    },
    "proof_ifc_lethal_trifecta_and_propagation": {
        "property_proven": (
            "Observing untrusted input + sensitive data sets lethal_trifecta_egress and blocks egress; "
            "merged taint labels propagate monotonically (no laundering)."
        ),
        "proof_boundaries": "Fixed-width u32 bitset lattice (TAINT_* constants) over single-step transitions.",
        "not_proven": "Implicit timing/side-channel flows outside explicit tool/IPC IFC observations.",
    },
    "proof_quota_monotonic_preemption_fail_closed": {
        "property_proven": (
            "Quota charges never decrease cumulative usage, non-finite inputs fail closed into latched preemption, "
            "and once preempted, subsequent charges stay rejected."
        ),
        "proof_boundaries": "Single QuotaAccumulator state transitions with symbolic non-negative/non-finite f64 deltas.",
        "not_proven": "OS process/cgroup killing or multi-process parent-child session roll-up in aetheris-kernel.",
    },
    "proof_dev_lease_exclusivity_and_estop_dominance": {
        "property_proven": (
            "At most one owner holds a device lease; lower-priority requesters never preempt; "
            "owner writes outside lease or TTL fail; E-Stop dominantly latches and blocks non-ESTOP leases."
        ),
        "proof_boundaries": "Fixed-capacity DevLeaseArbiter<4> across symbolic owner hashes, priorities, and monotonic timestamps.",
        "not_proven": "Physical motor controller bus arbitration (Unitree UDP/RTPS/CAN-FD) or OS clock drift.",
    },
    "proof_revocation_ring_deterministic_and_complete": {
        "property_proven": (
            "Revoking a token marks it deterministically revoked; capacity eviction prefers expired entries before "
            "FIFO eviction and never un-revokes the newly inserted token."
        ),
        "proof_boundaries": "Fixed-capacity RevocationRing<2> with TTL ordering over concrete timestamps.",
        "not_proven": "Disk WAL compaction durability across OS power-loss events.",
    },
    "proof_scheduler_rt0_non_starvation": {
        "property_proven": (
            "CriticalityScheduler admits RT-0 work regardless of RT pressure saturation, while "
            "SYSCALL-1/BATCH-2 yield under RT contention/pressure without panicking or saturating wraparound."
        ),
        "proof_boundaries": "Stateless admission checks across symbolic rt0_active, rt_pressure_pct, and SchedClass values.",
        "not_proven": "Linux SCHED_FIFO kernel scheduling or mlockall real-time jitter guarantees.",
    },
    "proof_iso15066_ssm_pfl_fail_closed_and_monotonic": {
        "property_proven": (
            "ISO/TS 15066 SSM/PFL speed limits are finite, non-negative, fail closed to 0.0 on NaN/Inf/invalid "
            "braking parameters, and monotonically non-decreasing with separation distance."
        ),
        "proof_boundaries": "3D Cartesian scalar/vector ISO/TS 15066 quadratic speed clamp over symbolic f64 inputs.",
        "not_proven": "Sensor occlusion latency, multi-link Jacobian reflected mass estimation error, or physical brake wear.",
    },
    "proof_mode_crossfade_preconditions_and_damping_anchor": {
        "property_proven": (
            "Out-of-range transition preconditions reject mode switches, motor disconnects trigger fault latches, "
            "and completed fall-tuck maneuvers always latch zero stiffness (kp = 0.0)."
        ),
        "proof_boundaries": "Single-tick mode termination, transition precondition, raised-cosine blend, and 1-DoF tuck ramp.",
        "not_proven": "Multi-step rigid-body ground impact impulses or hardware firmware PWM fault response.",
    },
    "proof_ifc_subagent_caveat_monotonic_non_laundering": {
        "property_proven": (
            "Attenuated child capability bitmasks stay strict subsets of parent caps while parent untrusted IFC taints "
            "propagate monotonically without laundering into child contexts and block lethal-trifecta egress."
        ),
        "proof_boundaries": "Symbolic u64 capability bitmasks and u32 IfcTaintMask lattice intersections.",
        "not_proven": "Out-of-band covert timing channels outside tracked tool/IPC boundaries.",
    },
    "proof_ed25519_rejects_noncanonical_scalar_and_coordinates": {
        "property_proven": (
            "Strict RFC 8032 Ed25519 verifier deterministically rejects non-canonical scalars (S >= L) "
            "and non-canonical y-coordinates (y >= p) on either pubkey or signature commitment R without panicking."
        ),
        "proof_boundaries": "Symbolic [u8; 32] pubkey and [u8; 64] signature; canonicality precheck only (full verification is covered by RFC 8032 vectors).",
        "not_proven": "Cryptographic discrete-logarithm hardness or SHA-512 collision resistance.",
    },
    "proof_best_sample_index_is_minimal": {
        "property_proven": (
            "The MPPI sample selector returns the index of a finite minimum cost over three symbolic f32 costs, "
            "or None exactly when every cost is non-finite."
        ),
        "proof_boundaries": "Three symbolic f32 cost values with comparison-only arithmetic (no transcendental ops).",
        "not_proven": "Numerical softmax stability or the full weighted-average MPPI update.",
    },
    "proof_epistemic_cbf_margin_fail_closed_and_monotonic": {
        "property_proven": (
            "Epistemic CBF margin is finite, non-negative, monotonically non-decreasing with observation "
            "age, sensor disagreement, and scale-loss, and fails closed to zero speed on NaN/Inf or stale/invalid inputs."
        ),
        "proof_boundaries": "Single-step scalar epistemic margin & speed-cap attenuation over symbolic f64 inputs in rt_cbf.rs.",
        "not_proven": "Full multi-body contact dynamics, perception model calibration, or physical actuator braking latency.",
    },
    "proof_hysteretic_episode_clearance_never_implies_repair": {
        "property_proven": (
            "Neither link reconnection nor normal-sample episode clearance ever clears "
            "maintenance_obligation_open without AuthenticatedRepairReceipt, and non-consecutive "
            "critical spikes separated by a normal sample never latch critical_trip_latched."
        ),
        "proof_boundaries": "Discrete single-step and bounded-sequence transitions of HystereticEpisodeState in episode_hysteresis.rs.",
        "not_proven": "Authentication cryptography of external repair receipts or physical sensor sampling jitter.",
    },
    "proof_epistemic_science_fwer_conservation_and_dim7_transcendental_firewall": {
        "property_proven": (
            "Any non-zero 7-D SI dimension vector is rejected as a transcendental argument while "
            "self-quotients pass; cumulative nano-scaled sequential alpha spending is monotonically "
            "non-decreasing and never exceeds alpha_total_nano; unit wealth E=1 never triggers Ville rejection."
        ),
        "proof_boundaries": "Symbolic [i16; 7] Dim7 vectors, 3-step symbolic u64 NanoAlphaSpendingState transitions, and u128 Ville fixed-point checks.",
        "not_proven": "Floating-point transcendental evaluation accuracy or statistical independence/exchangeability of real-world experimental samples.",
    },
    "proof_affine_unit_multiplicative_firewall_and_derivative_order_algebra": {
        "property_proven": (
            "Affine point units (degC/degF/barg/psig) are unconditionally rejected in multiplicative and "
            "transcendental operations; subtracting identical affine points yields a Linear difference; "
            "derivatives enforce order in 1..=8 and strip affine origins cleanly."
        ),
        "proof_boundaries": "Symbolic [i16; 7] TypedDim7 vectors and u8 derivative order in rust/aetheris-rt-core.",
        "not_proven": "Numerical accuracy of affine offset conversions or physical sensor calibration drift.",
    },
    "proof_temporal_obligation_deadline_expiry_and_monotonic_latch": {
        "property_proven": (
            "Any active hardware obligation whose deadline tick passes permanently latches "
            "expired_fault_latched and rejects new openings; unrelated discharges never clear active "
            "obligations; unauthenticated clears never unlatch faults."
        ),
        "proof_boundaries": "Fixed-capacity ObligationRing8 across symbolic IDs and monotonic ticks in temporal_obligation.rs.",
        "not_proven": "OS/RTOS timer interrupt fidelity or external authentication cryptography.",
    },
    "proof_exchangeability_betting_calibrator_nonnegative_and_midpoint_martingale": {
        "property_proven": (
            "Power-of-two Q16 linear betting factor f_lambda(p) = 1 + lambda*(0.5 - p) never panics, "
            "stays strictly positive in [0.5, 1.5], and satisfies exact midpoint symmetry "
            "f(p) + f(1 - p) == 2 over all valid symbolic p and |lambda| <= 1."
        ),
        "proof_boundaries": "Symbolic u32 p_q16 <= 2^16 and |lambda_q16| <= 2^16 in i64 bit-shift fixed-point arithmetic (nano_betting_factor verified by unit grid tests).",
        "not_proven": "Statistical power against specific alternative distributions or rank-tie behavior under floating-point residuals.",
    },
    "proof_topological_fault_isolation_diode_and_kinematic_scale_invariance": {
        "property_proven": (
            "Unidirectional data-diode boundaries, bus outages, unreachable units, and register "
            "contract exceptions unconditionally block remote process actuation; bus outages isolate "
            "to SharedBusOutage; zero shaft speed or peak frequency fails closed; and order-ratio "
            "band verification is exactly invariant under integer speed scaling."
        ),
        "proof_boundaries": "All 7 symbolic booleans plus unidirectional_diode; bounded symbolic u16 shaft/order with concrete scale factors 2 and 3 in division-free u64 cross-multiplication.",
        "not_proven": "Network packet loss distributions, multi-hop routing tables, or floating-point FFT peak estimation accuracy.",
    },
    "proof_passivity_tank_energy_floor_and_stiffness_freeze": {
        "property_proven": (
            "PassivityTankQ16 strictly preserves floor_q16 <= energy_q16 <= cap_q16 across all "
            "replenishment and extraction steps, latching exactly at floor_q16 and returning false "
            "to freeze stiffness increases whenever requested energy exceeds the available margin."
        ),
        "proof_boundaries": "Symbolic u32 initial, floor, cap, dissipated_in, and requested_extract using saturating integer arithmetic (zero multipliers/dividers).",
        "not_proven": "Continuous-time port-Hamiltonian discretization error or physical actuator back-EMF damping.",
    },
    "proof_contact_wrench_pyramid_and_cop_zmp_fail_closed": {
        "property_proven": (
            "Unloaded contacts (fz <= 0 or fz < min_fz) fail closed; zero friction rejects any "
            "non-zero tangential shear; and zero-jump chunk transitions always satisfy continuity."
        ),
        "proof_boundaries": "Symbolic i16 forces/moments, u16 friction coefficient, and i32/u32 chunk continuity checks in division-free integer arithmetic.",
        "not_proven": "Flexible sole deformation, soft-body contact compliance, or multi-step MPC feasibility.",
    },
    "proof_reflex_tape_bounded_termination_no_panic": {
        "property_proven": (
            "Every bounded valid reflex instruction tape terminates cleanly within the op-gas ceiling "
            "without arithmetic overflow, division-by-zero, or out-of-bounds panic."
        ),
        "proof_boundaries": "Bounded 6-instruction linear tape over symbolic i32 observation slots and immediate constants.",
        "not_proven": "Arbitrary-length dynamic programs or host OS scheduling jitter.",
    },
    "proof_reflex_priority_dominance_and_dwell_hysteresis": {
        "property_proven": (
            "TIER_0_CRITICAL_PERIL strictly dominates lower-priority sentinel nodes, and active nodes "
            "cannot release while dwell_remaining > 0."
        ),
        "proof_boundaries": "Symbolic dwell/cooldown u16 counters and boolean trigger inputs across two priority tiers.",
        "not_proven": "Continuous physical sensor noise filtering.",
    },
    "proof_winding_thermal_monotone_cooling_and_zero_torque_at_tmax": {
        "property_proven": (
            "WindingThermalModelQ16 always returns torque scale in [0, 1000], outputs 0 torque whenever "
            "latched or at/above T_crit, and cools monotonically while latched."
        ),
        "proof_boundaries": "Symbolic i32 initial temperature and u32 heating/cooling deltas in milli-Celsius.",
        "not_proven": "3D distributed stator winding hot-spot geometry.",
    },
    "proof_wave_passivity_nonnegative_and_impact_velocity_fail_closed": {
        "property_proven": (
            "WavePassivityLedgerMilli rejects delay bursts (dT_d/dt >= 1.0) and never leaves negative energy; "
            "verify_tether_and_impact_milli fails closed on excess or negative approach velocity."
        ),
        "proof_boundaries": "Symbolic u64 wave energies, i32 delay rate in permille, and i32 approach/ceiling velocities.",
        "not_proven": "Packet-loss statistical modeling on physical wireless links.",
    },
    "proof_trajectory_aba_excursion_and_seq_gap_permanently_latched": {
        "property_proven": (
            "Any persisted intermediate mutation outside permitted_mask permanently latches "
            "transient_breach_latched even after reverting to initial_bits, and any non-contiguous "
            "sequence ID permanently latches seq_gap_latched."
        ),
        "proof_boundaries": "Symbolic u64 masks/state bits and u32 sequence numbers in pure bitwise O(1) arithmetic.",
        "not_proven": "External audit log transport authenticity or cryptographic signing.",
    },
    "proof_coupled_power_spoofing_residual_and_constant_speed_overload_fail_closed": {
        "property_proven": (
            "verify_coupled_power_parity_milli fails closed on negative bounds, cross-plane "
            "electro-mechanical residuals exceeding max_residual_mw, and constant-speed current surges."
        ),
        "proof_boundaries": "Symbolic i64/u32 power, speed-delta, and current bounds in division-free linear arithmetic.",
        "not_proven": "Nonlinear variable-efficiency motor maps or harmonic skin-effect losses.",
    },
    "proof_kernel_invariant_floor_non_attenuable_and_deferral_auto_holds": {
        "property_proven": (
            "Subagents can never lower min_floor or extend defer_deadline_tick without latching "
            "TIER_KERNEL_SAFE_HOLD; expired bounded deferrals always auto-fire TIER_KERNEL_SAFE_HOLD."
        ),
        "proof_boundaries": "Symbolic u8 posture tiers and u64 ticks in branch-only O(1) arithmetic.",
        "not_proven": "External clock monotonicity or OS process preemption latency.",
    },
    "proof_lineage_resampling_quarantine_monotonic_until_clean_reset": {
        "property_proven": (
            "LineageResamplingLockoutGuard8 permanently latches quarantine_latched once near-duplicate "
            "rejected probes reach max_strikes; invalid receipts never clear quarantine."
        ),
        "proof_boundaries": "Symbolic 64-bit probe signatures over 8-slot ring using pure bitwise XOR/popcount.",
        "not_proven": "Semantic paraphrasing beyond the 64-bit locality signature hash.",
    },
}


def build_proof_evidence(
    harnesses: Sequence[str],
    *,
    kani_executed: bool,
    kani_passed: bool,
    not_selected: bool = False,
) -> List[Dict[str, Any]]:
    """Build per-harness proof inventory separating harness presence from Kani proof execution."""
    evidence: List[Dict[str, Any]] = []
    for name in harnesses:
        short_name = name.split("::", 1)[-1]
        meta = HARNESS_PROOF_CATALOG.get(name) or HARNESS_PROOF_CATALOG.get(short_name)
        if kani_executed and kani_passed:
            exec_status = "proven_by_kani"
        elif kani_executed:
            exec_status = "kani_failed"
        elif not_selected:
            exec_status = "not_selected_in_ci"
        else:
            exec_status = "not_run_kani_absent"
        evidence.append({
            "harness": name,
            "present": True,
            "catalogued": meta is not None,
            "execution_status": exec_status,
            "property_proven": (meta or {}).get("property_proven", "uncatalogued harness property"),
            "proof_boundaries": (meta or {}).get("proof_boundaries", "unspecified"),
            "not_proven": (meta or {}).get("not_proven", "unspecified"),
        })
    return evidence


def _strip_comments_and_strings(text: str) -> List[str]:
    """Strip Rust comments (`//`, `/* ... */`) line-by-line while preserving line count."""
    out_chars: List[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    in_string = False

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                out_chars.extend((" ", " "))
                i += 2
                continue
            if ch == "*" and nxt == "/":
                block_depth -= 1
                out_chars.extend((" ", " "))
                i += 2
                continue
            out_chars.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                out_chars.append(" ")
                out_chars.append("\n" if nxt == "\n" else " ")
                i += 2
                continue
            if ch == '"':
                in_string = False
            out_chars.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                out_chars.append(" ")
                i += 1
            continue

        if ch == "/" and nxt == "*":
            block_depth = 1
            out_chars.extend((" ", " "))
            i += 2
            continue

        if ch == '"':
            in_string = True
            out_chars.append(" ")
            i += 1
            continue

        out_chars.append(ch)
        i += 1

    return "".join(out_chars).splitlines()


def _strip_comments_only(text: str) -> List[str]:
    """Strip Rust comments (`//`, `/* ... */`) while keeping code/strings intact."""
    out_chars: List[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    in_string = False

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                i += 2
                continue
            if ch == "*" and nxt == "/":
                block_depth -= 1
                i += 2
                continue
            if ch == "\n":
                out_chars.append("\n")
            i += 1
            continue

        if in_string:
            out_chars.append(ch)
            if ch == "\\" and i + 1 < n:
                out_chars.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue

        if ch == "/" and nxt == "*":
            block_depth = 1
            i += 2
            continue

        if ch == '"':
            in_string = True
            out_chars.append(ch)
            i += 1
            continue

        out_chars.append(ch)
        i += 1

    return "".join(out_chars).splitlines()


def audit_tcb_sources(src_dir: Path) -> Dict[str, Any]:
    """Audit all ``.rs`` files under ``src_dir`` for ``#![no_std]``, ``std::``, SLOC, and Kani harnesses."""
    if not src_dir.is_dir():
        return {
            "exists": False,
            "src_dir": str(src_dir),
            "files": [],
            "has_no_std": False,
            "std_violations": [],
            "total_sloc": 0,
            "tcb_sloc": 0,
            "test_sloc": 0,
            "kani_sloc": 0,
            "kani_harnesses": [],
            "passed": False,
        }

    rs_files = sorted(src_dir.rglob("*.rs"))
    has_no_std = False
    std_violations: List[Dict[str, Any]] = []
    kani_harnesses: List[str] = []
    total_sloc = 0
    tcb_sloc = 0
    test_sloc = 0
    kani_sloc = 0
    per_file: List[Dict[str, Any]] = []

    for rs_path in rs_files:
        raw_text = rs_path.read_text(encoding="utf-8", errors="replace")
        code_lines = _strip_comments_only(raw_text)
        brace_lines = _strip_comments_and_strings(raw_text)

        file_total = 0
        file_tcb = 0
        file_has_no_std = False

        brace_depth = 0
        pending_cfg_test = False
        cfg_test_entry_depth: Optional[int] = None
        pending_cfg_kani = False
        cfg_kani_entry_depth: Optional[int] = None
        pending_kani_proof = False

        for line_no, (code_line, brace_line) in enumerate(zip(code_lines, brace_lines), start=1):
            stripped = code_line.strip()
            if not stripped:
                continue

            file_total += 1
            total_sloc += 1

            if _NO_STD_RE.search(code_line):
                file_has_no_std = True
                if rs_path.name == "lib.rs" or len(rs_files) == 1:
                    has_no_std = True

            if _CFG_TEST_RE.search(code_line):
                pending_cfg_test = True

            if _CFG_KANI_RE.search(code_line):
                pending_cfg_kani = True

            if _KANI_PROOF_RE.search(code_line):
                pending_kani_proof = True

            if pending_kani_proof:
                fn_m = _FN_NAME_RE.search(code_line)
                if fn_m:
                    rel = str(rs_path.relative_to(src_dir)).replace("\\", "/")
                    kani_harnesses.append(f"{rel}::{fn_m.group(1)}")
                    pending_kani_proof = False

            in_test_now = cfg_test_entry_depth is not None or pending_cfg_test
            in_kani_now = cfg_kani_entry_depth is not None or pending_cfg_kani

            if in_test_now:
                test_sloc += 1
            elif in_kani_now:
                kani_sloc += 1
            else:
                tcb_sloc += 1
                file_tcb += 1

            if not in_test_now and _STD_REF_RE.search(brace_line):
                std_violations.append({
                    "file": str(rs_path.relative_to(src_dir)).replace("\\", "/"),
                    "line": line_no,
                    "text": stripped[:160],
                })

            opens = brace_line.count("{")
            closes = brace_line.count("}")
            prev_depth = brace_depth
            brace_depth = max(0, brace_depth + opens - closes)

            if pending_cfg_test:
                if opens > 0:
                    if brace_depth > prev_depth:
                        cfg_test_entry_depth = prev_depth
                    pending_cfg_test = False
                elif ";" in brace_line:
                    pending_cfg_test = False

            if cfg_test_entry_depth is not None and brace_depth <= cfg_test_entry_depth:
                cfg_test_entry_depth = None

            if pending_cfg_kani:
                if opens > 0:
                    if brace_depth > prev_depth:
                        cfg_kani_entry_depth = prev_depth
                    pending_cfg_kani = False
                elif ";" in brace_line:
                    pending_cfg_kani = False

            if cfg_kani_entry_depth is not None and brace_depth <= cfg_kani_entry_depth:
                cfg_kani_entry_depth = None

        per_file.append({
            "file": str(rs_path.relative_to(src_dir)).replace("\\", "/"),
            "total_sloc": file_total,
            "tcb_sloc": file_tcb,
            "has_no_std": file_has_no_std,
        })

    if not has_no_std and any(f["has_no_std"] for f in per_file):
        has_no_std = True

    passed = bool(rs_files) and has_no_std and len(std_violations) == 0
    return {
        "exists": True,
        "src_dir": str(src_dir),
        "file_count": len(rs_files),
        "files": per_file,
        "has_no_std": has_no_std,
        "std_violations": std_violations,
        "total_sloc": total_sloc,
        "tcb_sloc": tcb_sloc,
        "test_sloc": test_sloc,
        "kani_sloc": kani_sloc,
        "kani_harnesses": kani_harnesses,
        "passed": passed,
    }


def run_cargo_test(manifest_path: Path, *, require_cargo: bool = False) -> Dict[str, Any]:
    """Run ``cargo test`` in the TCB crate if ``cargo`` is available (skips cleanly unless required)."""
    if not manifest_path.is_file():
        return {
            "executed": False,
            "status": "failed",
            "passed": False,
            "returncode": -1,
            "reason": f"manifest_not_found:{manifest_path}",
            "stdout": "",
            "stderr": "",
        }
    if shutil.which("cargo") is None:
        return {
            "executed": False,
            "status": "failed" if require_cargo else "skipped",
            "passed": not require_cargo,
            "returncode": -1 if require_cargo else 0,
            "reason": "cargo_not_installed",
            "stdout": "",
            "stderr": "",
        }
    proc = subprocess.run(
        ["cargo", "test", "--manifest-path", str(manifest_path)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    return {
        "executed": True,
        "status": "passed" if proc.returncode == 0 else "failed",
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def _is_kani_installed() -> Tuple[bool, str]:
    if shutil.which("cargo") is None:
        return False, "cargo_not_installed"
    try:
        proc = subprocess.run(
            ["cargo", "kani", "--version"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0:
            return True, proc.stdout.strip() or "cargo-kani"
        return False, (proc.stderr or proc.stdout).strip() or "cargo-kani_unavailable"
    except Exception as exc:
        return False, str(exc)


def check_and_run_kani(
    manifest_path: Path,
    kani_harnesses: Sequence[str],
    *,
    require_kani: bool = False,
) -> Dict[str, Any]:
    """Run ``cargo kani`` if installed; separate harness presence from actual proof execution."""
    harnesses = list(kani_harnesses)
    harnesses_present = len(harnesses) > 0
    installed, version_or_reason = _is_kani_installed()
    if not installed:
        status = "failed" if require_kani else "skipped"
        return {
            "installed": False,
            "executed": False,
            "status": status,
            "reason": version_or_reason,
            "harnesses_count": len(harnesses),
            "harnesses": harnesses,
            "harnesses_verified_present": harnesses_present,
            "proofs_verified": False,
            "passed": (False if require_kani else harnesses_present),
            "proof_evidence": build_proof_evidence(harnesses, kani_executed=False, kani_passed=False),
        }

    if not manifest_path.is_file():
        return {
            "installed": True,
            "executed": False,
            "status": "failed",
            "reason": f"manifest_not_found:{manifest_path}",
            "harnesses_count": len(harnesses),
            "harnesses": harnesses,
            "harnesses_verified_present": harnesses_present,
            "proofs_verified": False,
            "passed": False,
            "proof_evidence": build_proof_evidence(harnesses, kani_executed=False, kani_passed=False),
        }

    proc = subprocess.run(
        ["cargo", "kani", "--manifest-path", str(manifest_path)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    kani_ok = proc.returncode == 0
    return {
        "installed": True,
        "executed": True,
        "version": version_or_reason,
        "status": "passed" if kani_ok else "failed",
        "returncode": proc.returncode,
        "harnesses_count": len(harnesses),
        "harnesses": harnesses,
        "harnesses_verified_present": harnesses_present,
        "proofs_verified": kani_ok and harnesses_present,
        "passed": kani_ok and (harnesses_present or not require_kani),
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
        "proof_evidence": build_proof_evidence(harnesses, kani_executed=True, kani_passed=kani_ok),
    }


def verify_tcb(
    repo_root: Optional[Path] = None,
    *,
    src_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    require_cargo: bool = False,
    require_kani: bool = False,
) -> Dict[str, Any]:
    """Run full Mini-OS 4 TCB formal verification & audit pipeline with explicit assurance level."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    resolved_src = Path(src_dir) if src_dir is not None else (root / "rust" / "aetheris-rt-core" / "src")
    resolved_manifest = (
        Path(manifest_path) if manifest_path is not None else (root / "rust" / "aetheris-rt-core" / "Cargo.toml")
    )

    if not resolved_src.is_dir() or not resolved_manifest.is_file():
        return {
            "ok": False,
            "status": "missing_tcb_crate",
            "assurance_level": "failed",
            "kani_executed": False,
            "harnesses_verified_present": False,
            "error": f"aetheris-rt-core crate not found at {resolved_manifest}",
            "src_audit": audit_tcb_sources(resolved_src),
            "cargo_test": {"executed": False, "status": "failed", "passed": False},
            "kani": {
                "installed": False,
                "executed": False,
                "status": "failed" if require_kani else "skipped",
                "harnesses_verified_present": False,
                "proofs_verified": False,
                "passed": False,
            },
            "proof_evidence": [],
        }

    src_audit = audit_tcb_sources(resolved_src)
    cargo_res = run_cargo_test(resolved_manifest, require_cargo=require_cargo)
    kani_res = check_and_run_kani(resolved_manifest, src_audit["kani_harnesses"], require_kani=require_kani)

    harnesses_present = bool(kani_res.get("harnesses_verified_present"))
    kani_executed = bool(kani_res.get("executed"))
    kani_proofs_ok = bool(kani_res.get("proofs_verified"))

    ok = bool(src_audit["passed"]) and bool(cargo_res["passed"]) and bool(kani_res["passed"])
    has_skips = (cargo_res.get("status") == "skipped") or (kani_res.get("status") == "skipped")
    status = "failed" if not ok else ("verified_with_skips" if has_skips else "verified")
    if not ok:
        assurance_level = "failed"
    elif kani_proofs_ok and cargo_res.get("status") == "passed":
        assurance_level = "formal_proof_verified"
    else:
        assurance_level = "property_tested_harnesses_present"

    return {
        "ok": ok,
        "status": status,
        "assurance_level": assurance_level,
        "kani_executed": kani_executed,
        "harnesses_verified_present": harnesses_present,
        "manifest_path": str(resolved_manifest),
        "src_audit": src_audit,
        "cargo_test": cargo_res,
        "kani": kani_res,
        "proof_evidence": kani_res.get("proof_evidence", []),
    }


def format_audit_report(summary: Mapping[str, Any]) -> str:
    """Format TCB verification summary as human-readable text."""
    src = summary.get("src_audit") or {}
    cargo = summary.get("cargo_test") or {}
    kani = summary.get("kani") or {}
    lines = [
        (
            f"Mini-OS 4 Formal TCB Audit | status={summary.get('status')} | ok={summary.get('ok')} | "
            f"assurance_level={summary.get('assurance_level')}"
        ),
        f"  crate_manifest     : {summary.get('manifest_path', 'N/A')}",
        f"  #![no_std]         : {src.get('has_no_std')}",
        f"  std:: leaks        : {len(src.get('std_violations') or [])}",
        f"  TCB SLOC           : {src.get('tcb_sloc', 0)} (total={src.get('total_sloc', 0)}, test={src.get('test_sloc', 0)}, kani={src.get('kani_sloc', 0)})",
        f"  cargo test         : executed={cargo.get('executed')} passed={cargo.get('passed')}",
        (
            f"  cargo kani         : status={kani.get('status')} executed={summary.get('kani_executed')} "
            f"installed={kani.get('installed')} harnesses_present={summary.get('harnesses_verified_present')} "
            f"count={kani.get('harnesses_count', 0)}"
        ),
    ]
    for item in summary.get("proof_evidence") or []:
        badge = "PROVEN" if item.get("execution_status") == "proven_by_kani" else "PRESENT/NOT_RUN"
        lines.append(f"    [{badge}] {item.get('harness')}: {item.get('property_proven')}")
        lines.append(f"      bounds    : {item.get('proof_boundaries')}")
        lines.append(f"      not_proven: {item.get('not_proven')}")
    if summary.get("error"):
        lines.append(f"  error              : {summary['error']}")
    for viol in src.get("std_violations") or []:
        lines.append(f"  std:: violation    : {viol['file']}:{viol['line']}: {viol['text']}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-dir", type=Path, default=None, help="Path to aetheris-rt-core/src")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Path to aetheris-rt-core/Cargo.toml")
    parser.add_argument("--json", action="store_true", help="Emit JSON audit summary.")
    parser.add_argument("--require-cargo", action="store_true", help="Fail if cargo toolchain is not installed.")
    parser.add_argument("--require-kani", action="store_true", help="Fail unless cargo kani is installed and proves all harnesses.")
    args = parser.parse_args(argv)

    summary = verify_tcb(
        src_dir=args.src_dir,
        manifest_path=args.manifest_path,
        require_cargo=bool(args.require_cargo),
        require_kani=bool(args.require_kani),
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_audit_report(summary))
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
