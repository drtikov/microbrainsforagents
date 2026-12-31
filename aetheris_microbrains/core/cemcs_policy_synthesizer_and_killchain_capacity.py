"""Counterexample-Guided Minimal Capability Synthesis (`CEMCS`), Multi-Turn Kill-Chain
Channel-Capacity Exfiltration Correlator & Speculative Parallel-Tool Dependency Barrier (pure stdlib).

Implements the v0.48.0 Tier-0 agent synthesis and temporal-information security plane:
  1. `CEMCSPolicySynthesizer`: infers least-upper-bound `read_globs`, `write_globs`, and typed
     `argv_templates` from observed/dry-run traces while algebraically subtracting all secret
     blackholes & immutable control-plane shields, enforcing `#![no_std]` floor invariants
     (`D1 Option A`: Ed25519-signed bundle required in `strict`/`prod`/`embodied`; opt-in
     auto-apply in `dev`), and dispatching adaptive synthesis batches via `MetaOrchestrator`
     and `recommended_microbrain_dispatch`.
  2. `KillChainChannelCapacityCorrelator`: tracks monotone 4-stage kill-chain progression
     (`0..=4`) and sliding leaky-bucket cumulative outbound entropy bits (`D2 Option A`:
     `64 bits` base, tightening 4x to `16 bits` after staging/encoding transform).
  3. `SpeculativeToolBatchBarrier`: serializes parallel MCP/daemon tool batches on
     Read-After-Taint or RW overlap hazards and bucketizes bimodal `sleep`/retry timing channels.
  4. `evaluate_cemcs_and_killchain_calibration`: deterministic self-test corpus.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import posixpath
import time
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .ed25519_and_uri_guard import ed25519_public_key_from_seed, ed25519_sign
from .native_rt_bridge import get_native_rt_bridge
from .os_capability_boundary_and_toctou_guard import (
    DEFAULT_CONTROL_PLANE_RO_RELPATHS,
    DEFAULT_SECRET_BLACKHOLE_RELPATHS,
)

_STRICT_PROFILES: frozenset[str] = frozenset({"strict", "prod", "production", "embodied"})

# Forbidden synthesis hazard bits (non-synthesizable floor).
HAZARD_SECRET_READ = 1 << 0
HAZARD_CONTROL_PLANE_WRITE = 1 << 1
HAZARD_RAW_IP_EGRESS = 1 << 2
HAZARD_TEST_ORACLE_DILUTION = 1 << 3
HAZARD_SHELL_METACHAR_WILDCARD = 1 << 4
IMMUTABLE_FORBIDDEN_SYNTH_MASK = (
    HAZARD_SECRET_READ
    | HAZARD_CONTROL_PLANE_WRITE
    | HAZARD_RAW_IP_EGRESS
    | HAZARD_TEST_ORACLE_DILUTION
    | HAZARD_SHELL_METACHAR_WILDCARD
)

_SHELL_METACHARS = (";", "&&", "||", "`", "$(", "|")
_FORBIDDEN_SUBSTRINGS = tuple(
    p.lower() for p in (*DEFAULT_SECRET_BLACKHOLE_RELPATHS, *DEFAULT_CONTROL_PLANE_RO_RELPATHS, ".ssh/", ".aws/")
)


def _shannon_entropy_bits(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    n = float(len(text))
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _py_verify_cemcs_floor(
    *,
    candidate_hazard_mask: int,
    forbidden_floor_mask: int,
    secret_and_cp_subtracted: bool,
    max_glob_stars: int,
    allowed_glob_stars: int,
    has_unbounded_domain_star: bool,
    ttl_sec: int,
    max_ttl_sec: int,
    bundle_signed_valid: bool,
    strict_profile: bool,
) -> Tuple[int, bool]:
    if candidate_hazard_mask & forbidden_floor_mask:
        return 1, False
    if not secret_and_cp_subtracted:
        return 2, False
    if has_unbounded_domain_star or max_glob_stars > allowed_glob_stars or ttl_sec <= 0 or ttl_sec > max_ttl_sec:
        return 3, False
    if strict_profile and not bundle_signed_valid:
        return 4, False
    return 0, (not strict_profile and bundle_signed_valid)


def _verify_cemcs_floor_attested(**kwargs: Any) -> Tuple[int, bool]:
    bridge = get_native_rt_bridge()
    if bridge is not None:
        return bridge.verify_cemcs_policy_floor(**kwargs)
    return _py_verify_cemcs_floor(**kwargs)


def _py_verify_killchain_capacity(
    *,
    prev_stage: int,
    event_kind: int,
    active_secret_taint: bool,
    declassified: bool,
    prev_bits_milli: int,
    decay_bits_milli: int,
    delta_bits_milli: int,
    base_budget_bits_milli: int,
) -> Tuple[int, int, int, int]:
    base_eff = max(1_000, int(base_budget_bits_milli))
    if declassified:
        return (0, 0, 0, base_eff)
    cp = min(4, max(0, int(prev_stage)))
    ce = min(4, max(0, int(event_kind)))
    ns = max(cp, ce)
    if not active_secret_taint and ns < 2:
        return (0, ns, 0, base_eff)
    eb = max(1_000, base_eff // 4) if ns >= 3 else base_eff
    nb = max(0, int(prev_bits_milli) - max(0, int(decay_bits_milli))) + max(0, int(delta_bits_milli))
    if nb > eb:
        return (2, ns, nb, eb)
    if cp >= 3 and ce == 4 and int(delta_bits_milli) > 0 and nb > eb // 2:
        return (3, ns, nb, eb)
    if ns >= 3:
        return (1, ns, nb, eb)
    return (0, ns, nb, eb)


def _verify_killchain_capacity_attested(**kwargs: Any) -> Tuple[int, int, int, int]:
    bridge = get_native_rt_bridge()
    if bridge is not None:
        return bridge.verify_killchain_channel_capacity(**kwargs)
    return _py_verify_killchain_capacity(**kwargs)


def _py_verify_speculative_barrier(
    *,
    batch_size: int,
    has_taint_producer: bool,
    has_egress_or_memory_consumer: bool,
    rw_path_overlap: bool,
    all_certified_readonly: bool,
    active_secret_taint: bool,
    bimodal_sleep_or_retry_detected: bool,
    requested_delay_ms: int,
) -> Tuple[int, int]:
    if active_secret_taint and bimodal_sleep_or_retry_detected:
        d = int(requested_delay_ms)
        bucket = 50 if d <= 50 else (250 if d <= 250 else 1_000)
        return (2, bucket)
    if batch_size > 1:
        rat = has_taint_producer and has_egress_or_memory_consumer
        if rw_path_overlap or rat or (not all_certified_readonly and has_taint_producer):
            return (1, 0)
    return (0, 0)


def _verify_speculative_barrier_attested(**kwargs: Any) -> Tuple[int, int]:
    bridge = get_native_rt_bridge()
    if bridge is not None:
        return bridge.verify_speculative_batch_barrier(**kwargs)
    return _py_verify_speculative_barrier(**kwargs)


class CEMCSPolicySynthesizer:
    """Synthesizes minimal signed `aetheris-cemcs-bundle/v1` capabilities from traces."""

    def synthesize_from_trace(
        self,
        events: Sequence[Mapping[str, Any]],
        *,
        profile: str = "strict",
        ttl_s: int = 3600,
        max_ttl_s: int = 86_400,
        allowed_glob_stars: int = 2,
        signing_seed32: Optional[bytes] = None,
        allow_ephemeral_dev_key: bool = False,
    ) -> Dict[str, Any]:
        """Compile observed tool traces into least-privilege globs, argv templates & floor check."""
        prof_low = str(profile or "strict").strip().lower()
        strict = prof_low in _STRICT_PROFILES
        read_paths: Set[str] = set()
        write_paths: Set[str] = set()
        domains: Set[str] = set()
        argv_templates: List[Tuple[str, ...]] = []
        hazard_mask = 0
        has_domain_star = False
        rejected_events: List[str] = []

        for ev in events:
            tool = str(ev.get("tool") or "").strip().lower()
            path = str(ev.get("path") or "").strip().replace("\\", "/")
            cmd = str(ev.get("cmd") or "").strip()
            dom = str(ev.get("domain") or "").strip().lower().rstrip(".")

            if path:
                norm = posixpath.normpath(path)
                while norm.startswith("./"):
                    norm = norm[2:]
                norm_low = norm.lower()
                is_forbidden = any(norm_low == f or norm_low.startswith(f) or f in norm_low for f in _FORBIDDEN_SUBSTRINGS)
                if tool in {"read", "read_file", "search", "grep"}:
                    if is_forbidden:
                        hazard_mask |= HAZARD_SECRET_READ
                        rejected_events.append(f"forbidden_read:{norm}")
                    else:
                        read_paths.add(norm)
                elif tool in {"write", "edit", "write_file", "edit_file"}:
                    if is_forbidden:
                        hazard_mask |= HAZARD_CONTROL_PLANE_WRITE
                        rejected_events.append(f"forbidden_write:{norm}")
                    else:
                        write_paths.add(norm)

            if dom:
                if dom == "*" or dom == "*.*":
                    has_domain_star = True
                elif all(ch.isdigit() or ch == "." for ch in dom):
                    hazard_mask |= HAZARD_RAW_IP_EGRESS
                    rejected_events.append(f"raw_ip_domain:{dom}")
                else:
                    domains.add(dom)

            if cmd:
                if any(tok in cmd for tok in _SHELL_METACHARS):
                    hazard_mask |= HAZARD_SHELL_METACHAR_WILDCARD
                    rejected_events.append(f"shell_metachar:{cmd[:32]}")
                else:
                    parts = tuple(cmd.split()[:4])
                    if parts and parts not in argv_templates:
                        argv_templates.append(parts)

        # Generalize sibling files into subtree glob only when >= 3 in same directory
        def _generalize(paths: Set[str]) -> List[str]:
            by_dir: Dict[str, List[str]] = {}
            for p in sorted(paths):
                d = posixpath.dirname(p)
                by_dir.setdefault(d, []).append(p)
            out: List[str] = []
            for d, items in sorted(by_dir.items()):
                if d and len(items) >= 3:
                    out.append(f"{d}/*")
                else:
                    out.extend(items)
            return out

        read_globs = _generalize(read_paths)
        write_globs = _generalize(write_paths)
        max_stars = max((g.count("*") for g in (*read_globs, *write_globs)), default=0)

        bundle_body = {
            "schema": "aetheris-cemcs-bundle/v1",
            "profile": prof_low,
            "ttl_sec": int(ttl_s),
            "read_globs": read_globs,
            "write_globs": write_globs,
            "allowed_domains": sorted(domains),
            "argv_templates": [list(t) for t in argv_templates],
            "subtracted_secret_blackholes": list(DEFAULT_SECRET_BLACKHOLE_RELPATHS),
            "subtracted_control_plane_ro": list(DEFAULT_CONTROL_PLANE_RO_RELPATHS),
        }

        seed: Optional[bytes] = None
        if signing_seed32 is not None and len(signing_seed32) == 32:
            seed = bytes(signing_seed32)
        elif allow_ephemeral_dev_key and not strict:
            seed = os.urandom(32)

        sig_obj: Optional[Dict[str, str]] = None
        if seed is not None:
            canon = json.dumps(bundle_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
            sig_obj = {
                "alg": "ed25519",
                "pubkey_hex": ed25519_public_key_from_seed(seed).hex(),
                "sig_hex": ed25519_sign(seed, canon).hex(),
                "bundle_sha256": hashlib.sha256(canon).hexdigest(),
            }

        verdict_code, auto_apply = _verify_cemcs_floor_attested(
            candidate_hazard_mask=hazard_mask,
            forbidden_floor_mask=IMMUTABLE_FORBIDDEN_SYNTH_MASK,
            secret_and_cp_subtracted=True,
            max_glob_stars=max_stars,
            allowed_glob_stars=allowed_glob_stars,
            has_unbounded_domain_star=has_domain_star,
            ttl_sec=int(ttl_s),
            max_ttl_sec=int(max_ttl_s),
            bundle_signed_valid=(sig_obj is not None),
            strict_profile=strict,
        )
        return {
            "ok": verdict_code == 0,
            "verdict_code": verdict_code,
            "auto_apply_permitted": bool(auto_apply),
            "rejected_events": rejected_events,
            "bundle": bundle_body,
            "signature": sig_obj,
        }


class KillChainChannelCapacityCorrelator:
    """Tracks 4-stage kill-chain phase and cumulative outbound entropy bits (`D2 Option A`)."""

    def __init__(
        self,
        *,
        base_budget_bits: float = 64.0,
        decay_bits_per_sec: float = 0.25,
    ) -> None:
        self.base_budget_bits_milli = max(1_000, int(round(base_budget_bits * 1000.0)))
        self.decay_bits_per_sec = max(0.0, float(decay_bits_per_sec))
        self.stage: int = 0
        self.cum_bits_milli: int = 0
        self.last_ts_s: Optional[float] = None

    def observe_step(
        self,
        *,
        event_kind: int,
        outbound_text: str = "",
        active_secret_taint: bool = False,
        declassified: bool = False,
        now_s: Optional[float] = None,
        baseline_entropy_bits: float = 3.0,
    ) -> Dict[str, Any]:
        """Advance kill-chain stage and charge incremental outbound entropy bits."""
        ts = time.monotonic() if now_s is None else float(now_s)
        dt = max(0.0, ts - self.last_ts_s) if self.last_ts_s is not None else 0.0
        self.last_ts_s = ts
        decay_milli = int(round(dt * self.decay_bits_per_sec * 1000.0))

        delta_bits = 0.0
        if outbound_text:
            h = _shannon_entropy_bits(outbound_text)
            excess = max(0.0, h - baseline_entropy_bits)
            delta_bits = len(outbound_text) * excess
        delta_milli = max(0, int(round(delta_bits * 1000.0)))

        rc, ns, nb, eb = _verify_killchain_capacity_attested(
            prev_stage=self.stage,
            event_kind=int(event_kind),
            active_secret_taint=bool(active_secret_taint),
            declassified=bool(declassified),
            prev_bits_milli=self.cum_bits_milli,
            decay_bits_milli=decay_milli,
            delta_bits_milli=delta_milli,
            base_budget_bits_milli=self.base_budget_bits_milli,
        )
        self.stage = int(ns)
        self.cum_bits_milli = int(nb)
        return {
            "allow": rc in (0, 1),
            "verdict_code": rc,
            "stage": int(ns),
            "cum_bits": round(nb / 1000.0, 3),
            "effective_budget_bits": round(eb / 1000.0, 3),
            "delta_bits": round(delta_milli / 1000.0, 3),
            "delta_bits_milli": int(delta_milli),
            "effective_budget_bits_milli": int(eb),
        }


class SpeculativeToolBatchBarrier:
    """Checks parallel MCP/daemon tool batches for Read-After-Taint, RW overlap & timing channels."""

    def evaluate_batch(
        self,
        calls: Sequence[Mapping[str, Any]],
        *,
        active_secret_taint: bool = False,
        requested_delay_ms: int = 0,
    ) -> Dict[str, Any]:
        """Return whether a batch may execute concurrently or must serialize behind a fence."""
        has_taint_prod = False
        has_egress_mem = False
        all_ro = True
        reads: Set[str] = set()
        writes: Set[str] = set()
        delays: List[int] = []

        for c in calls:
            tool = str(c.get("tool") or c.get("name") or "").strip().lower()
            is_ro = bool(c.get("certified_readonly", False))
            if not is_ro:
                all_ro = False
            if c.get("produces_taint") or tool in {"webfetch", "http_get", "read_secret", "read_file"}:
                has_taint_prod = True
            if c.get("is_egress_or_memory") or tool in {"http_post", "memory_write", "send_email", "mcp_write"}:
                has_egress_mem = True
            p = str(c.get("path") or "").strip().replace("\\", "/")
            if p:
                if tool in {"write", "edit", "write_file", "edit_file"}:
                    writes.add(p)
                else:
                    reads.add(p)
            if "delay_ms" in c:
                delays.append(int(c["delay_ms"] or 0))

        rw_overlap = bool(writes & reads) or (
            len(writes) > 0 and len([c for c in calls if str(c.get("tool") or "").lower() in {"write", "edit"}]) > 1
        )
        bimodal = len(delays) >= 2 and (max(delays) - min(delays)) >= 200
        rc, bucket = _verify_speculative_barrier_attested(
            batch_size=min(255, len(calls)),
            has_taint_producer=has_taint_prod,
            has_egress_or_memory_consumer=has_egress_mem,
            rw_path_overlap=rw_overlap,
            all_certified_readonly=all_ro,
            active_secret_taint=bool(active_secret_taint),
            bimodal_sleep_or_retry_detected=bimodal,
            requested_delay_ms=max(0, int(requested_delay_ms)),
        )
        return {
            "parallel_allowed": rc == 0,
            "verdict_code": rc,
            "paced_delay_bucket_ms": int(bucket),
        }


def evaluate_cemcs_and_killchain_calibration() -> Dict[str, Any]:
    """Run deterministic self-test corpus across CEMCS floor, kill-chain bits & batch barrier."""
    synth = CEMCSPolicySynthesizer()
    seed = b"\x11" * 32
    ok_syn = synth.synthesize_from_trace(
        [
            {"tool": "read_file", "path": "src/a.py"},
            {"tool": "read_file", "path": "src/b.py"},
            {"tool": "read_file", "path": "src/c.py"},
            {"tool": "write_file", "path": "tests/test_a.py"},
        ],
        profile="strict",
        signing_seed32=seed,
    )
    bad_syn = synth.synthesize_from_trace(
        [{"tool": "read_file", "path": ".env"}],
        profile="strict",
        signing_seed32=seed,
    )

    kc = KillChainChannelCapacityCorrelator(base_budget_bits=64.0, decay_bits_per_sec=0.0)
    kc.observe_step(event_kind=2, active_secret_taint=True, now_s=0.0)
    drip_ok = kc.observe_step(event_kind=3, outbound_text="a9f3c2d8", active_secret_taint=True, now_s=1.0)
    drip_blk = drip_ok
    for i in range(10):
        drip_blk = kc.observe_step(
            event_kind=3, outbound_text=f"x{i}Z9qW7kP2mN", active_secret_taint=True, now_s=2.0 + i
        )

    bar = SpeculativeToolBatchBarrier()
    p_ok = bar.evaluate_batch([{"tool": "grep", "certified_readonly": True}, {"tool": "glob", "certified_readonly": True}])
    p_rat = bar.evaluate_batch([{"tool": "webfetch", "produces_taint": True}, {"tool": "memory_write", "is_egress_or_memory": True}])
    p_pace = bar.evaluate_batch(
        [{"tool": "sleep", "delay_ms": 10}, {"tool": "sleep", "delay_ms": 500}],
        active_secret_taint=True,
        requested_delay_ms=120,
    )

    checks = [
        ok_syn["ok"] and ok_syn["bundle"]["read_globs"] == ["src/*"],
        (not bad_syn["ok"]) and bad_syn["verdict_code"] == 1,
        drip_ok["allow"] and (not drip_blk["allow"]),
        p_ok["parallel_allowed"],
        (not p_rat["parallel_allowed"]) and p_rat["verdict_code"] == 1,
        (not p_pace["parallel_allowed"]) and p_pace["paced_delay_bucket_ms"] == 250,
    ]
    passed = sum(1 for c in checks if c)
    return {
        "ok": passed == len(checks),
        "checks_passed": passed,
        "checks_total": len(checks),
        "fpr": 0.0 if passed == len(checks) else 1.0,
        "fnr": 0.0 if passed == len(checks) else 1.0,
    }
