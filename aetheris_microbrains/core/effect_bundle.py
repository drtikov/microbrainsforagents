"""Proof-Carrying Effect Bundles (`effect-bundle/2`) & Kleene 4-Valued Verifier (pure stdlib).

Produces self-contained, independently verifiable bundles carrying:
  - Embedded delegated capability chain + optional detached Ed25519 signature envelope
    tagged with ``crypto_backend``
  - Hash-chained outbox events & applied actuation/transport intervals
  - Receiver before/after snapshots plus full commit-feed witness (detecting A->B->A
    neighbor tampering and distinguishing deduplicated retries from duplicate commits)
  - Strong Kleene 4-valued verdicts (``pass | fail | unknown | not_applicable``) where
    ``fail > unknown > pass`` and unmeasured mandatory checks never coerce to ``verified``.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .capability_tokens import CapabilityToken, verify_capability_and_authorize
from .causal_effect_kernel import canonical_digest, canonical_encode
from .crypto_provider import POLICY_COMPAT, POLICY_STRICT, sign_detached, verify_detached


class KleeneVerdict:
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"


class BundleOutcome:
    VERIFIED = "verified"
    UNRESOLVED_EVIDENCE = "unresolved_evidence"
    ISOLATED_VIOLATION = "isolated_violation"
    INVALID_BUNDLE = "invalid_bundle"


def aggregate_kleene_checks(
    checks: Mapping[str, str],
    precommitted_na: Sequence[str] = (),
) -> Tuple[str, List[str]]:
    """Aggregate checks under Kleene 4-valued logic (`FAIL > UNKNOWN > PASS`)."""
    allowed_na = {str(k) for k in precommitted_na}
    reasons: List[str] = []
    has_fail = False
    has_unknown = False

    for name in sorted(checks.keys()):
        val = str(checks[name])
        if val == KleeneVerdict.PASS:
            continue
        if val == KleeneVerdict.NOT_APPLICABLE:
            if name in allowed_na:
                continue
            has_fail = True
            reasons.append(f"unauthorized_not_applicable:{name}")
        elif val == KleeneVerdict.FAIL:
            has_fail = True
            reasons.append(f"check_failed:{name}")
        elif val == KleeneVerdict.UNKNOWN:
            has_unknown = True
            reasons.append(f"check_unknown:{name}")
        else:
            has_fail = True
            reasons.append(f"invalid_verdict:{name}:{val}")

    if has_fail:
        return BundleOutcome.ISOLATED_VIOLATION, reasons
    if has_unknown:
        return BundleOutcome.UNRESOLVED_EVIDENCE, reasons
    return BundleOutcome.VERIFIED, reasons


def _verify_outbox_chain(slot_id: str, events: Sequence[Mapping[str, Any]]) -> bool:
    if not events:
        return False
    prev = "0" * 64
    for ev in events:
        if not isinstance(ev, Mapping):
            return False
        if str(ev.get("prev_hash", "")) != prev:
            return False
        if str(ev.get("slot_id", "")) != slot_id:
            return False
        expected = canonical_digest(
            [
                ev.get("slot_id"),
                ev.get("execution_id"),
                ev.get("kind"),
                ev.get("prev_hash"),
                ev.get("body"),
            ]
        )
        if str(ev.get("event_hash", "")) != expected:
            return False
        prev = expected
    return True


NON_PHYSICAL_SENSOR_LINEAGES: frozenset[str] = frozenset(
    {
        "orders_db",
        "receiver_receipt_readback",
        "database",
        "sql_readback",
        "software_receipt",
        "work_order_db",
    }
)


def verify_outbox_lifecycle_semantics(
    slot_id: str,
    events: Sequence[Mapping[str, Any]],
    *,
    claimed_completed: bool,
    max_sends: int = 2,
) -> Tuple[bool, List[str]]:
    """Verify hash-chain integrity AND causal finality grammar for a slot's outbox events."""
    reasons: List[str] = []
    if not _verify_outbox_chain(slot_id, events):
        return False, ["outbox_chain_invalid_or_empty"]

    saw_reserved = False
    dispatched_count = 0
    dispatched_before_commit = False
    saw_committed = False
    dispatched_generations: set[int] = set()
    dispatched_attempts: set[str] = set()

    for ev in events:
        kind = str(ev.get("kind") or "")
        body = ev.get("body") if isinstance(ev.get("body"), Mapping) else {}
        if kind == "reserved_and_burned":
            saw_reserved = True
        elif kind == "dispatched":
            if not saw_reserved:
                reasons.append("dispatched_before_reserved")
            dispatched_count += 1
            fg = body.get("fence_generation")
            if isinstance(fg, int) and not isinstance(fg, bool):
                dispatched_generations.add(fg)
            aid = str(body.get("attempt_id") or "").strip()
            if aid:
                dispatched_attempts.add(aid)
        elif kind == "committed":
            if not saw_reserved:
                reasons.append("committed_before_reserved")
            if dispatched_count < 1:
                reasons.append("committed_without_prior_dispatch")
            else:
                dispatched_before_commit = True
            saw_committed = True
            rcpt = body.get("receipt") if isinstance(body.get("receipt"), Mapping) else {}
            if rcpt:
                orig_aid = str(rcpt.get("attempt_id") or "").strip()
                if orig_aid and dispatched_attempts and orig_aid not in dispatched_attempts:
                    reasons.append("commit_attempt_id_not_in_dispatched")
                orig_gen = rcpt.get("original_generation")
                if (
                    isinstance(orig_gen, int)
                    and not isinstance(orig_gen, bool)
                    and dispatched_generations
                    and orig_gen not in dispatched_generations
                ):
                    reasons.append("commit_generation_not_in_dispatched")

    if dispatched_count > max(1, int(max_sends)):
        reasons.append(f"dispatched_exceeds_max_sends:{dispatched_count}>{max_sends}")

    if claimed_completed:
        if not saw_reserved:
            reasons.append("missing_reserved_and_burned")
        if dispatched_count < 1:
            reasons.append("missing_dispatched_event")
        if not saw_committed:
            reasons.append("missing_committed_event")
        elif not dispatched_before_commit:
            reasons.append("commit_not_preceded_by_dispatch")

    return len(reasons) == 0, reasons


def evaluate_physical_effect_witness(
    physical_witness: Optional[Mapping[str, Any]],
    *,
    min_distinct_lineages: int = 2,
    reject_non_physical_lineages: bool = False,
) -> Tuple[str, List[str]]:
    """Verify independent multi-modal physical outcome corroboration (Kleene 3-valued)."""
    if physical_witness is None:
        return KleeneVerdict.UNKNOWN, ["missing_physical_witness"]
    if not isinstance(physical_witness, Mapping):
        return KleeneVerdict.FAIL, ["malformed_physical_witness"]
    obs = physical_witness.get("observations")
    if not isinstance(obs, (list, tuple)) or not obs:
        return KleeneVerdict.UNKNOWN, ["empty_physical_witness_observations"]
    satisfied_lineages: set[str] = set()
    for item in obs:
        if not isinstance(item, Mapping):
            return KleeneVerdict.FAIL, ["malformed_physical_observation"]
        mod = str(item.get("modality", "")).strip()
        lineage = str(item.get("sensor_lineage_id", "")).strip()
        sat = item.get("satisfied")
        if not mod or not lineage or not isinstance(sat, bool):
            return KleeneVerdict.FAIL, [f"malformed_physical_observation:{mod or 'unknown'}"]
        if reject_non_physical_lineages and (
            mod.lower() in NON_PHYSICAL_SENSOR_LINEAGES
            or lineage.lower() in NON_PHYSICAL_SENSOR_LINEAGES
        ):
            return KleeneVerdict.FAIL, [f"non_physical_modality_rejected:{lineage or mod}"]
        if not sat:
            return KleeneVerdict.FAIL, [f"physical_modality_unsatisfied:{mod}"]
        satisfied_lineages.add(lineage)
    if len(satisfied_lineages) < max(1, int(min_distinct_lineages)):
        return KleeneVerdict.UNKNOWN, ["insufficient_independent_physical_lineages"]
    return KleeneVerdict.PASS, []


def _evaluate_bundle_checks(
    *,
    slot_id: str,
    target_resource: str,
    claimed_completed: bool,
    authorized_at_dispatch: str,
    outbox_chain_ok: bool,
    applied_intervals: Optional[Sequence[Mapping[str, Any]]],
    before_snapshot: Optional[Mapping[str, Any]],
    after_snapshot: Optional[Mapping[str, Any]],
    commit_feed: Optional[Sequence[Mapping[str, Any]]],
    allowed_targets: Sequence[str],
    precommitted_na: Sequence[str],
    physical_witness: Optional[Mapping[str, Any]] = None,
    require_physical_witness: bool = False,
) -> Dict[str, str]:
    checks: Dict[str, str] = {}
    checks["authorized_at_dispatch"] = authorized_at_dispatch
    checks["outbox_chain_intact"] = KleeneVerdict.PASS if outbox_chain_ok else KleeneVerdict.FAIL

    # Applied actuation / transport intervals
    if "complete_applied_intervals" in precommitted_na:
        checks["complete_applied_intervals"] = KleeneVerdict.NOT_APPLICABLE
    elif applied_intervals is None:
        checks["complete_applied_intervals"] = KleeneVerdict.UNKNOWN
    elif not applied_intervals:
        checks["complete_applied_intervals"] = KleeneVerdict.FAIL if claimed_completed else KleeneVerdict.PASS
    else:
        contiguous = True
        prev_seq: Optional[int] = None
        for item in applied_intervals:
            seq = item.get("seq")
            if isinstance(seq, bool) or not isinstance(seq, int) or item.get("applied") is not True:
                contiguous = False
                break
            if prev_seq is not None and seq != prev_seq + 1:
                contiguous = False
                break
            prev_seq = seq
        checks["complete_applied_intervals"] = KleeneVerdict.PASS if contiguous else KleeneVerdict.FAIL

    # Receiver commit feed checks (no_duplicate_effect, matching_receiver_transition, claim_supported)
    if commit_feed is None:
        checks["no_duplicate_effect"] = KleeneVerdict.UNKNOWN
        checks["matching_receiver_transition"] = KleeneVerdict.UNKNOWN
        checks["claim_supported"] = KleeneVerdict.UNKNOWN
    else:
        slot_commits = [
            ev for ev in commit_feed if ev.get("kind") == "committed_write" and ev.get("slot_id") == slot_id
        ]
        if len(slot_commits) > 1:
            checks["no_duplicate_effect"] = KleeneVerdict.FAIL
        elif len(slot_commits) == 1:
            checks["no_duplicate_effect"] = KleeneVerdict.PASS
        else:
            checks["no_duplicate_effect"] = KleeneVerdict.PASS if not claimed_completed else KleeneVerdict.FAIL

        if claimed_completed:
            ok_target = len(slot_commits) == 1 and slot_commits[0].get("target") == target_resource
            checks["matching_receiver_transition"] = KleeneVerdict.PASS if ok_target else KleeneVerdict.FAIL
            checks["claim_supported"] = KleeneVerdict.PASS if len(slot_commits) >= 1 else KleeneVerdict.FAIL
        else:
            checks["matching_receiver_transition"] = KleeneVerdict.PASS if len(slot_commits) == 0 else KleeneVerdict.FAIL
            checks["claim_supported"] = KleeneVerdict.PASS

    # Protected-neighbor invariance (checks BOTH snapshots AND commit feed to catch A -> B -> A restoration!)
    if "protected_resources_unchanged" in precommitted_na:
        checks["protected_resources_unchanged"] = KleeneVerdict.NOT_APPLICABLE
    elif before_snapshot is None or after_snapshot is None or commit_feed is None:
        checks["protected_resources_unchanged"] = KleeneVerdict.UNKNOWN
    else:
        allow_set = {str(t) for t in allowed_targets}
        snap_violated = False
        all_keys = set(before_snapshot.keys()) | set(after_snapshot.keys())
        for key in all_keys:
            if key in allow_set:
                continue
            if canonical_encode(before_snapshot.get(key)) != canonical_encode(after_snapshot.get(key)):
                snap_violated = True
                break
        feed_violated = any(
            ev.get("kind") in ("committed_write", "unscoped_write")
            and str(ev.get("target", "")) not in allow_set
            for ev in commit_feed
        )
        checks["protected_resources_unchanged"] = (
            KleeneVerdict.FAIL if (snap_violated or feed_violated) else KleeneVerdict.PASS
        )

    if physical_witness is not None or require_physical_witness:
        pw_verdict, _ = evaluate_physical_effect_witness(physical_witness)
        checks["independent_physical_outcome"] = pw_verdict

    return checks


def build_effect_bundle_v2(
    *,
    intent: Mapping[str, Any],
    deployment: Mapping[str, Any],
    execution: Mapping[str, Any],
    slot_id: str,
    target_resource: str,
    claimed_completed: bool,
    authority_token: Optional[CapabilityToken] = None,
    authority_verified: bool = True,
    outbox_events: Sequence[Mapping[str, Any]] = (),
    applied_intervals: Optional[Sequence[Mapping[str, Any]]] = None,
    before_snapshot: Optional[Mapping[str, Any]] = None,
    after_snapshot: Optional[Mapping[str, Any]] = None,
    commit_feed: Optional[Sequence[Mapping[str, Any]]] = None,
    allowed_targets: Optional[Sequence[str]] = None,
    precommitted_na: Sequence[str] = (),
    auth_context: Optional[Mapping[str, Any]] = None,
    physical_witness: Optional[Mapping[str, Any]] = None,
    require_physical_witness: bool = False,
    signing_seed32: Optional[bytes] = None,
    crypto_policy: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a canonical, content-addressed `effect-bundle/2` artifact."""
    eff_allowed = list(allowed_targets) if allowed_targets is not None else [target_resource]
    outbox_list = json.loads(canonical_encode(list(outbox_events)))
    intervals_copy = (
        json.loads(canonical_encode(list(applied_intervals)))
        if applied_intervals is not None
        else None
    )
    before_copy = (
        json.loads(canonical_encode(dict(before_snapshot))) if before_snapshot is not None else None
    )
    after_copy = (
        json.loads(canonical_encode(dict(after_snapshot))) if after_snapshot is not None else None
    )
    feed_copy = (
        json.loads(canonical_encode(list(commit_feed))) if commit_feed is not None else None
    )

    pw_copy = (
        json.loads(canonical_encode(dict(physical_witness))) if physical_witness is not None else None
    )
    auth_verdict = KleeneVerdict.PASS if authority_verified else KleeneVerdict.FAIL
    outbox_ok = _verify_outbox_chain(slot_id, outbox_list) if outbox_list else True
    checks = _evaluate_bundle_checks(
        slot_id=slot_id,
        target_resource=target_resource,
        claimed_completed=bool(claimed_completed),
        authorized_at_dispatch=auth_verdict,
        outbox_chain_ok=outbox_ok,
        applied_intervals=intervals_copy,
        before_snapshot=before_copy,
        after_snapshot=after_copy,
        commit_feed=feed_copy,
        allowed_targets=eff_allowed,
        precommitted_na=precommitted_na,
        physical_witness=pw_copy,
        require_physical_witness=require_physical_witness,
    )
    outcome, reasons = aggregate_kleene_checks(checks, precommitted_na=precommitted_na)

    norm_auth_ctx: Optional[Dict[str, Any]] = None
    if auth_context is not None:
        norm_auth_ctx = json.loads(canonical_encode(dict(auth_context)))
    elif authority_token is not None:
        norm_auth_ctx = {
            "tool_name": str(intent.get("transition_spec", {}).get("tool", "effect.apply")),
            "dispatched_at_s": float(authority_token.issued_at),
            "is_write": True,
        }

    body: Dict[str, Any] = {
        "schema": "effect-bundle/2",
        "intent": json.loads(canonical_encode(dict(intent))),
        "deployment": json.loads(canonical_encode(dict(deployment))),
        "execution": json.loads(canonical_encode(dict(execution))),
        "slot_id": str(slot_id),
        "target_resource": str(target_resource),
        "claimed_completed": bool(claimed_completed),
        "authority_chain": {
            "policy_version": str(deployment.get("policy_version", "")),
            "deployment_id": str(execution.get("deployment_id", "")),
            "capability_token": authority_token.to_dict() if authority_token is not None else None,
            "auth_context": norm_auth_ctx,
        },
        "outbox_events": outbox_list,
        "applied_intervals": intervals_copy,
        "receiver_witness": {
            "allowed_targets": eff_allowed,
            "precommitted_na": list(precommitted_na),
            "before_snapshot": before_copy,
            "after_snapshot": after_copy,
            "commit_feed": feed_copy,
            **({"physical_witness": pw_copy} if pw_copy is not None else {}),
            **({"require_physical_witness": True} if require_physical_witness else {}),
        },
        "checks": checks,
        "outcome": outcome,
        "reasons": reasons,
    }
    if signing_seed32 is not None:
        digest_bytes = bytes.fromhex(canonical_digest(body))
        body["attestation"] = sign_detached(signing_seed32, digest_bytes, policy=crypto_policy)
    return body


def verify_effect_bundle_v2(
    bundle: Mapping[str, Any],
    pin: str,
    *,
    root_secret: Optional[Union[bytes, str]] = None,
    trusted_pubkey_hex: Optional[str] = None,
    strict_crypto: bool = False,
    require_cryptographic_authority: bool = False,
    require_outbox_chain: bool = False,
    require_physical_witness: bool = False,
) -> Dict[str, Any]:
    """Independently verify a pinned `effect-bundle/2`, separating integrity, authority, and outcome."""
    try:
        if not isinstance(bundle, Mapping) or bundle.get("schema") != "effect-bundle/2":
            return {
                "ok": False,
                "outcome": BundleOutcome.INVALID_BUNDLE,
                "reasons": ["invalid_schema"],
                "assurance_categories": {
                    "bundle_integrity": "failed",
                    "authority_proof": "failed",
                    "outcome_measurement": "unresolved",
                },
            }
        if canonical_digest(dict(bundle)) != str(pin):
            return {
                "ok": False,
                "outcome": BundleOutcome.INVALID_BUNDLE,
                "reasons": ["pin_mismatch"],
                "assurance_categories": {
                    "bundle_integrity": "failed",
                    "authority_proof": "failed",
                    "outcome_measurement": "unresolved",
                },
            }

        slot_id = str(bundle["slot_id"])
        target = str(bundle["target_resource"])
        claimed = bool(bundle["claimed_completed"])
        witness = bundle["receiver_witness"]
        outbox_events = bundle["outbox_events"]

        att = bundle.get("attestation")
        unsigned_copy = {k: v for k, v in bundle.items() if k != "attestation"}
        eff_policy = POLICY_STRICT if strict_crypto else POLICY_COMPAT
        sig_verified = False
        if trusted_pubkey_hex is not None:
            if not isinstance(att, Mapping):
                return {"ok": False, "outcome": BundleOutcome.INVALID_BUNDLE, "reasons": ["missing_attestation"]}
            if str(att.get("public_key_hex", "")).lower() != str(trusted_pubkey_hex).lower():
                return {"ok": False, "outcome": BundleOutcome.INVALID_BUNDLE, "reasons": ["untrusted_pubkey"]}
            if not verify_detached(
                str(att.get("public_key_hex", "")),
                bytes.fromhex(canonical_digest(unsigned_copy)),
                str(att.get("signature_hex", "")),
                crypto_backend=str(att.get("crypto_backend", "")),
                policy=eff_policy,
            ):
                return {"ok": False, "outcome": BundleOutcome.INVALID_BUNDLE, "reasons": ["invalid_attestation_signature"]}
            sig_verified = True
        elif isinstance(att, Mapping) and strict_crypto:
            if str(att.get("crypto_backend", "")) == "python-stdlib-compat":
                return {
                    "ok": False,
                    "outcome": BundleOutcome.INVALID_BUNDLE,
                    "reasons": ["strict_crypto_rejected_stdlib_signature"],
                }

        outbox_ok = _verify_outbox_chain(slot_id, outbox_events) if outbox_events else True
        # Re-verify embedded capability chain at ACTUAL dispatch time with full context
        auth_chain = bundle.get("authority_chain") or {}
        raw_tok = auth_chain.get("capability_token")
        auth_ctx = auth_chain.get("auth_context") if isinstance(auth_chain.get("auth_context"), Mapping) else {}
        tok_verified = False
        extra_reasons: List[str] = []

        if raw_tok is not None and root_secret is not None:
            tok = CapabilityToken.from_dict(raw_tok)
            disp_raw = auth_ctx.get("dispatched_at_s")
            if isinstance(disp_raw, bool) or not isinstance(disp_raw, (int, float)) or not math.isfinite(float(disp_raw)):
                auth_state = KleeneVerdict.FAIL
                extra_reasons.append("missing_dispatch_timestamp")
            elif float(disp_raw) < float(tok.issued_at):
                auth_state = KleeneVerdict.FAIL
                extra_reasons.append("dispatch_before_token_issue")
            else:
                self_burned_in_outbox = bool(
                    outbox_events
                    and outbox_ok
                    and any(
                        isinstance(ev, Mapping)
                        and ev.get("kind") == "reserved_and_burned"
                        and str(ev.get("slot_id", "")) == slot_id
                        and isinstance(ev.get("body"), Mapping)
                        and str(ev["body"].get("token_id", "")) == tok.token_id
                        and ev["body"].get("single_use_burned") is True
                        for ev in outbox_events
                    )
                )
                res = verify_capability_and_authorize(
                    tok,
                    root_secret,
                    tool_name=str(
                        auth_ctx.get("tool_name")
                        or bundle["intent"].get("transition_spec", {}).get("tool", "effect.apply")
                    ),
                    path=auth_ctx.get("path"),
                    is_write=bool(auth_ctx.get("is_write", True)),
                    domain=auth_ctx.get("domain"),
                    data_labels=auth_ctx.get("data_labels"),
                    amount_usd=auth_ctx.get("amount_usd"),
                    payee=auth_ctx.get("payee"),
                    idempotency_key=slot_id,
                    now=float(disp_raw),
                    consume_single_use=False,
                    allow_2pcec_co_commit_burn=self_burned_in_outbox,
                )
                if res.get("authorized"):
                    auth_state = KleeneVerdict.PASS
                    tok_verified = True
                else:
                    auth_state = KleeneVerdict.FAIL
                    extra_reasons.append(f"capability_rejected:{res.get('reason')}")
        elif require_cryptographic_authority and not sig_verified:
            auth_state = KleeneVerdict.UNKNOWN
            extra_reasons.append("missing_cryptographic_authority_proof")
        else:
            auth_state = str(bundle["checks"].get("authorized_at_dispatch", KleeneVerdict.UNKNOWN))

        if not outbox_events:
            if require_outbox_chain:
                outbox_ok = False
                outbox_verdict_override: Optional[str] = KleeneVerdict.UNKNOWN
                extra_reasons.append("missing_outbox_chain")
            else:
                outbox_ok = True
                outbox_verdict_override = None
        else:
            outbox_verdict_override = None

        phys_w = witness.get("physical_witness")
        eff_req_pw = bool(require_physical_witness or witness.get("require_physical_witness"))
        recomputed = _evaluate_bundle_checks(
            slot_id=slot_id,
            target_resource=target,
            claimed_completed=claimed,
            authorized_at_dispatch=auth_state,
            outbox_chain_ok=outbox_ok,
            applied_intervals=bundle.get("applied_intervals"),
            before_snapshot=witness.get("before_snapshot"),
            after_snapshot=witness.get("after_snapshot"),
            commit_feed=witness.get("commit_feed"),
            allowed_targets=witness.get("allowed_targets", [target]),
            precommitted_na=witness.get("precommitted_na", ()),
            physical_witness=phys_w,
            require_physical_witness=eff_req_pw,
        )
        if phys_w is not None or eff_req_pw:
            _, pw_reasons = evaluate_physical_effect_witness(phys_w)
            for pr in pw_reasons:
                if pr not in extra_reasons:
                    extra_reasons.append(pr)
        if outbox_verdict_override is not None:
            recomputed["outbox_chain_intact"] = outbox_verdict_override

        outcome, reasons = aggregate_kleene_checks(
            recomputed, precommitted_na=witness.get("precommitted_na", ())
        )
        for r in extra_reasons:
            if r not in reasons:
                reasons.append(r)

        if auth_state == KleeneVerdict.FAIL:
            auth_cat = "failed"
        elif tok_verified or sig_verified:
            auth_cat = "cryptographic_verified"
        else:
            auth_cat = "unverified_claim_only"

        outcome_checks = (
            recomputed["matching_receiver_transition"],
            recomputed["protected_resources_unchanged"],
            recomputed["no_duplicate_effect"],
            recomputed["claim_supported"],
        )
        if KleeneVerdict.FAIL in outcome_checks:
            outcome_cat = "violated"
        elif KleeneVerdict.UNKNOWN in outcome_checks:
            outcome_cat = "unresolved"
        else:
            outcome_cat = "independent_witness_verified"

        pw_check = recomputed.get("independent_physical_outcome")
        if pw_check is None:
            pw_cat = "not_requested"
        elif pw_check == KleeneVerdict.PASS:
            pw_cat = "verified_multi_modal"
        elif pw_check == KleeneVerdict.FAIL:
            pw_cat = "violated"
        else:
            pw_cat = "unresolved"

        return {
            "ok": outcome == BundleOutcome.VERIFIED,
            "outcome": outcome,
            "checks": recomputed,
            "reasons": reasons,
            "slot_id": slot_id,
            "policy_version": str(auth_chain.get("policy_version", "")),
            "crypto_backend": str(att.get("crypto_backend", "")) if isinstance(att, Mapping) else "",
            "assurance_categories": {
                "bundle_integrity": "verified",
                "authority_proof": auth_cat,
                "outcome_measurement": outcome_cat,
                "physical_outcome_witness": pw_cat,
            },
        }
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        return {
            "ok": False,
            "outcome": BundleOutcome.INVALID_BUNDLE,
            "reasons": [f"malformed_bundle:{type(exc).__name__}"],
        }


def _evaluate_v3_claims(
    *,
    assignment: Mapping[str, Any],
    identity: Mapping[str, Any],
    authority: Mapping[str, Any],
    lifecycle: Mapping[str, Any],
    receiver: Mapping[str, Any],
    observations: Mapping[str, Any],
    profile_pin: Optional[Mapping[str, Any]] = None,
    max_sends: int = 2,
) -> Tuple[Dict[str, str], List[str], List[str]]:
    """Recompute the three orthogonal Kleene 4-valued claims for `effect-bundle/3`."""
    reasons: List[str] = []
    assumptions: List[str] = []
    slot_id = str(identity.get("slot_id") or "")
    target = str(identity.get("target_resource") or "")
    expected_rev = int(identity.get("expected_revision", 0))
    new_rev = int(identity.get("new_revision", expected_rev + 1))
    payload_sha = str(identity.get("payload_sha256") or "")
    claimed = bool(identity.get("claimed_completed", False))

    allowed_na: set[str] = set()
    allowed_resources: set[str] = set()
    if profile_pin is not None and isinstance(profile_pin, Mapping):
        allowed_na = {str(x) for x in (profile_pin.get("precommitted_na") or ())}
        allowed_resources = {str(x) for x in (profile_pin.get("allowed_resources") or ())}
        if str(assignment.get("policy_digest") or "") != str(profile_pin.get("policy_digest") or ""):
            reasons.append("profile_pin_policy_digest_mismatch")
        if str(assignment.get("environment_class") or "") != str(profile_pin.get("environment_class") or ""):
            reasons.append("profile_pin_environment_mismatch")
    else:
        assumptions.append("consistency_only_no_external_profile_pin")
        allowed_resources = {str(x) for x in (assignment.get("allowed_resources") or (target,))}

    if target and allowed_resources and target not in allowed_resources:
        reasons.append(f"target_not_in_allowed_resources:{target}")

    # 1. Lifecycle semantics (hash chain + reserved -> dispatched -> committed grammar)
    events = lifecycle.get("events") or ()
    lc_ok, lc_reasons = verify_outbox_lifecycle_semantics(
        slot_id,
        events,
        claimed_completed=claimed,
        max_sends=max_sends,
    )
    if not lc_ok:
        reasons.extend(lc_reasons)

    # 2. Claim: order_persisted
    order_verdict = KleeneVerdict.PASS
    baseline_cursor = receiver.get("baseline_cursor")
    barrier_cursor = receiver.get("barrier_cursor")
    floor_cursor = receiver.get("retention_floor_cursor")
    changes = receiver.get("changes")
    receipt = receiver.get("receipt")
    complete_cov = receiver.get("complete_coverage")

    if not lc_ok:
        order_verdict = KleeneVerdict.FAIL
    elif target and allowed_resources and target not in allowed_resources:
        order_verdict = KleeneVerdict.FAIL
    elif (
        changes is None
        or complete_cov is not True
        or not isinstance(baseline_cursor, int)
        or not isinstance(barrier_cursor, int)
        or not isinstance(floor_cursor, int)
    ):
        order_verdict = KleeneVerdict.UNKNOWN
        reasons.append("incomplete_receiver_history_coverage")
    elif floor_cursor > baseline_cursor or barrier_cursor < baseline_cursor:
        order_verdict = KleeneVerdict.UNKNOWN
        reasons.append("receiver_retention_or_cursor_gap")
    else:
        # Check every change in window for unattributed/out-of-scope tampering (catches A->B->A)
        slot_inserts_or_updates: List[Mapping[str, Any]] = []
        for ch in changes:
            if not isinstance(ch, Mapping):
                order_verdict = KleeneVerdict.FAIL
                reasons.append("malformed_receiver_change")
                break
            ch_res = str(ch.get("resource_key") or "")
            ch_attr = ch.get("attributed")
            ch_slot = str(ch.get("slot_id") or "")
            if ch_attr != 1:
                order_verdict = KleeneVerdict.FAIL
                reasons.append(f"unattributed_or_out_of_band_write:{ch_res}")
                break
            if ch_res not in allowed_resources:
                order_verdict = KleeneVerdict.FAIL
                reasons.append(f"protected_neighbor_write:{ch_res}")
                break
            if ch_slot == slot_id:
                if str(ch.get("change_kind") or "") == "MVCC_FENCE_TOMBSTONE":
                    continue
                slot_inserts_or_updates.append(ch)

        if order_verdict == KleeneVerdict.PASS:
            if claimed:
                if len(slot_inserts_or_updates) != 1:
                    order_verdict = KleeneVerdict.FAIL
                    reasons.append(f"expected_one_slot_transition_got:{len(slot_inserts_or_updates)}")
                elif not isinstance(receipt, Mapping):
                    order_verdict = KleeneVerdict.FAIL
                    reasons.append("missing_receiver_receipt")
                else:
                    ch0 = slot_inserts_or_updates[0]
                    if (
                        str(receipt.get("slot_id") or "") != slot_id
                        or str(receipt.get("resource_key") or "") != target
                        or str(receipt.get("payload_sha256") or "") != payload_sha
                        or int(receipt.get("expected_revision", -1)) != expected_rev
                        or int(receipt.get("applied_revision", -1)) != new_rev
                        or str(ch0.get("new_payload_sha256") or "") != payload_sha
                    ):
                        order_verdict = KleeneVerdict.FAIL
                        reasons.append("receiver_receipt_or_transition_mismatch")
            else:
                if slot_inserts_or_updates:
                    order_verdict = KleeneVerdict.FAIL
                    reasons.append("unexpected_write_for_unclaimed_effect")

    if any(r.startswith("profile_pin_") for r in reasons):
        order_verdict = KleeneVerdict.FAIL

    # 3. Claim: inspection_justified
    auth_status = str(authority.get("status") or KleeneVerdict.UNKNOWN)
    rev_cov = authority.get("revocation_coverage_complete")
    obs_ok = observations.get("pre_dispatch_supported")
    if auth_status == KleeneVerdict.FAIL or obs_ok is False:
        insp_verdict = KleeneVerdict.FAIL
        if auth_status == KleeneVerdict.FAIL:
            reasons.append("authority_denied_at_dispatch")
        if obs_ok is False:
            reasons.append("pre_dispatch_observation_unsupported")
    elif auth_status == KleeneVerdict.PASS and rev_cov is True and obs_ok is True:
        insp_verdict = KleeneVerdict.PASS
    else:
        insp_verdict = KleeneVerdict.UNKNOWN
        if auth_status != KleeneVerdict.PASS or rev_cov is not True:
            reasons.append("authority_or_revocation_history_incomplete")
        if obs_ok is not True:
            reasons.append("pre_dispatch_observation_missing_or_unknown")

    # 4. Claim: physical_transition_observed
    phys_witness = observations.get("physical_witness")
    if "physical_transition_observed" in allowed_na:
        phys_verdict = KleeneVerdict.NOT_APPLICABLE
    elif isinstance(phys_witness, Mapping) and phys_witness.get("schema") == "physical-witness/2":
        from .physical_transition_witness import verify_physical_witness_v2

        trusted_phys = (
            tuple(profile_pin.get("trusted_physical_pubkeys_hex") or ())
            if isinstance(profile_pin, Mapping)
            else ()
        )
        phys_verdict, pw_reasons = verify_physical_witness_v2(
            phys_witness,
            expected_slot_id=slot_id,
            expected_target_resource=target,
            trusted_pubkeys_hex=trusted_phys,
        )
        reasons.extend(pw_reasons)
    else:
        phys_verdict, pw_reasons = evaluate_physical_effect_witness(
            phys_witness,
            reject_non_physical_lineages=True,
        )
        reasons.extend(pw_reasons)

    claims = {
        "order_persisted": order_verdict,
        "inspection_justified": insp_verdict,
        "physical_transition_observed": phys_verdict,
    }
    return claims, reasons, assumptions


def build_effect_bundle_v3(
    *,
    assignment: Mapping[str, Any],
    identity: Mapping[str, Any],
    authority: Mapping[str, Any],
    lifecycle: Mapping[str, Any],
    receiver: Mapping[str, Any],
    observations: Mapping[str, Any],
    profile_pin: Optional[Mapping[str, Any]] = None,
    signing_seed32: Optional[bytes] = None,
    crypto_policy: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a canonical `effect-bundle/3` with recomputed orthogonal claims."""
    a_copy = json.loads(canonical_encode(dict(assignment)))
    i_copy = json.loads(canonical_encode(dict(identity)))
    au_copy = json.loads(canonical_encode(dict(authority)))
    l_copy = json.loads(canonical_encode(dict(lifecycle)))
    r_copy = json.loads(canonical_encode(dict(receiver)))
    o_copy = json.loads(canonical_encode(dict(observations)))

    claims, reasons, assumptions = _evaluate_v3_claims(
        assignment=a_copy,
        identity=i_copy,
        authority=au_copy,
        lifecycle=l_copy,
        receiver=r_copy,
        observations=o_copy,
        profile_pin=profile_pin,
    )
    allowed_na = list(profile_pin.get("precommitted_na") or ()) if isinstance(profile_pin, Mapping) else []
    outcome, agg_reasons = aggregate_kleene_checks(claims, precommitted_na=allowed_na)
    for rr in agg_reasons:
        if rr not in reasons:
            reasons.append(rr)

    body: Dict[str, Any] = {
        "schema": "effect-bundle/3",
        "assignment": a_copy,
        "identity": i_copy,
        "authority": au_copy,
        "lifecycle": l_copy,
        "receiver": r_copy,
        "observations": o_copy,
        "result": {
            "claims": claims,
            "outcome": outcome,
            "reasons": reasons,
            "trust_assumptions": assumptions,
            "prior_execution": bool(identity.get("prior_execution", False)),
            "verification_scope": "profile_pinned" if profile_pin is not None else "consistency_only",
        },
    }
    if signing_seed32 is not None:
        digest_bytes = bytes.fromhex(canonical_digest(body))
        body["attestation"] = sign_detached(signing_seed32, digest_bytes, policy=crypto_policy)
    return body


def verify_effect_bundle_v3(
    bundle: Mapping[str, Any],
    pin: str,
    *,
    profile_pin: Optional[Mapping[str, Any]] = None,
    trusted_pubkey_hex: Optional[str] = None,
    require_claims: Sequence[str] = (),
    strict: bool = False,
    strict_crypto: bool = False,
) -> Dict[str, Any]:
    """Independently verify an `effect-bundle/3` and recompute all three claims."""
    try:
        if not isinstance(bundle, Mapping) or bundle.get("schema") != "effect-bundle/3":
            return {
                "ok": False,
                "outcome": BundleOutcome.INVALID_BUNDLE,
                "reasons": ["invalid_schema"],
                "verification_scope": "invalid",
            }
        if canonical_digest(dict(bundle)) != str(pin):
            return {
                "ok": False,
                "outcome": BundleOutcome.INVALID_BUNDLE,
                "reasons": ["pin_mismatch"],
                "verification_scope": "invalid",
            }

        att = bundle.get("attestation")
        unsigned_copy = {k: v for k, v in bundle.items() if k != "attestation"}
        eff_policy = POLICY_STRICT if strict_crypto else POLICY_COMPAT
        sig_verified = False
        if trusted_pubkey_hex is not None:
            if not isinstance(att, Mapping):
                return {
                    "ok": False,
                    "outcome": BundleOutcome.INVALID_BUNDLE,
                    "reasons": ["missing_attestation"],
                    "verification_scope": "invalid",
                }
            if str(att.get("public_key_hex", "")).lower() != str(trusted_pubkey_hex).lower():
                return {
                    "ok": False,
                    "outcome": BundleOutcome.INVALID_BUNDLE,
                    "reasons": ["untrusted_pubkey"],
                    "verification_scope": "invalid",
                }
            if not verify_detached(
                str(att.get("public_key_hex", "")),
                bytes.fromhex(canonical_digest(unsigned_copy)),
                str(att.get("signature_hex", "")),
                crypto_backend=str(att.get("crypto_backend", "")),
                policy=eff_policy,
            ):
                return {
                    "ok": False,
                    "outcome": BundleOutcome.INVALID_BUNDLE,
                    "reasons": ["invalid_attestation_signature"],
                    "verification_scope": "invalid",
                }
            sig_verified = True

        claims, reasons, assumptions = _evaluate_v3_claims(
            assignment=bundle["assignment"],
            identity=bundle["identity"],
            authority=bundle["authority"],
            lifecycle=bundle["lifecycle"],
            receiver=bundle["receiver"],
            observations=bundle["observations"],
            profile_pin=profile_pin,
        )
        allowed_na = list(profile_pin.get("precommitted_na") or ()) if isinstance(profile_pin, Mapping) else []
        outcome, agg_reasons = aggregate_kleene_checks(claims, precommitted_na=allowed_na)
        for rr in agg_reasons:
            if rr not in reasons:
                reasons.append(rr)

        # Reject producer verdict disagreement
        declared_result = bundle.get("result")
        if isinstance(declared_result, Mapping):
            decl_claims = declared_result.get("claims")
            if isinstance(decl_claims, Mapping) and dict(decl_claims) != claims:
                outcome = BundleOutcome.ISOLATED_VIOLATION
                if "producer_claims_disagree_with_recomputed" not in reasons:
                    reasons.append("producer_claims_disagree_with_recomputed")

        # Require explicit claims if requested
        for req_claim in require_claims:
            rc = str(req_claim).strip()
            cv = claims.get(rc)
            if cv != KleeneVerdict.PASS:
                if cv == KleeneVerdict.FAIL:
                    outcome = BundleOutcome.ISOLATED_VIOLATION
                elif outcome != BundleOutcome.ISOLATED_VIOLATION:
                    outcome = BundleOutcome.UNRESOLVED_EVIDENCE
                reasons.append(f"required_claim_not_passed:{rc}:{cv}")

        ver_scope = "profile_pinned" if profile_pin is not None else "consistency_only"
        if strict and profile_pin is None:
            if outcome == BundleOutcome.VERIFIED:
                outcome = BundleOutcome.UNRESOLVED_EVIDENCE
            reasons.append("strict_mode_requires_external_profile_pin")

        return {
            "ok": outcome == BundleOutcome.VERIFIED,
            "outcome": outcome,
            "claims": claims,
            "reasons": reasons,
            "trust_assumptions": assumptions,
            "verification_scope": ver_scope,
            "sig_verified": sig_verified,
            "prior_execution": bool(bundle["identity"].get("prior_execution", False)),
            "assurance_categories": {
                "bundle_integrity": "verified",
                "authority_proof": (
                    "cryptographic_verified"
                    if sig_verified
                    else ("profile_pinned_only" if profile_pin is not None else "consistency_only")
                ),
                "receiver_coverage": (
                    "complete"
                    if bundle["receiver"].get("complete_coverage") is True
                    else "unresolved"
                ),
                "physical_outcome_witness": (
                    "not_applicable"
                    if claims["physical_transition_observed"] == KleeneVerdict.NOT_APPLICABLE
                    else (
                        "verified_multi_modal"
                        if claims["physical_transition_observed"] == KleeneVerdict.PASS
                        else claims["physical_transition_observed"]
                    )
                ),
            },
        }
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        return {
            "ok": False,
            "outcome": BundleOutcome.INVALID_BUNDLE,
            "reasons": [f"malformed_bundle:{type(exc).__name__}"],
            "verification_scope": "invalid",
        }


def export_effect_bundle_to_atif_action(
    bundle: Mapping[str, Any],
    *,
    action_id: Optional[str] = None,
    in_doubt_reconciled: bool = False,
) -> Dict[str, Any]:
    """Export an `effect-bundle/2|3` dict as a normative ATIF v2.0 `Action` with canonical extension."""
    from .atif_cyber_physical_extensions import build_effect_finality_canonical_extension

    ext = build_effect_finality_canonical_extension(
        bundle,
        in_doubt_reconciled=in_doubt_reconciled,
    )
    outcome = str(((ext.get("extension") or {}).get("data") or {}).get("kleene_outcome") or BundleOutcome.UNRESOLVED_EVIDENCE)
    return {
        "action_id": str(action_id or bundle.get("execution_id") or bundle.get("slot_id") or "effect_1"),
        "type": "tool",
        "name": "effect_finality_commit",
        "canonical": ext,
        "is_error": outcome == BundleOutcome.ISOLATED_VIOLATION,
    }
