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
            outbox_ok = _verify_outbox_chain(slot_id, outbox_events)
            outbox_verdict_override = None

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
        )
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
            },
        }
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        return {
            "ok": False,
            "outcome": BundleOutcome.INVALID_BUNDLE,
            "reasons": [f"malformed_bundle:{type(exc).__name__}"],
        }
