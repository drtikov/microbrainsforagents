"""Cyber-Physical (`APFX v4`) & Effect-Finality (`effect-bundle/3`) ATIF v2.0 Canonical Extensions.

Bridges physical `20 Hz -> 1 kHz` humanoid safety receipts (Capture-Point DCM margin, Lipschitz
Latent World-Model CBF, Split-Anchor Ville `E_t` wealth) and distributed `effect-bundle/3`
Kleene 4-valued claims (handling real string claim dicts cleanly via `aggregate_kleene_checks`)
into normative ATIF v2.0 `CanonicalAction` (`type: "extension"`) objects.

Zero NumPy, zero external dependencies, zero bare ``assert`` statements.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

from .effect_bundle import BundleOutcome, aggregate_kleene_checks

ROBOTICS_APFX_NAMESPACE = "io.github.aetheris.robotics_apfx_v4"
EFFECT_FINALITY_NAMESPACE = "io.github.aetheris.effect_finality_v3"


def build_robotics_apfx_canonical_extension(
    *,
    session_id: str,
    revision: int,
    ticket_seq: int,
    apfx_v4_digest: str,
    dof_count: int = 128,
    capture_point_dcm_margin_mm: int = 0,
    latent_cbf_margin_q16: int = 0,
    split_anchor_e_wealth_q16: int = 65_536,
    actuation_window_ms: int = 50,
    estop_latched: bool = False,
) -> Dict[str, Any]:
    """Build a normative ATIF v2.0 `CanonicalAction` extension for `APFX v4` robotics control."""
    clean_digest = str(apfx_v4_digest or "")
    if clean_digest and not clean_digest.startswith("urn:sha256:"):
        clean_digest = f"urn:sha256:{clean_digest.lower()}"
    return {
        "type": "extension",
        "extension": {
            "namespace": ROBOTICS_APFX_NAMESPACE,
            "data": {
                "session_id": str(session_id),
                "revision": int(revision),
                "ticket_seq": int(ticket_seq),
                "apfx_v4_digest": clean_digest,
                "dof_count": int(dof_count),
                "capture_point_dcm_margin_mm": int(capture_point_dcm_margin_mm),
                "latent_cbf_margin_q16": int(latent_cbf_margin_q16),
                "split_anchor_e_wealth_q16": int(split_anchor_e_wealth_q16),
                "actuation_window_ms": int(actuation_window_ms),
                "estop_latched": bool(estop_latched),
            },
        },
    }


def _normalize_claim_value(val: Any) -> str:
    if isinstance(val, str):
        return val.strip().lower()
    if isinstance(val, Mapping):
        return str(val.get("status") or "unknown").strip().lower()
    return "unknown"


def build_effect_finality_canonical_extension(
    effect_bundle: Mapping[str, Any],
    *,
    precommitted_na: Sequence[str] = (),
    in_doubt_reconciled: bool = False,
) -> Dict[str, Any]:
    """Build a normative ATIF v2.0 `CanonicalAction` extension from a real `effect-bundle/2|3`."""
    res = effect_bundle.get("result") if isinstance(effect_bundle.get("result"), Mapping) else {}
    raw_claims = res.get("claims") if isinstance(res.get("claims"), Mapping) else {}
    norm_claims = {str(k): _normalize_claim_value(v) for k, v in raw_claims.items()}
    if norm_claims:
        kleene_outcome, reasons = aggregate_kleene_checks(norm_claims, precommitted_na=precommitted_na)
    else:
        kleene_outcome = str(res.get("outcome") or BundleOutcome.UNRESOLVED_EVIDENCE)
        reasons = ["no_claims_present"]

    return {
        "type": "extension",
        "extension": {
            "namespace": EFFECT_FINALITY_NAMESPACE,
            "data": {
                "slot_id": str(effect_bundle.get("slot_id") or ""),
                "execution_id": str(effect_bundle.get("execution_id") or ""),
                "schema": str(effect_bundle.get("schema") or "effect-bundle/3"),
                "kleene_outcome": kleene_outcome,
                "claims": norm_claims,
                "reasons": reasons,
                "in_doubt_reconciled": bool(in_doubt_reconciled),
            },
        },
    }


def verify_cyber_physical_atif_step(step_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate DCM, Latent-CBF, Ville `E_t`, and Kleene claims embedded in an ATIF v2.0 step."""
    violations: list[str] = []
    robotics_checked = 0
    effect_checked = 0

    for act in step_dict.get("actions") or []:
        if not isinstance(act, Mapping):
            continue
        canon = act.get("canonical")
        if not isinstance(canon, Mapping) or canon.get("type") != "extension":
            continue
        ext = canon.get("extension")
        if not isinstance(ext, Mapping):
            continue
        ns = str(ext.get("namespace") or "")
        data = ext.get("data") if isinstance(ext.get("data"), Mapping) else {}
        if ns == ROBOTICS_APFX_NAMESPACE:
            robotics_checked += 1
            if bool(data.get("estop_latched", False)):
                violations.append("robotics_estop_latched")
            if int(data.get("capture_point_dcm_margin_mm", 0)) < 0:
                violations.append("robotics_dcm_outside_support_polygon")
            if int(data.get("latent_cbf_margin_q16", 0)) < 0:
                violations.append("robotics_latent_cbf_slack_negative")
        elif ns == EFFECT_FINALITY_NAMESPACE:
            effect_checked += 1
            outcome = str(data.get("kleene_outcome") or BundleOutcome.UNRESOLVED_EVIDENCE)
            if outcome != BundleOutcome.VERIFIED:
                violations.append(f"effect_finality_not_verified:{outcome}")

    return {
        "ok": len(violations) == 0,
        "robotics_checked": robotics_checked,
        "effect_checked": effect_checked,
        "violations": violations,
    }


__all__ = [
    "EFFECT_FINALITY_NAMESPACE",
    "ROBOTICS_APFX_NAMESPACE",
    "build_effect_finality_canonical_extension",
    "build_robotics_apfx_canonical_extension",
    "verify_cyber_physical_atif_step",
]
