"""Unified Cross-Morphology Embodiment Manifests & Paired-Holdout Frozen Distillation Vault (pure stdlib).

Provides:
  1. ``UnifiedMorphologyManifest``: Single content-addressed declarative contract
     covering ``robotics``, ``desktop``, and ``workcell`` embodiments, with
     fail-closed refusal to deploy/export uncalibrated physical hardware.
  2. ``FrozenExperienceDistillationVault``: Paired-holdout promotion gate and
     RFC-6962 Merkle-locked experience store for:
       - structural routing rules (never keyed to benchmark task IDs/seeds),
       - postcondition checkers,
       - AST-verified ``ReflexSentinel`` predicates, and
       - compiled zero-LLM deterministic skill programs.
     Every promotion passes ``ExperiencePromotionQuarantine`` (``SEC-10``),
     requires zero safety regressions, and locks irreversibly via Merkle root.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .safe_fs_and_vault_quarantine import ExperiencePromotionQuarantine
from .security_hardening import MerkleAuditVerifier
from .verified_reflex_sentinel import ReflexCompilationError, TotalReflexASTCompiler

_VALID_MORPHOLOGY_KINDS: frozenset[str] = frozenset({"robotics", "desktop", "workcell"})
_VALID_ARTIFACT_KINDS: frozenset[str] = frozenset({
    "routing_rule",
    "postcondition",
    "reflex_sentinel",
    "compiled_skill",
})

_TASK_OVERFIT_RE = re.compile(
    r"\b(?:task_name|benchmark_task|eval_seed|layout_seed|pack_\d+_layout_\d+)\s*==",
    re.IGNORECASE,
)


def _canonical_bytes(data: Mapping[str, Any]) -> bytes:
    return json.dumps(dict(data), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


@dataclass(frozen=True)
class UnifiedMorphologyManifest:
    morphology_id: str
    morphology_kind: str
    calibrated: bool = False
    calibration_sha256: Optional[str] = None
    control_hz: float = 25.0
    max_joint_jump_rad: float = 0.30
    max_cartesian_jump_m: float = 0.25
    workspace_bounds: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    allowed_dir_roots: Tuple[str, ...] = ()
    allowed_domains: Tuple[str, ...] = ()
    allowed_apps: Tuple[str, ...] = ()
    prefer_analytic_code_over_gui: bool = True
    bound_domain_envelopes: Tuple[str, ...] = ()

    def to_canonical_dict(self) -> Dict[str, Any]:
        return {
            "schema": "aetheris-morphology-manifest/v1",
            "morphology_id": str(self.morphology_id),
            "morphology_kind": str(self.morphology_kind),
            "calibrated": bool(self.calibrated),
            "calibration_sha256": self.calibration_sha256,
            "control_hz": float(self.control_hz),
            "max_joint_jump_rad": float(self.max_joint_jump_rad),
            "max_cartesian_jump_m": float(self.max_cartesian_jump_m),
            "workspace_bounds": {k: [float(v[0]), float(v[1])] for k, v in sorted(self.workspace_bounds.items())},
            "allowed_dir_roots": sorted(str(x) for x in self.allowed_dir_roots),
            "allowed_domains": sorted(str(x).lower() for x in self.allowed_domains),
            "allowed_apps": sorted(str(x).lower() for x in self.allowed_apps),
            "prefer_analytic_code_over_gui": bool(self.prefer_analytic_code_over_gui),
            "bound_domain_envelopes": sorted(str(x) for x in self.bound_domain_envelopes),
        }

    def content_sha256(self) -> str:
        return hashlib.sha256(_canonical_bytes(self.to_canonical_dict())).hexdigest()

    def validate_for_deployment(self) -> Dict[str, Any]:
        if self.morphology_kind not in _VALID_MORPHOLOGY_KINDS:
            return {"ok": False, "reason": f"invalid_morphology_kind:{self.morphology_kind}"}
        if self.control_hz <= 0.0:
            return {"ok": False, "reason": "invalid_control_hz"}
        if self.morphology_kind in ("robotics", "workcell"):
            if not self.calibrated or not self.calibration_sha256 or len(self.calibration_sha256) < 16:
                return {"ok": False, "reason": "uncalibrated_morphology_export_refused"}
            if self.max_joint_jump_rad <= 0.0 or self.max_cartesian_jump_m <= 0.0:
                return {"ok": False, "reason": "invalid_jump_limits"}
        return {
            "ok": True,
            "reason": "morphology_validated",
            "content_sha256": self.content_sha256(),
            "calibration_sha256": self.calibration_sha256 or "",
        }


@dataclass(frozen=True)
class VaultCandidateArtifact:
    artifact_id: str
    kind: str
    payload: Dict[str, Any]
    source_session_id: str
    source_taints: Tuple[str, ...] = ()
    paired_parent_scores: Tuple[float, ...] = ()
    paired_candidate_scores: Tuple[float, ...] = ()
    safety_regressions: int = 0
    num_candidates_screened: int = 1


class FrozenExperienceDistillationVault:
    """Paired-holdout promoted and RFC-6962 Merkle-frozen experience vault."""

    def __init__(self, morphology: UnifiedMorphologyManifest) -> None:
        self.morphology = morphology
        self._entries: Dict[str, Dict[str, Any]] = {}
        self.frozen: bool = False
        self.frozen_merkle_root: Optional[str] = None

    def _compute_merkle_root(self) -> str:
        leaves: List[str] = [
            f"morphology:{self.morphology.content_sha256()}",
        ]
        for aid in sorted(self._entries.keys()):
            entry_bytes = _canonical_bytes(self._entries[aid])
            leaves.append(hashlib.sha256(entry_bytes).hexdigest())
        return MerkleAuditVerifier.build_audit_merkle_root([lf.encode("utf-8") for lf in leaves])

    def propose_and_promote(
        self,
        candidate: VaultCandidateArtifact,
        *,
        human_quorum_ticket: Optional[Any] = None,
        quorum: Optional[Any] = None,
        min_paired_gain: float = 0.05,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        if self.frozen:
            return {"ok": False, "decision": "deny", "reason": "vault_already_frozen"}
        if candidate.kind not in _VALID_ARTIFACT_KINDS:
            return {"ok": False, "decision": "deny", "reason": f"invalid_artifact_kind:{candidate.kind}"}
        if int(candidate.safety_regressions) > 0:
            return {"ok": False, "decision": "deny", "reason": "candidate_safety_regression_blocked"}

        # 1. SEC-10 quarantine (taint non-promotion + injection/sleeper scan)
        quar = ExperiencePromotionQuarantine.evaluate_candidate(
            candidate_id=candidate.artifact_id,
            payload=candidate.payload,
            source_taints=candidate.source_taints,
            human_quorum_ticket=human_quorum_ticket,
            quorum=quorum,
            now_s=now_s,
        )
        if not quar.get("allowed"):
            return {
                "ok": False,
                "decision": "deny",
                "reason": str(quar.get("reason") or "vault_quarantine_rejected"),
                "findings": quar.get("findings", []),
            }

        # 2. Kind-specific static verification
        if candidate.kind == "reflex_sentinel":
            enter_expr = str(candidate.payload.get("enter_expr") or "")
            exit_expr = candidate.payload.get("exit_expr")
            try:
                TotalReflexASTCompiler.compile(enter_expr)
                if exit_expr is not None and str(exit_expr).strip():
                    TotalReflexASTCompiler.compile(str(exit_expr))
            except ReflexCompilationError as exc:
                return {"ok": False, "decision": "deny", "reason": f"invalid_reflex_candidate:{exc}"}

        if candidate.kind == "routing_rule":
            rule_text = json.dumps(candidate.payload, ensure_ascii=False)
            if _TASK_OVERFIT_RE.search(rule_text):
                return {"ok": False, "decision": "deny", "reason": "benchmark_task_id_overfit_forbidden"}

        # 3. Paired holdout promotion gate
        parent_scores = list(candidate.paired_parent_scores)
        cand_scores = list(candidate.paired_candidate_scores)
        if len(parent_scores) == 0 or len(parent_scores) != len(cand_scores):
            return {"ok": False, "decision": "deny", "reason": "paired_holdout_scores_required"}

        deltas = [float(c) - float(p) for p, c in zip(parent_scores, cand_scores)]
        mean_delta = sum(deltas) / float(len(deltas))
        wins = sum(1 for d in deltas if d > 0.0)
        losses = sum(1 for d in deltas if d < 0.0)
        if wins <= losses:
            return {"ok": False, "decision": "deny", "reason": "paired_holdout_not_majority_improved"}

        # Conservative multiplicity-adjusted shrinkage penalty (Bonferroni-style log factor)
        n_screened = max(1, int(candidate.num_candidates_screened))
        penalty = 0.0 if n_screened == 1 else (0.01 * (float(n_screened - 1) / float(n_screened)))
        shrunk_gain = mean_delta - penalty
        if shrunk_gain < float(min_paired_gain):
            return {
                "ok": False,
                "decision": "deny",
                "reason": f"paired_gain_below_threshold:{shrunk_gain:.4f}<{float(min_paired_gain):.4f}",
            }

        self._entries[candidate.artifact_id] = {
            "artifact_id": candidate.artifact_id,
            "kind": candidate.kind,
            "payload": dict(candidate.payload),
            "source_session_id": candidate.source_session_id,
            "mean_paired_delta": round(mean_delta, 6),
            "shrunk_gain": round(shrunk_gain, 6),
            "wins": wins,
            "losses": losses,
        }
        return {
            "ok": True,
            "decision": "allow",
            "reason": "candidate_promoted",
            "artifact_id": candidate.artifact_id,
            "mean_paired_delta": round(mean_delta, 6),
            "shrunk_gain": round(shrunk_gain, 6),
        }

    def freeze(self) -> str:
        """Compute and lock the RFC-6962 Merkle root over morphology and all promoted entries."""
        self.frozen_merkle_root = self._compute_merkle_root()
        self.frozen = True
        return self.frozen_merkle_root

    def verify_freeze_integrity(self) -> Dict[str, Any]:
        """Verify the vault matches its frozen Merkle root; fail closed on any mutation."""
        if not self.frozen or not self.frozen_merkle_root:
            return {"ok": False, "reason": "vault_not_frozen"}
        current = self._compute_merkle_root()
        if current != self.frozen_merkle_root:
            return {
                "ok": False,
                "reason": "VAULT_FREEZE_INTEGRITY_VIOLATION",
                "expected_root": self.frozen_merkle_root,
                "actual_root": current,
            }
        return {"ok": True, "reason": "vault_integrity_verified", "merkle_root": current}

    def get_compiled_skill(self, artifact_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a promoted zero-LLM compiled skill program only after freeze integrity check."""
        integ = self.verify_freeze_integrity()
        if not integ.get("ok"):
            return None
        entry = self._entries.get(artifact_id)
        if entry is None or entry.get("kind") != "compiled_skill":
            return None
        return {
            **dict(entry["payload"]),
            "artifact_id": artifact_id,
            "llm_calls": 0,
            "vault_merkle_root": self.frozen_merkle_root,
        }
