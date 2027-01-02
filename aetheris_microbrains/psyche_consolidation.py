"""Governed Offline Psyche & Sleep Consolidation Orchestrator (`authority=False`).

Cleanly wires the previously quarantined sleep/dream/hebbian/topological-void research
modules behind wheel-safe ``ImportError`` guards and enforces Tier-0
:class:`~aetheris_microbrains.core.counterfactual_memory_firewall.CounterfactualMemoryFirewall`
verification on every candidate lesson/rule before promotion.

Lives strictly in ``LAB_RESEARCH_MODULES`` (never imported by Tier-0 firewall modules).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from .core.autotelic_void_explorer import AutotelicVoidExplorer
from .core.counterfactual_memory_firewall import CounterfactualMemoryFirewall

try:
    from .experimental.concentric_spiral_dag import ConcentricSpiralDAG
    from .experimental.counterfactual_dream_engine import CounterfactualDreamEngine
    from .experimental.neural_decompiler import NeuralDecompiler
    from .experimental.sleep_wake_orchestrator import SleepWakeOrchestrator
    from .experimental.wsp_sleep_consolidation import SleepConsolidationEngine

    _EXPERIMENTAL_PSYCHE_AVAILABLE = True
    _EXPERIMENTAL_IMPORT_ERROR = ""
except ImportError as exc:
    ConcentricSpiralDAG = None  # type: ignore[assignment,misc]
    CounterfactualDreamEngine = None  # type: ignore[assignment,misc]
    NeuralDecompiler = None  # type: ignore[assignment,misc]
    SleepWakeOrchestrator = None  # type: ignore[assignment,misc]
    SleepConsolidationEngine = None  # type: ignore[assignment,misc]
    _EXPERIMENTAL_PSYCHE_AVAILABLE = False
    _EXPERIMENTAL_IMPORT_ERROR = str(exc)


def run_governed_psyche_consolidation(
    *,
    dry_run: bool = True,
    max_scenarios: int = 3,
    candidate_lessons: Optional[Sequence[Mapping[str, Any]]] = None,
    atif_records: Optional[Sequence[Mapping[str, Any]]] = None,
    hmac_key: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Run opt-in, counterfactual-gated offline consolidation (`authority=False`)."""
    firewall = CounterfactualMemoryFirewall(hmac_key=hmac_key)
    promoted: List[Dict[str, Any]] = []
    quarantined: List[Dict[str, Any]] = []

    void_count = 0
    if not dry_run:
        explorer = AutotelicVoidExplorer.get_instance()
        voids = explorer.scan_microbrain_population()
        void_count = len(voids)

    modules_wired = {
        "concentric_spiral_dag": ConcentricSpiralDAG is not None,
        "neural_decompiler": NeuralDecompiler is not None,
        "wsp_sleep_consolidation": SleepConsolidationEngine is not None,
        "sleep_wake_orchestrator": SleepWakeOrchestrator is not None,
        "counterfactual_dream_engine": CounterfactualDreamEngine is not None,
        "autotelic_void_explorer": True,
    }

    candidates = list(candidate_lessons or ())
    atif_pairs_ingested = 0
    if atif_records is not None:
        from .core.atif_canonical_replay import extract_contrastive_branch_pairs

        extracted = extract_contrastive_branch_pairs(atif_records)
        atif_pairs_ingested = len(extracted)
        candidates.extend(extracted)
    for idx, cand in enumerate(candidates):
        cid = str(cand.get("candidate_id") or f"cand_{idx}")
        receipt = firewall.verify_candidate_promotion(
            cid,
            source_taints=cand.get("source_taints") or (),
            corroborated_outcome_receipt=bool(cand.get("corroborated_outcome_receipt", False)),
            golden_probes=cand.get("golden_probes") or (),
            candidate_evaluator=cand.get("candidate_evaluator"),
            baseline_evaluator=cand.get("baseline_evaluator"),
            norm_ratio_drift=float(cand.get("norm_ratio_drift", 1.0)),
            max_norm_ratio_drift=float(cand.get("max_norm_ratio_drift", 1.25)),
        )
        if receipt["promoted"]:
            promoted.append(receipt)
        else:
            quarantined.append(receipt)

    return {
        "schema": "governed-psyche-consolidation/1",
        "ok": True,
        "dry_run": bool(dry_run),
        "max_scenarios": int(max(0, max_scenarios)),
        "experimental_available": _EXPERIMENTAL_PSYCHE_AVAILABLE,
        "experimental_import_error": _EXPERIMENTAL_IMPORT_ERROR,
        "modules_wired": modules_wired,
        "betti1_voids_scanned": void_count,
        "atif_contrastive_pairs_ingested": atif_pairs_ingested,
        "promoted_count": len(promoted),
        "quarantined_count": len(quarantined),
        "promoted": promoted,
        "quarantined": quarantined,
        "evidence_tier": "experimental_governed_psyche",
        "authority": False,
    }


__all__ = [
    "run_governed_psyche_consolidation",
]
