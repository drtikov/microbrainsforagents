"""Blinded Multi-Agent Clean-Room Vault, Ed25519 RO-Crate Dossier & MCP Science Dispatcher (pure stdlib).

Zero NumPy, zero third-party deps, zero bare ``assert`` statements (all invariants
remain active under ``python -O``). Provides:

  1. :class:`BlindedArmVault`: HMAC-SHA256 double-blind arm commitment binding
     opaque labels (``ARM_A``, ``ARM_B``, ...) to true experimental conditions
     (``control``, ``treatment``, ...). Refuses unblinding until the exact
     ``analysis_pipeline_sha256`` is committed and verified.
  2. :class:`DiscoveryDossierExporter`: Exports an RO-Crate v1.1 JSON + GSN
     :class:`AssuranceCase` discovery dossier signed with RFC 8032 Ed25519 via
     :mod:`ed25519_and_uri_guard`, plus offline tamper-evident verification.
  3. :func:`invoke_science_mcp_tool`: Stateless/session-aware Tier-0 dispatcher
     backing the 5 MCP science tools exposed by :mod:`aetheris_microbrains.mcp_server`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .ed25519_and_uri_guard import (
    ed25519_public_key_from_seed,
    ed25519_sign,
    ed25519_verify,
)
from .epistemic_lifecycle import KnowledgeStore

_DOSSIER_DOMAIN_SEP = b"aetheris-sci-dossier-v1|"
SCIENCE_MCP_TOOLS: Tuple[str, ...] = (
    "microbrain_sci_verify_equation",
    "microbrain_sci_gum_uncertainty",
    "microbrain_sci_causal_check",
    "microbrain_sci_preregister",
    "microbrain_sci_export_dossier",
    "microbrain_sci_verify_stoichiometry",
    "microbrain_sci_verify_law_identifiability",
)


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class BlindedArmVault:
    """HMAC-SHA256 double-blind arm assignment & analysis-lock vault."""

    def __init__(self, *, study_id: str, salt: Optional[bytes] = None) -> None:
        sid = str(study_id or "").strip()
        if not sid:
            raise ValueError("study_id must be non-empty")
        self.study_id = sid
        self._salt: bytes = bytes(salt) if salt is not None else secrets.token_bytes(32)
        if len(self._salt) < 16:
            raise ValueError("salt must be at least 16 bytes")
        self._arm_map: Dict[str, str] = {}
        self.commitment_sha256: str = ""
        self._committed_pipeline_sha256: Optional[str] = None
        self.unblinded: bool = False

    def seal_arms(
        self,
        true_conditions: Sequence[str],
        *,
        blinded_labels: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Bind opaque labels to true conditions behind an HMAC-SHA256 commitment."""
        if not true_conditions or len(true_conditions) < 2:
            raise ValueError("at least 2 experimental conditions required for blinding")
        conds = [str(c).strip() for c in true_conditions]
        if any(not c for c in conds) or len(set(conds)) != len(conds):
            raise ValueError("conditions must be non-empty and unique")
        if blinded_labels is not None:
            labels = [str(lbl).strip() for lbl in blinded_labels]
            if len(labels) != len(conds) or len(set(labels)) != len(labels):
                raise ValueError("blinded_labels must match conditions length and be unique")
        else:
            labels = [f"ARM_{chr(65 + i)}" if i < 26 else f"ARM_{i}" for i in range(len(conds))]

        self._arm_map = dict(zip(labels, conds))
        payload = _canonical_json_bytes({"study_id": self.study_id, "arm_map": self._arm_map})
        self.commitment_sha256 = hmac.new(self._salt, payload, hashlib.sha256).hexdigest()
        return {
            "study_id": self.study_id,
            "blinded_labels": labels,
            "commitment_sha256": self.commitment_sha256,
        }

    def commit_analysis_pipeline(self, analysis_pipeline_sha256: str) -> Dict[str, Any]:
        """Lock the analysis pipeline SHA-256 before unblinding is permitted."""
        digest = str(analysis_pipeline_sha256 or "").strip().lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            return {"ok": False, "decision": "deny", "reason": "invalid_analysis_pipeline_sha256"}
        if self._committed_pipeline_sha256 is not None and self._committed_pipeline_sha256 != digest:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "analysis_pipeline_already_locked_mismatch",
            }
        self._committed_pipeline_sha256 = digest
        return {
            "ok": True,
            "decision": "allow",
            "reason": "analysis_pipeline_committed",
            "analysis_pipeline_sha256": digest,
        }

    def unblind(self, *, analysis_pipeline_sha256: str) -> Dict[str, Any]:
        """Unblind arm mapping strictly after verifying committed pipeline SHA-256."""
        if not self.commitment_sha256:
            return {"ok": False, "decision": "deny", "reason": "arms_not_sealed"}
        if self._committed_pipeline_sha256 is None:
            return {"ok": False, "decision": "deny", "reason": "unblind_requires_committed_analysis_pipeline"}
        digest = str(analysis_pipeline_sha256 or "").strip().lower()
        if not hmac.compare_digest(digest, self._committed_pipeline_sha256):
            return {"ok": False, "decision": "deny", "reason": "analysis_pipeline_sha256_mismatch"}
        payload = _canonical_json_bytes({"study_id": self.study_id, "arm_map": self._arm_map})
        recomputed = hmac.new(self._salt, payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(recomputed, self.commitment_sha256):
            return {"ok": False, "decision": "deny", "reason": "arm_commitment_integrity_failed"}
        self.unblinded = True
        return {
            "ok": True,
            "decision": "allow",
            "reason": "arms_unblinded",
            "study_id": self.study_id,
            "arm_map": dict(self._arm_map),
            "commitment_sha256": self.commitment_sha256,
        }


class DiscoveryDossierExporter:
    """Builds and verifies Ed25519-signed RO-Crate v1.1 + GSN discovery dossiers."""

    @staticmethod
    def build_dossier(
        *,
        study_id: str,
        title: str,
        preregistration: Optional[Mapping[str, Any]] = None,
        equation_certificate: Optional[Mapping[str, Any]] = None,
        gum_budget: Optional[Mapping[str, Any]] = None,
        meta_analysis: Optional[Mapping[str, Any]] = None,
        causal_certificate: Optional[Mapping[str, Any]] = None,
        evalue_ledger: Optional[Mapping[str, Any]] = None,
        knowledge_store: Optional[KnowledgeStore] = None,
        signing_seed32: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        gsn_case = (
            knowledge_store.to_assurance_case(system_name=title)
            if knowledge_store is not None
            else KnowledgeStore().to_assurance_case(system_name=title)
        )
        artifacts: List[Dict[str, Any]] = []
        sections: Dict[str, Any] = {
            "preregistration": dict(preregistration) if preregistration else None,
            "equation_certificate": dict(equation_certificate) if equation_certificate else None,
            "gum_budget": dict(gum_budget) if gum_budget else None,
            "meta_analysis": dict(meta_analysis) if meta_analysis else None,
            "causal_certificate": dict(causal_certificate) if causal_certificate else None,
            "evalue_ledger": dict(evalue_ledger) if evalue_ledger else None,
        }
        for key, val in sections.items():
            if val is not None:
                artifacts.append(
                    {
                        "@id": f"#{key}",
                        "@type": "CreativeWork",
                        "name": key,
                        "sha256": _sha256_hex(_canonical_json_bytes(val)),
                    }
                )

        ro_crate = {
            "@context": "https://w3id.org/ro/crate/1.1/context",
            "@graph": [
                {
                    "@id": "ro-crate-metadata.json",
                    "@type": "CreativeWork",
                    "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"},
                    "about": {"@id": "./"},
                },
                {
                    "@id": "./",
                    "@type": "Dataset",
                    "identifier": str(study_id),
                    "name": str(title),
                    "hasPart": [{"@id": a["@id"]} for a in artifacts],
                },
                *artifacts,
            ],
        }

        body: Dict[str, Any] = {
            "schema": "aetheris-discovery-dossier/v1",
            "study_id": str(study_id),
            "title": str(title),
            "ro_crate": ro_crate,
            "evidence": sections,
            "assurance_case": gsn_case.to_dict(),
            "assurance_markdown": gsn_case.to_markdown(),
        }
        body_digest = _sha256_hex(_canonical_json_bytes(body))
        dossier: Dict[str, Any] = {
            **body,
            "content_sha256": body_digest,
        }
        if signing_seed32 is not None:
            seed = bytes(signing_seed32)
            if len(seed) != 32:
                raise ValueError("signing_seed32 must be exactly 32 bytes")
            pub = ed25519_public_key_from_seed(seed)
            sig = ed25519_sign(seed, _DOSSIER_DOMAIN_SEP + _canonical_json_bytes(body))
            dossier["signature"] = {
                "algorithm": "Ed25519",
                "public_key_hex": pub.hex(),
                "signature_hex": sig.hex(),
            }
        return dossier

    @staticmethod
    def verify_dossier(
        dossier: Mapping[str, Any],
        *,
        expected_public_key_hex: Optional[str] = None,
        require_signature: bool = True,
    ) -> Dict[str, Any]:
        if not isinstance(dossier, Mapping):
            return {"ok": False, "decision": "deny", "reason": "dossier_must_be_mapping"}
        if dossier.get("schema") != "aetheris-discovery-dossier/v1":
            return {"ok": False, "decision": "deny", "reason": "unsupported_dossier_schema"}

        body = {k: v for k, v in dossier.items() if k not in ("content_sha256", "signature")}
        body_bytes = _canonical_json_bytes(body)
        expected_hash = _sha256_hex(body_bytes)
        got_hash = str(dossier.get("content_sha256") or "")
        if not hmac.compare_digest(expected_hash, got_hash):
            return {"ok": False, "decision": "deny", "reason": "dossier_content_sha256_mismatch"}

        sig_block = dossier.get("signature")
        if sig_block is None:
            if require_signature:
                return {"ok": False, "decision": "deny", "reason": "dossier_missing_ed25519_signature"}
            return {
                "ok": True,
                "decision": "allow",
                "reason": "dossier_hash_verified_unsigned",
                "content_sha256": expected_hash,
            }

        if not isinstance(sig_block, Mapping) or sig_block.get("algorithm") != "Ed25519":
            return {"ok": False, "decision": "deny", "reason": "invalid_dossier_signature_block"}
        pub_hex = str(sig_block.get("public_key_hex") or "").strip().lower()
        sig_hex = str(sig_block.get("signature_hex") or "").strip().lower()
        if expected_public_key_hex is not None and not hmac.compare_digest(
            pub_hex, str(expected_public_key_hex).strip().lower()
        ):
            return {"ok": False, "decision": "deny", "reason": "dossier_public_key_pin_mismatch"}
        try:
            pub_bytes = bytes.fromhex(pub_hex)
            sig_bytes = bytes.fromhex(sig_hex)
        except ValueError:
            return {"ok": False, "decision": "deny", "reason": "dossier_signature_hex_invalid"}
        if len(pub_bytes) != 32 or len(sig_bytes) != 64:
            return {"ok": False, "decision": "deny", "reason": "dossier_signature_length_invalid"}
        if not ed25519_verify(pub_bytes, _DOSSIER_DOMAIN_SEP + body_bytes, sig_bytes):
            return {"ok": False, "decision": "deny", "reason": "dossier_ed25519_signature_invalid"}
        return {
            "ok": True,
            "decision": "allow",
            "reason": "dossier_ed25519_verified",
            "content_sha256": expected_hash,
            "public_key_hex": pub_hex,
        }


def invoke_science_mcp_tool(tool_name: str, args: Mapping[str, Any]) -> Dict[str, Any]:
    """Tier-0 pure-stdlib dispatcher backing native MCP science tools."""
    from .active_experimental_design import ConfoundingSensitivityAnalyzer
    from .causal_discovery_verifier import CausalIdentificationVerifier
    from .differential_operator_calculus import DifferentialEquationVerifier
    from .metrology_and_meta_analysis import GUMUncertaintyPropagator
    from .scientific_discovery_engine import PreregistrationManifest
    from .symbolic_dimensional_engine import SymbolicEquationVerifier

    name = str(tool_name or "").strip()
    if name == "microbrain_sci_verify_equation":
        sym_units = args.get("symbol_units") or {}
        if "lhs_expr" in args and args["lhs_expr"]:
            return DifferentialEquationVerifier.verify_differential_equation(
                lhs_expr=str(args["lhs_expr"]),
                rhs_expr=str(args.get("rhs_expr") or ""),
                symbol_units=sym_units,
                strict_scale=bool(args.get("strict_scale", False)),
                expected_rank=args.get("expected_rank"),
            )
        return SymbolicEquationVerifier.verify_symbolic_equation(
            lhs_unit=str(args.get("lhs_unit") or "1"),
            rhs_expr=str(args.get("rhs_expr") or ""),
            symbol_units=sym_units,
            strict_scale=bool(args.get("strict_scale", False)),
        )

    if name == "microbrain_sci_gum_uncertainty":
        return GUMUncertaintyPropagator.propagate(
            expr=str(args.get("expr") or ""),
            values=args.get("values") or {},
            uncertainties=args.get("uncertainties") or {},
            covariances=args.get("covariances"),
            degrees_of_freedom=args.get("degrees_of_freedom"),
            coverage_k=args.get("coverage_k", "2.0"),
            baseline_value=args.get("baseline_value"),
            baseline_uncertainty=args.get("baseline_uncertainty", "0.0"),
        )

    if name == "microbrain_sci_causal_check":
        res = CausalIdentificationVerifier.verify_causal_claim(
            args.get("causal_dag") or {},
            treatment=str(args.get("treatment") or ""),
            outcome=str(args.get("outcome") or ""),
            adjustment_set=args.get("adjustment_set") or (),
            mediator_set=args.get("mediator_set") or (),
            interventional_do=bool(args.get("interventional_do", False)),
        )
        if res.get("ok") and (args.get("risk_ratio") is not None or args.get("cohen_d") is not None):
            ev = ConfoundingSensitivityAnalyzer.compute_vanderweele_evalue(
                risk_ratio=args.get("risk_ratio"),
                cohen_d=args.get("cohen_d"),
                ci_bound_rr=args.get("ci_bound_rr"),
                min_required_evalue=args.get("min_required_evalue", "1.5"),
                interventional_do=bool(args.get("interventional_do", False)),
            )
            res["confounding_sensitivity"] = ev
            if not ev["ok"]:
                res["ok"] = False
                res["decision"] = "deny"
                res["reason"] = ev["reason"]
        return res

    if name == "microbrain_sci_preregister":
        try:
            manifest = PreregistrationManifest(
                hypothesis_id=str(args["hypothesis_id"]),
                primary_metric=str(args["primary_metric"]),
                direction=str(args.get("direction") or "higher"),
                null_baseline_id=str(args["null_baseline_id"]),
                dataset_split_sha256=str(args["dataset_split_sha256"]),
                min_effect_size=args.get("min_effect_size", "0"),
                covariates=tuple(args.get("covariates") or ()),
            )
        except (KeyError, ValueError) as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_preregistration_manifest:{exc}"}
        return {
            "ok": True,
            "decision": "allow",
            "hypothesis_hash": manifest.digest(),
            "manifest": manifest.to_dict(),
        }

    if name == "microbrain_sci_export_dossier":
        seed_hex = args.get("signing_seed_hex")
        seed_bytes = bytes.fromhex(str(seed_hex)) if seed_hex else None
        dossier = DiscoveryDossierExporter.build_dossier(
            study_id=str(args.get("study_id") or "study_default"),
            title=str(args.get("title") or "Microbrains Discovery Dossier"),
            preregistration=args.get("preregistration"),
            equation_certificate=args.get("equation_certificate"),
            gum_budget=args.get("gum_budget"),
            meta_analysis=args.get("meta_analysis"),
            causal_certificate=args.get("causal_certificate"),
            evalue_ledger=args.get("evalue_ledger"),
            signing_seed32=seed_bytes,
        )
        return {"ok": True, "decision": "allow", "dossier": dossier}

    if name == "microbrain_sci_verify_stoichiometry":
        from .stoichiometry_and_thermodynamics import StoichiometricBalanceVerifier

        try:
            if args.get("balance_mode"):
                return StoichiometricBalanceVerifier.balance_nullspace(
                    args.get("reactant_formulas") or (),
                    args.get("product_formulas") or (),
                )
            return StoichiometricBalanceVerifier.verify_reaction(
                args.get("reactants") or {},
                args.get("products") or {},
            )
        except ValueError as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_stoichiometry:{exc}"}

    if name == "microbrain_sci_verify_law_identifiability":
        from .symbolic_law_identifiability import ParameterIdentifiabilityVerifier

        try:
            return ParameterIdentifiabilityVerifier.verify_identifiability(
                expr=str(args.get("expr") or ""),
                parameter_values=args.get("parameter_values") or {},
                sample_inputs=args.get("sample_inputs") or (),
                min_pivot_tol=float(args.get("min_pivot_tol", 1e-6)),
            )
        except (TypeError, ValueError) as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_law_identifiability:{exc}"}

    return {"ok": False, "decision": "deny", "reason": f"unknown_science_mcp_tool:{name}"}


__all__ = [
    "BlindedArmVault",
    "DiscoveryDossierExporter",
    "SCIENCE_MCP_TOOLS",
    "invoke_science_mcp_tool",
]
