"""Durable Epistemic Memory Capsules & Paired State-Projection A/B Architecture Evaluator.

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe
under ``python -O``). Provides:
  1. :class:`DurableEpistemicCapsuleStore`: Local-first, crash-atomic, SHA-256
     Merkle-chained and optionally HMAC-authenticated cross-session investigation
     capsules enforcing TTL freshness, entity-generation re-verification, and
     monotonic IFC taint restoration across session restarts.
  2. :class:`PairedContextArchitectureEvaluator`: Deterministic paired A/B
     evaluation harness comparing Host-Held State Projection (Arm A) against
     Growing Raw Transcript Context (Arm B) with strict experimental pinning,
     exact binomial McNemar testing, and exact ``Decimal`` Cost-per-Verified-Pass.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .runtime_paths import file_lock

NumericLike = Union[Decimal, int, float, str]


def _dec(val: NumericLike, label: str = "value") -> Decimal:
    if isinstance(val, bool):
        raise ValueError(f"{label} must not be boolean")
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise ValueError(f"{label} must be finite Decimal")
        return val
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"{label} must be finite float")
        return Decimal(str(val))
    if isinstance(val, str):
        try:
            d = Decimal(val.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{label} invalid decimal: {val!r}") from exc
        if not d.is_finite():
            raise ValueError(f"{label} must be finite decimal")
        return d
    raise ValueError(f"{label} unsupported numeric type: {type(val).__name__}")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _fact_hash(prev_hash: str, fact_body: Mapping[str, Any]) -> str:
    raw = _canonical_json({"prev_hash": prev_hash, "fact": dict(fact_body)})
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _hmac_seal(secret: Optional[bytes], head_hash: str, capsule_id: str) -> Optional[str]:
    if not secret:
        return None
    msg = f"{capsule_id}:{head_hash}".encode("utf-8")
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()


def _exact_mcnemar_two_sided_p(b10: int, b01: int) -> float:
    n = b10 + b01
    if n == 0:
        return 1.0
    k = min(b10, b01)
    # Two-sided exact binomial test with p = 0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


class DurableEpistemicCapsuleStore:
    """Crash-atomic, Merkle-chained cross-session epistemic memory store."""

    def __init__(self, store_path: Path, *, hmac_key: Optional[bytes] = None) -> None:
        self.store_path = Path(store_path)
        self._hmac_key = bytes(hmac_key) if hmac_key is not None else None

    def _load_unlocked(self, capsule_id: str) -> Dict[str, Any]:
        if not self.store_path.is_file():
            return {
                "capsule_id": capsule_id,
                "facts": [],
                "ruled_out_hypotheses": [],
                "open_cohort_obligations": [],
                "head_hash": "0" * 64,
                "hmac_seal": None,
            }
        data = json.loads(self.store_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("capsule store file is not a JSON object")
        return data

    def _verify_chain_and_seal(self, data: Mapping[str, Any]) -> Tuple[bool, str]:
        facts = data.get("facts")
        if not isinstance(facts, list):
            return False, "capsule_facts_malformed"
        prev = "0" * 64
        for idx, entry in enumerate(facts):
            if not isinstance(entry, Mapping):
                return False, f"capsule_fact_not_mapping:{idx}"
            body = entry.get("body")
            recorded_prev = entry.get("prev_hash")
            recorded_hash = entry.get("entry_hash")
            if not isinstance(body, Mapping) or recorded_prev != prev:
                return False, f"capsule_chain_break:{idx}"
            expected = _fact_hash(prev, body)
            if recorded_hash != expected:
                return False, f"capsule_hash_mismatch:{idx}"
            prev = expected
        if str(data.get("head_hash") or "") != prev:
            return False, "capsule_head_hash_mismatch"
        if self._hmac_key is not None:
            expected_seal = _hmac_seal(self._hmac_key, prev, str(data.get("capsule_id") or ""))
            actual_seal = data.get("hmac_seal")
            if not isinstance(actual_seal, str) or not hmac.compare_digest(actual_seal, expected_seal or ""):
                return False, "capsule_hmac_seal_invalid"
        return True, "ok"

    def append_fact(
        self,
        *,
        capsule_id: str,
        fact_id: str,
        summary: str,
        payload: Mapping[str, Any],
        evidence_tool_call_sha256: str,
        entity_id: str,
        entity_generation: int,
        observed_at_s: float,
        ttl_s: float,
        ifc_taint_mask: int = 0,
        ruled_out_hypothesis: Optional[str] = None,
        open_cohort_obligation: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Atomically append a provenance-bound fact to the Merkle-chained capsule."""
        if not isinstance(entity_generation, int) or isinstance(entity_generation, bool) or entity_generation < 0:
            raise ValueError("entity_generation must be non-negative int")
        if isinstance(observed_at_s, bool) or not math.isfinite(float(observed_at_s)):
            raise ValueError("observed_at_s must be finite float")
        if isinstance(ttl_s, bool) or not math.isfinite(float(ttl_s)) or float(ttl_s) <= 0.0:
            raise ValueError("ttl_s must be > 0")
        if isinstance(ifc_taint_mask, bool) or not isinstance(ifc_taint_mask, int) or ifc_taint_mask < 0:
            raise ValueError("ifc_taint_mask must be non-negative int")

        body: Dict[str, Any] = {
            "fact_id": str(fact_id).strip(),
            "summary": str(summary),
            "payload": dict(payload),
            "evidence_tool_call_sha256": str(evidence_tool_call_sha256).strip(),
            "entity_id": str(entity_id).strip(),
            "entity_generation": entity_generation,
            "observed_at_s": float(observed_at_s),
            "ttl_s": float(ttl_s),
            "ifc_taint_mask": ifc_taint_mask,
        }
        with file_lock(self.store_path):
            data = self._load_unlocked(capsule_id)
            if data.get("facts"):
                ok, reason = self._verify_chain_and_seal(data)
                if not ok:
                    raise ValueError(f"capsule_tamper_detected:{reason}")
            prev = str(data.get("head_hash") or ("0" * 64))
            ehash = _fact_hash(prev, body)
            data.setdefault("capsule_id", str(capsule_id))
            data.setdefault("facts", []).append({"prev_hash": prev, "entry_hash": ehash, "body": body})
            if ruled_out_hypothesis:
                ro = list(data.get("ruled_out_hypotheses") or [])
                if str(ruled_out_hypothesis) not in ro:
                    ro.append(str(ruled_out_hypothesis))
                data["ruled_out_hypotheses"] = ro
            if open_cohort_obligation is not None:
                data.setdefault("open_cohort_obligations", []).append(dict(open_cohort_obligation))
            data["head_hash"] = ehash
            data["hmac_seal"] = _hmac_seal(self._hmac_key, ehash, str(data["capsule_id"]))
            _atomic_write_json(self.store_path, data)
            return {"ok": True, "capsule_id": data["capsule_id"], "head_hash": ehash, "fact_count": len(data["facts"])}

    def rehydrate_for_working_view(
        self,
        *,
        capsule_id: str,
        now_s: float,
        current_generations: Optional[Mapping[str, int]] = None,
    ) -> Dict[str, Any]:
        """Verify integrity and partition facts into fresh verified vs stale reread obligations."""
        gens = dict(current_generations or {})
        with file_lock(self.store_path):
            if not self.store_path.is_file():
                return {
                    "authority": False,
                    "ok": True,
                    "decision": "allow",
                    "reason": "empty_capsule",
                    "fresh_verified_facts": [],
                    "stale_reread_obligations": [],
                    "restored_ifc_taint_mask": 0,
                    "ruled_out_hypotheses": [],
                    "open_cohort_obligations": [],
                    "working_view_state": {"verified": [], "pending": [], "now": float(now_s)},
                }
            try:
                data = self._load_unlocked(capsule_id)
            except (OSError, json.JSONDecodeError, ValueError):
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "reason": "capsule_tamper_detected:invalid_json",
                    "fresh_verified_facts": [],
                    "stale_reread_obligations": [],
                    "restored_ifc_taint_mask": 0,
                    "ruled_out_hypotheses": [],
                    "open_cohort_obligations": [],
                    "working_view_state": {"verified": [], "pending": ["capsule_integrity_failure"], "now": float(now_s)},
                }
            ok, err = self._verify_chain_and_seal(data)
            if not ok:
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "reason": f"capsule_tamper_detected:{err}",
                    "fresh_verified_facts": [],
                    "stale_reread_obligations": [],
                    "restored_ifc_taint_mask": 0,
                    "ruled_out_hypotheses": [],
                    "open_cohort_obligations": [],
                    "working_view_state": {"verified": [], "pending": ["capsule_integrity_failure"], "now": float(now_s)},
                }

            fresh: List[Dict[str, Any]] = []
            stale: List[Dict[str, Any]] = []
            taint_union = 0
            for entry in data.get("facts") or ():
                body = dict(entry["body"])
                taint_union |= int(body.get("ifc_taint_mask", 0))
                eid = str(body.get("entity_id") or "")
                gen = int(body.get("entity_generation", 0))
                age = float(now_s) - float(body.get("observed_at_s", 0.0))
                ttl = float(body.get("ttl_s", 0.0))
                gen_mismatch = eid in gens and int(gens[eid]) != gen
                expired = age < 0.0 or age > ttl
                if expired or gen_mismatch:
                    stale.append(
                        {
                            **body,
                            "stale_reason": "entity_generation_changed" if gen_mismatch else "ttl_expired",
                        }
                    )
                else:
                    fresh.append(body)

            return {
                "authority": False,
                "ok": True,
                "decision": "allow",
                "reason": "capsule_rehydrated_zero_trust",
                "capsule_id": data.get("capsule_id"),
                "head_hash": data.get("head_hash"),
                "fresh_verified_facts": fresh,
                "stale_reread_obligations": stale,
                "restored_ifc_taint_mask": taint_union,
                "ruled_out_hypotheses": list(data.get("ruled_out_hypotheses") or ()),
                "open_cohort_obligations": list(data.get("open_cohort_obligations") or ()),
                "working_view_state": {
                    "verified": [f["fact_id"] for f in fresh],
                    "pending": [f"reread:{s['entity_id']}:{s['fact_id']}" for s in stale],
                    "constraints": list(data.get("ruled_out_hypotheses") or ()),
                    "now": float(now_s),
                },
            }


class PairedContextArchitectureEvaluator:
    """Interleaved paired A/B evaluator: Host-Held State Projection vs Raw Transcript."""

    _PINNED_KEYS: Tuple[str, ...] = (
        "model_id",
        "task_commit_sha",
        "verifier_sha",
        "tool_surface_sha",
        "step_limit",
        "temperature",
    )

    @classmethod
    def evaluate_paired_arms(
        cls,
        *,
        trials_arm_a: Sequence[Mapping[str, Any]],
        trials_arm_b: Sequence[Mapping[str, Any]],
        pinned_config: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Compare paired (task_id, repeat_idx) outcomes with strict confound detection."""
        if not trials_arm_a or not trials_arm_b:
            return {"authority": False, "ok": False, "decision": "deny", "reason": "empty_trial_arm"}

        # Verify every trial matches pinned configuration
        for arm_label, arm_trials in (("arm_a", trials_arm_a), ("arm_b", trials_arm_b)):
            for idx, tr in enumerate(arm_trials):
                for pk in cls._PINNED_KEYS:
                    if pk in pinned_config and tr.get(pk) != pinned_config[pk]:
                        return {
                            "authority": False,
                            "ok": False,
                            "decision": "deny",
                            "reason": "experimental_confound_detected",
                            "detail": f"{arm_label}[{idx}].{pk}={tr.get(pk)!r} != pinned {pinned_config[pk]!r}",
                        }

        def _validate_and_index(arm_label: str, arm_trials: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, int], Mapping[str, Any]]:
            indexed: Dict[Tuple[str, int], Mapping[str, Any]] = {}
            for idx, tr in enumerate(arm_trials):
                if not isinstance(tr, Mapping):
                    raise ValueError(f"{arm_label}[{idx}] must be a mapping")
                tid = tr["task_id"]
                if not isinstance(tid, str) or not tid.strip():
                    raise ValueError(f"{arm_label}[{idx}].task_id must be non-empty string")
                rep = tr["repeat_idx"]
                if isinstance(rep, bool) or not isinstance(rep, int) or rep < 0:
                    raise ValueError(f"{arm_label}[{idx}].repeat_idx must be non-negative int")
                _dec(tr.get("cost_usd", 0), f"{arm_label}[{idx}].cost_usd")
                for tk_key in ("input_tokens", "cached_tokens"):
                    tv = tr.get(tk_key, 0)
                    if isinstance(tv, bool) or not isinstance(tv, int) or tv < 0:
                        raise ValueError(f"{arm_label}[{idx}].{tk_key} must be non-negative int")
                indexed[(tid.strip(), rep)] = tr
            return indexed

        try:
            map_a = _validate_and_index("arm_a", trials_arm_a)
            map_b = _validate_and_index("arm_b", trials_arm_b)
        except (KeyError, ValueError, TypeError) as exc:
            return {"authority": False, "ok": False, "decision": "deny", "reason": f"invalid_trial_record:{exc}"}
        shared_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
        if not shared_keys or len(shared_keys) != len(map_a) or len(shared_keys) != len(map_b):
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "unpaired_trial_keys_mismatch",
            }

        b10 = 0  # A pass, B fail
        b01 = 0  # A fail, B pass
        pass_a = 0
        pass_b = 0
        cost_a = Decimal("0")
        cost_b = Decimal("0")
        tok_a = 0
        tok_b = 0
        cache_hits_a = 0
        cache_hits_b = 0

        for k in shared_keys:
            ta = map_a[k]
            tb = map_b[k]
            ok_a = bool(ta.get("passed"))
            ok_b = bool(tb.get("passed"))
            if ok_a:
                pass_a += 1
            if ok_b:
                pass_b += 1
            if ok_a and not ok_b:
                b10 += 1
            elif ok_b and not ok_a:
                b01 += 1
            cost_a += _dec(ta.get("cost_usd", 0), "cost_usd")
            cost_b += _dec(tb.get("cost_usd", 0), "cost_usd")
            tok_a += int(ta.get("input_tokens", 0))
            tok_b += int(tb.get("input_tokens", 0))
            cache_hits_a += int(ta.get("cached_tokens", 0))
            cache_hits_b += int(tb.get("cached_tokens", 0))

        n = len(shared_keys)
        cpvp_a = cost_a / Decimal(max(1, pass_a))
        cpvp_b = cost_b / Decimal(max(1, pass_b))
        compression = (Decimal(tok_b) / Decimal(max(1, tok_a))) if tok_a > 0 else Decimal("0")
        cache_rate_a = (cache_hits_a / tok_a) if tok_a > 0 else 0.0
        cache_rate_b = (cache_hits_b / tok_b) if tok_b > 0 else 0.0
        mcnemar_p = _exact_mcnemar_two_sided_p(b10, b01)

        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "reason": "paired_ab_evaluation_verified",
            "paired_trials": n,
            "arm_a_pass_rate": round(pass_a / n, 4),
            "arm_b_pass_rate": round(pass_b / n, 4),
            "mcnemar_b10_a_only": b10,
            "mcnemar_b01_b_only": b01,
            "mcnemar_exact_p": round(mcnemar_p, 6),
            "arm_a_input_tokens": tok_a,
            "arm_b_input_tokens": tok_b,
            "token_compression_ratio_b_over_a": str(compression.quantize(Decimal("0.0001"))),
            "arm_a_cache_hit_ratio": round(cache_rate_a, 4),
            "arm_b_cache_hit_ratio": round(cache_rate_b, 4),
            "arm_a_total_cost_usd": str(cost_a.quantize(Decimal("0.0001"))),
            "arm_b_total_cost_usd": str(cost_b.quantize(Decimal("0.0001"))),
            "cpvp_arm_a_usd": str(cpvp_a.quantize(Decimal("0.0001"))),
            "cpvp_arm_b_usd": str(cpvp_b.quantize(Decimal("0.0001"))),
        }


__all__ = [
    "DurableEpistemicCapsuleStore",
    "PairedContextArchitectureEvaluator",
]
