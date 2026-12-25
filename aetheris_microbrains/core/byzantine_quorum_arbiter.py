"""Proof-Carrying Execution Receipts (PCER) & Diversity-Audited Byzantine Quorum (pure stdlib).

Zero external dependencies, zero bare ``assert`` statements (all invariants remain
active under ``python -O``). Closes hallucinated verification and Sybil quorum
illusions across multi-agent / subagent swarms:

  1. :class:`ExecutionReceiptChain`: Hash-chained HMAC-SHA256 or RFC 8032 Ed25519
     receipts binding ``(session_id, step_seq, tool_name, sha256(args), sha256(stdout),
     exit_code, observed_at_s, prev_receipt_hash)``.
  2. :class:`EpistemicQuorumArbiter`: Collapses voters sharing ``(model_family,
     prompt_prefix_sha256)`` or ``sensor_lineage_id`` into at most 1 independent
     vote, disqualifies rubber-stamp critics that approve seeded canary flaws, and
     enforces ``effective_independent_approvals >= 2*f + 1``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .ed25519_and_uri_guard import (
    ed25519_public_key_from_seed,
    ed25519_sign,
    ed25519_verify,
)

_PCER_DOMAIN_SEP = b"aetheris-pcer-v1|"
_GENESIS_PREV = "0" * 64


def _canonical_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ExecutionReceiptChain:
    """Tamper-evident HMAC-SHA256 or Ed25519 Proof-Carrying Execution Receipt chain."""

    def __init__(
        self,
        *,
        secret_key: Optional[Union[bytes, str]] = None,
        signing_seed32: Optional[bytes] = None,
    ) -> None:
        if (secret_key is None) == (signing_seed32 is None):
            raise ValueError("specify exactly one of secret_key or signing_seed32")
        if secret_key is not None:
            raw_k = secret_key.encode("utf-8") if isinstance(secret_key, str) else bytes(secret_key)
            if not raw_k:
                raise ValueError("secret_key must be non-empty")
            self._alg = "hmac-sha256"
            self._secret: Optional[bytes] = raw_k
            self._seed: Optional[bytes] = None
            self.public_key_hex: str = ""
        else:
            seed = bytes(signing_seed32)  # type: ignore[arg-type]
            if len(seed) != 32:
                raise ValueError("signing_seed32 must be exactly 32 bytes")
            self._alg = "ed25519"
            self._secret = None
            self._seed = seed
            self.public_key_hex = ed25519_public_key_from_seed(seed).hex()
        self._seq: int = 0
        self._prev_hash: str = _GENESIS_PREV
        self.receipts: List[Dict[str, Any]] = []

    def mint_receipt(
        self,
        *,
        session_id: str,
        tool_name: str,
        args: Any,
        stdout_text: str,
        exit_code: int,
        observed_at_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        ts = float(time.time() if observed_at_s is None else observed_at_s)
        body = {
            "version": 1,
            "alg": self._alg,
            "session_id": str(session_id or "default"),
            "step_seq": self._seq,
            "tool_name": str(tool_name or ""),
            "args_sha256": _sha256_hex(_canonical_bytes(args)),
            "stdout_sha256": _sha256_hex(str(stdout_text or "").encode("utf-8")),
            "exit_code": int(exit_code),
            "observed_at_s": round(ts, 6),
            "prev_receipt_hash": self._prev_hash,
        }
        msg = _PCER_DOMAIN_SEP + _canonical_bytes(body)
        if self._alg == "hmac-sha256":
            sig_hex = hmac.new(self._secret, msg, hashlib.sha256).hexdigest()  # type: ignore[arg-type]
            sig_field = {"signature_hex": sig_hex}
        else:
            sig = ed25519_sign(self._seed, msg)  # type: ignore[arg-type]
            sig_field = {"signature_hex": sig.hex(), "public_key_hex": self.public_key_hex}
        receipt_hash = _sha256_hex(_canonical_bytes({**body, **sig_field}))
        receipt = {**body, **sig_field, "receipt_hash": receipt_hash}
        self._prev_hash = receipt_hash
        self._seq += 1
        self.receipts.append(receipt)
        return receipt

    @staticmethod
    def verify_chain(
        receipts: Sequence[Mapping[str, Any]],
        *,
        secret_key: Optional[Any] = None,
        public_key_hex: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not isinstance(receipts, Sequence) or isinstance(receipts, (str, bytes)) or not receipts:
            return {"ok": False, "decision": "deny", "reason": "empty_receipt_chain"}

        key_bytes = (
            secret_key.encode("utf-8") if isinstance(secret_key, str) else (bytes(secret_key) if secret_key is not None else None)
        )
        prev_expected = _GENESIS_PREV
        for idx, rec in enumerate(receipts):
            if not isinstance(rec, Mapping):
                return {"ok": False, "decision": "deny", "reason": f"invalid_receipt_entry:{idx}"}
            if int(rec.get("step_seq", -1)) != idx:
                return {"ok": False, "decision": "deny", "reason": f"receipt_seq_gap:{idx}"}
            if str(rec.get("prev_receipt_hash") or "") != prev_expected:
                return {"ok": False, "decision": "deny", "reason": f"receipt_chain_broken:{idx}"}

            alg = str(rec.get("alg") or "")
            sig_hex = str(rec.get("signature_hex") or "").strip().lower()
            body = {
                k: v for k, v in rec.items() if k not in ("signature_hex", "public_key_hex", "receipt_hash")
            }
            msg = _PCER_DOMAIN_SEP + _canonical_bytes(body)
            if alg == "hmac-sha256":
                if not key_bytes:
                    return {"ok": False, "decision": "deny", "reason": "missing_hmac_secret_for_pcer"}
                exp_sig = hmac.new(key_bytes, msg, hashlib.sha256).hexdigest()
                if not hmac.compare_digest(sig_hex, exp_sig):
                    return {"ok": False, "decision": "deny", "reason": f"invalid_receipt_hmac:{idx}"}
                sig_dict = {"signature_hex": sig_hex}
            elif alg == "ed25519":
                pub_h = str(rec.get("public_key_hex") or "").strip().lower()
                if public_key_hex is not None and not hmac.compare_digest(
                    pub_h, str(public_key_hex).strip().lower()
                ):
                    return {"ok": False, "decision": "deny", "reason": f"receipt_pubkey_pin_mismatch:{idx}"}
                try:
                    pub_b = bytes.fromhex(pub_h)
                    sig_b = bytes.fromhex(sig_hex)
                except ValueError:
                    return {"ok": False, "decision": "deny", "reason": f"invalid_receipt_ed25519_hex:{idx}"}
                if len(pub_b) != 32 or len(sig_b) != 64 or not ed25519_verify(pub_b, msg, sig_b):
                    return {"ok": False, "decision": "deny", "reason": f"invalid_receipt_ed25519:{idx}"}
                sig_dict = {"signature_hex": sig_hex, "public_key_hex": pub_h}
            else:
                return {"ok": False, "decision": "deny", "reason": f"unsupported_receipt_alg:{alg}"}

            recomputed_hash = _sha256_hex(_canonical_bytes({**body, **sig_dict}))
            if not hmac.compare_digest(recomputed_hash, str(rec.get("receipt_hash") or "")):
                return {"ok": False, "decision": "deny", "reason": f"receipt_hash_tampered:{idx}"}
            prev_expected = recomputed_hash

        return {
            "ok": True,
            "decision": "allow",
            "reason": "receipt_chain_verified",
            "count": len(receipts),
            "head_hash": prev_expected,
        }

    @classmethod
    def verify_attested_claim(
        cls,
        claim_kind: str,
        receipts: Sequence[Mapping[str, Any]],
        *,
        secret_key: Optional[Any] = None,
        public_key_hex: Optional[str] = None,
        required_tool_prefixes: Sequence[str] = ("pytest", "cargo", "test", "verify"),
        max_age_s: float = 3600.0,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        chain_res = cls.verify_chain(receipts, secret_key=secret_key, public_key_hex=public_key_hex)
        if not chain_res["ok"]:
            return {
                "ok": False,
                "decision": "deny",
                "reason": f"unattested_execution_claim:{chain_res['reason']}",
                "claim_kind": str(claim_kind),
            }
        ts = float(time.time() if now_s is None else now_s)
        prefixes = tuple(str(p).strip().lower() for p in required_tool_prefixes if str(p).strip())
        for rec in reversed(receipts):
            t_low = str(rec.get("tool_name") or "").strip().lower()
            if prefixes and not any(t_low.startswith(p) or p in t_low for p in prefixes):
                continue
            obs_t = float(rec.get("observed_at_s") or 0.0)
            if (ts - obs_t) > max_age_s or obs_t > ts + 5.0:
                continue
            if int(rec.get("exit_code", 1)) == 0:
                return {
                    "ok": True,
                    "decision": "allow",
                    "reason": "attested_execution_claim_verified",
                    "claim_kind": str(claim_kind),
                    "receipt_hash": rec["receipt_hash"],
                    "tool_name": rec["tool_name"],
                }
        return {
            "ok": False,
            "decision": "deny",
            "reason": "unattested_execution_claim:no_passing_fresh_receipt",
            "claim_kind": str(claim_kind),
        }


class EpistemicQuorumArbiter:
    """Lineage-diverse Byzantine quorum arbiter with rubber-stamp canary detection."""

    @staticmethod
    def evaluate_quorum(
        votes: Sequence[Mapping[str, Any]],
        *,
        max_faulty: int = 1,
        canary_expected_reject_ids: Sequence[str] = (),
    ) -> Dict[str, Any]:
        if isinstance(max_faulty, bool) or not isinstance(max_faulty, int) or max_faulty < 0:
            return {"ok": False, "decision": "deny", "reason": "invalid_max_faulty"}
        if not isinstance(votes, Sequence) or isinstance(votes, (str, bytes)) or not votes:
            return {"ok": False, "decision": "deny", "reason": "empty_quorum_votes"}

        required_quorum = 2 * max_faulty + 1
        canary_set = {str(cid).strip() for cid in canary_expected_reject_ids if str(cid).strip()}
        disqualified: List[str] = []
        valid_votes: List[Dict[str, Any]] = []

        for idx, raw in enumerate(votes):
            if not isinstance(raw, Mapping):
                continue
            vid = str(raw.get("voter_id") or f"voter_{idx}").strip()
            verdicts = raw.get("canary_verdicts")
            rubber_stamped = False
            if canary_set and isinstance(verdicts, Mapping):
                for cid in canary_set:
                    if verdicts.get(cid) is True:
                        rubber_stamped = True
                        break
            if rubber_stamped:
                disqualified.append(vid)
                continue
            valid_votes.append(
                {
                    "voter_id": vid,
                    "approve": bool(raw.get("approve", False)),
                    "model_family": str(raw.get("model_family") or "unknown").strip().lower(),
                    "prompt_prefix_sha256": str(raw.get("prompt_prefix_sha256") or "").strip().lower(),
                    "sensor_lineage_id": str(raw.get("sensor_lineage_id") or "").strip().lower(),
                }
            )

        # Union-find clustering: collapse voters sharing (model_family, prompt_prefix_sha256)
        # OR sharing a non-empty sensor_lineage_id into a single independent vote.
        n = len(valid_votes)
        parent = list(range(n))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        by_model_prompt: Dict[Tuple[str, str], int] = {}
        by_sensor: Dict[str, int] = {}
        for i, v in enumerate(valid_votes):
            mp_key = (v["model_family"], v["prompt_prefix_sha256"])
            if mp_key in by_model_prompt:
                _union(i, by_model_prompt[mp_key])
            else:
                by_model_prompt[mp_key] = i
            if v["sensor_lineage_id"]:
                if v["sensor_lineage_id"] in by_sensor:
                    _union(i, by_sensor[v["sensor_lineage_id"]])
                else:
                    by_sensor[v["sensor_lineage_id"]] = i

        clusters: Dict[int, List[Dict[str, Any]]] = {}
        for i, v in enumerate(valid_votes):
            clusters.setdefault(_find(i), []).append(v)

        eff_approve = 0
        eff_reject = 0
        cluster_summary: List[Dict[str, Any]] = []
        for members in clusters.values():
            all_yes = all(m["approve"] for m in members)
            if all_yes:
                eff_approve += 1
            else:
                eff_reject += 1
            cluster_summary.append(
                {
                    "voters": [m["voter_id"] for m in members],
                    "effective_vote": "approve" if all_yes else "reject",
                }
            )

        ok = eff_approve >= required_quorum and eff_approve > eff_reject
        if ok:
            reason = "byzantine_quorum_reached"
        elif eff_approve < required_quorum:
            reason = f"insufficient_independent_quorum:{eff_approve}<{required_quorum}"
        else:
            reason = f"quorum_rejected:{eff_approve}<={eff_reject}"

        return {
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": reason,
            "required_quorum": required_quorum,
            "raw_votes": len(votes),
            "disqualified_voters": disqualified,
            "effective_independent_approvals": eff_approve,
            "effective_independent_rejections": eff_reject,
            "clusters": cluster_summary,
        }


__all__ = [
    "EpistemicQuorumArbiter",
    "ExecutionReceiptChain",
]
