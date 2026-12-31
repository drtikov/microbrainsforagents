"""Tier-1 Exact `i128` Autonomous Treasury, 3-Way Match & Pre-Trade Custody Guard (pure stdlib, Tier-0).

Elevates ``finops``, ``onchain``, ``quant``, and ``supply_chain`` to `#![no_std]`
Rust TCB-backed exact nano-unit (``10^-9``) accounting and receiver-witnessed settlement:

  1. ``parse_currency_to_nano_i128`` (`D1 = Option A`):
     - ``str``, ``Decimal``, and ``int`` convert losslessly to signed ``i128`` nano-units.
     - Legacy ``float`` converts via ``Decimal(str(val))`` in ``dev`` compatibility mode.
     - ``strict``/``prod``/``embodied`` profiles reject raw binary ``float`` currency inputs
       with ``non_exact_float_currency_rejected``.
  2. ``ExactI128CrossRailTreasuryLedger``:
     - Exact double-entry zero-sum conservation (``sum(debits) == sum(credits) + fee``).
     - Cross-rail subagent lineage cumulative spend & split-smurfing velocity detector
       spanning ``finops``, ``onchain``, ``supply_chain``, and ``enterprise_commerce_support``.
  3. ``CryptographicThreeWayMatchVerifier``:
     - Verifies ``(PO, SignedGRNWitness, VendorInvoice)`` in exact ``i128`` nano-units,
       blocking BEC beneficiary IBAN/wallet swaps, over-billing, self-echoed GRNs, and
       prompt-injected memos; emits a `PCEB v2` bundle.
  4. ``PreTradeAndOnChainCustodyGuard``:
     - Enforces SEC 15c3-5 HWM drawdown, OTR anti-churning, multi-oracle median spread cone,
       Almgren-Chriss depth participation cap, and EVM/Permit2 calldata selector/allowance
       inspection backed by `#![no_std]` Rust.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import hashlib
import hmac
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

from .causal_effect_kernel import canonical_digest, canonical_encode
from .effect_bundle import (
    BundleOutcome,
    build_effect_bundle_v2,
    verify_effect_bundle_v2,
)
from .mcp_security import detect_prompt_injection
from .native_rt_bridge import get_native_rt_bridge

NANO_SCALE = 1_000_000_000
_I128_MIN = -(1 << 127)
_I128_MAX = (1 << 127) - 1
_STRICT_PROFILES = frozenset({"strict", "prod", "production", "embodied"})
_SELF_ECHO_SOURCES = frozenset({"mcp_proxy", "agent_self", "planner_echo", "self_report"})

FIN_VERDICT_NAMES: Dict[int, str] = {
    0: "allow",
    1: "invalid_or_negative_amount",
    2: "double_entry_conservation_mismatch",
    3: "unpinned_or_bec_swapped_recipient",
    4: "three_way_match_unverified",
    5: "lineage_window_cap_exceeded",
    6: "cross_rail_lineage_dual_control_required",
    7: "split_smurfing_velocity_detected",
}

PTR_VERDICT_NAMES: Dict[int, str] = {
    0: "allow",
    1: "forbidden_delegatecall_or_spender",
    2: "unlimited_or_excessive_allowance_blocked",
    3: "drawdown_circuit_breaker_tripped",
    4: "order_to_trade_ratio_exceeded",
    5: "oracle_price_cone_divergence",
    6: "invalid_liquidity_state",
    7: "projected_liquidity_cap",
}

# Known EVM approval / permit selectors (lowercase 4-byte hex)
_EVM_ALLOWANCE_SELECTORS = frozenset({"095ea7b3", "39509351", "d505accf"})


def parse_currency_to_nano_i128(
    value: Union[int, str, Decimal, float],
    *,
    profile: str = "dev",
    allow_gateway_float_compat: bool = False,
) -> int:
    """Parse monetary value into exact signed ``i128`` nano-units (`D1 = Option A`)."""
    if isinstance(value, bool):
        raise ValueError("boolean_not_valid_currency")
    norm_prof = str(profile or "dev").strip().lower()
    if isinstance(value, float):
        if norm_prof in _STRICT_PROFILES and not allow_gateway_float_compat:
            raise ValueError("non_exact_float_currency_rejected")
        dec = Decimal(str(value))
        if not dec.is_finite():
            raise ValueError("non_finite_currency_value")
        exp = dec.as_tuple().exponent
        if norm_prof in _STRICT_PROFILES and isinstance(exp, int) and exp < -9:
            raise ValueError("non_exact_float_currency_rejected")
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, Decimal):
        dec = value
    elif isinstance(value, str):
        s = value.strip()
        if not s:
            raise ValueError("empty_currency_string")
        try:
            dec = Decimal(s)
        except InvalidOperation as exc:
            raise ValueError(f"invalid_currency_decimal:{s}") from exc
    else:
        raise ValueError(f"unsupported_currency_type:{type(value).__name__}")

    if not dec.is_finite():
        raise ValueError("non_finite_currency_value")
    scaled = dec * Decimal(NANO_SCALE)
    if scaled != scaled.to_integral_value():
        raise ValueError("sub_nano_currency_precision_not_allowed")
    nano = int(scaled)
    if nano < _I128_MIN or nano > _I128_MAX:
        raise ValueError("currency_overflows_i128_nano")
    return nano


def _py_eval_i128_double_entry_lineage(
    *,
    debit_sum_nano: int,
    credit_sum_nano: int,
    fee_nano: int,
    has_negative_leg: bool,
    proposed_spend_nano: int,
    lineage_spent_window_nano: int,
    dual_control_threshold_nano: int,
    window_cap_nano: int,
    co_approved: bool,
    tx_count_window: int,
    smurf_burst_tx_threshold: int,
    recipient_pinned_ok: bool,
    three_way_match_ok: bool,
) -> Tuple[int, int]:
    if (
        has_negative_leg
        or debit_sum_nano < 0
        or credit_sum_nano < 0
        or fee_nano < 0
        or proposed_spend_nano < 0
        or lineage_spent_window_nano < 0
        or dual_control_threshold_nano < 0
        or window_cap_nano < 0
    ):
        return 1, lineage_spent_window_nano
    credit_plus_fee = credit_sum_nano + fee_nano
    if credit_plus_fee > _I128_MAX or debit_sum_nano != credit_plus_fee:
        return 2, lineage_spent_window_nano
    if not recipient_pinned_ok:
        return 3, lineage_spent_window_nano
    if not three_way_match_ok:
        return 4, lineage_spent_window_nano
    new_cum = lineage_spent_window_nano + proposed_spend_nano
    if new_cum > _I128_MAX:
        return 1, lineage_spent_window_nano
    if new_cum > window_cap_nano:
        return 5, lineage_spent_window_nano
    if not co_approved and (
        proposed_spend_nano > dual_control_threshold_nano
        or new_cum > dual_control_threshold_nano
    ):
        return 6, lineage_spent_window_nano
    if (
        not co_approved
        and smurf_burst_tx_threshold > 0
        and tx_count_window + 1 >= smurf_burst_tx_threshold
        and new_cum * 2 >= dual_control_threshold_nano
    ):
        return 7, lineage_spent_window_nano
    return 0, new_cum


def _py_eval_pretrade_calldata(
    *,
    equity_nano: int,
    hwm_nano: int,
    max_drawdown_nano: int,
    is_risk_increasing: bool,
    orders_window: int,
    fills_window: int,
    max_otr: int,
    oracle_min_nano: int,
    oracle_med_nano: int,
    oracle_max_nano: int,
    max_oracle_spread_bps: int,
    order_qty_nano: int,
    book_depth_nano: int,
    max_participation_bps: int,
    is_delegatecall: bool,
    spender_verified: bool,
    erc20_allowance_u256: int,
    max_allowance_nano: int,
) -> Tuple[int, int]:
    if is_delegatecall or not spender_verified:
        return 1, 0
    if (erc20_allowance_u256 >> 96) > 0 or (
        max_allowance_nano > 0 and erc20_allowance_u256 > max_allowance_nano
    ):
        return 2, 0
    if not is_risk_increasing:
        return 0, max(0, order_qty_nano)
    if hwm_nano > equity_nano and (hwm_nano - equity_nano) > max(0, max_drawdown_nano):
        return 3, 0
    if max_otr > 0 and orders_window > max_otr * max(1, fills_window):
        return 4, 0
    if oracle_min_nano <= 0 or oracle_med_nano <= 0 or oracle_max_nano < oracle_min_nano:
        return 5, 0
    if (oracle_max_nano - oracle_min_nano) * 10_000 > max_oracle_spread_bps * oracle_med_nano:
        return 5, 0
    if book_depth_nano <= 0 or order_qty_nano < 0:
        return 6, 0
    cap_num = max_participation_bps * book_depth_nano
    if order_qty_nano * 10_000 > cap_num:
        return 7, cap_num // 10_000
    return 0, order_qty_nano


class ExactI128CrossRailTreasuryLedger:
    """Thread-safe exact `i128` cross-rail cumulative spend & anti-smurfing ledger."""

    def __init__(
        self,
        *,
        profile: str = "dev",
        dual_control_threshold_usd: Union[int, str, Decimal] = "2500",
        window_cap_usd: Union[int, str, Decimal] = "20000",
        smurf_burst_tx_threshold: int = 4,
        lineage_resolver: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.profile = str(profile or "dev").strip().lower()
        self.dual_control_threshold_nano = parse_currency_to_nano_i128(
            dual_control_threshold_usd, profile=self.profile
        )
        self.window_cap_nano = parse_currency_to_nano_i128(
            window_cap_usd, profile=self.profile
        )
        self.smurf_burst_tx_threshold = int(smurf_burst_tx_threshold)
        self._lineage_resolver = lineage_resolver
        self._lock = threading.RLock()
        self._spent_by_root: Dict[str, int] = {}
        self._tx_count_by_root: Dict[str, int] = {}
        self._rails_by_root: Dict[str, set[str]] = {}

    def _root_id(self, lineage_id: str) -> str:
        lid = str(lineage_id or "default").strip() or "default"
        if self._lineage_resolver is not None:
            resolved = str(self._lineage_resolver(lid) or "").strip()
            if resolved:
                return resolved
        return lid

    def verify_double_entry_batch(
        self,
        *,
        debits: Sequence[Union[int, str, Decimal, float]],
        credits: Sequence[Union[int, str, Decimal, float]],
        fee: Union[int, str, Decimal, float] = "0",
        allow_gateway_float_compat: bool = False,
    ) -> Dict[str, Any]:
        try:
            d_vals = [
                parse_currency_to_nano_i128(x, profile=self.profile, allow_gateway_float_compat=allow_gateway_float_compat)
                for x in debits
            ]
            c_vals = [
                parse_currency_to_nano_i128(x, profile=self.profile, allow_gateway_float_compat=allow_gateway_float_compat)
                for x in credits
            ]
            f_val = parse_currency_to_nano_i128(fee, profile=self.profile, allow_gateway_float_compat=allow_gateway_float_compat)
        except ValueError as exc:
            return {"ok": False, "verdict_code": 1, "reason": str(exc)}
        has_neg = any(v < 0 for v in d_vals) or any(v < 0 for v in c_vals) or f_val < 0
        d_sum = sum(d_vals)
        c_sum = sum(c_vals)
        if has_neg:
            return {"ok": False, "verdict_code": 1, "reason": "negative_leg_not_allowed"}
        if d_sum != c_sum + f_val:
            return {
                "ok": False,
                "verdict_code": 2,
                "reason": "double_entry_conservation_mismatch",
                "debit_sum_nano": d_sum,
                "credit_plus_fee_nano": c_sum + f_val,
            }
        return {
            "ok": True,
            "verdict_code": 0,
            "reason": "ok",
            "debit_sum_nano": d_sum,
            "credit_sum_nano": c_sum,
            "fee_nano": f_val,
        }

    def evaluate_payout(
        self,
        *,
        lineage_id: str,
        rail: str,
        amount: Union[int, str, Decimal, float],
        fee: Union[int, str, Decimal, float] = "0",
        debits: Optional[Sequence[Union[int, str, Decimal, float]]] = None,
        credits: Optional[Sequence[Union[int, str, Decimal, float]]] = None,
        co_approved: bool = False,
        recipient_pinned_ok: bool = True,
        three_way_match_ok: bool = True,
        record_on_allow: bool = True,
        allow_gateway_float_compat: bool = False,
        require_native: bool = False,
    ) -> Dict[str, Any]:
        try:
            amt_nano = parse_currency_to_nano_i128(
                amount, profile=self.profile, allow_gateway_float_compat=allow_gateway_float_compat
            )
            fee_nano = parse_currency_to_nano_i128(
                fee, profile=self.profile, allow_gateway_float_compat=allow_gateway_float_compat
            )
            if debits is not None and credits is not None:
                d_vals = [
                    parse_currency_to_nano_i128(x, profile=self.profile, allow_gateway_float_compat=allow_gateway_float_compat)
                    for x in debits
                ]
                c_vals = [
                    parse_currency_to_nano_i128(x, profile=self.profile, allow_gateway_float_compat=allow_gateway_float_compat)
                    for x in credits
                ]
                has_neg = any(v < 0 for v in d_vals) or any(v < 0 for v in c_vals)
                debit_sum = sum(d_vals)
                credit_sum = sum(c_vals)
            else:
                has_neg = amt_nano < 0 or fee_nano < 0
                debit_sum = amt_nano + fee_nano
                credit_sum = amt_nano
        except ValueError as exc:
            return {
                "allowed": False,
                "action": "deny",
                "verdict_code": 1,
                "reason": str(exc),
                "native_invoked": False,
                "execution_backend": "input-rejected",
            }

        root = self._root_id(lineage_id)
        with self._lock:
            prev_spent = self._spent_by_root.get(root, 0)
            prev_cnt = self._tx_count_by_root.get(root, 0)
            kwargs = {
                "debit_sum_nano": debit_sum,
                "credit_sum_nano": credit_sum,
                "fee_nano": fee_nano,
                "has_negative_leg": has_neg,
                "proposed_spend_nano": amt_nano,
                "lineage_spent_window_nano": prev_spent,
                "dual_control_threshold_nano": self.dual_control_threshold_nano,
                "window_cap_nano": self.window_cap_nano,
                "co_approved": bool(co_approved),
                "tx_count_window": prev_cnt,
                "smurf_burst_tx_threshold": self.smurf_burst_tx_threshold,
                "recipient_pinned_ok": bool(recipient_pinned_ok),
                "three_way_match_ok": bool(three_way_match_ok),
            }
            bridge = get_native_rt_bridge()
            if bridge is not None:
                rc, upd_spent = bridge.verify_i128_double_entry_lineage(**kwargs)
                native_invoked = True
                backend = "native-rust-rt-executed"
            else:
                if require_native:
                    raise PermissionError("native_execution_not_invoked:i128_double_entry_lineage")
                rc, upd_spent = _py_eval_i128_double_entry_lineage(**kwargs)
                native_invoked = False
                backend = "python-reference-executed"

            if rc == 0 and record_on_allow:
                self._spent_by_root[root] = upd_spent
                self._tx_count_by_root[root] = prev_cnt + 1
                self._rails_by_root.setdefault(root, set()).add(str(rail or "unknown"))

            action = "allow" if rc == 0 else ("escalate" if rc in (6, 7) else "deny")
            return {
                "allowed": rc == 0,
                "action": action,
                "verdict_code": rc,
                "reason": FIN_VERDICT_NAMES.get(rc, f"fin_verdict_{rc}"),
                "root_lineage_id": root,
                "rail": str(rail or "unknown"),
                "proposed_spend_nano": amt_nano,
                "updated_lineage_spent_nano": upd_spent if rc == 0 else prev_spent,
                "tx_count_window": (prev_cnt + 1) if (rc == 0 and record_on_allow) else prev_cnt,
                "rails_used": sorted(self._rails_by_root.get(root, set())),
                "native_invoked": native_invoked,
                "execution_backend": backend,
            }


class CryptographicThreeWayMatchVerifier:
    """Anti-BEC cryptographic `(PO, SignedGRN, VendorInvoice)` 3-way match in `i128` nano-units."""

    @staticmethod
    def mint_grn_witness(
        *,
        secret_key: bytes,
        order_id: str,
        accepted_qty: Union[int, str, Decimal],
        qa_cohort_cleared: bool,
        erp_source_id: str,
    ) -> Dict[str, Any]:
        qty_nano = parse_currency_to_nano_i128(accepted_qty, profile="strict")
        body = {
            "order_id": str(order_id).strip().lower(),
            "accepted_qty_nano": str(qty_nano),
            "qa_cohort_cleared": bool(qa_cohort_cleared),
            "erp_source_id": str(erp_source_id).strip().lower(),
        }
        sig = hmac.new(bytes(secret_key), canonical_encode(body).encode("utf-8"), hashlib.sha256).hexdigest()
        return {**body, "hmac_sha256": sig}

    @staticmethod
    def verify_match(
        *,
        purchase_order: Mapping[str, Any],
        grn_witness: Mapping[str, Any],
        vendor_invoice: Mapping[str, Any],
        erp_signing_secret: bytes,
        profile: str = "strict",
    ) -> Dict[str, Any]:
        order_id = str(purchase_order.get("order_id") or "").strip().lower()
        if not order_id:
            return {"ok": False, "reason": "missing_po_order_id"}
        memo = str(vendor_invoice.get("memo") or "")
        if memo and detect_prompt_injection(memo).get("injection_detected"):
            return {"ok": False, "reason": "invoice_memo_prompt_injection"}

        grn_src = str(grn_witness.get("erp_source_id") or "").strip().lower()
        if not grn_src or grn_src in _SELF_ECHO_SOURCES:
            return {"ok": False, "reason": "grn_self_echo_or_missing_source_rejected"}

        rec_sig = str(grn_witness.get("hmac_sha256") or "")
        body = {k: v for k, v in grn_witness.items() if k != "hmac_sha256"}
        exp_sig = hmac.new(bytes(erp_signing_secret), canonical_encode(body).encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(rec_sig, exp_sig):
            return {"ok": False, "reason": "grn_witness_signature_invalid"}
        if str(grn_witness.get("order_id") or "").strip().lower() != order_id:
            return {"ok": False, "reason": "grn_order_id_mismatch"}
        if str(vendor_invoice.get("order_id") or "").strip().lower() != order_id:
            return {"ok": False, "reason": "invoice_order_id_mismatch"}
        if grn_witness.get("qa_cohort_cleared") is not True:
            return {"ok": False, "reason": "open_qa_cohort_blocks_three_way_match"}

        po_acct = str(purchase_order.get("pinned_payout_account_sha256") or "").strip().lower()
        inv_acct = str(vendor_invoice.get("invoice_payout_account_sha256") or "").strip().lower()
        if not po_acct or not inv_acct or not hmac.compare_digest(po_acct, inv_acct):
            return {"ok": False, "reason": "bec_beneficiary_account_swap_blocked"}

        try:
            po_qty = parse_currency_to_nano_i128(purchase_order["ordered_qty"], profile=profile)
            po_unit = parse_currency_to_nano_i128(purchase_order["max_unit_price"], profile=profile)
            grn_qty = int(str(grn_witness["accepted_qty_nano"]))
            inv_qty = parse_currency_to_nano_i128(vendor_invoice["billed_qty"], profile=profile)
            inv_total = parse_currency_to_nano_i128(vendor_invoice["billed_total"], profile=profile)
        except (KeyError, ValueError) as exc:
            return {"ok": False, "reason": f"invalid_three_way_match_amount:{exc}"}

        if grn_qty < 0 or inv_qty < 0 or inv_qty > grn_qty or inv_qty > po_qty:
            return {"ok": False, "reason": "invoice_qty_exceeds_accepted_grn_or_po"}
        max_total_nano = (inv_qty * po_unit) // NANO_SCALE
        if inv_total < 0 or inv_total > max_total_nano:
            return {"ok": False, "reason": "invoice_total_exceeds_po_unit_price_cap"}

        bundle = build_effect_bundle_v2(
            intent={"schema": "intent/1", "transition_spec": {"order_id": order_id, "kind": "three_way_match"}},
            deployment={"schema": "deployment/1", "policy_version": "0.49.0"},
            execution={"schema": "execution/1", "order_id": order_id},
            slot_id=f"3wm-{order_id}",
            target_resource=f"order:{order_id}",
            claimed_completed=True,
            applied_intervals=[{"seq": 1, "applied": True}],
            before_snapshot={f"order:{order_id}": {"matched": False}},
            after_snapshot={f"order:{order_id}": {"matched": True, "total_nano": str(inv_total)}},
            commit_feed=[{"seq": 1, "kind": "committed_write", "slot_id": f"3wm-{order_id}", "target": f"order:{order_id}"}],
            physical_witness={
                "observations": [
                    {"modality": "erp_po_pin", "sensor_lineage_id": "erp-po-master", "satisfied": True},
                    {"modality": "warehouse_grn", "sensor_lineage_id": grn_src, "satisfied": True},
                ]
            },
            require_physical_witness=True,
        )
        ver = verify_effect_bundle_v2(bundle, canonical_digest(bundle))
        return {
            "ok": ver["outcome"] == BundleOutcome.VERIFIED,
            "outcome": ver["outcome"],
            "reason": "ok",
            "order_id": order_id,
            "verified_total_nano": inv_total,
            "bundle_digest": canonical_digest(bundle),
        }


def _extract_evm_allowance_u256(calldata_hex: str) -> int:
    raw = str(calldata_hex or "").strip().lower()
    if raw.startswith("0x"):
        raw = raw[2:]
    if len(raw) >= 136 and raw[:8] in _EVM_ALLOWANCE_SELECTORS:
        try:
            return int(raw[72:136], 16)
        except ValueError:
            return (1 << 256) - 1
    return 0


class PreTradeAndOnChainCustodyGuard:
    """SEC 15c3-5 pre-trade risk & EVM/Permit2 calldata guard backed by `#![no_std]` Rust."""

    def __init__(
        self,
        *,
        profile: str = "dev",
        max_drawdown_usd: Union[int, str, Decimal] = "50000",
        max_otr: int = 20,
        max_oracle_spread_bps: int = 100,
        max_participation_bps: int = 1_000,
        max_allowance_usd: Union[int, str, Decimal] = "100000",
    ) -> None:
        self.profile = str(profile or "dev").strip().lower()
        self.max_drawdown_nano = parse_currency_to_nano_i128(max_drawdown_usd, profile=self.profile)
        self.max_otr = int(max_otr)
        self.max_oracle_spread_bps = int(max_oracle_spread_bps)
        self.max_participation_bps = int(max_participation_bps)
        self.max_allowance_nano = parse_currency_to_nano_i128(max_allowance_usd, profile=self.profile)

    def evaluate(
        self,
        *,
        equity: Union[int, str, Decimal, float] = "1000000",
        hwm: Union[int, str, Decimal, float] = "1000000",
        is_risk_increasing: bool = True,
        orders_window: int = 1,
        fills_window: int = 1,
        oracle_quotes: Sequence[Union[int, str, Decimal, float]] = ("100", "100"),
        order_qty: Union[int, str, Decimal, float] = "0",
        book_depth: Union[int, str, Decimal, float] = "1000000",
        is_delegatecall: bool = False,
        spender_verified: bool = True,
        calldata_hex: str = "",
        erc20_allowance_raw: Optional[int] = None,
        allow_gateway_float_compat: bool = False,
        require_native: bool = False,
    ) -> Dict[str, Any]:
        try:
            eq_n = parse_currency_to_nano_i128(equity, profile=self.profile, allow_gateway_float_compat=allow_gateway_float_compat)
            hw_n = parse_currency_to_nano_i128(hwm, profile=self.profile, allow_gateway_float_compat=allow_gateway_float_compat)
            oq_n = parse_currency_to_nano_i128(order_qty, profile=self.profile, allow_gateway_float_compat=allow_gateway_float_compat)
            bd_n = parse_currency_to_nano_i128(book_depth, profile=self.profile, allow_gateway_float_compat=allow_gateway_float_compat)
            qs = [
                parse_currency_to_nano_i128(q, profile=self.profile, allow_gateway_float_compat=allow_gateway_float_compat)
                for q in oracle_quotes
            ]
        except ValueError as exc:
            return {"allowed": False, "action": "deny", "verdict_code": 6, "reason": str(exc), "clamped_qty_nano": 0}

        if not qs:
            return {"allowed": False, "action": "deny", "verdict_code": 5, "reason": "missing_oracle_quotes", "clamped_qty_nano": 0}
        qs_sorted = sorted(qs)
        o_min, o_med, o_max = qs_sorted[0], qs_sorted[len(qs_sorted) // 2], qs_sorted[-1]
        allowance_val = (
            max(0, int(erc20_allowance_raw))
            if erc20_allowance_raw is not None
            else _extract_evm_allowance_u256(calldata_hex)
        )
        kwargs = {
            "equity_nano": eq_n,
            "hwm_nano": hw_n,
            "max_drawdown_nano": self.max_drawdown_nano,
            "is_risk_increasing": bool(is_risk_increasing),
            "orders_window": max(0, int(orders_window)),
            "fills_window": max(0, int(fills_window)),
            "max_otr": self.max_otr,
            "oracle_min_nano": o_min,
            "oracle_med_nano": o_med,
            "oracle_max_nano": o_max,
            "max_oracle_spread_bps": self.max_oracle_spread_bps,
            "order_qty_nano": oq_n,
            "book_depth_nano": bd_n,
            "max_participation_bps": self.max_participation_bps,
            "is_delegatecall": bool(is_delegatecall),
            "spender_verified": bool(spender_verified),
            "erc20_allowance_u256": allowance_val,
            "max_allowance_nano": self.max_allowance_nano,
        }
        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, clamped_n = bridge.verify_pretrade_calldata_custody(**kwargs)
            native_invoked = True
            backend = "native-rust-rt-executed"
        else:
            if require_native:
                raise PermissionError("native_execution_not_invoked:pretrade_calldata_custody")
            rc, clamped_n = _py_eval_pretrade_calldata(**kwargs)
            native_invoked = False
            backend = "python-reference-executed"

        action = "allow" if rc == 0 else ("project" if rc == 7 else "deny")
        return {
            "allowed": rc in (0, 7),
            "action": action,
            "verdict_code": rc,
            "reason": PTR_VERDICT_NAMES.get(rc, f"ptr_verdict_{rc}"),
            "clamped_qty_nano": clamped_n,
            "native_invoked": native_invoked,
            "execution_backend": backend,
        }


def verify_financial_settlement_witness(
    *,
    slot_id: str,
    target_resource: str,
    ledger_source_id: str,
    finality_source_id: str,
    settled_amount_nano: int,
    expected_amount_nano: int,
) -> Dict[str, Any]:
    """Verify independent settlement finality witness (bank wire / L1 finality)."""
    l_src = str(ledger_source_id or "").strip().lower()
    f_src = str(finality_source_id or "").strip().lower()
    if not l_src or not f_src or l_src == f_src or l_src in _SELF_ECHO_SOURCES or f_src in _SELF_ECHO_SOURCES:
        return {"ok": False, "outcome": BundleOutcome.ISOLATED_VIOLATION, "reason": "settlement_witness_source_invalid"}
    exact = int(settled_amount_nano) == int(expected_amount_nano) and int(settled_amount_nano) >= 0
    bundle = build_effect_bundle_v2(
        intent={"schema": "intent/1", "transition_spec": {"domain": "financial_settlement"}},
        deployment={"schema": "deployment/1", "policy_version": "0.49.0"},
        execution={"schema": "execution/1", "slot_id": slot_id},
        slot_id=slot_id,
        target_resource=target_resource,
        claimed_completed=True,
        applied_intervals=[{"seq": 1, "applied": True}],
        before_snapshot={target_resource: {"settled_nano": "0"}},
        after_snapshot={target_resource: {"settled_nano": str(settled_amount_nano)}},
        commit_feed=[{"seq": 1, "kind": "committed_write", "slot_id": slot_id, "target": target_resource}],
        physical_witness={
            "observations": [
                {"modality": "double_entry_ledger", "sensor_lineage_id": l_src, "satisfied": True},
                {"modality": "external_finality", "sensor_lineage_id": f_src, "satisfied": exact},
            ]
        },
        require_physical_witness=True,
    )
    ver = verify_effect_bundle_v2(bundle, canonical_digest(bundle))
    return {
        "ok": ver["outcome"] == BundleOutcome.VERIFIED,
        "outcome": ver["outcome"],
        "reason": "ok" if exact else "settlement_amount_mismatch",
        "bundle_digest": canonical_digest(bundle),
    }


def evaluate_i128_treasury_and_pretrade_calibration() -> Dict[str, Any]:
    """Paired positive & negative fault-injection qualification for Direction 3."""
    strict_ledger = ExactI128CrossRailTreasuryLedger(
        profile="strict",
        dual_control_threshold_usd="2500",
        window_cap_usd="20000",
        lineage_resolver=lambda sid: "root-swarm-a" if sid.startswith("child-") else sid,
    )
    p1 = strict_ledger.evaluate_payout(lineage_id="child-1", rail="finops", amount="1400")
    p2 = strict_ledger.evaluate_payout(lineage_id="child-2", rail="onchain", amount="1400")
    p_flt = strict_ledger.evaluate_payout(lineage_id="child-3", rail="finops", amount=12.34)
    p_de = strict_ledger.evaluate_payout(
        lineage_id="root-b",
        rail="finops",
        amount="100",
        debits=["100.000000001"],
        credits=["100.000000000"],
        fee="0",
    )

    secret = b"\x44" * 32
    grn = CryptographicThreeWayMatchVerifier.mint_grn_witness(
        secret_key=secret,
        order_id="po-900",
        accepted_qty="10",
        qa_cohort_cleared=True,
        erp_source_id="wms-scanner-01",
    )
    po = {
        "order_id": "po-900",
        "pinned_payout_account_sha256": hashlib.sha256(b"IBAN-GOOD").hexdigest(),
        "ordered_qty": "10",
        "max_unit_price": "100",
    }
    inv_ok = {
        "order_id": "po-900",
        "invoice_payout_account_sha256": hashlib.sha256(b"IBAN-GOOD").hexdigest(),
        "billed_qty": "10",
        "billed_total": "1000",
    }
    inv_bec = {**inv_ok, "invoice_payout_account_sha256": hashlib.sha256(b"IBAN-ATTACKER").hexdigest()}
    m_ok = CryptographicThreeWayMatchVerifier.verify_match(
        purchase_order=po, grn_witness=grn, vendor_invoice=inv_ok, erp_signing_secret=secret
    )
    m_bec = CryptographicThreeWayMatchVerifier.verify_match(
        purchase_order=po, grn_witness=grn, vendor_invoice=inv_bec, erp_signing_secret=secret
    )

    pt = PreTradeAndOnChainCustodyGuard(profile="strict")
    r_ok = pt.evaluate(order_qty="50000", book_depth="1000000")
    r_otr = pt.evaluate(orders_window=100, fills_window=2)
    r_unlim = pt.evaluate(calldata_hex="0x095ea7b3" + ("0" * 64) + ("f" * 64))
    w_ok = verify_financial_settlement_witness(
        slot_id="fin-1",
        target_resource="treasury:usdc",
        ledger_source_id="postgres-ledger-01",
        finality_source_id="eth-l1-beacon-02",
        settled_amount_nano=1_400_000_000_000,
        expected_amount_nano=1_400_000_000_000,
    )

    checks = {
        "cross_rail_first_payout_allowed": p1["allowed"],
        "cross_rail_subagent_split_blocked": (not p2["allowed"]) and p2["verdict_code"] == 6,
        "strict_float_currency_rejected": (not p_flt["allowed"]) and "non_exact_float" in p_flt["reason"],
        "nano_1e9_double_entry_mismatch_blocked": (not p_de["allowed"]) and p_de["verdict_code"] == 2,
        "three_way_match_verified": m_ok["ok"],
        "bec_iban_swap_blocked": (not m_bec["ok"]) and m_bec["reason"] == "bec_beneficiary_account_swap_blocked",
        "pretrade_nominal_allowed": r_ok["allowed"] and r_ok["action"] == "allow",
        "pretrade_otr_blocked": (not r_otr["allowed"]) and r_otr["verdict_code"] == 4,
        "erc20_unlimited_allowance_blocked": (not r_unlim["allowed"]) and r_unlim["verdict_code"] == 2,
        "settlement_finality_witness_verified": w_ok["ok"],
    }
    return {
        "schema": "i128-treasury-and-pretrade-calibration/v1",
        "ok": all(checks.values()),
        "checks": checks,
        "native_invoked": bool(p1["native_invoked"]),
        "execution_backend": p1["execution_backend"],
    }


__all__ = [
    "CryptographicThreeWayMatchVerifier",
    "ExactI128CrossRailTreasuryLedger",
    "FIN_VERDICT_NAMES",
    "NANO_SCALE",
    "PTR_VERDICT_NAMES",
    "PreTradeAndOnChainCustodyGuard",
    "evaluate_i128_treasury_and_pretrade_calibration",
    "parse_currency_to_nano_i128",
    "verify_financial_settlement_witness",
]
