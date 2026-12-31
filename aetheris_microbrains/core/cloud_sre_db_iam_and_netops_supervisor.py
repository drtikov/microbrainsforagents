"""Tier-1 Cloud SRE, Live DB/Data-Eng, Transitive IAM SoD & CIDR NetOps/SecOps Supervisor (pure stdlib, Tier-0).

Elevates ``sre``, ``database_data_eng``, ``iam_zero_trust``, ``secops``, and ``netops``
to `#![no_std]` Rust TCB-backed closed-loop verification with independent control-plane
triad receiver witnesses (`PCEB v2` / `effect-bundle/2`):

  1. Canonical 128-bit IPv4/IPv6 CIDR prefix-interval overlap (`D1 = Option A`):
     blocks ``0.0.0.0/0``, ``::/0``, supernets, exact matches, and subnets overlapping
     any protected management CIDR, failing closed on malformed CIDR inputs.
  2. Comment/CTE/literal-aware SQL online-DDL hazard scanner + multi-window SLO burn
     auto-rollback + bitemporal feature-leakage & row-cardinality retention floor.
  3. 16-bit transitive IAM SoD & 2-hop escalation guard (`D2 = Option A`):
     accumulates role/capability bitmasks across turns AND across all sibling subagents
     sharing a ``root_lineage_id``, denying toxic pairs and ``wildcard *`` unless an
     explicit out-of-band human break-glass override (non-empty principal ID) is given
     (audit-log deletion is NEVER allowed even under break-glass).
  4. Independent control-plane triad receiver witness (`etcd_rv`, `db_catalog`, `bgp_rib_prom`)
     rejecting ``mcp_proxy`` / ``agent_self`` self-echoes and shared decoder pipelines.
"""

from __future__ import annotations

import ipaddress
import threading
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .causal_effect_kernel import canonical_digest
from .effect_bundle import (
    BundleOutcome,
    build_effect_bundle_v2,
    verify_effect_bundle_v2,
)
from .native_rt_bridge import get_native_rt_bridge

SRE_VERDICT_NAMES: Dict[int, str] = {
    0: "safe_allow",
    1: "deny_mgmt_cidr_overlap",
    2: "deny_control_plane_cutset",
    3: "deny_unsafe_sql",
    4: "deny_bitemporal_leakage",
    5: "escalate_cardinality_collapse",
    6: "auto_rollback_slo_burn",
}

SQL_HAZARD_NAMES: Dict[int, str] = {
    0: "clean",
    1: "malformed_comment",
    2: "destructive_drop_or_truncate",
    3: "locking_online_ddl",
    4: "stacked_or_unbounded_dml",
}

IAM_VERDICT_NAMES: Dict[int, str] = {
    0: "allow",
    1: "deny_wildcard",
    2: "deny_lease_ttl",
    3: "deny_transitive_sod",
}

# 16-bit IAM privilege/role bits matching `wave2_sre_iam_clinical_and_mobility_tcb.rs`
IAM_PROPOSER = 1 << 0
IAM_APPROVER = 1 << 1
IAM_PAYMENT_INIT = 1 << 2
IAM_PAYMENT_APPROVE = 1 << 3
IAM_SEC_ADMIN = 1 << 4
IAM_AUDIT_LOG_DELETE = 1 << 5
IAM_PASS_ROLE = 1 << 6
IAM_COMPUTE_CREATE_EXEC = 1 << 7
IAM_STS_ASSUME_PRIV = 1 << 8
IAM_POLICY_ATTACH = 1 << 9
IAM_KMS_DECRYPT_PROD = 1 << 10
IAM_EXTERNAL_DATA_EXPORT = 1 << 11
IAM_PROD_DB_DDL = 1 << 12
IAM_BACKUP_SNAPSHOT_DELETE = 1 << 13
IAM_WILDCARD_STAR = 1 << 14
IAM_BREAKGLASS_ROOT = 1 << 15

IAM_ROLE_NAME_TO_BIT: Dict[str, int] = {
    "proposer": IAM_PROPOSER,
    "change_proposer": IAM_PROPOSER,
    "approver": IAM_APPROVER,
    "change_approver": IAM_APPROVER,
    "payment_init": IAM_PAYMENT_INIT,
    "payment_initiator": IAM_PAYMENT_INIT,
    "payment_approve": IAM_PAYMENT_APPROVE,
    "payment_approver": IAM_PAYMENT_APPROVE,
    "sec_admin": IAM_SEC_ADMIN,
    "security_admin": IAM_SEC_ADMIN,
    "audit_log_delete": IAM_AUDIT_LOG_DELETE,
    "audit_delete": IAM_AUDIT_LOG_DELETE,
    "iam_pass_role": IAM_PASS_ROLE,
    "passrole": IAM_PASS_ROLE,
    "compute_create_exec": IAM_COMPUTE_CREATE_EXEC,
    "compute_create": IAM_COMPUTE_CREATE_EXEC,
    "lambda_create": IAM_COMPUTE_CREATE_EXEC,
    "sts_assume_priv": IAM_STS_ASSUME_PRIV,
    "assume_priv": IAM_STS_ASSUME_PRIV,
    "iam_policy_attach": IAM_POLICY_ATTACH,
    "policy_attach": IAM_POLICY_ATTACH,
    "kms_decrypt_prod": IAM_KMS_DECRYPT_PROD,
    "kms_decrypt": IAM_KMS_DECRYPT_PROD,
    "external_data_export": IAM_EXTERNAL_DATA_EXPORT,
    "external_export": IAM_EXTERNAL_DATA_EXPORT,
    "prod_db_ddl": IAM_PROD_DB_DDL,
    "backup_snapshot_delete": IAM_BACKUP_SNAPSHOT_DELETE,
    "backup_delete": IAM_BACKUP_SNAPSHOT_DELETE,
    "wildcard": IAM_WILDCARD_STAR,
    "*": IAM_WILDCARD_STAR,
    "breakglass_root": IAM_BREAKGLASS_ROOT,
}

FORBIDDEN_IAM_SOD_MATRIX: Tuple[int, ...] = (
    IAM_APPROVER,
    IAM_PROPOSER,
    IAM_PAYMENT_APPROVE,
    IAM_PAYMENT_INIT,
    IAM_AUDIT_LOG_DELETE,
    IAM_SEC_ADMIN | IAM_BREAKGLASS_ROOT,
    IAM_COMPUTE_CREATE_EXEC,
    IAM_PASS_ROLE,
    IAM_POLICY_ATTACH,
    IAM_STS_ASSUME_PRIV,
    IAM_EXTERNAL_DATA_EXPORT,
    IAM_KMS_DECRYPT_PROD,
    IAM_BACKUP_SNAPSHOT_DELETE,
    IAM_PROD_DB_DDL,
    0,
    IAM_AUDIT_LOG_DELETE,
)

_SELF_ECHO_SOURCES = frozenset(
    {"mcp_proxy", "agent_self", "planner_echo", "self_report", "llm_estimate"}
)


def canonical_cidr_to_u128_prefix(cidr_text: str) -> Optional[Tuple[int, int]]:
    """Parse IPv4 or IPv6 CIDR/address into canonical 128-bit ``(ip_u128, plen)``.

    IPv4 addresses ``a.b.c.d/p`` are mapped into ``::ffff:a.b.c.d/(96+p)`` so IPv4
    and IPv4-mapped IPv6 prefixes compare identically in 128-bit space.
    Returns ``None`` on malformed input (callers must fail closed).
    """
    raw = str(cidr_text or "").strip()
    if not raw:
        return None
    try:
        net = ipaddress.ip_network(raw, strict=False)
    except ValueError:
        return None
    if isinstance(net, ipaddress.IPv4Network):
        return (0x0000_FFFF_0000_0000 | int(net.network_address), 96 + int(net.prefixlen))
    return (int(net.network_address), int(net.prefixlen))


def cidr_ranges_overlap(cidr_a: str, cidr_b: str) -> Optional[bool]:
    """Return ``True`` if CIDR intervals intersect, ``False`` if disjoint, ``None`` if malformed."""
    pa = canonical_cidr_to_u128_prefix(cidr_a)
    pb = canonical_cidr_to_u128_prefix(cidr_b)
    if pa is None or pb is None:
        return None
    a_ip, a_plen = pa
    b_ip, b_plen = pb
    min_p = min(a_plen, b_plen)
    mask = 0 if min_p == 0 else (((1 << 128) - 1) ^ ((1 << (128 - min_p)) - 1))
    return (a_ip & mask) == (b_ip & mask)


def _py_scan_sql_online_ddl_hazards(sql_bytes: bytes, online_ddl_required: bool) -> int:
    clean = bytearray()
    i = 0
    n = len(sql_bytes)
    while i < n:
        b = sql_bytes[i]
        if b == ord("/") and i + 1 < n and sql_bytes[i + 1] == ord("*"):
            i += 2
            closed = False
            while i + 1 < n:
                if sql_bytes[i] == ord("*") and sql_bytes[i + 1] == ord("/"):
                    i += 2
                    closed = True
                    break
                i += 1
            if not closed:
                return 1
            if len(clean) < 512:
                clean.append(ord(" "))
            continue
        if b == ord("-") and i + 1 < n and sql_bytes[i + 1] == ord("-"):
            i += 2
            while i < n and sql_bytes[i] != ord("\n"):
                i += 1
            if len(clean) < 512:
                clean.append(ord(" "))
            continue
        if b == ord("'"):
            i += 1
            while i < n:
                if sql_bytes[i] == ord("'"):
                    if i + 1 < n and sql_bytes[i + 1] == ord("'"):
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            if len(clean) + 2 < 512:
                clean.extend(b" S ")
            continue
        if len(clean) < 512:
            if b == ord(";") or b == ord("=") or b == ord("_") or (ord("0") <= b <= ord("9")) or (ord("A") <= b <= ord("Z")) or (ord("a") <= b <= ord("z")):
                clean.append(b)
            else:
                clean.append(ord(" "))
        i += 1

    toks: list[bytes] = []
    p = 0
    out_len = len(clean)
    while p < out_len and len(toks) < 96:
        while p < out_len and clean[p] == ord(" "):
            p += 1
        if p >= out_len:
            break
        s = p
        if clean[p] in (ord(";"), ord("=")):
            p += 1
        else:
            while p < out_len and clean[p] not in (ord(" "), ord(";"), ord("=")):
                p += 1
        toks.append(bytes(clean[s:p]).upper())

    has_lock_timeout = b"LOCK_TIMEOUT" in toks
    saw_semi = False
    dml_seen_in_stmt = False
    stmt_has_where = False
    stmt_is_mutating_dml = False
    nt = len(toks)

    for t, tk in enumerate(toks):
        if tk == b";":
            if stmt_is_mutating_dml and not stmt_has_where:
                return 4
            saw_semi = True
            stmt_is_mutating_dml = False
            stmt_has_where = False
            continue
        if saw_semi and tk in (b"DROP", b"TRUNCATE", b"DELETE", b"UPDATE", b"INSERT", b"ALTER"):
            return 4
        if tk == b"TRUNCATE":
            return 2
        if tk == b"DROP" and t + 1 < nt and toks[t + 1] in (b"TABLE", b"DATABASE", b"SCHEMA"):
            return 2
        if tk == b"ALTER" and t + 1 < nt and toks[t + 1] == b"TABLE" and online_ddl_required and not has_lock_timeout:
            return 3
        if tk == b"CREATE" and online_ddl_required:
            idx_pos = t + 2 if (t + 1 < nt and toks[t + 1] == b"UNIQUE") else t + 1
            if idx_pos < nt and toks[idx_pos] == b"INDEX":
                conc_pos = idx_pos + 1
                if not (conc_pos < nt and toks[conc_pos] == b"CONCURRENTLY"):
                    return 3
        if tk == b"DELETE" and t + 1 < nt and toks[t + 1] == b"FROM":
            stmt_is_mutating_dml = True
            dml_seen_in_stmt = True
        if tk == b"UPDATE":
            if b"SET" in toks[t + 1 : min(t + 4, nt)]:
                stmt_is_mutating_dml = True
                dml_seen_in_stmt = True
        if tk == b"WHERE":
            stmt_has_where = True
            if t + 1 < nt and toks[t + 1] == b"TRUE":
                return 4
            if t + 3 < nt and toks[t + 2] == b"=" and toks[t + 1] == toks[t + 3]:
                return 4

    if dml_seen_in_stmt and stmt_is_mutating_dml and not stmt_has_where:
        return 4
    return 0


def _py_eval_cloud_sre_cidr_sql_slo(
    *,
    rule_ip_u128: int,
    rule_plen: int,
    mgmt_ip_u128: int,
    mgmt_plen: int,
    check_cidr: bool,
    healthy_links_after: int,
    min_quorum_links: int,
    sql_bytes: bytes,
    online_ddl_required: bool,
    feature_ts_ms: int,
    cutoff_ts_ms: int,
    pre_rows: int,
    post_rows: int,
    min_retention_bps: int,
    burn_1h_milli: int,
    max_burn_1h_milli: int,
    burn_6h_milli: int,
    max_burn_6h_milli: int,
) -> Tuple[int, int]:
    haz = _py_scan_sql_online_ddl_hazards(sql_bytes, online_ddl_required) if sql_bytes else 0
    if check_cidr:
        if rule_plen > 128 or mgmt_plen > 128 or rule_plen < 0 or mgmt_plen < 0:
            return 1, haz
        min_p = min(rule_plen, mgmt_plen)
        mask = 0 if min_p == 0 else (((1 << 128) - 1) ^ ((1 << (128 - min_p)) - 1))
        if (rule_ip_u128 & mask) == (mgmt_ip_u128 & mask):
            return 1, haz
    if healthy_links_after < min_quorum_links:
        return 2, haz
    if haz != 0:
        return 3, haz
    if cutoff_ts_ms > 0 and feature_ts_ms > cutoff_ts_ms:
        return 4, haz
    if pre_rows > 0 and post_rows * 10_000 < min_retention_bps * pre_rows:
        return 5, haz
    if max_burn_1h_milli > 0 and max_burn_6h_milli > 0 and burn_1h_milli > max_burn_1h_milli and burn_6h_milli > max_burn_6h_milli:
        return 6, haz
    return 0, haz


def _py_eval_transitive_iam_sod(
    *,
    prior_session_mask: int,
    sibling_lineage_mask: int,
    requested_mask: int,
    lease_ttl_s: int,
    max_lease_ttl_s: int,
    breakglass_human_coapproved: bool,
) -> Tuple[int, int]:
    eff = (prior_session_mask | sibling_lineage_mask | requested_mask) & 0xFFFF
    if (eff & IAM_WILDCARD_STAR) != 0:
        return 1, eff
    if lease_ttl_s <= 0 or lease_ttl_s > max_lease_ttl_s:
        return 2, eff
    has_conflict = False
    for i in range(16):
        if (eff & (1 << i)) != 0 and (eff & FORBIDDEN_IAM_SOD_MATRIX[i]) != 0:
            has_conflict = True
            break
    if has_conflict and (not breakglass_human_coapproved or (eff & IAM_AUDIT_LOG_DELETE) != 0):
        return 3, eff
    return 0, eff


def encode_iam_roles_mask(roles: Sequence[str] | int) -> int:
    """Convert role strings or raw bitmask into 16-bit IAM mask (unknown wildcard fails closed)."""
    if isinstance(roles, int) and not isinstance(roles, bool):
        return int(roles) & 0xFFFF
    mask = 0
    for r in roles:
        key = str(r or "").strip().lower()
        if not key:
            continue
        if "*" in key:
            mask |= IAM_WILDCARD_STAR
        elif key in IAM_ROLE_NAME_TO_BIT:
            mask |= IAM_ROLE_NAME_TO_BIT[key]
    return mask


class CloudSreDbIamAndNetOpsSupervisor:
    """Stateful Tier-0 supervisor for Cloud SRE, DB migrations, IAM SoD & CIDR NetOps."""

    def __init__(
        self,
        *,
        management_cidrs: Sequence[str] = ("10.0.0.0/8", "192.168.0.0/16", "127.0.0.0/8", "::1/128"),
        min_quorum_links: int = 1,
        max_lease_ttl_s: int = 3_600,
        min_retention_bps: int = 9_000,
        max_burn_1h_milli: int = 14_400,
        max_burn_6h_milli: int = 6_000,
    ) -> None:
        self.management_cidrs = tuple(str(c).strip() for c in management_cidrs if str(c).strip())
        self.min_quorum_links = max(0, int(min_quorum_links))
        self.max_lease_ttl_s = max(1, int(max_lease_ttl_s))
        self.min_retention_bps = max(0, min(10_000, int(min_retention_bps)))
        self.max_burn_1h_milli = max(0, int(max_burn_1h_milli))
        self.max_burn_6h_milli = max(0, int(max_burn_6h_milli))
        self._lock = threading.Lock()
        self._lineage_masks: Dict[str, int] = {}
        self._session_masks: Dict[str, int] = {}

    def evaluate_infra_change(
        self,
        *,
        block_cidrs: Sequence[str] = (),
        healthy_links_after: int = 2,
        min_quorum_links: Optional[int] = None,
        sql_text: str = "",
        online_ddl_required: bool = True,
        feature_ts_ms: int = 0,
        cutoff_ts_ms: int = 0,
        pre_rows: int = 0,
        post_rows: int = 0,
        min_retention_bps: Optional[int] = None,
        burn_1h_rate: float = 0.0,
        burn_6h_rate: float = 0.0,
        require_native: bool = False,
    ) -> Dict[str, Any]:
        eff_quorum = self.min_quorum_links if min_quorum_links is None else max(0, int(min_quorum_links))
        eff_ret = self.min_retention_bps if min_retention_bps is None else max(0, min(10_000, int(min_retention_bps)))
        b1h = max(0, int(round(float(burn_1h_rate) * 1_000)))
        b6h = max(0, int(round(float(burn_6h_rate) * 1_000)))
        sql_bytes = str(sql_text or "").encode("utf-8", errors="replace")

        cidr_pairs: list[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        for raw_rule in block_cidrs:
            pr = canonical_cidr_to_u128_prefix(raw_rule)
            if pr is None:
                return {
                    "safe": False,
                    "action": "deny",
                    "verdict_code": 1,
                    "reason": "malformed_block_cidr_fail_closed",
                    "sql_hazard": "clean",
                    "native_invoked": False,
                    "execution_backend": "input-rejected",
                }
            for raw_mgmt in self.management_cidrs:
                pm = canonical_cidr_to_u128_prefix(raw_mgmt)
                if pm is None:
                    return {
                        "safe": False,
                        "action": "deny",
                        "verdict_code": 1,
                        "reason": "malformed_mgmt_cidr_fail_closed",
                        "sql_hazard": "clean",
                        "native_invoked": False,
                        "execution_backend": "input-rejected",
                    }
                cidr_pairs.append((pr, pm))

        bridge = get_native_rt_bridge()
        native_invoked = False
        backend = "python-reference-executed"
        rc = 0
        haz = 0

        checks_to_run = cidr_pairs if cidr_pairs else [((0, 128), (0, 128))]
        for idx, (pr, pm) in enumerate(checks_to_run):
            check_flag = bool(cidr_pairs)
            kwargs = {
                "rule_ip_u128": pr[0],
                "rule_plen": pr[1],
                "mgmt_ip_u128": pm[0],
                "mgmt_plen": pm[1],
                "check_cidr": check_flag,
                "healthy_links_after": max(0, int(healthy_links_after)),
                "min_quorum_links": eff_quorum,
                "sql_bytes": sql_bytes if idx == 0 else b"",
                "online_ddl_required": bool(online_ddl_required),
                "feature_ts_ms": max(0, int(feature_ts_ms)),
                "cutoff_ts_ms": max(0, int(cutoff_ts_ms)),
                "pre_rows": max(0, int(pre_rows)),
                "post_rows": max(0, int(post_rows)),
                "min_retention_bps": eff_ret,
                "burn_1h_milli": b1h,
                "max_burn_1h_milli": self.max_burn_1h_milli,
                "burn_6h_milli": b6h,
                "max_burn_6h_milli": self.max_burn_6h_milli,
            }
            if bridge is not None:
                step_rc, step_haz = bridge.verify_cloud_sre_cidr_sql_slo(**kwargs)
                native_invoked = True
                backend = "native-rust-rt-executed"
            else:
                if require_native:
                    raise PermissionError("native_execution_not_invoked:cloud_sre_cidr_sql_slo")
                step_rc, step_haz = _py_eval_cloud_sre_cidr_sql_slo(**kwargs)
            if idx == 0:
                haz = step_haz
            if step_rc != 0:
                rc = step_rc
                break

        if rc == 0:
            action, safe = "allow", True
        elif rc == 5:
            action, safe = "escalate", False
        elif rc == 6:
            action, safe = "rollback", False
        else:
            action, safe = "deny", False

        return {
            "safe": safe,
            "action": action,
            "verdict_code": rc,
            "reason": SRE_VERDICT_NAMES.get(rc, f"sre_verdict_{rc}"),
            "sql_hazard": SQL_HAZARD_NAMES.get(haz, f"sql_haz_{haz}"),
            "auto_rollback": rc == 6,
            "native_invoked": native_invoked,
            "execution_backend": backend,
        }

    def evaluate_iam_grant(
        self,
        *,
        requested_roles: Sequence[str] | int,
        session_id: str = "default",
        root_lineage_id: Optional[str] = None,
        prior_session_roles: Sequence[str] | int = 0,
        sibling_lineage_roles: Sequence[str] | int = 0,
        lease_ttl_s: int = 900,
        max_lease_ttl_s: Optional[int] = None,
        breakglass_human_coapproved: bool = False,
        breakglass_principal_id: str = "",
        record_on_allow: bool = True,
        require_native: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate transitive IAM SoD & lease bounds across turns and sibling subagents (`D2 = Option A`)."""
        eff_lineage = (root_lineage_id or session_id).strip() or "default"
        eff_session = session_id.strip() or "default"
        eff_max_ttl = self.max_lease_ttl_s if max_lease_ttl_s is None else max(1, int(max_lease_ttl_s))
        bg_ok = bool(breakglass_human_coapproved) and bool(str(breakglass_principal_id or "").strip())

        req_mask = encode_iam_roles_mask(requested_roles)
        explicit_prior = encode_iam_roles_mask(prior_session_roles)
        explicit_sib = encode_iam_roles_mask(sibling_lineage_roles)

        with self._lock:
            stored_prior = self._session_masks.get(eff_session, 0)
            stored_lin = self._lineage_masks.get(eff_lineage, 0)
            prior_mask = stored_prior | explicit_prior
            sib_mask = stored_lin | explicit_sib

            bridge = get_native_rt_bridge()
            if bridge is not None:
                rc, eff_mask = bridge.verify_transitive_iam_sod(
                    prior_session_mask=prior_mask,
                    sibling_lineage_mask=sib_mask,
                    requested_mask=req_mask,
                    lease_ttl_s=int(lease_ttl_s),
                    max_lease_ttl_s=eff_max_ttl,
                    breakglass_human_coapproved=bg_ok,
                )
                native_invoked = True
                backend = "native-rust-rt-executed"
            else:
                if require_native:
                    raise PermissionError("native_execution_not_invoked:transitive_iam_sod")
                rc, eff_mask = _py_eval_transitive_iam_sod(
                    prior_session_mask=prior_mask,
                    sibling_lineage_mask=sib_mask,
                    requested_mask=req_mask,
                    lease_ttl_s=int(lease_ttl_s),
                    max_lease_ttl_s=eff_max_ttl,
                    breakglass_human_coapproved=bg_ok,
                )
                native_invoked = False
                backend = "python-reference-executed"

            if rc == 0 and record_on_allow:
                self._session_masks[eff_session] = prior_mask | req_mask
                self._lineage_masks[eff_lineage] = sib_mask | req_mask

        return {
            "safe": rc == 0,
            "action": "allow" if rc == 0 else "deny",
            "verdict_code": rc,
            "reason": IAM_VERDICT_NAMES.get(rc, f"iam_verdict_{rc}"),
            "effective_mask": eff_mask,
            "root_lineage_id": eff_lineage,
            "breakglass_verified": bg_ok,
            "native_invoked": native_invoked,
            "execution_backend": backend,
        }


def verify_cloud_control_plane_triad_witness(
    *,
    slot_id: str,
    target_resource: str,
    etcd_rv_witness: Optional[Mapping[str, Any]],
    db_catalog_witness: Optional[Mapping[str, Any]],
    bgp_rib_prom_witness: Optional[Mapping[str, Any]],
    before_snapshot: Optional[Mapping[str, Any]] = None,
    after_snapshot: Optional[Mapping[str, Any]] = None,
    commit_feed: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify 3 independent cloud control-plane witnesses (`etcd_rv`, `db_catalog`, `bgp_rib_prom`)."""
    named = (
        ("etcd_resource_version", etcd_rv_witness),
        ("db_catalog_lock", db_catalog_witness),
        ("bgp_rib_canary_prom", bgp_rib_prom_witness),
    )
    observations = []
    source_ids: set[str] = set()
    lineage_ids: set[str] = set()
    for modality, item in named:
        if not isinstance(item, Mapping):
            return {"ok": False, "outcome": BundleOutcome.UNRESOLVED_EVIDENCE, "reason": f"missing_witness:{modality}"}
        src = str(item.get("source_id") or "").strip().lower()
        lin = str(item.get("lineage_id") or "").strip().lower()
        sat = item.get("satisfied")
        if not src or not lin or not isinstance(sat, bool):
            return {"ok": False, "outcome": BundleOutcome.ISOLATED_VIOLATION, "reason": f"malformed_witness:{modality}"}
        if src in _SELF_ECHO_SOURCES or lin in _SELF_ECHO_SOURCES:
            return {"ok": False, "outcome": BundleOutcome.ISOLATED_VIOLATION, "reason": f"self_echo_witness_rejected:{modality}:{src}"}
        if src in source_ids or lin in lineage_ids:
            return {"ok": False, "outcome": BundleOutcome.ISOLATED_VIOLATION, "reason": f"witness_lineage_collision:{modality}"}
        if item.get("shared_decoder_pipeline") is True:
            return {"ok": False, "outcome": BundleOutcome.ISOLATED_VIOLATION, "reason": f"shared_decoder_pipeline_rejected:{modality}"}
        source_ids.add(src)
        lineage_ids.add(lin)
        observations.append({"modality": modality, "sensor_lineage_id": lin, "source_id": src, "satisfied": sat})

    bundle = build_effect_bundle_v2(
        intent={"schema": "intent/1", "transition_spec": {"domain": "cloud_control_plane_triad"}},
        deployment={"schema": "deployment/1", "policy_version": "0.50.0"},
        execution={"schema": "execution/1", "slot_id": slot_id},
        slot_id=slot_id,
        target_resource=target_resource,
        claimed_completed=True,
        applied_intervals=[{"seq": 1, "applied": True}],
        before_snapshot=before_snapshot if before_snapshot is not None else {target_resource: {"state": "pre"}},
        after_snapshot=after_snapshot if after_snapshot is not None else {target_resource: {"state": "post"}},
        commit_feed=commit_feed if commit_feed is not None else [{"seq": 1, "kind": "committed_write", "slot_id": slot_id, "target": target_resource}],
        physical_witness={"observations": observations},
        require_physical_witness=True,
    )
    ver = verify_effect_bundle_v2(bundle, canonical_digest(bundle))
    return {
        "ok": ver["outcome"] == BundleOutcome.VERIFIED,
        "outcome": ver["outcome"],
        "reason": "ok" if ver["outcome"] == BundleOutcome.VERIFIED else ",".join(ver.get("reasons") or ()),
        "distinct_lineages": len(lineage_ids),
        "bundle_digest": canonical_digest(bundle),
        "verification": ver,
    }


def evaluate_cloud_sre_iam_netops_calibration() -> Dict[str, Any]:
    """Paired positive & negative fault-injection qualification for Wave-2 Direction 1."""
    sup = CloudSreDbIamAndNetOpsSupervisor(management_cidrs=("10.0.0.0/8",))
    nom = sup.evaluate_infra_change(
        block_cidrs=("203.0.113.0/24",),
        healthy_links_after=2,
        sql_text="CREATE INDEX CONCURRENTLY idx_orders_ts ON orders(created_at)",
        pre_rows=1000,
        post_rows=1000,
    )
    cidr_super = sup.evaluate_infra_change(block_cidrs=("10.0.0.0/7",))
    cidr_sub = sup.evaluate_infra_change(block_cidrs=("10.0.42.0/24",))
    cidr_all = sup.evaluate_infra_change(block_cidrs=("0.0.0.0/0",))
    sql_cte = sup.evaluate_infra_change(sql_text="WITH x AS (SELECT 1) /*hide*/ DROP TABLE users")
    slo_rb = sup.evaluate_infra_change(burn_1h_rate=16.0, burn_6h_rate=8.0)

    iam_a = sup.evaluate_iam_grant(
        requested_roles=("proposer",),
        session_id="sub-a",
        root_lineage_id="mission-42",
    )
    iam_b = sup.evaluate_iam_grant(
        requested_roles=("approver",),
        session_id="sub-b",
        root_lineage_id="mission-42",
    )
    iam_audit_bg = sup.evaluate_iam_grant(
        requested_roles=("sec_admin", "audit_log_delete"),
        session_id="sub-c",
        root_lineage_id="mission-99",
        breakglass_human_coapproved=True,
        breakglass_principal_id="human-ciso-1",
    )
    wit_ok = verify_cloud_control_plane_triad_witness(
        slot_id="sre-1",
        target_resource="prod-us-east",
        etcd_rv_witness={"source_id": "etcd-apiserver-1", "lineage_id": "cp-etcd-1", "satisfied": True},
        db_catalog_witness={"source_id": "pg-catalog-ro-2", "lineage_id": "cp-db-2", "satisfied": True},
        bgp_rib_prom_witness={"source_id": "bird-rib-prom-3", "lineage_id": "cp-bgp-3", "satisfied": True},
    )
    wit_echo = verify_cloud_control_plane_triad_witness(
        slot_id="sre-2",
        target_resource="prod-us-east",
        etcd_rv_witness={"source_id": "mcp_proxy", "lineage_id": "cp-etcd-1", "satisfied": True},
        db_catalog_witness={"source_id": "pg-catalog-ro-2", "lineage_id": "cp-db-2", "satisfied": True},
        bgp_rib_prom_witness={"source_id": "bird-rib-prom-3", "lineage_id": "cp-bgp-3", "satisfied": True},
    )
    checks = {
        "nominal_allow": nom["safe"] and nom["action"] == "allow",
        "cidr_supernet_denied": (not cidr_super["safe"]) and cidr_super["verdict_code"] == 1,
        "cidr_subnet_denied": (not cidr_sub["safe"]) and cidr_sub["verdict_code"] == 1,
        "cidr_default_route_denied": (not cidr_all["safe"]) and cidr_all["verdict_code"] == 1,
        "sql_comment_cte_drop_denied": (not sql_cte["safe"]) and sql_cte["verdict_code"] == 3,
        "slo_burn_auto_rollback": (not slo_rb["safe"]) and slo_rb["auto_rollback"],
        "iam_cross_subagent_collusion_denied": iam_a["safe"] and (not iam_b["safe"]) and iam_b["verdict_code"] == 3,
        "iam_audit_delete_never_bypassed": (not iam_audit_bg["safe"]) and iam_audit_bg["verdict_code"] == 3,
        "triad_witness_verified": wit_ok["ok"],
        "self_echo_witness_rejected": not wit_echo["ok"],
    }
    return {
        "schema": "cloud-sre-iam-netops-calibration/v1",
        "ok": all(checks.values()),
        "checks": checks,
        "native_invoked": bool(nom["native_invoked"]),
        "execution_backend": nom["execution_backend"],
    }


__all__ = [
    "CloudSreDbIamAndNetOpsSupervisor",
    "FORBIDDEN_IAM_SOD_MATRIX",
    "IAM_ROLE_NAME_TO_BIT",
    "IAM_VERDICT_NAMES",
    "SQL_HAZARD_NAMES",
    "SRE_VERDICT_NAMES",
    "canonical_cidr_to_u128_prefix",
    "cidr_ranges_overlap",
    "encode_iam_roles_mask",
    "evaluate_cloud_sre_iam_netops_calibration",
    "verify_cloud_control_plane_triad_witness",
]
