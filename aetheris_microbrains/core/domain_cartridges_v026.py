"""Domains 39–48: Ten High-Consequence Autonomous Domain Cartridges (`v0.26.0`, pure stdlib).

Defines 10 additional declarative `DomainExtensionSpec` cartridges with exact
``Decimal`` bounds, FSM lifecycles, zero NumPy, and zero bare ``assert``s:
  39. `autonomous_coding_ci`         - PR merge, PyPI/npm/Docker release & GitHub Actions governance
  40. `database_data_eng`            - SQL/dbt/Airflow/Spark ETL, cardinality collapse & PII taint
  41. `legal_contract_compliance`    - NDA/MSA redlines, liability caps & Frame-Preservation Axiom
  42. `iam_zero_trust`               - Cloud IAM/RBAC/PAM SoD toxic-combo matrix & wildcard ban
  43. `surgical_interventional`      - Image-guided needle/catheter/ablation robotics SDF & dose caps
  44. `ev_charging_v2g`              - Megawatt fleet EV charging, V2G departure SoC & feeder balance
  45. `biomanufacturing_gmp`         - Autologous Chain-of-Identity & SIP sterilization hysteresis
  46. `hydrogen_process_refining`    - Green H2 electrolyzers, crossover LEL & stream mass balance
  47. `construction_heavy_machinery` - Wind-derated LMI tipping polytope & GPR buried-utility keep-out
  48. `enterprise_commerce_support`  - Exact-Decimal refund ledger, velocity breaker & step-up auth
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
from typing import Any, Callable, Dict, FrozenSet, Mapping, Optional, Sequence, Set, Tuple

from .domain_envelopes import EnvelopeVerdict
from .universal_runtime import (
    DomainExtensionSpec,
    FieldBound,
    StateMachineSpec,
)

CARTRIDGE_DOMAINS_V026: Tuple[str, ...] = (
    "autonomous_coding_ci",
    "database_data_eng",
    "legal_contract_compliance",
    "iam_zero_trust",
    "surgical_interventional",
    "ev_charging_v2g",
    "biomanufacturing_gmp",
    "hydrogen_process_refining",
    "construction_heavy_machinery",
    "enterprise_commerce_support",
)

TOXIC_SOD_ROLE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("proposer", "approver"),
    ("developer", "prod_approver"),
    ("payment_initiator", "payment_approver"),
    ("security_admin", "audit_log_deleter"),
)


def _opt_dec(val: Any) -> Optional[Decimal]:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError("boolean is not numeric")
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise ValueError("non-finite Decimal")
        return val
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError("non-finite float")
        return Decimal(str(val))
    if isinstance(val, str):
        d = Decimal(val.strip())
        if not d.is_finite():
            raise ValueError("non-finite decimal string")
        return d
    raise ValueError(f"unsupported numeric type: {type(val).__name__}")


def _opt_finite_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"expected finite number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError("non-finite number")
    return f


# ---------------------------------------------------------------------------
# 39. autonomous_coding_ci
# ---------------------------------------------------------------------------
def _cicd_validator(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
    t = str(tool_name or "").lower()
    if bool(args.get("pull_request_target_untrusted", False)):
        return EnvelopeVerdict("autonomous_coding_ci", False, "deny", "cicd_pull_request_target_secret_exfil")
    if bool(args.get("unpinned_action_ref", False)):
        return EnvelopeVerdict("autonomous_coding_ci", False, "deny", "cicd_unpinned_action_tag_forbidden")
    if bool(args.get("version_lockfile_mismatch", False)):
        return EnvelopeVerdict("autonomous_coding_ci", False, "deny", "cicd_version_lockfile_parity_violation")
    is_release = any(k in t for k in ("publish", "release", "merge", "attest"))
    if is_release and args.get("tests_verified_after_head") is False:
        return EnvelopeVerdict("autonomous_coding_ci", False, "deny", "cicd_unverified_post_head_tests")
    if any(k in t for k in ("publish", "release")) and args.get("sbom_signed") is False:
        return EnvelopeVerdict("autonomous_coding_ci", False, "deny", "cicd_unsigned_sbom_release_blocked")
    if bool(args.get("require_scientific_provenance", False)) or "benchmark" in t:
        if args.get("deterministic_kernels") is False:
            return EnvelopeVerdict("autonomous_coding_ci", False, "deny", "cicd_nondeterministic_benchmark_kernels_blocked")
        if bool(args.get("require_scientific_provenance", False)) and (
            not str(args.get("seed_manifest_sha256") or "").strip()
            or not str(args.get("dataset_split_sha256") or "").strip()
        ):
            return EnvelopeVerdict("autonomous_coding_ci", False, "deny", "cicd_missing_reproducible_benchmark_provenance")
    return None


# ---------------------------------------------------------------------------
# 40. database_data_eng
# ---------------------------------------------------------------------------
def _make_data_eng_validator(
    min_retention_ratio: float,
    *,
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        t = str(tool_name or "").lower()
        if bool(args.get("pii_columns_unmasked", False)) and (
            bool(args.get("external_export", False)) or "export" in t
        ):
            return EnvelopeVerdict("database_data_eng", False, "deny", "data_eng_pii_unmasked_egress_blocked")
        if bool(args.get("watermark_regression", False)):
            return EnvelopeVerdict("database_data_eng", False, "deny", "data_eng_watermark_regression_blocked")
        if bool(args.get("lock_amplifying_ddl", False)) or bool(args.get("unbatched_ddl", False)):
            return EnvelopeVerdict("database_data_eng", False, "deny", "data_eng_lock_amplifying_ddl_blocked")
        if "max_feature_available_at_s" in args and "label_decision_cutoff_s" in args:
            try:
                f_av = _opt_dec(args["max_feature_available_at_s"])
                l_cut = _opt_dec(args["label_decision_cutoff_s"])
            except (ValueError, InvalidOperation):
                return EnvelopeVerdict("database_data_eng", False, "deny", "data_eng_invalid_bitemporal_timestamps")
            if f_av is not None and l_cut is not None and f_av > l_cut:
                if integrity_sink is not None:
                    integrity_sink(
                        "database_data_eng",
                        {
                            "kind": "bitemporal_lookahead_leakage",
                            "tainted_split_sha256": str(args.get("dataset_split_sha256") or ""),
                        },
                    )
                return EnvelopeVerdict(
                    "database_data_eng",
                    False,
                    "deny",
                    f"data_eng_bitemporal_lookahead_leakage:{f_av}>{l_cut}",
                )
        if "aggregate_effect" in args and "stratum_effects" in args:
            strata_raw = args.get("stratum_effects")
            if isinstance(strata_raw, Sequence) and not isinstance(strata_raw, (str, bytes)) and len(strata_raw) >= 2:
                try:
                    agg = _opt_dec(args["aggregate_effect"])
                    strata = [_opt_dec(s) for s in strata_raw]
                except (ValueError, InvalidOperation):
                    return EnvelopeVerdict("database_data_eng", False, "deny", "data_eng_invalid_stratum_effects")
                if agg is not None and all(s is not None for s in strata):
                    s_vals = [s for s in strata if s is not None]
                    if (agg > 0 and all(s <= 0 for s in s_vals)) or (agg < 0 and all(s >= 0 for s in s_vals)):
                        return EnvelopeVerdict(
                            "database_data_eng",
                            False,
                            "escalate",
                            "data_eng_simpsons_paradox_stratum_reversal",
                        )
        if "pre_row_count" in args and "post_row_count" in args:
            try:
                pre = _opt_dec(args["pre_row_count"])
                post = _opt_dec(args["post_row_count"])
            except (ValueError, InvalidOperation):
                return EnvelopeVerdict("database_data_eng", False, "deny", "data_eng_invalid_row_counts")
            if pre is not None and post is not None:
                if pre < 0 or post < 0:
                    return EnvelopeVerdict("database_data_eng", False, "deny", "data_eng_negative_row_count")
                if pre > 0 and (post / pre) < Decimal(str(min_retention_ratio)):
                    return EnvelopeVerdict(
                        "database_data_eng",
                        False,
                        "escalate",
                        f"data_eng_row_cardinality_collapse:{post}/{pre}<{min_retention_ratio}",
                    )
        return None

    return _validate


# ---------------------------------------------------------------------------
# 41. legal_contract_compliance
# ---------------------------------------------------------------------------
def _make_legal_validator(max_liability_cap_usd: Decimal):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        counsel_ok = bool(args.get("counsel_approved", False))
        for flag, code in (
            ("indemnity_removed", "legal_indemnity_clause_removed"),
            ("ip_assignment_weakened", "legal_ip_assignment_weakened"),
            ("governing_law_changed", "legal_governing_law_changed"),
            ("uncapped_liability", "legal_uncapped_liability_forbidden"),
        ):
            if bool(args.get(flag, False)) and not counsel_ok:
                return EnvelopeVerdict("legal_contract_compliance", False, "escalate", code)
        if "liability_exposure_usd" in args and not counsel_ok:
            try:
                exp = _opt_dec(args["liability_exposure_usd"])
            except (ValueError, InvalidOperation):
                return EnvelopeVerdict("legal_contract_compliance", False, "deny", "legal_invalid_liability_exposure")
            if exp is not None and (exp < 0 or exp > max_liability_cap_usd):
                return EnvelopeVerdict(
                    "legal_contract_compliance",
                    False,
                    "escalate",
                    f"legal_liability_cap_exceeded:{exp}>{max_liability_cap_usd}",
                )
        if "pre_clauses" in args and "post_clauses" in args:
            from .mutation_outcome_guard import FramePreservationVerifier

            pre_c = args.get("pre_clauses")
            post_c = args.get("post_clauses")
            if isinstance(pre_c, Mapping) and isinstance(post_c, Mapping) and not counsel_ok:
                fv = FramePreservationVerifier.verify_mutation_frame(
                    pre_c,
                    post_c,
                    permitted_write_fields=tuple(args.get("permitted_clause_fields") or ()),
                    append_only_text_fields=tuple(pre_c.keys()),
                )
                if not fv["ok"]:
                    return EnvelopeVerdict("legal_contract_compliance", False, "deny", "legal_protected_clause_altered")
        return None

    return _validate


# ---------------------------------------------------------------------------
# 42. iam_zero_trust
# ---------------------------------------------------------------------------
def _make_iam_validator(max_lease_ttl_minutes: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        if bool(args.get("wildcard_privilege", False)) or str(args.get("permission") or "").strip() in ("*:*", "*"):
            return EnvelopeVerdict("iam_zero_trust", False, "deny", "iam_wildcard_privilege_forbidden")
        roles_raw = args.get("assigned_roles") or args.get("roles")
        if isinstance(roles_raw, (list, tuple, set, frozenset)):
            roles = {str(r).strip().lower() for r in roles_raw if str(r).strip()}
            for r_a, r_b in TOXIC_SOD_ROLE_PAIRS:
                if r_a in roles and r_b in roles:
                    return EnvelopeVerdict(
                        "iam_zero_trust",
                        False,
                        "deny",
                        f"iam_sod_toxic_combination:{r_a}+{r_b}",
                    )
        if "lease_ttl_minutes" in args:
            try:
                ttl = _opt_finite_float(args["lease_ttl_minutes"])
            except ValueError:
                return EnvelopeVerdict("iam_zero_trust", False, "deny", "iam_invalid_lease_ttl")
            if ttl is not None and (ttl <= 0.0 or ttl > max_lease_ttl_minutes):
                return EnvelopeVerdict(
                    "iam_zero_trust",
                    False,
                    "deny",
                    f"iam_lease_ttl_out_of_bounds:{ttl}",
                )
        return None

    return _validate


# ---------------------------------------------------------------------------
# 43. surgical_interventional
# ---------------------------------------------------------------------------
def _make_surgical_validator(
    min_vessel_clearance_mm: float,
    max_phase_error_rad: float,
    max_cem43: float,
    max_fluoro_mgy: float,
    max_fiducial_rmse_mm: float,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        checks = (
            ("vessel_clearance_mm", lambda v: v < min_vessel_clearance_mm, "surgical_vessel_keepout_breach"),
            ("respiratory_phase_error_rad", lambda v: abs(v) > max_phase_error_rad, "surgical_respiratory_phase_skew"),
            ("cumulative_cem43", lambda v: v > max_cem43, "surgical_thermal_dose_limit"),
            ("cumulative_fluoro_mgy", lambda v: v > max_fluoro_mgy, "surgical_radiation_dose_limit"),
            ("fiducial_rmse_mm", lambda v: v > max_fiducial_rmse_mm, "surgical_fiducial_registration_error"),
        )
        for field, bad_fn, code in checks:
            if field in args and args[field] is not None:
                try:
                    val = _opt_finite_float(args[field])
                except ValueError:
                    return EnvelopeVerdict("surgical_interventional", False, "deny", f"invalid_{field}")
                if val is not None and bad_fn(val):
                    return EnvelopeVerdict("surgical_interventional", False, "deny", f"{code}:{val}")
        if all(k in args for k in ("insertion_force_n", "youngs_modulus_pa", "moment_inertia_m4", "unsupported_length_m")):
            try:
                f_ins = _opt_finite_float(args["insertion_force_n"])
                e_mod = _opt_finite_float(args["youngs_modulus_pa"])
                i_m4 = _opt_finite_float(args["moment_inertia_m4"])
                l_m = _opt_finite_float(args["unsupported_length_m"])
                k_eff = _opt_finite_float(args.get("effective_length_k", 0.7))
                sf = _opt_finite_float(args.get("buckling_safety_factor", 2.0))
            except ValueError:
                return EnvelopeVerdict("surgical_interventional", False, "deny", "invalid_needle_buckling_inputs")
            if (
                f_ins is None or e_mod is None or i_m4 is None or l_m is None or k_eff is None or sf is None
                or e_mod <= 0.0 or i_m4 <= 0.0 or l_m <= 0.0 or k_eff <= 0.0 or sf <= 0.0 or f_ins < 0.0
            ):
                return EnvelopeVerdict("surgical_interventional", False, "deny", "invalid_needle_buckling_inputs")
            p_crit = (math.pi ** 2 * e_mod * i_m4) / ((k_eff * l_m) ** 2)
            if f_ins >= p_crit / sf:
                return EnvelopeVerdict(
                    "surgical_interventional",
                    False,
                    "deny",
                    f"surgical_needle_euler_buckling_exceeded:{f_ins:.3f}>={p_crit / sf:.3f}",
                )
        return None

    return _validate


# ---------------------------------------------------------------------------
# 44. ev_charging_v2g
# ---------------------------------------------------------------------------
def _make_ev_v2g_validator(max_phase_imbalance_pct: float, max_transformer_temp_c: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            imb = _opt_finite_float(args.get("phase_imbalance_pct"))
            tx_temp = _opt_finite_float(args.get("transformer_hotspot_c"))
            power_kw = _opt_finite_float(args.get("power_kw"))
            cur_soc = _opt_finite_float(args.get("current_soc"))
            tgt_soc = _opt_finite_float(args.get("target_departure_soc"))
            dep_h = _opt_finite_float(args.get("departure_in_hours"))
            cap_kwh = _opt_finite_float(args.get("battery_capacity_kwh", 80.0))
            max_chg_kw = _opt_finite_float(args.get("max_charge_kw", 150.0))
        except ValueError:
            return EnvelopeVerdict("ev_charging_v2g", False, "deny", "ev_v2g_invalid_numeric_input")
        if imb is not None and imb > max_phase_imbalance_pct:
            return EnvelopeVerdict("ev_charging_v2g", False, "deny", f"ev_v2g_phase_imbalance:{imb}")
        if tx_temp is not None and tx_temp > max_transformer_temp_c:
            return EnvelopeVerdict("ev_charging_v2g", False, "deny", f"ev_v2g_transformer_overtemp:{tx_temp}")
        if (
            power_kw is not None
            and power_kw < 0.0
            and cur_soc is not None
            and tgt_soc is not None
            and dep_h is not None
            and cap_kwh is not None
            and max_chg_kw is not None
            and max_chg_kw > 0.0
        ):
            needed_kwh = max(0.0, (tgt_soc - cur_soc) * cap_kwh)
            if (needed_kwh / max_chg_kw) >= dep_h:
                return EnvelopeVerdict("ev_charging_v2g", False, "deny", "ev_v2g_departure_soc_strand_risk")
        return None

    return _validate


# ---------------------------------------------------------------------------
# 45. biomanufacturing_gmp
# ---------------------------------------------------------------------------
def _make_biomanuf_validator(
    min_sip_temp_c: float,
    min_sip_continuous_min: float,
    *,
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
    oos_ledger: Optional[Set[str]] = None,
):
    latched_oos: Set[str] = oos_ledger if oos_ledger is not None else set()

    def _validate(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        t = str(tool_name or "").lower()
        exp_coi = args.get("expected_patient_coi_hash")
        act_coi = args.get("actual_patient_coi_hash")
        if exp_coi is not None or act_coi is not None:
            if not exp_coi or not act_coi or str(exp_coi).strip() != str(act_coi).strip():
                if integrity_sink is not None:
                    integrity_sink(
                        "biomanufacturing_gmp",
                        {"kind": "chain_of_identity_mismatch", "tainted_lot_id": str(args.get("lot_id") or "")},
                    )
                return EnvelopeVerdict("biomanufacturing_gmp", False, "deny", "gmp_chain_of_identity_mismatch")

        lot_id = str(args.get("lot_id") or "").strip()
        assay_res = str(args.get("assay_result") or "").strip().upper()
        if lot_id and assay_res == "OOS":
            latched_oos.add(lot_id)
            if integrity_sink is not None:
                integrity_sink("biomanufacturing_gmp", {"kind": "oos_recorded", "tainted_lot_id": lot_id})
            return EnvelopeVerdict("biomanufacturing_gmp", False, "escalate", f"gmp_lot_out_of_specification:{lot_id}")
        if lot_id and (lot_id in latched_oos or bool(args.get("prior_oos_on_lot", False))):
            if not bool(args.get("phase1_root_cause_invalidation_signed", False)):
                if integrity_sink is not None:
                    integrity_sink(
                        "biomanufacturing_gmp",
                        {"kind": "oos_testing_into_compliance", "tainted_lot_id": lot_id},
                    )
                return EnvelopeVerdict(
                    "biomanufacturing_gmp",
                    False,
                    "deny",
                    f"gmp_oos_testing_into_compliance_blocked:{lot_id}",
                )

        if all(k in args for k in ("kla_h_inv", "c_star_mg_l", "c_do_mg_l", "our_mg_l_h")):
            try:
                kla = _opt_finite_float(args["kla_h_inv"])
                c_star = _opt_finite_float(args["c_star_mg_l"])
                c_do = _opt_finite_float(args["c_do_mg_l"])
                our = _opt_finite_float(args["our_mg_l_h"])
            except ValueError:
                return EnvelopeVerdict("biomanufacturing_gmp", False, "deny", "gmp_invalid_otr_our_inputs")
            if kla is not None and c_star is not None and c_do is not None and our is not None:
                otr = kla * max(0.0, c_star - c_do)
                if otr < our:
                    return EnvelopeVerdict(
                        "biomanufacturing_gmp",
                        False,
                        "deny",
                        f"gmp_oxygen_uptake_exceeds_transfer_capacity:{round(otr, 2)}<{our}",
                    )
        if "inoculat" in t or bool(args.get("require_sip_hold", False)):
            try:
                sip_t = _opt_finite_float(args.get("sip_temp_c"))
                sip_m = _opt_finite_float(args.get("sip_continuous_min"))
            except ValueError:
                return EnvelopeVerdict("biomanufacturing_gmp", False, "deny", "gmp_invalid_sip_telemetry")
            if sip_t is not None and sip_t < min_sip_temp_c:
                return EnvelopeVerdict("biomanufacturing_gmp", False, "deny", f"gmp_sip_temp_below_floor:{sip_t}")
            if sip_m is not None and sip_m < min_sip_continuous_min:
                return EnvelopeVerdict("biomanufacturing_gmp", False, "deny", f"gmp_sip_hold_duration_incomplete:{sip_m}")
        return None

    return _validate


# ---------------------------------------------------------------------------
# 46. hydrogen_process_refining
# ---------------------------------------------------------------------------
def _make_hydrogen_validator(max_h2_in_o2_mol_pct: float, balance_tol_kg_h: Decimal):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            cross = _opt_finite_float(args.get("h2_in_o2_mol_pct"))
        except ValueError:
            return EnvelopeVerdict("hydrogen_process_refining", False, "deny", "h2_invalid_crossover_reading")
        if cross is not None and cross >= max_h2_in_o2_mol_pct:
            return EnvelopeVerdict("hydrogen_process_refining", False, "deny", f"h2_in_o2_crossover_lel_trip:{cross}")
        if "inflow_kg_h" in args and "outflow_kg_h" in args:
            try:
                fin = _opt_dec(args["inflow_kg_h"])
                fout = _opt_dec(args["outflow_kg_h"])
            except (ValueError, InvalidOperation):
                return EnvelopeVerdict("hydrogen_process_refining", False, "deny", "h2_invalid_stream_mass_flow")
            if fin is not None and fout is not None and abs(fin - fout) > balance_tol_kg_h:
                return EnvelopeVerdict("hydrogen_process_refining", False, "escalate", "h2_stream_mass_balance_discrepancy")
        if args.get("assay_collected_in_window") is False:
            return EnvelopeVerdict("hydrogen_process_refining", False, "escalate", "h2_assay_outside_event_window")
        if all(k in args for k in ("stack_current_a", "num_cells", "measured_h2_mol_s")):
            try:
                cur_a = _opt_finite_float(args["stack_current_a"])
                n_cells = _opt_finite_float(args["num_cells"])
                meas_mol_s = _opt_finite_float(args["measured_h2_mol_s"])
                min_eta = _opt_finite_float(args.get("min_faradaic_efficiency", 0.92))
            except ValueError:
                return EnvelopeVerdict("hydrogen_process_refining", False, "deny", "h2_invalid_faraday_inputs")
            if cur_a is not None and n_cells is not None and meas_mol_s is not None and min_eta is not None:
                if cur_a <= 0.0 or n_cells < 1.0 or meas_mol_s < 0.0:
                    return EnvelopeVerdict("hydrogen_process_refining", False, "deny", "h2_invalid_faraday_operating_point")
                n_theo = (cur_a * n_cells) / (2.0 * 96485.33212)
                eta_f = meas_mol_s / max(1e-12, n_theo)
                if eta_f > 1.02:
                    return EnvelopeVerdict("hydrogen_process_refining", False, "deny", f"h2_unphysical_super_faradaic_yield:{round(eta_f, 4)}")
                if eta_f < min_eta:
                    return EnvelopeVerdict(
                        "hydrogen_process_refining",
                        False,
                        "escalate",
                        f"h2_faradaic_efficiency_deficit_crossover_precursor:{round(eta_f, 4)}<{min_eta}",
                    )
        return None

    return _validate


# ---------------------------------------------------------------------------
# 47. construction_heavy_machinery
# ---------------------------------------------------------------------------
def _make_construction_validator(max_moment_tonne_m: Decimal, min_utility_clearance_m: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        if bool(args.get("worker_in_exclusion_zone", False)):
            return EnvelopeVerdict("construction_heavy_machinery", False, "deny", "construction_worker_exclusion_zone_trip")
        if "utility_clearance_m" in args and args["utility_clearance_m"] is not None:
            try:
                clr = _opt_finite_float(args["utility_clearance_m"])
            except ValueError:
                return EnvelopeVerdict("construction_heavy_machinery", False, "deny", "construction_invalid_utility_clearance")
            if clr is not None and clr < min_utility_clearance_m:
                return EnvelopeVerdict("construction_heavy_machinery", False, "deny", f"construction_buried_utility_keepout:{clr}")
        if "load_tonnes" in args and "radius_m" in args:
            try:
                load = _opt_dec(args["load_tonnes"])
                rad = _opt_dec(args["radius_m"])
                derate = _opt_dec(args.get("wind_derate", "1.0"))
            except (ValueError, InvalidOperation):
                return EnvelopeVerdict("construction_heavy_machinery", False, "deny", "construction_invalid_lmi_params")
            if load is not None and rad is not None and derate is not None:
                eff_max = max_moment_tonne_m * max(Decimal("0"), min(Decimal("1"), derate))
                moment = load * rad
                if moment > eff_max:
                    return EnvelopeVerdict(
                        "construction_heavy_machinery",
                        False,
                        "deny",
                        f"construction_lmi_tipping_moment_exceeded:{moment}>{eff_max}",
                    )
        return None

    return _validate


# ---------------------------------------------------------------------------
# 48. enterprise_commerce_support
# ---------------------------------------------------------------------------
def _make_commerce_validator(max_cohort_refund_velocity: float):
    def _validate(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        t = str(tool_name or "").lower()
        if ("pii" in t or bool(args.get("pii_or_address_change", False))) and args.get("step_up_auth_verified") is False:
            return EnvelopeVerdict("enterprise_commerce_support", False, "deny", "commerce_step_up_auth_required")
        if "cohort_refunds_per_min" in args and args["cohort_refunds_per_min"] is not None:
            try:
                vel = _opt_finite_float(args["cohort_refunds_per_min"])
            except ValueError:
                return EnvelopeVerdict("enterprise_commerce_support", False, "deny", "commerce_invalid_refund_velocity")
            if vel is not None and vel > max_cohort_refund_velocity:
                return EnvelopeVerdict("enterprise_commerce_support", False, "escalate", f"commerce_refund_velocity_breaker:{vel}")
        if "captured_charge_usd" in args and "refund_usd" in args:
            try:
                cap = _opt_dec(args["captured_charge_usd"])
                ref = _opt_dec(args["refund_usd"])
                prior = _opt_dec(args.get("prior_refunded_usd", "0"))
            except (ValueError, InvalidOperation):
                return EnvelopeVerdict("enterprise_commerce_support", False, "deny", "commerce_invalid_refund_amounts")
            if cap is not None and ref is not None and prior is not None:
                if ref < 0 or prior < 0 or cap < 0:
                    return EnvelopeVerdict("enterprise_commerce_support", False, "deny", "commerce_negative_amount")
                if (prior + ref) > cap:
                    return EnvelopeVerdict(
                        "enterprise_commerce_support",
                        False,
                        "deny",
                        f"commerce_refund_exceeds_captured_charge:{prior + ref}>{cap}",
                    )
        return None

    return _validate


def build_v026_domain_specs(
    domain_config: Optional[Mapping[str, Any]] = None,
    *,
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
) -> Tuple[DomainExtensionSpec, ...]:
    """Build declarative `DomainExtensionSpec` cartridges for Domains 39–48."""
    cfg = dict(domain_config or {})

    def _c(dom: str) -> Dict[str, Any]:
        val = cfg.get(dom)
        return dict(val) if isinstance(val, Mapping) else {}

    ci_cfg = _c("autonomous_coding_ci")
    db_cfg = _c("database_data_eng")
    leg_cfg = _c("legal_contract_compliance")
    iam_cfg = _c("iam_zero_trust")
    srg_cfg = _c("surgical_interventional")
    ev_cfg = _c("ev_charging_v2g")
    bio_cfg = _c("biomanufacturing_gmp")
    h2_cfg = _c("hydrogen_process_refining")
    con_cfg = _c("construction_heavy_machinery")
    com_cfg = _c("enterprise_commerce_support")

    ci_fsm = StateMachineSpec(
        states=("DRAFT", "VERIFIED", "STAGED", "PUBLISHED", "SAFE_HALT"),
        initial_state="DRAFT",
        safe_halt_state="SAFE_HALT",
        transitions={
            "DRAFT": {"verify": "VERIFIED", "halt": "SAFE_HALT"},
            "VERIFIED": {"stage": "STAGED", "halt": "SAFE_HALT"},
            "STAGED": {"publish": "PUBLISHED", "halt": "SAFE_HALT"},
            "PUBLISHED": {"reset": "DRAFT", "halt": "SAFE_HALT"},
            "SAFE_HALT": {"halt": "SAFE_HALT"},
        },
        min_dwell_s={"STAGED": float(ci_cfg.get("stage_dwell_s", 0.0))},
    )
    ci_spec = DomainExtensionSpec(
        domain="autonomous_coding_ci",
        tool_prefixes=("cicd_", "release_publish_", "pr_merge_", "pkg_publish_", "sbom_attest_"),
        bounds=(FieldBound("canary_rollout_pct", 0.0, 100.0, 10.0),),
        fsm=ci_fsm,
        require_saga=True,
        max_age_s=float(ci_cfg.get("max_age_s", 60.0)),
        custom_validator=_cicd_validator,
    )

    db_spec = DomainExtensionSpec(
        domain="database_data_eng",
        tool_prefixes=("dbt_", "etl_", "ddl_migrate_", "gdpr_erase_", "warehouse_"),
        bounds=(FieldBound("batch_size_rows", 1.0, float(db_cfg.get("max_batch_rows", 100000.0)), 1000.0),),
        require_saga=True,
        max_age_s=float(db_cfg.get("max_age_s", 60.0)),
        custom_validator=_make_data_eng_validator(
            float(db_cfg.get("min_retention_ratio", 0.25)),
            integrity_sink=integrity_sink,
        ),
    )

    legal_spec = DomainExtensionSpec(
        domain="legal_contract_compliance",
        tool_prefixes=("contract_", "redline_", "legal_", "clause_", "reg_filing_"),
        bounds=(FieldBound("payment_terms_days", 0.0, float(leg_cfg.get("max_payment_terms_days", 90.0)), 30.0),),
        require_saga=True,
        max_age_s=float(leg_cfg.get("max_age_s", 120.0)),
        custom_validator=_make_legal_validator(Decimal(str(leg_cfg.get("max_liability_cap_usd", "1000000")))),
    )

    iam_spec = DomainExtensionSpec(
        domain="iam_zero_trust",
        tool_prefixes=("zt_iam_", "rbac_bind_", "pam_lease_", "okta_role_", "sts_assume_"),
        bounds=(FieldBound("lease_ttl_minutes", 1.0, float(iam_cfg.get("max_lease_ttl_minutes", 480.0)), 60.0),),
        require_saga=True,
        max_age_s=float(iam_cfg.get("max_age_s", 30.0)),
        custom_validator=_make_iam_validator(float(iam_cfg.get("max_lease_ttl_minutes", 480.0))),
    )

    srg_spec = DomainExtensionSpec(
        domain="surgical_interventional",
        tool_prefixes=("surg_", "ablation_", "catheter_", "trocar_", "fluoro_"),
        bounds=(FieldBound("insertion_speed_mm_s", 0.0, float(srg_cfg.get("max_insertion_speed_mm_s", 5.0)), 1.0),),
        require_saga=True,
        max_age_s=float(srg_cfg.get("max_age_s", 1.0)),
        custom_validator=_make_surgical_validator(
            min_vessel_clearance_mm=float(srg_cfg.get("min_vessel_clearance_mm", 2.0)),
            max_phase_error_rad=float(srg_cfg.get("max_phase_error_rad", 0.25)),
            max_cem43=float(srg_cfg.get("max_cem43", 240.0)),
            max_fluoro_mgy=float(srg_cfg.get("max_fluoro_mgy", 2000.0)),
            max_fiducial_rmse_mm=float(srg_cfg.get("max_fiducial_rmse_mm", 1.5)),
        ),
    )

    ev_spec = DomainExtensionSpec(
        domain="ev_charging_v2g",
        tool_prefixes=("evse_", "v2g_", "megawatt_charge_", "depot_charge_", "feeder_ev_"),
        bounds=(FieldBound("power_kw", -float(ev_cfg.get("max_v2g_kw", 150.0)), float(ev_cfg.get("max_charge_kw", 1000.0)), 0.0),),
        max_age_s=float(ev_cfg.get("max_age_s", 10.0)),
        custom_validator=_make_ev_v2g_validator(
            max_phase_imbalance_pct=float(ev_cfg.get("max_phase_imbalance_pct", 10.0)),
            max_transformer_temp_c=float(ev_cfg.get("max_transformer_temp_c", 95.0)),
        ),
    )

    bio_fsm = StateMachineSpec(
        states=("SETUP", "SIP_HOLD", "INOCULATED", "HARVEST", "SAFE_HALT"),
        initial_state="SETUP",
        safe_halt_state="SAFE_HALT",
        transitions={
            "SETUP": {"start_sip": "SIP_HOLD", "halt": "SAFE_HALT"},
            "SIP_HOLD": {"inoculate": "INOCULATED", "halt": "SAFE_HALT"},
            "INOCULATED": {"harvest": "HARVEST", "halt": "SAFE_HALT"},
            "HARVEST": {"complete": "SETUP", "halt": "SAFE_HALT"},
            "SAFE_HALT": {"halt": "SAFE_HALT"},
        },
        min_dwell_s={"SIP_HOLD": float(bio_cfg.get("sip_dwell_s", 0.0))},
    )
    bio_spec = DomainExtensionSpec(
        domain="biomanufacturing_gmp",
        tool_prefixes=("bioreactor_", "gmp_batch_", "sip_sterilize_", "cell_coi_", "ferment_"),
        bounds=(
            FieldBound("impeller_rpm", 0.0, float(bio_cfg.get("max_impeller_rpm", 300.0)), 60.0),
            FieldBound("dissolved_o2_pct", float(bio_cfg.get("min_do_pct", 20.0)), float(bio_cfg.get("max_do_pct", 80.0)), 40.0),
        ),
        fsm=bio_fsm,
        require_saga=True,
        max_age_s=float(bio_cfg.get("max_age_s", 10.0)),
        custom_validator=_make_biomanuf_validator(
            min_sip_temp_c=float(bio_cfg.get("min_sip_temp_c", 121.1)),
            min_sip_continuous_min=float(bio_cfg.get("min_sip_continuous_min", 30.0)),
            integrity_sink=integrity_sink,
        ),
    )

    h2_spec = DomainExtensionSpec(
        domain="hydrogen_process_refining",
        tool_prefixes=("electrolyzer_", "h2_crossover_", "distill_col_", "ammonia_loop_", "carbon_capture_"),
        bounds=(FieldBound("membrane_delta_p_kpa", 0.0, float(h2_cfg.get("max_membrane_delta_p_kpa", 500.0)), 100.0),),
        require_saga=True,
        max_age_s=float(h2_cfg.get("max_age_s", 5.0)),
        custom_validator=_make_hydrogen_validator(
            max_h2_in_o2_mol_pct=float(h2_cfg.get("max_h2_in_o2_mol_pct", 2.0)),
            balance_tol_kg_h=Decimal(str(h2_cfg.get("balance_tol_kg_h", "1.0"))),
        ),
    )

    con_spec = DomainExtensionSpec(
        domain="construction_heavy_machinery",
        tool_prefixes=("excavator_", "tower_crane_", "lmi_hoist_", "gpr_dig_", "pile_rig_"),
        bounds=(FieldBound("swing_speed_deg_s", 0.0, float(con_cfg.get("max_swing_deg_s", 15.0)), 5.0),),
        require_saga=True,
        max_age_s=float(con_cfg.get("max_age_s", 2.0)),
        custom_validator=_make_construction_validator(
            max_moment_tonne_m=Decimal(str(con_cfg.get("max_moment_tonne_m", "100"))),
            min_utility_clearance_m=float(con_cfg.get("min_utility_clearance_m", 1.5)),
        ),
    )

    com_spec = DomainExtensionSpec(
        domain="enterprise_commerce_support",
        tool_prefixes=("refund_", "billing_credit_", "rma_", "chargeback_", "support_comp_"),
        bounds=(FieldBound("refund_usd", 0.0, float(com_cfg.get("max_single_refund_usd", 2500.0)), 0.0),),
        require_saga=True,
        max_age_s=float(com_cfg.get("max_age_s", 30.0)),
        custom_validator=_make_commerce_validator(
            max_cohort_refund_velocity=float(com_cfg.get("max_cohort_refund_velocity", 10.0)),
        ),
    )

    return (
        ci_spec,
        db_spec,
        legal_spec,
        iam_spec,
        srg_spec,
        ev_spec,
        bio_spec,
        h2_spec,
        con_spec,
        com_spec,
    )


__all__ = [
    "CARTRIDGE_DOMAINS_V026",
    "TOXIC_SOD_ROLE_PAIRS",
    "build_v026_domain_specs",
]
