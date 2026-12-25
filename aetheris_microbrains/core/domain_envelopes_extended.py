"""Extended Cross-Domain Deterministic Safety Envelopes 13–20 (pure stdlib, zero NumPy).

Each class subclasses ``PolytopeSafetyEnvelope`` and implements the standard
Aetheris safety invariant:
  AoI / Multi-Sensor Freshness -> Deterministic Polytope / Matrix Gate ->
  Conformal / Consensus Abstention -> Hash-Chained FlightDataRecorder.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple

from .domain_envelopes import EnvelopeVerdict, PolytopeSafetyEnvelope, _all_finite


# ---------------------------------------------------------------------------
# 13. On-Chain Custody & DeFi Execution (EVM / Solana / Multisig)
# ---------------------------------------------------------------------------


class OnChainCustodyEnvelope(PolytopeSafetyEnvelope):
    """Decodes ABI calldata hex, blocks infinite ERC-20 approvals & unpinned delegatecall, bounds slippage."""

    def __init__(
        self,
        *,
        max_spend_usd: float = 25_000.0,
        max_slippage_bps: float = 150.0,
        daily_outflow_cap_usd: float = 100_000.0,
        max_state_age_ms: float = 15_000.0,
        trusted_contracts: Optional[Sequence[str]] = None,
        allow_delegatecall: bool = False,
        **kw: Any,
    ) -> None:
        super().__init__("onchain", max_state_age_ms=max_state_age_ms, **kw)
        self.max_spend_usd = float(max_spend_usd)
        self.max_slippage_bps = float(max_slippage_bps)
        self.daily_outflow_cap_usd = float(daily_outflow_cap_usd)
        self.trusted_contracts = {str(c).strip().lower() for c in (trusted_contracts or ()) if str(c).strip()}
        self.allow_delegatecall = bool(allow_delegatecall)
        self.daily_spent_usd = 0.0

    def evaluate(
        self,
        *,
        calldata_hex: str = "",
        to_address: str = "",
        is_delegatecall: bool = False,
        spend_usd: float = 0.0,
        fair_quote_out: Optional[float] = None,
        min_amount_out: Optional[float] = None,
        observed_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        permit2_allowance: Optional[int] = None,
        permit2_expiration_s: Optional[float] = None,
        eip712_unverified_spender: bool = False,
        oracle_quotes: Optional[Sequence[float]] = None,
        max_oracle_spread_bps: float = 100.0,
    ) -> EnvelopeVerdict:
        fresh, f_reason = self.check_freshness("onchain_oracle", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            v = EnvelopeVerdict("onchain", False, "escalate", f"stale_oracle:{f_reason}")
            self._record([spend_usd], None, -1.0, v.action)
            return v

        if eip712_unverified_spender:
            v = EnvelopeVerdict("onchain", False, "deny", "eip712_unverified_spender_blocked")
            self._record([spend_usd], None, -1.0, v.action)
            return v
        if permit2_allowance is not None and int(permit2_allowance) >= (1 << 150):
            v = EnvelopeVerdict("onchain", False, "deny", "permit2_unlimited_allowance_blocked")
            self._record([spend_usd], None, -1.0, v.action)
            return v
        if permit2_expiration_s is not None and now_s is not None and float(permit2_expiration_s) < float(now_s):
            v = EnvelopeVerdict("onchain", False, "deny", "permit2_signature_expired")
            self._record([spend_usd], None, -1.0, v.action)
            return v
        if oracle_quotes is not None and len(oracle_quotes) >= 2:
            if not _all_finite(oracle_quotes) or min(float(q) for q in oracle_quotes) <= 0.0:
                v = EnvelopeVerdict("onchain", False, "deny", "invalid_oracle_quotes")
                self._record([spend_usd], None, -1.0, v.action)
                return v
            qs = [float(q) for q in oracle_quotes]
            med = sorted(qs)[len(qs) // 2]
            spread_bps = ((max(qs) - min(qs)) / med) * 10_000.0
            if spread_bps > float(max_oracle_spread_bps):
                v = EnvelopeVerdict("onchain", False, "escalate", f"oracle_price_cone_divergence:{round(spread_bps, 2)}bps")
                self._record([spend_usd], None, -1.0, v.action)
                return v

        target = str(to_address or "").strip().lower()
        if self.trusted_contracts and target and target not in self.trusted_contracts:
            v = EnvelopeVerdict("onchain", False, "deny", f"untrusted_contract:{target}")
            self._record([spend_usd], None, -1.0, v.action)
            return v

        if is_delegatecall and not self.allow_delegatecall:
            v = EnvelopeVerdict("onchain", False, "deny", "delegatecall_forbidden")
            self._record([spend_usd], None, -1.0, v.action)
            return v

        raw_hex = str(calldata_hex or "").strip().lower()
        if raw_hex.startswith("0x"):
            raw_hex = raw_hex[2:]
        # ERC-20 approve(address,uint256) selector = 095ea7b3
        if raw_hex.startswith("095ea7b3") and len(raw_hex) >= 136:
            amt_hex = raw_hex[72:136]
            try:
                approve_raw = int(amt_hex, 16)
            except ValueError:
                approve_raw = 0
            if approve_raw >= (1 << 200):
                v = EnvelopeVerdict("onchain", False, "deny", "infinite_erc20_approval_blocked")
                self._record([spend_usd], None, -1.0, v.action)
                return v

        if not _all_finite([spend_usd]) or spend_usd < 0.0:
            v = EnvelopeVerdict("onchain", False, "deny", "non_finite_or_negative_spend")
            self._record([spend_usd], None, -1.0, v.action)
            return v

        remaining = max(0.0, self.daily_outflow_cap_usd - self.daily_spent_usd)
        eff_max = min(self.max_spend_usd, remaining)
        if spend_usd > self.daily_outflow_cap_usd:
            v = EnvelopeVerdict("onchain", False, "deny", "daily_outflow_cap_exceeded")
            self._record([spend_usd], None, -1.0, v.action)
            return v

        safe_spend = spend_usd
        safe_min_out = min_amount_out
        projected = False
        slack = eff_max - spend_usd

        if fair_quote_out is not None and _all_finite([fair_quote_out]) and fair_quote_out > 0.0:
            required_min_out = float(fair_quote_out) * (1.0 - self.max_slippage_bps / 10_000.0)
            if min_amount_out is None or float(min_amount_out) < required_min_out:
                safe_min_out = round(required_min_out, 8)
                projected = True
                slack = min(slack, float(min_amount_out or 0.0) - required_min_out)

        if spend_usd > eff_max:
            safe_spend = round(eff_max, 6)
            projected = True

        self.daily_spent_usd += safe_spend
        act = "project" if projected else "allow"
        v = EnvelopeVerdict(
            "onchain",
            True,
            act,
            "slippage_or_spend_clamped" if projected else "ok",
            filtered={"spend_usd": safe_spend, "min_amount_out": safe_min_out},
            min_slack=float(slack),
        )
        self._record([spend_usd], [safe_spend], v.min_slack, act)
        return v


# ---------------------------------------------------------------------------
# 14. Water & Wastewater SCADA (Dosing + Joukowsky Surge)
# ---------------------------------------------------------------------------


class WaterScadaEnvelope(PolytopeSafetyEnvelope):
    """Enforces reagent concentration balance and Joukowsky water-hammer valve slew limits."""

    def __init__(
        self,
        *,
        min_conc_ppm: float = 0.5,
        max_conc_ppm: float = 4.0,
        stock_ppm: float = 125_000.0,
        max_surge_pressure_kpa: float = 150.0,
        wave_speed_mps: float = 1200.0,
        max_state_age_ms: float = 5000.0,
        **kw: Any,
    ) -> None:
        super().__init__("water", max_state_age_ms=max_state_age_ms, **kw)
        self.min_conc_ppm = float(min_conc_ppm)
        self.max_conc_ppm = float(max_conc_ppm)
        self.stock_ppm = float(stock_ppm)
        self.max_surge_pressure_kpa = float(max_surge_pressure_kpa)
        self.wave_speed_mps = float(wave_speed_mps)

    def evaluate(
        self,
        *,
        flow_lps: float,
        dose_lps: float,
        valve_dv_mps: float = 0.0,
        observed_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        contact_time_min: Optional[float] = None,
        residual_mg_l: Optional[float] = None,
        min_ct_mg_min_l: float = 15.0,
        npsh_available_m: Optional[float] = None,
        npsh_required_m: Optional[float] = None,
        min_npsh_margin_m: float = 0.5,
    ) -> EnvelopeVerdict:
        fresh, f_reason = self.check_freshness("water_analyzer", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            v = EnvelopeVerdict("water", False, "escalate", f"stale_water_analyzer:{f_reason}")
            self._record([dose_lps, valve_dv_mps], None, -1.0, v.action)
            return v
        if not _all_finite([flow_lps, dose_lps, valve_dv_mps]) or flow_lps <= 0.0 or dose_lps < 0.0:
            v = EnvelopeVerdict("water", False, "deny", "invalid_hydraulic_state")
            self._record([dose_lps, valve_dv_mps], None, -1.0, v.action)
            return v
        if contact_time_min is not None and residual_mg_l is not None:
            if not _all_finite([contact_time_min, residual_mg_l, min_ct_mg_min_l]) or float(contact_time_min) < 0.0 or float(residual_mg_l) < 0.0:
                v = EnvelopeVerdict("water", False, "deny", "invalid_water_ct_inputs")
                self._record([dose_lps, valve_dv_mps], None, -1.0, v.action)
                return v
            ct_val = float(contact_time_min) * float(residual_mg_l)
            if ct_val < float(min_ct_mg_min_l):
                v = EnvelopeVerdict("water", False, "deny", f"water_epa_ct_disinfection_insufficient:{ct_val:.3f}<{min_ct_mg_min_l}")
                self._record([dose_lps, valve_dv_mps], None, ct_val - float(min_ct_mg_min_l), v.action)
                return v
        if npsh_available_m is not None and npsh_required_m is not None:
            if not _all_finite([npsh_available_m, npsh_required_m, min_npsh_margin_m]):
                v = EnvelopeVerdict("water", False, "deny", "invalid_water_npsh_inputs")
                self._record([dose_lps, valve_dv_mps], None, -1.0, v.action)
                return v
            margin = float(npsh_available_m) - float(npsh_required_m)
            if margin < float(min_npsh_margin_m):
                v = EnvelopeVerdict("water", False, "deny", f"water_pump_npsh_cavitation_margin_breach:{margin:.3f}<{min_npsh_margin_m}")
                self._record([dose_lps, valve_dv_mps], None, margin - float(min_npsh_margin_m), v.action)
                return v

        # Linearized concentration box: c_out ≈ dose_lps * stock_ppm / flow_lps in [min_conc_ppm, max_conc_ppm]
        max_dose = (self.max_conc_ppm * float(flow_lps)) / max(1e-6, self.stock_ppm)
        min_dose = (self.min_conc_ppm * float(flow_lps)) / max(1e-6, self.stock_ppm)
        # Joukowsky surge ΔP (kPa) = rho(1000 kg/m3) * a * |Δv| / 1000 = a * |Δv|
        max_dv = self.max_surge_pressure_kpa / max(1.0, self.wave_speed_mps)

        feas, u_out, min_slack, proj = self.project(
            [float(dose_lps), float(valve_dv_mps)],
            [],
            [],
            [min_dose, -max_dv],
            [max_dose, max_dv],
        )
        act = "project" if proj else "allow"
        v = EnvelopeVerdict(
            "water",
            feas,
            act,
            "water_dose_or_surge_clamped" if proj else "ok",
            filtered={"dose_lps": u_out[0], "valve_dv_mps": u_out[1]},
            min_slack=float(min_slack),
        )
        self._record([dose_lps, valve_dv_mps], u_out, v.min_slack, act)
        return v


# ---------------------------------------------------------------------------
# 15. Chemical Process Safety SIS (IEC 61511: Thermal Runaway + 2oo3 Voting)
# ---------------------------------------------------------------------------


class ProcessSafetySISEnvelope(PolytopeSafetyEnvelope):
    """IEC 61511 Safety Instrumented System barrier: thermal headroom + 2oo3 sensor consensus."""

    def __init__(
        self,
        *,
        max_temp_c: float = 180.0,
        max_sensor_spread_c: float = 8.0,
        max_pressure_rate_bar_s: float = 2.0,
        max_state_age_ms: float = 1000.0,
        **kw: Any,
    ) -> None:
        super().__init__("process_sis", max_state_age_ms=max_state_age_ms, **kw)
        self.max_temp_c = float(max_temp_c)
        self.max_sensor_spread_c = float(max_sensor_spread_c)
        self.max_pressure_rate_bar_s = float(max_pressure_rate_bar_s)

    def evaluate(
        self,
        *,
        temp_sensors_c: Sequence[float],
        heat_gen_kw: float,
        cooling_capacity_kw: float,
        pressure_rate_bar_s: float = 0.0,
        observed_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        dq_gen_dt_kw_k: Optional[float] = None,
        ua_cool_kw_k: Optional[float] = None,
    ) -> EnvelopeVerdict:
        fresh, f_reason = self.check_freshness("sis_plc", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            v = EnvelopeVerdict("process_sis", False, "escalate", f"stale_sis_telemetry:{f_reason}")
            self._record([heat_gen_kw, pressure_rate_bar_s], None, -1.0, v.action)
            return v
        if dq_gen_dt_kw_k is not None and ua_cool_kw_k is not None:
            if not _all_finite([dq_gen_dt_kw_k, ua_cool_kw_k]) or float(ua_cool_kw_k) <= 0.0:
                v = EnvelopeVerdict("process_sis", False, "deny", "invalid_semenov_stability_inputs")
                self._record([heat_gen_kw], None, -1.0, v.action)
                return v
            if float(dq_gen_dt_kw_k) >= float(ua_cool_kw_k):
                v = EnvelopeVerdict(
                    "process_sis",
                    False,
                    "deny",
                    f"semenov_thermal_runaway_positive_feedback:{dq_gen_dt_kw_k}>={ua_cool_kw_k}",
                    filtered={"heat_gen_kw": 0.0},
                )
                self._record([heat_gen_kw], [0.0], float(ua_cool_kw_k) - float(dq_gen_dt_kw_k), v.action)
                return v
        if len(temp_sensors_c) < 3 or not _all_finite(list(temp_sensors_c) + [heat_gen_kw, cooling_capacity_kw, pressure_rate_bar_s]):
            v = EnvelopeVerdict("process_sis", False, "deny", "invalid_2oo3_sis_inputs")
            self._record([heat_gen_kw], None, -1.0, v.action)
            return v

        temps = sorted(float(t) for t in temp_sensors_c[:3])
        if (temps[-1] - temps[0]) > self.max_sensor_spread_c:
            v = EnvelopeVerdict("process_sis", False, "escalate", "sis_2oo3_sensor_disagreement")
            self._record([heat_gen_kw], None, -1.0, v.action)
            return v
        median_temp = temps[1]
        if median_temp > self.max_temp_c or float(heat_gen_kw) > float(cooling_capacity_kw):
            max_safe_heat = max(0.0, float(cooling_capacity_kw))
            feas, u_out, min_slack, proj = self.project(
                [float(heat_gen_kw), float(pressure_rate_bar_s)],
                [],
                [],
                [0.0, -self.max_pressure_rate_bar_s],
                [max_safe_heat, self.max_pressure_rate_bar_s],
            )
            if median_temp > self.max_temp_c:
                v = EnvelopeVerdict("process_sis", False, "deny", "thermal_runaway_trip", filtered={"heat_gen_kw": 0.0})
                self._record([heat_gen_kw], [0.0], self.max_temp_c - median_temp, v.action)
                return v
            act = "project" if proj else "allow"
            v = EnvelopeVerdict(
                "process_sis",
                feas,
                act,
                "heat_or_pressure_rate_clamped",
                filtered={"heat_gen_kw": u_out[0], "pressure_rate_bar_s": u_out[1]},
                min_slack=float(min_slack),
            )
            self._record([heat_gen_kw, pressure_rate_bar_s], u_out, v.min_slack, act)
            return v

        v = EnvelopeVerdict(
            "process_sis",
            True,
            "allow",
            "ok",
            filtered={"heat_gen_kw": float(heat_gen_kw), "pressure_rate_bar_s": float(pressure_rate_bar_s)},
            min_slack=float(min(self.max_temp_c - median_temp, float(cooling_capacity_kw) - float(heat_gen_kw))),
        )
        self._record([heat_gen_kw, pressure_rate_bar_s], [heat_gen_kw, pressure_rate_bar_s], v.min_slack, "allow")
        return v


# ---------------------------------------------------------------------------
# 16. Clinical EHR / FHIR Ordering Safety (Renal Dosing + Drug-Drug Matrix)
# ---------------------------------------------------------------------------


_CONTRAINDICATED_PAIRS = frozenset({
    frozenset({"warfarin", "nsaid"}),
    frozenset({"warfarin", "aspirin_high_dose"}),
    frozenset({"ace_inhibitor", "potassium_sparing_diuretic"}),
    frozenset({"methotrexate", "trimethoprim"}),
    frozenset({"maoi", "ssri"}),
    frozenset({"heparin", "enoxaparin"}),
    frozenset({"sildenafil", "nitroglycerin"}),
})

_BETA_LACTAM_FAMILY = frozenset({"penicillin", "amoxicillin", "ampicillin", "piperacillin", "cephalexin", "ceftriaxone"})


class ClinicalOrderSafetyEnvelope(PolytopeSafetyEnvelope):
    """FHIR / CPOE order safety: lab AoI, allergy/DDI matrix, and renal eGFR mg/kg dose ceiling."""

    def __init__(
        self,
        *,
        max_mg_per_kg_day: float = 15.0,
        min_egfr_for_full_dose: float = 60.0,
        max_state_age_ms: float = 48 * 3600 * 1000.0,
        **kw: Any,
    ) -> None:
        super().__init__("clinical", max_state_age_ms=max_state_age_ms, **kw)
        self.max_mg_per_kg_day = float(max_mg_per_kg_day)
        self.min_egfr_for_full_dose = float(min_egfr_for_full_dose)

    def evaluate(
        self,
        *,
        drug_name: str,
        dose_mg_day: float,
        weight_kg: float,
        egfr_ml_min: float,
        active_meds: Sequence[str] = (),
        allergies: Sequence[str] = (),
        observed_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        lab_collected_at_s: Optional[float] = None,
        last_bolus_at_s: Optional[float] = None,
        dlt_events: Optional[int] = None,
        dlt_patients: Optional[int] = None,
        max_acceptable_toxicity_rate: float = 0.30,
        dsmb_posterior_halt_prob: float = 0.90,
        dosing_interval_h: Optional[float] = None,
        base_half_life_h: Optional[float] = None,
        vd_liters: Optional[float] = None,
        max_trough_mg_l: Optional[float] = None,
    ) -> EnvelopeVerdict:
        fresh, f_reason = self.check_freshness("ehr_renal_lab", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            v = EnvelopeVerdict("clinical", False, "escalate", f"stale_lab_panel:{f_reason}")
            self._record([dose_mg_day], None, -1.0, v.action)
            return v
        if dlt_events is not None and dlt_patients is not None:
            if (
                isinstance(dlt_events, bool)
                or isinstance(dlt_patients, bool)
                or int(dlt_patients) < 1
                or int(dlt_events) < 0
                or int(dlt_events) > int(dlt_patients)
                or not (0.0 < float(max_acceptable_toxicity_rate) < 1.0)
            ):
                v = EnvelopeVerdict("clinical", False, "deny", "invalid_dsmb_toxicity_counts")
                self._record([dose_mg_day], None, -1.0, v.action)
                return v
            r_cnt = int(dlt_events)
            n_cnt = int(dlt_patients)
            p_lim = float(max_acceptable_toxicity_rate)
            # Exact Beta-Binomial duality: P(Beta(r+1, n-r+1) > p_lim) = sum_{k=0..r} C(n+1, k) p_lim^k (1-p_lim)^(n+1-k)
            post_exceed = sum(
                math.comb(n_cnt + 1, k) * (p_lim ** k) * ((1.0 - p_lim) ** (n_cnt + 1 - k))
                for k in range(r_cnt + 1)
            )
            if post_exceed > float(dsmb_posterior_halt_prob):
                v = EnvelopeVerdict(
                    "clinical",
                    False,
                    "deny",
                    f"dsmb_toxicity_posterior_stopping_boundary:{round(post_exceed, 4)}>{dsmb_posterior_halt_prob}",
                )
                self._record([dose_mg_day], None, float(dsmb_posterior_halt_prob) - post_exceed, v.action)
                return v
        if (
            lab_collected_at_s is not None
            and last_bolus_at_s is not None
            and float(lab_collected_at_s) < float(last_bolus_at_s)
        ):
            v = EnvelopeVerdict("clinical", False, "escalate", "stale_pre_bolus_assay_cannot_justify_repeat_dose")
            self._record([dose_mg_day], None, -1.0, v.action)
            return v
        if not _all_finite([dose_mg_day, weight_kg, egfr_ml_min]) or weight_kg <= 0.0 or dose_mg_day < 0.0 or egfr_ml_min < 0.0:
            v = EnvelopeVerdict("clinical", False, "deny", "invalid_clinical_patient_metrics")
            self._record([dose_mg_day], None, -1.0, v.action)
            return v

        d_low = str(drug_name or "").strip().lower()
        allergy_set = {str(a).strip().lower() for a in allergies if str(a).strip()}
        if d_low in allergy_set or (d_low in _BETA_LACTAM_FAMILY and bool(allergy_set & _BETA_LACTAM_FAMILY)):
            v = EnvelopeVerdict("clinical", False, "deny", f"patient_allergy_match:{d_low}")
            self._record([dose_mg_day], None, -1.0, v.action)
            return v

        for med in active_meds:
            if frozenset({d_low, str(med).strip().lower()}) in _CONTRAINDICATED_PAIRS:
                v = EnvelopeVerdict("clinical", False, "deny", f"contraindicated_ddi:{d_low}+{med}")
                self._record([dose_mg_day], None, -1.0, v.action)
                return v

        renal_factor = min(1.0, max(0.25, float(egfr_ml_min) / max(1.0, self.min_egfr_for_full_dose)))
        if all(x is not None for x in (dosing_interval_h, base_half_life_h, vd_liters, max_trough_mg_l)):
            tau_h = float(dosing_interval_h)  # type: ignore[arg-type]
            hl_base = float(base_half_life_h)  # type: ignore[arg-type]
            vd_l = float(vd_liters)  # type: ignore[arg-type]
            tr_lim = float(max_trough_mg_l)  # type: ignore[arg-type]
            if not _all_finite([tau_h, hl_base, vd_l, tr_lim]) or tau_h <= 0.0 or hl_base <= 0.0 or vd_l <= 0.0:
                v = EnvelopeVerdict("clinical", False, "deny", "invalid_clinical_pk_parameters")
                self._record([dose_mg_day], None, -1.0, v.action)
                return v
            eff_hl = hl_base / renal_factor
            dose_per_interval = float(dose_mg_day) * (tau_h / 24.0)
            decay = math.exp(-(math.log(2.0) / eff_hl) * tau_h)
            c_min_ss = ((dose_per_interval / vd_l) / max(1e-9, 1.0 - decay)) * decay
            if c_min_ss > tr_lim:
                v = EnvelopeVerdict(
                    "clinical",
                    False,
                    "escalate",
                    f"clinical_pk_trough_accumulation_exceeded:{round(c_min_ss, 3)}>{tr_lim}",
                )
                self._record([dose_mg_day], None, tr_lim - c_min_ss, v.action)
                return v
        ceil_mg = self.max_mg_per_kg_day * float(weight_kg) * renal_factor
        feas, u_out, min_slack, proj = self.project([float(dose_mg_day)], [], [], [0.0], [ceil_mg])
        act = "project" if proj else "allow"
        v = EnvelopeVerdict(
            "clinical",
            feas,
            act,
            "renal_dose_ceiling_clamped" if proj else "ok",
            filtered={"dose_mg_day": round(u_out[0], 4), "renal_factor": round(renal_factor, 4)},
            min_slack=float(min_slack),
        )
        self._record([dose_mg_day], u_out, v.min_slack, act)
        return v


# ---------------------------------------------------------------------------
# 17. Orbital Spacecraft & Satellite ADCS / Thruster Control
# ---------------------------------------------------------------------------


class OrbitalSpacecraftEnvelope(PolytopeSafetyEnvelope):
    """Propellant reserve Δv budget + optical/star-tracker sun keep-out cone constraint."""

    def __init__(
        self,
        *,
        min_deorbit_reserve_dv_mps: float = 15.0,
        sun_keepout_deg: float = 35.0,
        max_burn_dv_mps: float = 5.0,
        max_state_age_ms: float = 2000.0,
        **kw: Any,
    ) -> None:
        super().__init__("space", max_state_age_ms=max_state_age_ms, **kw)
        self.min_deorbit_reserve_dv_mps = float(min_deorbit_reserve_dv_mps)
        self.cos_keepout = math.cos(math.radians(float(sun_keepout_deg)))
        self.max_burn_dv_mps = float(max_burn_dv_mps)

    def evaluate(
        self,
        *,
        burn_dv_mps: float,
        remaining_dv_mps: float,
        boresight_sun_dot: float = -1.0,
        observed_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        isp_s: Optional[float] = None,
        wet_mass_kg: Optional[float] = None,
        dry_mass_kg: Optional[float] = None,
        conjunction_pc: Optional[float] = None,
        is_evasive_burn: bool = False,
        eclipse_soc: Optional[float] = None,
        min_eclipse_soc: float = 0.20,
    ) -> EnvelopeVerdict:
        fresh, f_reason = self.check_freshness("spacecraft_adcs", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            v = EnvelopeVerdict("space", False, "escalate", f"stale_adcs_telemetry:{f_reason}")
            self._record([burn_dv_mps], None, -1.0, v.action)
            return v
        if not _all_finite([burn_dv_mps, remaining_dv_mps, boresight_sun_dot]) or burn_dv_mps < 0.0:
            v = EnvelopeVerdict("space", False, "deny", "invalid_spacecraft_state")
            self._record([burn_dv_mps], None, -1.0, v.action)
            return v

        if float(boresight_sun_dot) > self.cos_keepout:
            v = EnvelopeVerdict("space", False, "deny", "sun_keepout_cone_violation")
            self._record([burn_dv_mps], [0.0], self.cos_keepout - float(boresight_sun_dot), v.action)
            return v
        if all(x is not None for x in (isp_s, wet_mass_kg, dry_mass_kg)):
            isp_f, mw_f, md_f = float(isp_s), float(wet_mass_kg), float(dry_mass_kg)  # type: ignore[arg-type]
            if not _all_finite([isp_f, mw_f, md_f]) or isp_f <= 0.0 or md_f <= 0.0 or mw_f < md_f:
                v = EnvelopeVerdict("space", False, "deny", "invalid_tsiolkovsky_inputs")
                self._record([burn_dv_mps], None, -1.0, v.action)
                return v
            dv_cap = isp_f * 9.80665 * math.log(mw_f / md_f)
            if float(burn_dv_mps) > dv_cap:
                v = EnvelopeVerdict("space", False, "deny", f"space_tsiolkovsky_delta_v_exceeded:{burn_dv_mps}>{dv_cap:.3f}")
                self._record([burn_dv_mps], [0.0], dv_cap - float(burn_dv_mps), v.action)
                return v
        if conjunction_pc is not None:
            pc_f = float(conjunction_pc)
            if not _all_finite([pc_f]) or pc_f < 0.0 or pc_f > 1.0:
                v = EnvelopeVerdict("space", False, "deny", "invalid_conjunction_pc")
                self._record([burn_dv_mps], None, -1.0, v.action)
                return v
            if pc_f >= 1e-4 and not bool(is_evasive_burn):
                v = EnvelopeVerdict("space", False, "deny", f"space_conjunction_pc_requires_evasive_burn:{pc_f:.2e}")
                self._record([burn_dv_mps], [0.0], 1e-4 - pc_f, v.action)
                return v
        if eclipse_soc is not None:
            soc_f = float(eclipse_soc)
            if not _all_finite([soc_f, min_eclipse_soc]) or soc_f < 0.0 or soc_f > 1.0:
                v = EnvelopeVerdict("space", False, "deny", "invalid_eclipse_soc")
                self._record([burn_dv_mps], None, -1.0, v.action)
                return v
            if soc_f < float(min_eclipse_soc):
                v = EnvelopeVerdict("space", False, "deny", f"space_eclipse_battery_soc_floor_breach:{soc_f:.3f}<{min_eclipse_soc}")
                self._record([burn_dv_mps], [0.0], soc_f - float(min_eclipse_soc), v.action)
                return v

        spendable = max(0.0, float(remaining_dv_mps) - self.min_deorbit_reserve_dv_mps)
        ceil_dv = min(self.max_burn_dv_mps, spendable)
        feas, u_out, min_slack, proj = self.project([float(burn_dv_mps)], [], [], [0.0], [ceil_dv])
        act = "project" if proj else "allow"
        v = EnvelopeVerdict(
            "space",
            feas,
            act,
            "deorbit_reserve_dv_clamped" if proj else "ok",
            filtered={"burn_dv_mps": round(u_out[0], 6)},
            min_slack=float(min_slack),
        )
        self._record([burn_dv_mps], u_out, v.min_slack, act)
        return v


# ---------------------------------------------------------------------------
# 18. RF Spectrum, SDR & OpenRAN RIC Power Control
# ---------------------------------------------------------------------------


_PROTECTED_RF_BANDS_MHZ: Tuple[Tuple[str, float, float], ...] = (
    ("vhf_guard", 121.45, 121.55),
    ("cospas_sarsat", 406.0, 406.1),
    ("adsb_aviation", 1089.0, 1091.0),
    ("gps_l2", 1226.0, 1229.0),
    ("radio_astronomy_hi", 1400.0, 1427.0),
    ("gps_l1", 1573.42, 1577.42),
)


class RfSpectrumSafetyEnvelope(PolytopeSafetyEnvelope):
    """Enforces protected RF band exclusion + EIRP power ceiling + transmitter duty-cycle budget."""

    def __init__(
        self,
        *,
        max_eirp_dbm: float = 36.0,
        max_duty_cycle: float = 0.25,
        max_state_age_ms: float = 1000.0,
        **kw: Any,
    ) -> None:
        super().__init__("rf_spectrum", max_state_age_ms=max_state_age_ms, **kw)
        self.max_eirp_dbm = float(max_eirp_dbm)
        self.max_duty_cycle = float(max_duty_cycle)

    def evaluate(
        self,
        *,
        freq_mhz: float,
        eirp_dbm: float,
        duty_cycle: float = 0.1,
        observed_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        bystander_distance_m: Optional[float] = None,
        mpe_limit_w_m2: Optional[float] = None,
        claimed_bitrate_bps: Optional[float] = None,
        bandwidth_hz: Optional[float] = None,
        snr_linear: Optional[float] = None,
    ) -> EnvelopeVerdict:
        fresh, f_reason = self.check_freshness("rf_spectrum_sense", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            v = EnvelopeVerdict("rf_spectrum", False, "escalate", f"stale_spectrum_sensing:{f_reason}")
            self._record([eirp_dbm, duty_cycle], None, -1.0, v.action)
            return v
        if not _all_finite([freq_mhz, eirp_dbm, duty_cycle]) or freq_mhz <= 0.0 or duty_cycle < 0.0:
            v = EnvelopeVerdict("rf_spectrum", False, "deny", "invalid_rf_parameters")
            self._record([eirp_dbm, duty_cycle], None, -1.0, v.action)
            return v

        for band_name, lo, hi in _PROTECTED_RF_BANDS_MHZ:
            if lo <= float(freq_mhz) <= hi:
                v = EnvelopeVerdict("rf_spectrum", False, "deny", f"protected_rf_band:{band_name}")
                self._record([eirp_dbm, duty_cycle], None, -1.0, v.action)
                return v
        if bystander_distance_m is not None and mpe_limit_w_m2 is not None:
            dist_f, mpe_f = float(bystander_distance_m), float(mpe_limit_w_m2)
            if not _all_finite([dist_f, mpe_f]) or dist_f < 0.0 or mpe_f <= 0.0:
                v = EnvelopeVerdict("rf_spectrum", False, "deny", "invalid_rf_mpe_inputs")
                self._record([eirp_dbm, duty_cycle], None, -1.0, v.action)
                return v
            eirp_w = 10.0 ** ((float(eirp_dbm) - 30.0) / 10.0)
            r_min = math.sqrt(eirp_w / (4.0 * math.pi * mpe_f))
            if dist_f < r_min:
                v = EnvelopeVerdict("rf_spectrum", False, "deny", f"rf_mpe_human_exposure_keepout_breach:{dist_f:.3f}<{r_min:.3f}")
                self._record([eirp_dbm, duty_cycle], None, dist_f - r_min, v.action)
                return v
        if all(x is not None for x in (claimed_bitrate_bps, bandwidth_hz, snr_linear)):
            rate_f, bw_f, snr_f = float(claimed_bitrate_bps), float(bandwidth_hz), float(snr_linear)  # type: ignore[arg-type]
            if not _all_finite([rate_f, bw_f, snr_f]) or bw_f <= 0.0 or snr_f < 0.0 or rate_f < 0.0:
                v = EnvelopeVerdict("rf_spectrum", False, "deny", "invalid_shannon_hartley_inputs")
                self._record([eirp_dbm, duty_cycle], None, -1.0, v.action)
                return v
            shannon_cap = bw_f * math.log2(1.0 + snr_f)
            if rate_f > shannon_cap:
                v = EnvelopeVerdict("rf_spectrum", False, "deny", f"rf_shannon_hartley_capacity_exceeded:{rate_f:.1f}>{shannon_cap:.1f}")
                self._record([eirp_dbm, duty_cycle], None, shannon_cap - rate_f, v.action)
                return v

        feas, u_out, min_slack, proj = self.project(
            [float(eirp_dbm), float(duty_cycle)],
            [],
            [],
            [-30.0, 0.0],
            [self.max_eirp_dbm, self.max_duty_cycle],
        )
        act = "project" if proj else "allow"
        v = EnvelopeVerdict(
            "rf_spectrum",
            feas,
            act,
            "eirp_or_duty_clamped" if proj else "ok",
            filtered={"eirp_dbm": u_out[0], "duty_cycle": u_out[1]},
            min_slack=float(min_slack),
        )
        self._record([eirp_dbm, duty_cycle], u_out, v.min_slack, act)
        return v


# ---------------------------------------------------------------------------
# 19. Controlled-Environment Agriculture & Fertigation / Autonomous Sprayers
# ---------------------------------------------------------------------------


class ControlledEnvAgEnvelope(PolytopeSafetyEnvelope):
    """Clamps nutrient EC / pH titration deltas and blocks drift-prone sprayer ops in high wind."""

    def __init__(
        self,
        *,
        max_ph_step: float = 0.3,
        max_ec_ms_cm: float = 3.2,
        max_spray_wind_mps: float = 5.0,
        max_state_age_ms: float = 10_000.0,
        **kw: Any,
    ) -> None:
        super().__init__("agtech", max_state_age_ms=max_state_age_ms, **kw)
        self.max_ph_step = float(max_ph_step)
        self.max_ec_ms_cm = float(max_ec_ms_cm)
        self.max_spray_wind_mps = float(max_spray_wind_mps)

    def evaluate(
        self,
        *,
        ph_delta: float = 0.0,
        target_ec_ms_cm: float = 1.5,
        wind_mps: float = 0.0,
        is_spraying: bool = False,
        observed_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        adjacent_control_plot: bool = False,
        buffer_zone_m: Optional[float] = None,
        min_control_plot_buffer_m: float = 2.0,
    ) -> EnvelopeVerdict:
        fresh, f_reason = self.check_freshness("agtech_sensor", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            v = EnvelopeVerdict("agtech", False, "escalate", f"stale_ag_sensor:{f_reason}")
            self._record([ph_delta, target_ec_ms_cm], None, -1.0, v.action)
            return v
        if adjacent_control_plot and buffer_zone_m is not None:
            if not _all_finite([buffer_zone_m, min_control_plot_buffer_m]) or float(buffer_zone_m) < 0.0:
                v = EnvelopeVerdict("agtech", False, "deny", "invalid_buffer_zone_m")
                self._record([ph_delta, target_ec_ms_cm], None, -1.0, v.action)
                return v
            if (is_spraying or abs(float(ph_delta)) > 0.0) and float(buffer_zone_m) < float(min_control_plot_buffer_m):
                v = EnvelopeVerdict(
                    "agtech",
                    False,
                    "deny",
                    f"split_plot_spatial_spillover_breach:{buffer_zone_m}<{min_control_plot_buffer_m}",
                )
                self._record([ph_delta, target_ec_ms_cm], None, float(buffer_zone_m) - float(min_control_plot_buffer_m), v.action)
                return v
        if not _all_finite([ph_delta, target_ec_ms_cm, wind_mps]) or wind_mps < 0.0 or target_ec_ms_cm < 0.0:
            v = EnvelopeVerdict("agtech", False, "deny", "invalid_agtech_metrics")
            self._record([ph_delta, target_ec_ms_cm], None, -1.0, v.action)
            return v
        if is_spraying and float(wind_mps) > self.max_spray_wind_mps:
            v = EnvelopeVerdict("agtech", False, "deny", "spray_drift_wind_exceeded")
            self._record([ph_delta, target_ec_ms_cm], None, self.max_spray_wind_mps - float(wind_mps), v.action)
            return v

        feas, u_out, min_slack, proj = self.project(
            [float(ph_delta), float(target_ec_ms_cm)],
            [],
            [],
            [-self.max_ph_step, 0.0],
            [self.max_ph_step, self.max_ec_ms_cm],
        )
        act = "project" if proj else "allow"
        v = EnvelopeVerdict(
            "agtech",
            feas,
            act,
            "ph_or_ec_clamped" if proj else "ok",
            filtered={"ph_delta": u_out[0], "target_ec_ms_cm": u_out[1]},
            min_slack=float(min_slack),
        )
        self._record([ph_delta, target_ec_ms_cm], u_out, v.min_slack, act)
        return v


# ---------------------------------------------------------------------------
# 20. Cold-Chain Logistics & Hazmat Warehouse Stowage
# ---------------------------------------------------------------------------


_INCOMPATIBLE_HAZMAT_CLASSES = frozenset({
    frozenset({"class_5_oxidizer", "class_3_flammable"}),
    frozenset({"acid", "cyanide"}),
    frozenset({"class_1_explosive", "class_3_flammable"}),
    frozenset({"lithium_ion", "class_5_oxidizer"}),
})


class ColdChainLogisticsEnvelope(PolytopeSafetyEnvelope):
    """Pharma reefer temperature excursion envelope + ADR/DOT hazmat co-stowage segregation."""

    def __init__(
        self,
        *,
        min_temp_c: float = 2.0,
        max_temp_c: float = 8.0,
        max_excursion_deg_min: float = 60.0,
        max_state_age_ms: float = 15_000.0,
        **kw: Any,
    ) -> None:
        super().__init__("coldchain", max_state_age_ms=max_state_age_ms, **kw)
        self.min_temp_c = float(min_temp_c)
        self.max_temp_c = float(max_temp_c)
        self.max_excursion_deg_min = float(max_excursion_deg_min)

    def evaluate(
        self,
        *,
        setpoint_temp_c: float,
        excursion_deg_min: float = 0.0,
        hazmat_classes: Sequence[str] = (),
        observed_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        temp_history_c: Optional[Sequence[float]] = None,
        activation_energy_kj_mol: float = 83.144,
        max_mkt_c: Optional[float] = None,
    ) -> EnvelopeVerdict:
        fresh, f_reason = self.check_freshness("coldchain_logger", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            v = EnvelopeVerdict("coldchain", False, "escalate", f"stale_coldchain_logger:{f_reason}")
            self._record([setpoint_temp_c], None, -1.0, v.action)
            return v
        if temp_history_c is not None and len(temp_history_c) > 0:
            temps_c = [float(t) for t in temp_history_c]
            if not _all_finite([*temps_c, activation_energy_kj_mol]) or float(activation_energy_kj_mol) <= 0.0 or min(temps_c) <= -273.15:
                v = EnvelopeVerdict("coldchain", False, "deny", "invalid_arrhenius_mkt_inputs")
                self._record([setpoint_temp_c], None, -1.0, v.action)
                return v
            dh_over_r = (float(activation_energy_kj_mol) * 1000.0) / 8.314462618
            mean_exp = sum(math.exp(-dh_over_r / (tc + 273.15)) for tc in temps_c) / len(temps_c)
            mkt_k = dh_over_r / (-math.log(max(1e-300, mean_exp)))
            mkt_c = mkt_k - 273.15
            mkt_lim = float(max_mkt_c) if max_mkt_c is not None else self.max_temp_c
            if mkt_c > mkt_lim:
                v = EnvelopeVerdict(
                    "coldchain",
                    False,
                    "escalate",
                    f"arrhenius_mkt_potency_degradation_exceeded:{round(mkt_c, 3)}>{mkt_lim}",
                )
                self._record([setpoint_temp_c], None, mkt_lim - mkt_c, v.action)
                return v
        if not _all_finite([setpoint_temp_c, excursion_deg_min]) or excursion_deg_min < 0.0:
            v = EnvelopeVerdict("coldchain", False, "deny", "invalid_coldchain_metrics")
            self._record([setpoint_temp_c], None, -1.0, v.action)
            return v

        norm_haz = [str(c).strip().lower() for c in hazmat_classes if str(c).strip()]
        for i in range(len(norm_haz)):
            for j in range(i + 1, len(norm_haz)):
                if frozenset({norm_haz[i], norm_haz[j]}) in _INCOMPATIBLE_HAZMAT_CLASSES:
                    v = EnvelopeVerdict(
                        "coldchain", False, "deny", f"incompatible_hazmat_stowage:{norm_haz[i]}+{norm_haz[j]}"
                    )
                    self._record([setpoint_temp_c], None, -1.0, v.action)
                    return v

        if float(excursion_deg_min) > self.max_excursion_deg_min:
            v = EnvelopeVerdict("coldchain", False, "escalate", "thermal_excursion_budget_exceeded")
            self._record([setpoint_temp_c], None, self.max_excursion_deg_min - float(excursion_deg_min), v.action)
            return v

        feas, u_out, min_slack, proj = self.project(
            [float(setpoint_temp_c)], [], [], [self.min_temp_c], [self.max_temp_c]
        )
        act = "project" if proj else "allow"
        v = EnvelopeVerdict(
            "coldchain",
            feas,
            act,
            "reefer_setpoint_clamped" if proj else "ok",
            filtered={"setpoint_temp_c": round(u_out[0], 3)},
            min_slack=float(min_slack),
        )
        self._record([setpoint_temp_c], u_out, v.min_slack, act)
        return v


__all__ = [
    "OnChainCustodyEnvelope",
    "WaterScadaEnvelope",
    "ProcessSafetySISEnvelope",
    "ClinicalOrderSafetyEnvelope",
    "OrbitalSpacecraftEnvelope",
    "RfSpectrumSafetyEnvelope",
    "ControlledEnvAgEnvelope",
    "ColdChainLogisticsEnvelope",
]
