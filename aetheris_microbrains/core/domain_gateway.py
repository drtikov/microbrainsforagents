"""Universal Cross-Domain Safety Envelope Gateway with In-Place Projection (pure stdlib, zero NumPy).

Automatically routes high-consequence MCP & agent tool calls to the matching
`PolytopeSafetyEnvelope` subclass across all 9 domains:
  1. `energy`   -> `EnergyGridBessEnvelope`    (`bess_*`, `scada_*`)
  2. `sre`      -> `CloudSreEnvelope`          (`kubectl_*`, `terraform_*`, `sql_*`)
  3. `quant`    -> `QuantExecutionEnvelope`    (`order_*`, `rebalance_*`, `swap_*`, `defi_*`)
  4. `browser`  -> `BrowserDomFirewall`        (`playwright_*`, `browser_*`, `dom_*`)
  5. `wetlab`   -> `WetLabProtocolEnvelope`    (`opentrons_*`, `pylabrobot_*`, `pipette_*`)
  6. `medical`  -> `PhysiologicalControlEnvelope` (`cgm_*`, `pump_*`, `insulin_*`)
  7. `aerial`   -> `AerialUtmEnvelope`         (`drone_*`, `utm_*`, `uav_*`)
  8. `plc`      -> `IndustrialPlcEnvelope`     (`plc_*`, `modbus_*`, `opcua_*`)
  9. `gpu`      -> `GpuTrainingClusterEnvelope`(`gpu_*`, `train_*`, `dcgm_*`)

When an envelope returns ``action == "project"``, `evaluate_tool_call(...)`
rewrites the tool argument fields in-place inside ``updated_args`` so downstream
execution receives clamped, polytope-certified parameters.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Mapping, Optional

from .domain_envelopes import (
    AerialUtmEnvelope,
    BrowserDomFirewall,
    CloudSreEnvelope,
    EnergyGridBessEnvelope,
    EnvelopeVerdict,
    GpuTrainingClusterEnvelope,
    IndustrialPlcEnvelope,
    PhysiologicalControlEnvelope,
    QuantExecutionEnvelope,
    WetLabProtocolEnvelope,
)
from .state_freshness import sha256_text

SUPPORTED_DOMAIN_MODES = frozenset({
    "none",
    "auto",
    "energy",
    "sre",
    "quant",
    "browser",
    "wetlab",
    "medical",
    "aerial",
    "plc",
    "gpu",
})


def detect_domain_for_tool(tool_name: str, args: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """Infer high-consequence domain from an MCP/agent tool name or payload."""
    t = str(tool_name or "").strip().lower()
    if "__" in t:
        t = t.split("__", 2)[-1]
    if t.startswith(("bess_", "bess-")) or (t.startswith(("scada_", "scada-")) and args and "soc" in args):
        return "energy"
    if t.startswith(("kubectl_", "kubectl-", "terraform_", "terraform-", "sql_", "sre_")):
        return "sre"
    if t.startswith(("order_", "order-", "rebalance_", "swap_", "defi_", "trade_")):
        return "quant"
    if t.startswith(("playwright_", "browser_", "dom_")) or t in {"click", "type_text", "submit_form"}:
        return "browser"
    if t.startswith(("opentrons_", "pylabrobot_", "pipette_", "wetlab_", "centrifuge_")):
        return "wetlab"
    if t.startswith(("cgm_", "pump_", "insulin_", "aid_", "infusion_")):
        return "medical"
    if t.startswith(("drone_", "utm_", "uav_", "waypoint_")):
        return "aerial"
    if t.startswith(("plc_", "modbus_", "opcua_", "scada_")):
        return "plc"
    if t.startswith(("gpu_", "train_", "dcgm_", "cluster_")):
        return "gpu"
    return None


class DomainEnvelopeGateway:
    """Stateful gateway evaluating and projecting cross-domain tool arguments."""

    def __init__(self, *, domain_mode: str = "auto") -> None:
        mode = str(domain_mode or "auto").strip().lower()
        self.domain_mode = mode if mode in SUPPORTED_DOMAIN_MODES else "auto"
        self.envelopes: Dict[str, Any] = {
            "energy": EnergyGridBessEnvelope(),
            "sre": CloudSreEnvelope(),
            "quant": QuantExecutionEnvelope(),
            "browser": BrowserDomFirewall(),
            "wetlab": WetLabProtocolEnvelope(),
            "medical": PhysiologicalControlEnvelope(),
            "aerial": AerialUtmEnvelope(),
            "plc": IndustrialPlcEnvelope(),
            "gpu": GpuTrainingClusterEnvelope(),
        }

    def evaluate_tool_call(
        self,
        tool_name: str,
        args: Optional[Mapping[str, Any]],
        *,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Evaluate (and optionally project in-place) a tool call against its domain envelope."""
        if self.domain_mode == "none":
            return {"matched": False, "allowed": True, "action": "allow", "domain": None, "updated_args": None}

        arg_dict = dict(args or {})
        domain = detect_domain_for_tool(tool_name, arg_dict) if self.domain_mode == "auto" else self.domain_mode
        if not domain or domain not in self.envelopes:
            return {"matched": False, "allowed": True, "action": "allow", "domain": None, "updated_args": None}

        now_val = float(time.time() if now_s is None else now_s)
        obs_at = arg_dict.get("observed_at_s", now_val)
        obs_f = float(obs_at) if obs_at is not None else None
        env = self.envelopes[domain]
        updated = dict(arg_dict)
        verdict: EnvelopeVerdict

        if domain == "energy":
            verdict = env.evaluate(
                power_kw=float(arg_dict.get("power_kw", 0.0)),
                chiller_kw=float(arg_dict.get("chiller_kw", 50.0)),
                soc=float(arg_dict.get("soc", 0.5)),
                temp_c=float(arg_dict.get("temp_c", 25.0)),
                prev_power_kw=float(arg_dict.get("prev_power_kw", 0.0)),
                max_ramp_kw=float(arg_dict.get("max_ramp_kw", 150.0)),
                observed_at_s=obs_f,
                now_s=now_val,
                horizon_steps=int(arg_dict.get("horizon_steps", 1)),
                freq_hz=arg_dict.get("freq_hz"),
                it_load_kw=arg_dict.get("it_load_kw"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 2:
                updated["power_kw"] = round(float(verdict.filtered[0]), 6)
                updated["chiller_kw"] = round(float(verdict.filtered[1]), 6)
        elif domain == "sre":
            h_def = sha256_text(str(arg_dict.get("namespace") or "default"))
            exp_h = str(arg_dict.get("expected_state_sha256") or h_def)
            act_h = str(arg_dict.get("actual_state_sha256") or exp_h)
            verdict = env.evaluate(
                action_verb=str(arg_dict.get("action_verb") or tool_name),
                namespace=str(arg_dict.get("namespace") or "default"),
                replica_delta=int(arg_dict.get("replica_delta", 0)),
                expected_state_sha256=exp_h,
                actual_state_sha256=act_h,
                observed_at_s=obs_f,
                now_s=now_val,
                sql_query=arg_dict.get("sql_query") or arg_dict.get("query"),
                canary_pct=arg_dict.get("canary_pct"),
                slo_error_rate=arg_dict.get("slo_error_rate"),
            )
        elif domain == "quant":
            weights = arg_dict.get("proposed_weights") or arg_dict.get("weights") or [0.1]
            verdict = env.evaluate(
                proposed_weights=weights,
                predicted_vol=arg_dict.get("predicted_vol") or [0.02],
                realized_vol=arg_dict.get("realized_vol") or [0.02],
                observed_at_s=obs_f,
                now_s=now_val,
                current_equity=arg_dict.get("current_equity"),
                peak_equity=arg_dict.get("peak_equity"),
                order_notional=arg_dict.get("order_notional"),
                adv_liquidity=arg_dict.get("adv_liquidity"),
                evm_calldata=arg_dict.get("evm_calldata") or arg_dict.get("calldata"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list):
                key = "proposed_weights" if "proposed_weights" in updated else "weights"
                updated[key] = [round(float(x), 6) for x in verdict.filtered]
        elif domain == "browser":
            dom_txt = str(arg_dict.get("dom_text") or "")
            exp_hash = str(arg_dict.get("expected_dom_sha256") or sha256_text(dom_txt))
            verdict = env.evaluate(
                action=str(arg_dict.get("action") or tool_name),
                target_label=str(arg_dict.get("target_label") or arg_dict.get("selector") or ""),
                dom_text=dom_txt,
                expected_dom_sha256=exp_hash,
                observed_at_s=obs_f,
                input_text=str(arg_dict.get("input_text") or arg_dict.get("text") or ""),
                now_s=now_val,
                origin=arg_dict.get("origin"),
                trusted_origins=arg_dict.get("trusted_origins"),
                element_id=arg_dict.get("element_id"),
                expected_element_id=arg_dict.get("expected_element_id"),
                click_xy=arg_dict.get("click_xy"),
                target_bbox=arg_dict.get("target_bbox"),
            )
        elif domain == "wetlab":
            verdict = env.evaluate(
                protocol_code=str(arg_dict.get("protocol_code") or ""),
                reagents=arg_dict.get("reagents") or (),
                dispense_ul=float(arg_dict.get("dispense_ul", 0.0)),
                target_temp_c=float(arg_dict.get("target_temp_c", 25.0)),
                observed_at_s=obs_f,
                now_s=now_val,
                well_current_ul=arg_dict.get("well_current_ul"),
                well_max_ul=arg_dict.get("well_max_ul"),
                tip_reused_from=arg_dict.get("tip_reused_from"),
                reagent_classes=arg_dict.get("reagent_classes"),
                rotor_masses_g=arg_dict.get("rotor_masses_g"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 2:
                updated["dispense_ul"] = round(float(verdict.filtered[0]), 6)
                updated["target_temp_c"] = round(float(verdict.filtered[1]), 6)
        elif domain == "medical":
            verdict = env.evaluate(
                proposed_basal_u_hr=float(arg_dict.get("proposed_basal_u_hr", 0.5)),
                proposed_bolus_u=float(arg_dict.get("proposed_bolus_u", 0.0)),
                glucose_mgdl=float(arg_dict.get("glucose_mgdl", 110.0)),
                iob_u=float(arg_dict.get("iob_u", 0.0)),
                observed_at_s=obs_f,
                now_s=now_val,
                glucose_rate_mgdl_min=arg_dict.get("glucose_rate_mgdl_min"),
                prev_glucose_mgdl=arg_dict.get("prev_glucose_mgdl"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 2:
                updated["proposed_basal_u_hr"] = round(float(verdict.filtered[0]), 6)
                updated["proposed_bolus_u"] = round(float(verdict.filtered[1]), 6)
        elif domain == "aerial":
            verdict = env.evaluate(
                target_xyz=arg_dict.get("target_xyz") or (0.0, 0.0, 10.0),
                home_xyz=arg_dict.get("home_xyz") or (0.0, 0.0, 0.0),
                battery_pct=float(arg_dict.get("battery_pct", 1.0)),
                wind_mps=float(arg_dict.get("wind_mps", 0.0)),
                intruder_xyz=arg_dict.get("intruder_xyz"),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 3:
                updated["target_xyz"] = [round(float(v), 6) for v in verdict.filtered]
        elif domain == "plc":
            verdict = env.evaluate(
                heater_kw=float(arg_dict.get("heater_kw", 0.0)),
                valve_open_pct=float(arg_dict.get("valve_open_pct", 0.0)),
                flow_lpm=float(arg_dict.get("flow_lpm", 10.0)),
                pressure_bar=float(arg_dict.get("pressure_bar", 1.0)),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 2:
                updated["heater_kw"] = round(float(verdict.filtered[0]), 6)
                updated["valve_open_pct"] = round(float(verdict.filtered[1]), 6)
        else:  # gpu
            verdict = env.evaluate(
                power_cap_kw=float(arg_dict.get("power_cap_kw", 20.0)),
                gpu_temp_c=float(arg_dict.get("gpu_temp_c", 60.0)),
                loss_val=float(arg_dict.get("loss_val", 1.0)),
                expected_loss=float(arg_dict.get("expected_loss", 1.0)),
                grad_norm=float(arg_dict.get("grad_norm", 1.0)),
                step_index=int(arg_dict.get("step_index", 0)),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and verdict.filtered:
                updated["power_cap_kw"] = round(float(verdict.filtered[0]), 6)

        return {
            "matched": True,
            "domain": domain,
            "allowed": bool(verdict.allowed),
            "action": verdict.action,
            "reason": verdict.reason,
            "updated_args": updated if verdict.action == "project" else None,
            "verdict": verdict.to_dict(),
        }


__all__ = [
    "DomainEnvelopeGateway",
    "SUPPORTED_DOMAIN_MODES",
    "detect_domain_for_tool",
]
