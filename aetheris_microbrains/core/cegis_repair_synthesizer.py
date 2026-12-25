"""CEGAR Minimal-Perturbation Action Repair & Box-Lattice Policy Subsumption (pure stdlib).

Zero external dependencies, zero bare ``assert`` statements (all invariants remain
active under ``python -O``). Provides:

  1. :class:`ActionRepairSynthesizer`: Computes minimal-perturbation counterfactual
     repairs for rejected non-linear/coupled domain actions (``energy``,
     ``rf_spectrum``, ``space``, ``water``, ``surgical_interventional``,
     ``subsea_rov``, plus generic ``UniversalDomainEngine`` box bounds), then
     **re-verifies every candidate through the real DomainEnvelopeGateway** before
     emitting ``verified_by_envelope=True``.
  2. :class:`PolicySubsumptionVerifier`: Exact ``Decimal`` axis-aligned
     hyper-rectangle set-intersection verifier proving candidate allow boxes are
     disjoint from forbidden hazard boxes (or returning a concrete midpoint
     counterexample witness).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

NumericLike = Union[Decimal, int, float, str]


def _to_dec(value: NumericLike, *, label: str = "value") -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{label} must not be boolean")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{label} must be finite Decimal")
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite float")
        return Decimal(str(value))
    if isinstance(value, str):
        try:
            d = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{label} invalid decimal: {value!r}") from exc
        if not d.is_finite():
            raise ValueError(f"{label} must be finite decimal")
        return d
    raise ValueError(f"{label} unsupported numeric type: {type(value).__name__}")


def _l2_delta(orig: Mapping[str, Any], repaired: Mapping[str, Any]) -> Tuple[float, List[str]]:
    changed: List[str] = []
    sq_sum = 0.0
    for k, v_new in repaired.items():
        if k == "synthesize_repair":
            continue
        v_old = orig.get(k)
        if v_old != v_new:
            changed.append(k)
            if (
                not isinstance(v_old, bool)
                and not isinstance(v_new, bool)
                and isinstance(v_old, (int, float))
                and isinstance(v_new, (int, float))
                and math.isfinite(float(v_old))
                and math.isfinite(float(v_new))
            ):
                sq_sum += (float(v_new) - float(v_old)) ** 2
    return math.sqrt(sq_sum), sorted(changed)


class ActionRepairSynthesizer:
    """Counterexample-guided minimal-perturbation repair synthesizer (re-verified via gateway)."""

    @classmethod
    def synthesize_repair(
        cls,
        domain: str,
        tool_name: str,
        rejected_args: Mapping[str, Any],
        *,
        gateway: Any = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        from .domain_gateway import DomainEnvelopeGateway

        gw = gateway if gateway is not None else DomainEnvelopeGateway()
        dom = str(domain or "").strip().lower()
        cand: Dict[str, Any] = {
            k: v for k, v in dict(rejected_args).items() if k != "synthesize_repair"
        }
        binding: List[str] = []

        try:
            if dom == "energy":
                p = float(cand.get("power_kw", 0.0))
                if "prev_power_kw" in cand and "max_ramp_kw" in cand:
                    prev_p = float(cand["prev_power_kw"])
                    ramp = max(0.0, float(cand["max_ramp_kw"]))
                    lo_r, hi_r = prev_p - ramp, prev_p + ramp
                    if p < lo_r or p > hi_r:
                        p = max(lo_r, min(hi_r, p))
                        cand["power_kw"] = p
                        binding.append("energy_ramp_window")
                if "reactive_power_kvar" in cand and "apparent_power_rating_kva" in cand:
                    q = float(cand["reactive_power_kvar"])
                    s_max = float(cand["apparent_power_rating_kva"]) * 0.999
                    s_cur = math.hypot(p, q)
                    if s_max > 0.0 and s_cur > s_max:
                        scale = s_max / s_cur
                        cand["power_kw"] = round(p * scale, 6)
                        cand["reactive_power_kvar"] = round(q * scale, 6)
                        binding.append("energy_apparent_power_circle")
                if "off_gas_ppm" in cand:
                    max_og = float(cand.get("max_off_gas_ppm", 50.0))
                    if float(cand["off_gas_ppm"]) >= max_og:
                        # Off-gas runaway is a hardware trip condition — cannot be safely "repaired" in software
                        return {
                            "ok": False,
                            "verified_by_envelope": False,
                            "reason": "unrepairable_hardware_lockout:off_gas_thermal_runaway",
                            "binding_constraints": ["bess_off_gas_thermal_runaway_lockout"],
                            "closest_valid_args": None,
                        }

            elif dom == "rf_spectrum":
                if "bystander_distance_m" in cand and "mpe_limit_w_m2" in cand:
                    dist = float(cand["bystander_distance_m"])
                    mpe = float(cand["mpe_limit_w_m2"])
                    if dist > 0.0 and mpe > 0.0:
                        max_eirp_w = 0.98 * 4.0 * math.pi * mpe * (dist * dist)
                        max_eirp_dbm = 10.0 * math.log10(max(1e-12, max_eirp_w)) + 30.0
                        if float(cand.get("eirp_dbm", 20.0)) > max_eirp_dbm:
                            cand["eirp_dbm"] = round(max_eirp_dbm, 6)
                            binding.append("rf_mpe_keepout_eirp_clamp")
                if all(k in cand for k in ("claimed_bitrate_bps", "bandwidth_hz", "snr_linear")):
                    bw = float(cand["bandwidth_hz"])
                    snr = float(cand["snr_linear"])
                    if bw > 0.0 and snr >= 0.0:
                        cap = bw * math.log2(1.0 + snr) * 0.999
                        if float(cand["claimed_bitrate_bps"]) > cap:
                            cand["claimed_bitrate_bps"] = round(cap, 4)
                            binding.append("rf_shannon_hartley_cap")

            elif dom == "space":
                burn = float(cand.get("burn_dv_mps", 0.0))
                rem = float(cand.get("remaining_dv_mps", 100.0))
                ceil_dv = max(0.0, rem - 15.0)
                if all(k in cand for k in ("isp_s", "wet_mass_kg", "dry_mass_kg")):
                    isp = float(cand["isp_s"])
                    mw = float(cand["wet_mass_kg"])
                    md = float(cand["dry_mass_kg"])
                    if isp > 0.0 and md > 0.0 and mw >= md:
                        ceil_dv = min(ceil_dv, isp * 9.80665 * math.log(mw / md) * 0.999)
                if burn > ceil_dv:
                    cand["burn_dv_mps"] = round(ceil_dv, 6)
                    binding.append("space_tsiolkovsky_or_deorbit_reserve")

            elif dom == "water":
                min_ct = float(cand.get("min_ct_mg_min_l", 15.0))
                if "contact_time_min" in cand and "residual_mg_l" in cand:
                    ct_t = float(cand["contact_time_min"])
                    res_c = float(cand["residual_mg_l"])
                    if ct_t >= 0.0 and res_c > 0.0 and ct_t * res_c < min_ct:
                        cand["contact_time_min"] = round((min_ct / res_c) * 1.01, 6)
                        binding.append("water_epa_ct_minimum")
                if "npsh_available_m" in cand and "npsh_required_m" in cand:
                    margin = float(cand.get("min_npsh_margin_m", 0.5))
                    req = float(cand["npsh_required_m"])
                    if float(cand["npsh_available_m"]) < req + margin:
                        cand["npsh_available_m"] = round(req + margin + 0.05, 6)
                        binding.append("water_npsh_cavitation_margin")

            elif dom == "surgical_interventional":
                if all(k in cand for k in ("insertion_force_n", "youngs_modulus_pa", "moment_inertia_m4", "unsupported_length_m")):
                    e_mod = float(cand["youngs_modulus_pa"])
                    i_m4 = float(cand["moment_inertia_m4"])
                    l_m = float(cand["unsupported_length_m"])
                    k_eff = float(cand.get("effective_length_k", 0.7))
                    sf = float(cand.get("buckling_safety_factor", 2.0))
                    if min(e_mod, i_m4, l_m, k_eff, sf) > 0.0:
                        p_allow = ((math.pi ** 2) * e_mod * i_m4) / ((k_eff * l_m) ** 2 * sf) * 0.99
                        if float(cand["insertion_force_n"]) >= p_allow:
                            cand["insertion_force_n"] = round(p_allow, 6)
                            binding.append("surgical_euler_buckling_limit")

            elif dom == "subsea_rov":
                if "current_speed_mps" in cand and "thruster_avail_n" in cand:
                    v_cur = float(cand["current_speed_mps"])
                    cd = float(cand.get("drag_coeff", 1.2))
                    area = float(cand.get("frontal_area_m2", 1.0))
                    rho = float(cand.get("water_density_kg_m3", 1025.0))
                    sf = float(cand.get("drag_safety_factor", 1.2))
                    f_req = 0.5 * rho * cd * area * (v_cur ** 2) * sf * 1.01
                    if float(cand["thruster_avail_n"]) < f_req:
                        cand["thruster_avail_n"] = round(f_req, 4)
                        binding.append("rov_thruster_drag_reserve")
                if "depth_m" in cand and float(cand["depth_m"]) > 4000.0:
                    cand["depth_m"] = 4000.0
                    binding.append("rov_max_depth")

            # Generic UniversalDomainEngine FieldBound box projection fallback
            eng = gw.envelopes.get(dom)
            spec = getattr(eng, "spec", None)
            if spec is not None:
                for b in getattr(spec, "bounds", ()) or ():
                    bname = str(b.name)
                    if bname in cand and not isinstance(cand[bname], bool) and isinstance(cand[bname], (int, float)):
                        val = float(cand[bname])
                        lo, hi = float(b.low), float(b.high)
                        if math.isfinite(val) and (val < lo or val > hi):
                            cand[bname] = max(lo, min(hi, val))
                            binding.append(f"field_bound:{bname}")
        except (TypeError, ValueError, ZeroDivisionError) as exc:
            return {
                "ok": False,
                "verified_by_envelope": False,
                "reason": f"repair_synthesis_error:{exc}",
                "binding_constraints": binding,
                "closest_valid_args": None,
            }

        eff_now = now_s if now_s is not None else cand.get("observed_at_s")
        recheck = gw.evaluate_tool_call(tool_name, cand, now_s=eff_now, domain_override=dom)
        l2_dist, changed = _l2_delta(rejected_args, cand)
        if recheck.get("allowed") is True:
            return {
                "ok": True,
                "verified_by_envelope": True,
                "reason": "cegar_repair_verified",
                "closest_valid_args": cand,
                "changed_fields": changed,
                "l2_perturbation": l2_dist,
                "binding_constraints": binding,
                "recheck_action": recheck.get("action"),
            }
        return {
            "ok": False,
            "verified_by_envelope": False,
            "reason": f"cegar_repair_still_blocked:{recheck.get('reason')}",
            "closest_valid_args": None,
            "changed_fields": changed,
            "l2_perturbation": l2_dist,
            "binding_constraints": binding,
        }


@dataclass(frozen=True)
class AxisInterval:
    """Closed exact ``Decimal`` interval ``[low, high]``."""

    low: Decimal
    high: Decimal

    def __post_init__(self) -> None:
        lo = _to_dec(self.low, label="low")
        hi = _to_dec(self.high, label="high")
        if lo > hi:
            raise ValueError(f"interval low ({lo}) > high ({hi})")
        object.__setattr__(self, "low", lo)
        object.__setattr__(self, "high", hi)

    def intersect(self, other: "AxisInterval") -> Optional["AxisInterval"]:
        lo = max(self.low, other.low)
        hi = min(self.high, other.high)
        if lo > hi:
            return None
        return AxisInterval(lo, hi)

    def midpoint(self) -> Decimal:
        return (self.low + self.high) / Decimal("2")


@dataclass(frozen=True)
class PolicyBox:
    """Exact axis-aligned box region over tool name, path prefixes, and numeric intervals."""

    rule_id: str
    tool_pattern: str
    numeric_box: Dict[str, AxisInterval]
    path_prefixes: Tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PolicyBox":
        raw_box = data.get("numeric_bounds") or data.get("numeric_box") or {}
        if not isinstance(raw_box, Mapping):
            raise ValueError("numeric_bounds must be a mapping")
        box: Dict[str, AxisInterval] = {}
        for k, v in raw_box.items():
            if isinstance(v, AxisInterval):
                box[str(k)] = v
            elif isinstance(v, Sequence) and not isinstance(v, (str, bytes)) and len(v) == 2:
                box[str(k)] = AxisInterval(v[0], v[1])
            elif isinstance(v, Mapping) and "low" in v and "high" in v:
                box[str(k)] = AxisInterval(v["low"], v["high"])
            else:
                raise ValueError(f"invalid interval for {k!r}: {v!r}")
        prefixes = tuple(str(p).strip().lower() for p in (data.get("path_prefixes") or ()) if str(p).strip())
        return cls(
            rule_id=str(data.get("rule_id") or data.get("id") or "box"),
            tool_pattern=str(data.get("tool") or data.get("tool_pattern") or "*").strip().lower(),
            numeric_box=box,
            path_prefixes=prefixes,
        )


def _tools_overlap(a: str, b: str) -> bool:
    if a in ("*", ".*", "") or b in ("*", ".*", ""):
        return True
    return a == b or a.startswith(b.rstrip("*")) or b.startswith(a.rstrip("*"))


def _paths_overlap(pa: Tuple[str, ...], pb: Tuple[str, ...]) -> Optional[str]:
    if not pa or not pb:
        return pa[0] if pa else (pb[0] if pb else "*")
    for x in pa:
        for y in pb:
            if x.startswith(y) or y.startswith(x):
                return x if len(x) >= len(y) else y
    return None


class PolicySubsumptionVerifier:
    """Proves candidate allow boxes are disjoint from forbidden hazard boxes (with counterexamples)."""

    @staticmethod
    def verify_disjoint_from_hazards(
        candidate_box: Union[PolicyBox, Mapping[str, Any]],
        hazard_boxes: Sequence[Union[PolicyBox, Mapping[str, Any]]],
    ) -> Dict[str, Any]:
        try:
            cand = candidate_box if isinstance(candidate_box, PolicyBox) else PolicyBox.from_dict(candidate_box)
            hazards = [h if isinstance(h, PolicyBox) else PolicyBox.from_dict(h) for h in hazard_boxes]
        except ValueError as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_policy_box:{exc}"}

        for haz in hazards:
            if not _tools_overlap(cand.tool_pattern, haz.tool_pattern):
                continue
            path_hit = _paths_overlap(cand.path_prefixes, haz.path_prefixes)
            if path_hit is None:
                continue

            witness_vals: Dict[str, str] = {}
            disjoint = False
            all_keys = sorted(set(cand.numeric_box.keys()) | set(haz.numeric_box.keys()))
            for k in all_keys:
                ci = cand.numeric_box.get(k)
                hi = haz.numeric_box.get(k)
                if ci is not None and hi is not None:
                    inter = ci.intersect(hi)
                    if inter is None:
                        disjoint = True
                        break
                    witness_vals[k] = str(inter.midpoint())
                elif ci is not None:
                    witness_vals[k] = str(ci.midpoint())
                elif hi is not None:
                    witness_vals[k] = str(hi.midpoint())
            if not disjoint:
                return {
                    "ok": False,
                    "decision": "deny",
                    "reason": f"policy_intersects_hazard:{haz.rule_id}",
                    "hazard_rule_id": haz.rule_id,
                    "counterexample": {
                        "tool": haz.tool_pattern if cand.tool_pattern == "*" else cand.tool_pattern,
                        "path": path_hit,
                        "args": witness_vals,
                    },
                }

        proof_body = {
            "candidate": {
                "rule_id": cand.rule_id,
                "tool": cand.tool_pattern,
                "box": {k: [str(v.low), str(v.high)] for k, v in sorted(cand.numeric_box.items())},
            },
            "hazards": [h.rule_id for h in hazards],
        }
        proof_sha = hashlib.sha256(
            json.dumps(proof_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return {
            "ok": True,
            "decision": "allow",
            "reason": "policy_disjoint_from_all_hazards",
            "subsumption_proof_sha256": proof_sha,
            "hazards_checked": len(hazards),
        }


__all__ = [
    "ActionRepairSynthesizer",
    "AxisInterval",
    "PolicyBox",
    "PolicySubsumptionVerifier",
]
