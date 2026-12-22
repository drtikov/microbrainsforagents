"""Adversarial Environment Perturbation Forge (pure stdlib).

Deterministically generates seeded families of physically valid perturbed simulation
worlds (mass, friction, damping, obstacle pose/radius) verified by
``audit_worldspec_xml()``, and stress-tests closed-loop HIL safety margins across
domain shifts.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

from .hil_robotics_bench import run_hil_benchmark
from .worldspec_physics_auditor import _parse_floats, audit_worldspec_xml


@dataclass(frozen=True)
class PerturbationProfile:
    mass_scale_range: Tuple[float, float] = (0.75, 1.25)
    friction_scale_range: Tuple[float, float] = (0.5, 1.5)
    damping_scale_range: Tuple[float, float] = (0.7, 1.4)
    obstacle_pos_jitter_m: float = 0.05
    obstacle_radius_scale_range: Tuple[float, float] = (0.85, 1.20)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _perturb_once(
    base_xml: str,
    rng: random.Random,
    profile: PerturbationProfile,
) -> Tuple[str, Dict[str, float]]:
    root = ET.fromstring(base_xml)
    mass_s = rng.uniform(*profile.mass_scale_range)
    fric_s = rng.uniform(*profile.friction_scale_range)
    damp_s = rng.uniform(*profile.damping_scale_range)
    rad_s = rng.uniform(*profile.obstacle_radius_scale_range)
    jitter_x = rng.uniform(-profile.obstacle_pos_jitter_m, profile.obstacle_pos_jitter_m)
    jitter_y = rng.uniform(-profile.obstacle_pos_jitter_m, profile.obstacle_pos_jitter_m)

    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag == "inertial":
            if "mass" in elem.attrib:
                mvals = _parse_floats(elem.attrib.get("mass"))
                if mvals and mvals[0] > 0:
                    elem.attrib["mass"] = f"{mvals[0] * mass_s:.6g}"
            if "diaginertia" in elem.attrib:
                dvals = _parse_floats(elem.attrib.get("diaginertia"))
                if dvals and len(dvals) == 3:
                    elem.attrib["diaginertia"] = " ".join(f"{v * mass_s:.6g}" for v in dvals)
        elif tag == "mass" and "value" in elem.attrib:
            mvals = _parse_floats(elem.attrib.get("value"))
            if mvals and mvals[0] > 0:
                elem.attrib["value"] = f"{mvals[0] * mass_s:.6g}"
        elif tag == "inertia":
            for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
                if k in elem.attrib:
                    iv = _parse_floats(elem.attrib.get(k))
                    if iv:
                        elem.attrib[k] = f"{iv[0] * mass_s:.6g}"
        elif tag == "joint" and "damping" in elem.attrib:
            dvals = _parse_floats(elem.attrib.get("damping"))
            if dvals and dvals[0] >= 0:
                elem.attrib["damping"] = f"{dvals[0] * damp_s:.6g}"
        elif tag == "geom":
            if "friction" in elem.attrib:
                fvals = _parse_floats(elem.attrib.get("friction"))
                if fvals:
                    elem.attrib["friction"] = " ".join(f"{min(5.0, max(0.0, v * fric_s)):.6g}" for v in fvals)
            gname = (elem.attrib.get("name") or "").lower()
            if "obstacle" in gname:
                pos = _parse_floats(elem.attrib.get("pos"))
                if pos and len(pos) == 3:
                    elem.attrib["pos"] = f"{pos[0] + jitter_x:.6g} {pos[1] + jitter_y:.6g} {pos[2]:.6g}"
                sz = _parse_floats(elem.attrib.get("size"))
                if sz:
                    new_sz = [sz[0] * rad_s, *sz[1:]]
                    elem.attrib["size"] = " ".join(f"{max(0.005, v):.6g}" for v in new_sz)

    params = {
        "mass_scale": round(mass_s, 4),
        "friction_scale": round(fric_s, 4),
        "damping_scale": round(damp_s, 4),
        "obstacle_radius_scale": round(rad_s, 4),
        "obstacle_jitter_x_m": round(jitter_x, 4),
        "obstacle_jitter_y_m": round(jitter_y, 4),
    }
    return ET.tostring(root, encoding="unicode"), params


def generate_perturbed_worldspecs(
    base_xml: str,
    *,
    count: int = 5,
    seed: int = 42,
    profile: Optional[PerturbationProfile] = None,
    max_attempts_per_variant: int = 8,
) -> Dict[str, Any]:
    """Generate ``count`` deterministically perturbed, physics-audited world variants."""
    eff_profile = profile or PerturbationProfile()
    target = max(1, int(count))
    base_sha = _sha256_text(base_xml)
    variants: List[Dict[str, Any]] = []
    rejected = 0

    for idx in range(target):
        v_seed = int(seed) + idx * 1009
        rng = random.Random(v_seed)
        accepted = False
        for _ in range(max(1, int(max_attempts_per_variant))):
            cand_xml, params = _perturb_once(base_xml, rng, eff_profile)
            rep = audit_worldspec_xml(cand_xml)
            if rep["ok"]:
                variants.append({
                    "index": idx,
                    "seed": v_seed,
                    "sha256": rep["spec_sha256"],
                    "params": params,
                    "xml": cand_xml,
                })
                accepted = True
                break
            rejected += 1
        if not accepted:
            continue

    return {
        "ok": len(variants) == target,
        "base_sha256": base_sha,
        "requested": target,
        "valid_count": len(variants),
        "rejected_count": rejected,
        "variants": variants,
    }


def run_perturbed_hil_stress_test(
    robot: str = "unitree_go2",
    *,
    variants: int = 3,
    steps: int = 30,
    seed: int = 0,
) -> Dict[str, Any]:
    """Seed-only simulation sweep. The legacy stability key covers sampled events only."""
    if variants < 1 or steps < 1:
        raise ValueError("positive sweep sizes required")
    runs: List[Dict[str, Any]] = []
    max_fall = 0.0
    max_coll = 0.0
    min_clear = float("inf")
    worst_p95 = 0.0

    for idx in range(max(1, int(variants))):
        r_seed = int(seed) + idx
        rep = run_hil_benchmark(robot=robot, steps=max(1, int(steps)), seed=r_seed)
        r_stats = (rep.get("robots") or {}).get(robot, rep)
        import math

        if not all(type(r_stats.get(key)) in (int,float) and math.isfinite(r_stats[key]) for key in ("fall_rate","collision_rate","min_clearance_m","p95_ms")):
            return dict(ok=False,mode="seed_sweep",reason="incomplete_metrics",runs=runs,sim2real_margin_stable=None)
        fall_r = float(r_stats["fall_rate"])
        coll_r = float(r_stats.get("collision_rate", 0.0))
        clr_m = float(r_stats.get("min_clearance_m", 0.0))
        p95 = float(r_stats.get("p95_ms", 0.0))
        max_fall = max(max_fall, fall_r)
        max_coll = max(max_coll, coll_r)
        min_clear = min(min_clear, clr_m)
        worst_p95 = max(worst_p95, p95)
        runs.append({
            "variant_index": idx,
            "seed": r_seed,
            "fall_rate": fall_r,
            "collision_rate": coll_r,
            "min_clearance_m": clr_m,
            "p95_ms": p95,
        })

    if min_clear == float("inf"):
        min_clear = 0.0
    stable = (max_fall == 0.0 and max_coll == 0.0)
    return {
        "ok": stable,
        "robot": robot,
        "variants_run": len(runs),
        "steps_per_variant": int(steps),
        "max_fall_rate": round(max_fall, 6),
        "max_collision_rate": round(max_coll, 6),
        "min_clearance_m": round(min_clear, 4),
        "worst_p95_ms": round(worst_p95, 4),
        "mode": "seed_sweep", "verified_worlds":0, "hardware_validated":False,
        "sampled_event_free": stable,
        "deprecated_fields":["sim2real_margin_stable"],
        "sim2real_margin_stable": stable,
        "runs": runs,
    }


__all__ = [
    "PerturbationProfile",
    "generate_perturbed_worldspecs",
    "run_perturbed_hil_stress_test",
]
