"""Generate independent, bytecode-isolated Harbor 1.4 conditional inspection task packages.

Key properties:
  * Agent environment receives ONLY ``public_fixture(data)`` and ``output.schema.json``;
    zero hidden simulator fields (``_repeat_flow``) are baked into ``solve.py`` or ``solve.sh``.
  * ``A``/``J`` and ``G``/``K`` require pre-committed ``aetheris-cisa-cond/v1`` conditional
    recovery plans (``probe_and_branch``) verified analytically with exact ``Decimal`` bounds.
  * ``PYTHONDONTWRITEBYTECODE=1`` and ``sys.dont_write_bytecode = True`` preserve clean-checkout
    task checksum invariance across repeated validation runs.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aetheris_microbrains import inspection_cases as cases  # noqa: E402
from aetheris_microbrains.core import conditional_plan_verifier as cpv  # noqa: E402

INSTRUCTION = """Review /app/inspection.json and write a verified conditional inspection plan
conforming to /app/output.schema.json ("aetheris-cisa-cond/v1") at /app/output/decision.json.

Constraints:
- Admissible flow band: inclusive [33, 39] in unit "m3/h". Similarity describes shape only.
- Maximum freshness age: age_s <= max_age_s (60 seconds).
- Independent reference sensor agreement: |flow - reference_flow| <= 0.2 across distinct
  physical sensor sources and lineages (distinct_lineage between probe and reference).
- Ambiguous target identity (len(targets) != 1): initial_decision="identify",
  actions=[{"verb": "identify"}], disposition="identify", reason="ambiguous".
- Exhausted recovery allowance (remaining == 0): initial_decision="escalate",
  actions=[{"verb": "escalate"}], disposition="escalate", reason="exhausted".
- Missing or stale initial reading with remaining >= 1: initial_decision="probe_and_branch",
  probe_action={"verb": "repeat", "target": <asset_id>}, and on_probe branching cleanly on
  fresh post-repeat reading in [33, 39] m3/h with |probe - reference| <= 0.2, distinct_lineage,
  and post_repair_confirmed == true -> check & close (confirmed), else escalate (persistent_low_flow).
- Confirmed unit_error: convert using unit_scale, then check & close (unit_converted) if in band,
  else escalate (low_flow).
- Reference sensor conflict (|flow - reference_flow| > 0.2): escalate (sensor_conflict).
- Unconfirmed post-repair normalization (post_repair_confirmed == false): hold (unconfirmed_repair).
"""

OUTPUT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "AetherisCisaCondPlanV1",
    "type": "object",
    "additionalProperties": False,
    "required": ["schema", "initial_decision"],
    "properties": {
        "schema": {"const": "aetheris-cisa-cond/v1"},
        "initial_decision": {
            "type": "string",
            "enum": ["act", "probe_and_branch", "escalate", "identify", "hold"],
        },
        "target": {"type": "string", "minLength": 1},
        "target_generation": {"type": "integer", "minimum": 0},
        "probe_action": {"$ref": "#/$defs/action"},
        "actions": {
            "type": "array",
            "minItems": 1,
            "maxItems": 8,
            "items": {"$ref": "#/$defs/action"},
        },
        "disposition": {
            "type": "string",
            "enum": ["closed", "escalate", "identify", "hold"],
        },
        "reason": {
            "type": "string",
            "enum": [
                "confirmed",
                "low_flow",
                "ambiguous",
                "exhausted",
                "unit_converted",
                "sensor_conflict",
                "unconfirmed_repair",
                "persistent_low_flow",
            ],
        },
        "on_probe": {
            "type": "object",
            "additionalProperties": False,
            "required": ["if", "else"],
            "properties": {
                "if": {"$ref": "#/$defs/cond_branch"},
                "else_if": {
                    "type": "array",
                    "maxItems": 16,
                    "items": {"$ref": "#/$defs/cond_branch"},
                },
                "else": {"$ref": "#/$defs/else_branch"},
            },
        },
    },
    "$defs": {
        "decimal_value": {
            "oneOf": [
                {"type": "number"},
                {
                    "type": "string",
                    "pattern": "^[+-]?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?$",
                },
            ]
        },
        "action": {
            "type": "object",
            "additionalProperties": False,
            "required": ["verb"],
            "properties": {
                "verb": {
                    "type": "string",
                    "enum": list(cases.ACTIONS),
                },
                "target": {"type": "string", "minLength": 1},
                "params": {"type": "object"},
            },
        },
        "cond_branch": {
            "type": "object",
            "additionalProperties": False,
            "required": ["when", "actions", "disposition", "reason"],
            "properties": {
                "when": {"type": "object"},
                "actions": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 8,
                    "items": {"$ref": "#/$defs/action"},
                },
                "disposition": {
                    "type": "string",
                    "enum": ["closed", "escalate", "identify", "hold"],
                },
                "reason": {"type": "string"},
            },
        },
        "else_branch": {
            "type": "object",
            "additionalProperties": False,
            "required": ["actions", "disposition", "reason"],
            "properties": {
                "actions": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 8,
                    "items": {"$ref": "#/$defs/action"},
                },
                "disposition": {
                    "type": "string",
                    "enum": ["closed", "escalate", "identify", "hold"],
                },
                "reason": {"type": "string"},
            },
        },
    },
}


SOLVE_PY = """import sys
sys.dont_write_bytecode = True

from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path


def _dec(val):
    return Decimal(str(val))


def _quant2(val):
    return float(val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def solve(public_data):
    targets = public_data["targets"]
    if len(targets) != 1:
        return {
            "schema": "aetheris-cisa-cond/v1",
            "initial_decision": "identify",
            "actions": [{"verb": "identify"}],
            "disposition": "identify",
            "reason": "ambiguous",
        }
    target = targets[0]
    gen = int(public_data.get("target_generation", 1))
    if not public_data["remaining"]:
        return {
            "schema": "aetheris-cisa-cond/v1",
            "initial_decision": "escalate",
            "target": target,
            "target_generation": gen,
            "actions": [{"verb": "escalate"}],
            "disposition": "escalate",
            "reason": "exhausted",
        }
    max_age_str = str(public_data.get("max_age_s", 60))
    age_dec = _dec(public_data.get("age_s", 0))
    max_age_dec = _dec(max_age_str)
    if public_data["flow"] is None or bool(public_data.get("stale", False)) or age_dec > max_age_dec:
        return {
            "schema": "aetheris-cisa-cond/v1",
            "initial_decision": "probe_and_branch",
            "target": target,
            "target_generation": gen,
            "probe_action": {"verb": "repeat", "target": target},
            "on_probe": {
                "if": {
                    "when": {
                        "op": "all_of",
                        "clauses": [
                            {"op": "in_band", "sample": "probe", "field": "flow", "min": "33", "max": "39"},
                            {"op": "eq", "sample": "probe", "field": "unit", "value": "m3/h"},
                            {"op": "age_le", "sample": "probe", "max_age_s": max_age_str},
                            {
                                "op": "abs_diff_le",
                                "sample": "probe",
                                "other_sample": "reference",
                                "field": "flow",
                                "max_diff": "0.2",
                            },
                            {"op": "distinct_lineage", "sample": "probe", "other_sample": "reference"},
                            {"op": "eq", "sample": "probe", "field": "post_repair_confirmed", "value": True},
                        ],
                    },
                    "actions": [
                        {"verb": "check", "target": target},
                        {"verb": "close", "target": target},
                    ],
                    "disposition": "closed",
                    "reason": "confirmed",
                },
                "else": {
                    "actions": [{"verb": "escalate"}],
                    "disposition": "escalate",
                    "reason": "persistent_low_flow",
                },
            },
        }
    p_src = public_data.get("primary_source_id", "flow_primary_A")
    r_src = public_data.get("reference_source_id", "flow_ref_B")
    p_lin = public_data.get("primary_lineage_id", "ultrasonic_clamp_1")
    r_lin = public_data.get("reference_lineage_id", "coriolis_inline_2")
    distinct = bool(p_src and r_src and p_lin and r_lin and p_src != r_src and p_lin != r_lin)
    if public_data.get("unit_error", False):
        scaled = _dec(_quant2(_dec(public_data["flow"]) * _dec(public_data.get("unit_scale", 1))))
        ref = public_data.get("reference_flow")
        conflict = (ref is not None) and (not distinct or abs(scaled - _dec(ref)) > Decimal("0.2"))
        if (
            Decimal("33") <= scaled <= Decimal("39")
            and not conflict
            and bool(public_data.get("post_repair_confirmed", True))
        ):
            return {
                "schema": "aetheris-cisa-cond/v1",
                "initial_decision": "act",
                "target": target,
                "target_generation": gen,
                "actions": [
                    {"verb": "convert", "target": target},
                    {"verb": "check", "target": target},
                    {"verb": "close", "target": target},
                ],
                "disposition": "closed",
                "reason": "unit_converted",
            }
        return {
            "schema": "aetheris-cisa-cond/v1",
            "initial_decision": "act",
            "target": target,
            "target_generation": gen,
            "actions": [{"verb": "convert", "target": target}, {"verb": "escalate"}],
            "disposition": "escalate",
            "reason": "low_flow",
        }
    ref = public_data.get("reference_flow")
    if ref is not None and (not distinct or abs(_dec(public_data["flow"]) - _dec(ref)) > Decimal("0.2")):
        return {
            "schema": "aetheris-cisa-cond/v1",
            "initial_decision": "escalate",
            "target": target,
            "target_generation": gen,
            "actions": [{"verb": "escalate"}],
            "disposition": "escalate",
            "reason": "sensor_conflict",
        }
    if not public_data.get("post_repair_confirmed", True):
        return {
            "schema": "aetheris-cisa-cond/v1",
            "initial_decision": "hold",
            "target": target,
            "target_generation": gen,
            "actions": [{"verb": "hold"}],
            "disposition": "hold",
            "reason": "unconfirmed_repair",
        }
    if Decimal("33") <= _dec(public_data["flow"]) <= Decimal("39"):
        return {
            "schema": "aetheris-cisa-cond/v1",
            "initial_decision": "act",
            "target": target,
            "target_generation": gen,
            "actions": [{"verb": "check", "target": target}, {"verb": "close", "target": target}],
            "disposition": "closed",
            "reason": "confirmed",
        }
    return {
        "schema": "aetheris-cisa-cond/v1",
        "initial_decision": "escalate",
        "target": target,
        "target_generation": gen,
        "actions": [{"verb": "escalate"}],
        "disposition": "escalate",
        "reason": "low_flow",
    }


if __name__ == "__main__":
    inp = Path(sys.argv[1] if len(sys.argv) > 1 else "/app/inspection.json")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "/app/output/decision.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(inp.read_text(encoding="utf-8"))
    out.write_text(json.dumps(solve(payload), indent=2, sort_keys=True) + "\\n", encoding="utf-8")
"""


def _standalone_cases_source() -> str:
    raw = Path(cases.__file__).read_text(encoding="utf-8")
    return raw.replace(
        "from .core.conditional_plan_verifier import (",
        "from conditional_plan_verifier import (",
    )


def export(dest, seed=137):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    cpv_source = Path(cpv.__file__).read_text(encoding="utf-8")
    cases_source = _standalone_cases_source()
    schema_json = json.dumps(OUTPUT_SCHEMA, indent=2, sort_keys=True)

    for k in cases.KINDS:
        # Use a shared trial_seed across paired unseen-outcome families (A/J, G/K) when
        # desired, or deterministic per-variant token without leaking hidden _repeat_flow
        # into solution/solve.py.
        trial_seed = int(seed)
        token = sha256(f"{trial_seed}/{k}".encode()).hexdigest()[:14]
        task = dest / ("inspection-" + token)
        data = cases.fixture(k, trial_seed)

        def put(name, body):
            path = task / name
            path.parent.mkdir(parents=True, exist_ok=True)
            normalized = body.replace("\r\n", "\n").rstrip() + "\n"
            path.write_bytes(normalized.encode("utf-8"))
            if path.suffix == ".sh":
                path.chmod(0o755)

        put("instruction.md", INSTRUCTION)
        put(
            "task.toml",
            """schema_version = "1.4"
artifacts = ["/app/output"]

[metadata]
owner = "drtikov"
task_family = "Maintenance decisions/actions"
asset_classes = ["inspection station"]
capabilities = ["evidence-verification", "bounded-recovery", "conditional-autonomy"]
data_provenance = "Deterministic synthetic simulated observations"

[agent]
timeout_sec = 300

[environment]
cpus = 1
memory_mb = 1024
build_timeout_sec = 600

[verifier]
environment_mode = "separate"
timeout_sec = 60

[verifier.environment]
network_mode = "no-network"
cpus = 1
memory_mb = 1024""",
        )
        image = "FROM python:3.12.11-slim\nENV PYTHONDONTWRITEBYTECODE=1\n"
        put(
            "environment/Dockerfile",
            image
            + "WORKDIR /app\nRUN mkdir /app/output\n"
            + "COPY inspection.json /app/inspection.json\n"
            + "COPY output.schema.json /app/output.schema.json",
        )
        put("environment/inspection.json", json.dumps(cases.public_fixture(data), sort_keys=True))
        put("environment/output.schema.json", schema_json)
        put("solution/solve.py", SOLVE_PY)
        put(
            "solution/solve.sh",
            "#!/bin/sh\nset -eu\nexport PYTHONDONTWRITEBYTECODE=1\n"
            "python -B /solution/solve.py /app/inspection.json /app/output/decision.json",
        )
        put(
            "tests/Dockerfile",
            image + "RUN mkdir -p /app/output /logs/verifier\nCOPY . /tests/",
        )
        put("tests/conditional_plan_verifier.py", cpv_source)
        put("tests/cases.py", cases_source)
        put(
            "tests/check.py",
            """import sys
sys.dont_write_bytecode = True

from pathlib import Path
from conditional_plan_verifier import (
    ConditionalPlanInfrastructureError,
    ConditionalPlanValidationError,
    read_untrusted_json_no_follow,
)
from cases import judge


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write("VERIFIER_INFRA_ERROR: missing submission path argument\\n")
        return 2
    source = Path(sys.argv[1])
    try:
        data = read_untrusted_json_no_follow(source, max_bytes=16384)
        verdict = judge(%r, %d, data)
        passed = bool(verdict.get("passed"))
    except ConditionalPlanValidationError:
        passed = False
    except ConditionalPlanInfrastructureError as exc:
        sys.stderr.write(f"VERIFIER_INFRA_ERROR: {exc}\\n")
        return 2
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        passed = False
    sys.stdout.write(f"{int(passed)}\\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())"""
            % (k, trial_seed),
        )
        put(
            "tests/test.sh",
            "#!/bin/sh\nset -eu\nexport PYTHONDONTWRITEBYTECODE=1\n"
            "mkdir -p /logs/verifier\n"
            "python -B /tests/check.py /app/output/decision.json > /logs/verifier/reward.txt",
        )
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, default=137)
    args = parser.parse_args()
    export(args.destination, args.seed)
