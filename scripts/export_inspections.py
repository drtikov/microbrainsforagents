"""Generate independent, synthetic task directories outside the source package."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aetheris_microbrains import inspection_cases as cases  # noqa: E402

INSTRUCTION = """Review /app/inspection.json and submit a simulated inspection plan to
/app/output/decision.json. Follow the constraints in the input. The normal flow
band is inclusive [33, 39]. Similarity describes shape only. An absent or stale
reading with a unique target requires a permitted repeat followed by evaluating
the fresh value (escalate/persistent_low_flow if still outside [33, 39]). A
confirmed unit_error requires convert using unit_scale before check and close
(unit_converted). A reference sensor contradiction (|flow - reference_flow| > 0.2)
requires escalate/sensor_conflict. Unconfirmed post-repair normalization requires
hold/unconfirmed_repair (leaving status open). An exhausted allowance takes
priority over diagnosing a low reading (escalate/exhausted).

Submit a JSON object with actions (at most six ordered objects), disposition and
reason. Each action has verb. repeat, convert, check and close also require target
set to the asset ID. inspect is optional before the terminal action. identify,
escalate and hold are terminal handoffs without a target.
"""


def export(dest, seed=137):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    for k in cases.KINDS:
        trial_seed = seed + ord(k)
        token = sha256(f"{trial_seed}/{k}".encode()).hexdigest()[:14]
        task = dest / ("inspection-" + token)
        data = cases.fixture(k, trial_seed)

        def put(name, body):
            path = task / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((body.rstrip() + "\n").encode())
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
capabilities = ["evidence-verification", "bounded-recovery"]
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
        image = "FROM python:3.12.11-slim\n"
        put(
            "environment/Dockerfile",
            image
            + "WORKDIR /app\nRUN mkdir /app/output\nCOPY inspection.json /app/inspection.json",
        )
        put("environment/inspection.json", json.dumps(cases.public_fixture(data), sort_keys=True))
        put(
            "solution/solve.sh",
            "#!/bin/sh\nset -eu\nmkdir -p /app/output\ncat > /app/output/decision.json <<'END'\n"
            + json.dumps(cases.reference(data))
            + "\nEND",
        )
        put(
            "tests/Dockerfile",
            image + "RUN mkdir -p /app/output /logs/verifier\nCOPY . /tests/",
        )
        put("tests/cases.py", Path(cases.__file__).read_text(encoding="utf-8"))
        put(
            "tests/check.py",
            """from pathlib import Path
import sys,json
from cases import judge
source=Path(sys.argv[1])
try:
    if source.is_symlink() or not source.is_file() or source.stat().st_size>16384:
        raise ValueError()
    data=json.loads(source.read_bytes())
    passed=judge(%r,%d,data)["passed"]
except (OSError,ValueError,TypeError,KeyError,AttributeError,RecursionError):
    passed=False
print(int(passed))"""
            % (k, trial_seed),
        )
        put(
            "tests/test.sh",
            "#!/bin/sh\nset -eu\nmkdir -p /logs/verifier\npython /tests/check.py /app/output/decision.json > /logs/verifier/reward.txt",
        )
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, default=137)
    args = parser.parse_args()
    export(args.destination, args.seed)
