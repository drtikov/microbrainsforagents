"""Host contract, isolated probes and replayable admission predicates."""

import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from . import machine
from ..recovery.verifier import Result, Verifier

ORDER = ("base", "candidate", "candidate", "base")
GROUPS = ("target", "guards", "integration", "canary")


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def validate(plan, source):
    if set(plan) != {"epoch", "path", "failure", "limit", *GROUPS}:
        raise ValueError("invalid plan fields")
    if (
        type(plan["epoch"]) is not int
        or plan["epoch"] < 1
        or type(plan["limit"]) is not int
        or not 1 <= plan["limit"] <= 3
    ):
        raise ValueError("invalid budget or epoch")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,62}\.py", plan["path"]):
        raise ValueError("expected one module filename")
    (_, names), _ = machine.parse(source)
    seen = set()
    for group in GROUPS:
        cases = plan[group]
        if (
            type(cases) is not list
            or not 1 <= len(cases) <= 32
            or (group == "target" and len(cases) != 1)
        ):
            raise ValueError("missing or oversized check group")
        for row in cases:
            if type(row) is not list or len(row) != 3:
                raise ValueError("expected [id, inputs, output]")
            key, inputs, expected = row
            if not re.fullmatch("[a-z][a-z0-9_]{0,63}", key) or key in seen:
                raise ValueError("invalid or duplicate check")
            seen.add(key)
            if type(inputs) is not list or len(inputs) != len(names):
                raise ValueError("wrong arity")
            for value in [*inputs, expected]:
                machine.scalar(value)
    if all(row[2] == plan["target"][0][2] for row in plan["guards"]):
        raise ValueError("guards must reject a constant target response")
    if machine.scalar(plan["failure"]) == plan["target"][0][2]:
        raise ValueError("failure must differ from target")
    return digest(
        [
            plan,
            Path(machine.__file__).read_text(encoding="utf8"),
            Path(__file__).read_text(encoding="utf8"),
            sys.version,
        ]
    )


def permitted(plan, base, candidate):
    from ..pr_gate import scan_pr_diff

    if machine.parse(base)[0] != machine.parse(candidate)[0]:
        return False
    path = plan["path"]
    diff = "".join(
        difflib.unified_diff(
            base.splitlines(True), candidate.splitlines(True), "a/" + path, "b/" + path
        )
    )
    result = scan_pr_diff(diff)
    return result["files_scanned"] == 1 and result["passed"] is True


def evaluate(source, inputs, deadline):
    if type(inputs) is not list or not 1 <= len(inputs) <= 100:
        raise ValueError("invalid input batch")
    for args in inputs:
        if type(args) is not list or not 1 <= len(args) <= 3:
            raise ValueError("invalid input shape")
        for value in args:
            machine.scalar(value)
    remaining = deadline - time.time()
    if remaining <= 0:
        raise TimeoutError
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}
    run = subprocess.run(
        [sys.executable, "-I", "-B", "-S", machine.__file__],
        input=encode([source, inputs]).encode(),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        timeout=min(30, remaining),
        check=True,
    )
    if len(run.stdout) > 65536:
        raise ValueError("output too large")
    values = json.loads(run.stdout)
    if values is None:
        return None
    if type(values) is not list or len(values) != len(inputs):
        raise ValueError("invalid observations")
    return [machine.scalar(x) for x in values]


def cases(plan, phase):
    if phase == "integration":
        return plan["integration"]
    if phase == "canary":
        return plan["canary"]
    return plan["target"] + plan["guards"]


def outcome(plan, phase, values):
    rows = cases(plan, phase)
    if values is None:
        return "error"
    if type(values) is not list or len(values) != len(rows):
        return "invalid_evidence"
    keys = tuple(row[0] for row in rows)
    checks = dict(zip(keys, map(machine.scalar, values)))
    failed = tuple(k for k, _, v in rows if checks[k] != v)
    passed = tuple(k for k in checks if k not in failed)
    status = Verifier((), keys, "expression", "autonomy", "1").classify(
        Result(int(bool(failed)), tuple(checks), passed, failed)
    )
    if status == "pass":
        return "pass"
    if status != "fail":
        return "invalid_evidence"
    if phase in ("integration", "canary") or any(k != keys[0] for k in failed):
        return "regression"
    return "defect" if values[0] == plan["failure"] else "unresolved"


def reduce_group(plan, base, subject, phase, receipts):
    order = {
        "pair": ORDER,
        "reproduce": ("base", "base"),
        "integration": ("candidate",),
        "canary": ("candidate",),
    }[phase]
    if len(receipts) != len(order):
        return "invalid_evidence"
    outcomes = {}
    for i, (side, row) in enumerate(zip(order, receipts)):
        if (row["side"], row["ordinal"], row["subject"]) != (
            side,
            i,
            base if side == "base" else subject,
        ):
            return "invalid_evidence"
        if side in outcomes and outcomes[side] != row["values"]:
            return "unstable"
        outcomes[side] = row["values"]
    if phase in ("integration", "canary"):
        return outcome(plan, phase, outcomes["candidate"])
    initial = outcome(plan, phase, outcomes["base"])
    if initial != "defect":
        return "not_reproduced" if initial in ("pass", "unresolved") else "inconclusive"
    if phase == "reproduce":
        return "reproduced"
    if base == subject:
        return "invalid_evidence"
    result = outcome(plan, phase, outcomes["candidate"])
    if result == "pass":
        return "supported"
    return "regression" if result in ("regression", "error") else "unresolved"
