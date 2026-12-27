"""Regression fixtures for the Kani artifact boundary."""

import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import kani_ci as ci
from verify_tcb_formal import reconcile

PLAN = [{"harness": "m::proof_example", "required_covers": ["admit"]}]
LOG = """Checking harness m::proof_example...
Check 1: m::proof_example.panic.1
 - Status: SUCCESS
 - Description: "assertion failed: ok"
Check 2: m::proof_example.cover.1
 - Status: SATISFIED
 - Description: "cover condition: admit"
SUMMARY:
 ** 0 of 1 failed
VERIFICATION:- SUCCESSFUL
"""


def test_inventory():
    rows = ci.inventory()
    assert len({c["harness"] for c in rows}) == len(rows)
    assert (ci.ROOT / "docs/KANI_CURRENT.md").read_text(encoding="utf8") == ci.render()[
        1
    ]
    assert all(c["scope"] and c["excluded"] for c in rows)


@pytest.mark.parametrize(
    "log,code",
    [
        ("", 0),
        (LOG, 124),
        (LOG + LOG, 0),
        (LOG.split("VERIFICATION")[0], 0),
        (LOG.replace("m::", "wrong::"), 0),
        (LOG.replace("SATISFIED", "UNSATISFIABLE"), 0),
        (LOG.replace("SATISFIED", "UNREACHABLE"), 0),
        (LOG.replace("admit", "other"), 0),
        (LOG.replace("Status: SUCCESS", "Status: UNREACHABLE"), 0),
        (LOG.replace("Status: SUCCESS", "Status: FAILURE"), 0),
        (LOG.replace("Status: SUCCESS", "Status: UNKNOWN"), 0),
        (LOG.replace("of 1", "of 3"), 0),
    ],
)
def test_bad_log(log, code):
    ok, rows = reconcile(log, PLAN, code)
    assert not ok and rows[0]["execution_status"] != "proven_by_kani"


def test_check_classes():
    assert reconcile(LOG, PLAN, 0)[0]
    bounds = LOG.replace("Status: SUCCESS", "Status: UNREACHABLE").replace(
        "assertion failed: ok", "index out of bounds"
    )
    assert reconcile(bounds, PLAN, 0)[0]
    unwind = LOG.replace("Status: SUCCESS", "Status: FAILURE").replace(
        "assertion failed: ok", "unwinding assertion loop 0"
    )
    assert reconcile(unwind, PLAN, 1)[1][0]["solver"] == "insufficient_unwind"
    assert not reconcile(LOG, PLAN + [dict(PLAN[0], harness="missing")], 0)[0]


def test_cross_revision_and_artifact_loss(tmp_path, monkeypatch):
    monkeypatch.setattr(ci, "identity", lambda: dict(commit="head", attempt="1"))
    assert not ci.check(tmp_path, PLAN)
    (tmp_path / "kani.log").write_bytes(LOG.encode())
    record = dict(
        ci.identity(),
        execution="completed",
        selected=PLAN,
        args=ci.command(PLAN),
        returncode=0,
        log_sha256=ci.digest(LOG.encode()),
        proof_evidence=reconcile(LOG, PLAN, 0)[1],
    )
    path = tmp_path / "result.json"
    path.write_text(json.dumps(record))
    assert ci.check(tmp_path, PLAN)
    for field in (
        "commit",
        "attempt",
        "execution",
        "args",
        "log_sha256",
        "proof_evidence",
    ):
        path.write_text(json.dumps(dict(record, **{field: "changed"})))
        assert not ci.check(tmp_path, PLAN)


def test_nested_discovery_and_duplicate(tmp_path, monkeypatch):
    root = tmp_path / "src"
    nested = root / "outer"
    nested.mkdir(parents=True)
    (root / "lib.rs").write_text("#![no_std]\n")
    code = """#[cfg(kani)]
mod kani_proofs {
    #[kani::proof]
    fn proof_example() {
        assert!(true);
    }
}
"""
    (nested / "inner.rs").write_text(code)
    monkeypatch.setattr(ci, "CORE", tmp_path)
    monkeypatch.setattr(
        ci,
        "CLAIMS",
        [
            dict(
                harness="outer::inner::kani_proofs::proof_example",
                lane="fast",
                required_covers=[],
            )
        ],
    )
    assert ci.inventory()[0]["file"] == "outer/inner.rs"
    (root / "other.rs").write_text(code)
    with pytest.raises(ValueError, match="Duplicate"):
        ci.inventory()
