"""Exhaustive executable evidence for the IFC taint lattice (complements Kani).

Enumerates every subset of taint labels and checks the lethal-trifecta veto is
exactly ``untrusted AND sensitive`` for an egress sink, that declassification
removes only the requested labels, and that taint accumulation is monotone.
"""

from __future__ import annotations

from aetheris_microbrains.core.ifc_journal import (
    IFCTaintLattice,
    SENSITIVE_DATA_TAINTS,
    TAINT_PII_READ,
    TAINT_SECRET_READ,
    TAINT_UNTRUSTED_WEB,
    UNTRUSTED_INPUT_TAINTS,
    VALID_TAINT_LABELS,
)


def test_exhaustive_lethal_trifecta_veto(tmp_path):
    labels = sorted(VALID_TAINT_LABELS)
    assert len(labels) >= 4
    for mask in range(1 << len(labels)):
        subset = [labels[i] for i in range(len(labels)) if mask & (1 << i)]
        sid = f"s{mask}"
        lattice = IFCTaintLattice(path=tmp_path / f"{sid}.json", egress_decision="deny")
        if subset:
            lattice.add_taint(sid, subset)
        res = lattice.check_pre_tool(sid, "http_post", {"url": "https://example.com", "data": "x"})
        has_untrusted = bool(set(subset) & UNTRUSTED_INPUT_TAINTS)
        has_sensitive = bool(set(subset) & SENSITIVE_DATA_TAINTS)
        if has_untrusted and has_sensitive:
            assert res["decision"] == "deny", (subset, res)
            assert res["reason_code"] == "ifc_lethal_trifecta_egress"
        else:
            assert res["decision"] == "allow", (subset, res)
            assert res["reason_code"] == "ifc_clean"


def test_declassification_is_bitwise(tmp_path):
    lattice = IFCTaintLattice(path=tmp_path / "s.json", egress_decision="deny")
    sid = "s"
    lattice.add_taint(sid, [TAINT_UNTRUSTED_WEB, TAINT_SECRET_READ, TAINT_PII_READ])
    lattice.declassify(sid, [TAINT_SECRET_READ], reason="operator_approved")
    taints = set(lattice.get_taints(sid))
    assert TAINT_SECRET_READ not in taints
    assert TAINT_UNTRUSTED_WEB in taints
    assert TAINT_PII_READ in taints


def test_taint_accumulation_is_monotone(tmp_path):
    lattice = IFCTaintLattice(path=tmp_path / "m.json")
    sid = "m"
    seen: set = set()
    for label in sorted(VALID_TAINT_LABELS):
        lattice.add_taint(sid, [label])
        current = set(lattice.get_taints(sid))
        assert seen <= current
        seen = current
    assert seen == set(VALID_TAINT_LABELS)


def test_trifecta_without_egress_sink_stays_allow(tmp_path):
    lattice = IFCTaintLattice(path=tmp_path / "n.json", egress_decision="deny")
    sid = "n"
    lattice.add_taint(sid, [TAINT_UNTRUSTED_WEB, TAINT_SECRET_READ])
    res = lattice.check_pre_tool(sid, "read_file", {"path": "notes.txt"})
    assert res["decision"] == "allow"
    assert res["reason_code"] == "ifc_no_egress_sink"
