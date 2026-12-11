"""Static consistency checks for the TLA+ specifications.

The model checker itself runs in the ``tla2tools` CI job (and locally via
`java -cp tla2tools.jar tlc2.TLC`); these tests keep the spec and its config
from drifting apart in the meantime.
"""

from __future__ import annotations

import re
from pathlib import Path

SPEC_DIR = Path(__file__).resolve().parents[2] / "spec"


def _invariants_defined(text: str) -> set:
    return set(re.findall(r"^(Inv_[A-Za-z0-9_]+)\s*==", text, flags=re.MULTILINE))


def test_safety_arbiter_spec_and_config_agree():
    tla = (SPEC_DIR / "SafetyArbiter.tla").read_text(encoding="utf-8")
    cfg = (SPEC_DIR / "SafetyArbiter.cfg").read_text(encoding="utf-8")
    assert "MODULE SafetyArbiter" in tla
    assert "Decision(guards)" in tla
    listed = set(re.findall(r"^\s+(Inv_[A-Za-z0-9_]+)\s*$", cfg, flags=re.MULTILINE))
    assert listed, "config must list invariants"
    assert listed <= _invariants_defined(tla), listed - _invariants_defined(tla)
    assert "SPECIFICATION Spec" in cfg
