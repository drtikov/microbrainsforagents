"""Static consistency checks for the TLA+ specifications.

The model checker itself runs in the ``tla-model-check`` CI job (and locally
via ``java -cp tla2tools.jar tlc2.TLC``); these tests keep each spec and its
configuration from drifting apart in the meantime.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

SPEC_DIR = Path(__file__).resolve().parents[2] / "spec"
SPECS = ("SafetyArbiter", "DelegationAttenuation")


def _invariants_defined(text: str) -> set:
    return set(re.findall(r"^(Inv_[A-Za-z0-9_]+)\s*==", text, flags=re.MULTILINE))


@pytest.mark.parametrize("name", SPECS)
def test_spec_and_config_agree(name):
    tla = (SPEC_DIR / f"{name}.tla").read_text(encoding="utf-8")
    cfg = (SPEC_DIR / f"{name}.cfg").read_text(encoding="utf-8")
    assert f"MODULE {name}" in tla
    assert "Spec ==" in tla
    listed = set(re.findall(r"^\s+(Inv_[A-Za-z0-9_]+)\s*$", cfg, flags=re.MULTILINE))
    assert listed, f"{name}.cfg must list invariants"
    assert listed <= _invariants_defined(tla), listed - _invariants_defined(tla)
    assert "SPECIFICATION Spec" in cfg
