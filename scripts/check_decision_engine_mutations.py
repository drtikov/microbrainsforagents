"""Isolated mutation-testing gate for the Python security TCB (`v0.54.0`).

Mirrors ``scripts/check_kani_controls.py``: copies ``aetheris_microbrains`` into
a temporary directory, injects targeted security-weakening mutations one at a
time, runs a focused assertion probe in an isolated subprocess, and verifies
every mutant is KILLED.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "aetheris_microbrains"

MUTATIONS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "capability_enforcer_malformed_allow",
        "core/capability_enforcer.py",
        '"decision": "deny",',
        '"decision": "allow",',
        (
            "from aetheris_microbrains.core.capability_enforcer import enforce_capability_for_hook; "
            "r = enforce_capability_for_hook({'capability_token': '{corrupt'}, root_secret=b'k'*32, tool_name='read_file'); "
            "assert r['decision'] == 'deny' and not r['allowed']"
        ),
    ),
    (
        "shared_state_strict_fail_open",
        "core/shared_security_state.py",
        "if self.require_persistence:",
        "if False:",
        (
            "import tempfile; from aetheris_microbrains.core.shared_security_state import SharedSecurityStateStore; "
            "td = tempfile.mkdtemp(); s = SharedSecurityStateStore(td, profile='strict'); s._sqlite_ok = False; "
            "r = s.step_persistent_channel_capacity('s1', added_bits_milli=10); "
            "assert r['allow'] is False and r.get('fail_closed') is True"
        ),
    ),
    (
        "env_lockdown_bypass",
        "core/industrial_sis_2oo3_h2_lng_and_subsurface_supervisor.py",
        "return 3 if breakglass_lease_verified else 2",
        "return 0",
        (
            "from aetheris_microbrains.core.industrial_sis_2oo3_h2_lng_and_subsurface_supervisor import _py_eval_profile_env_lockdown; "
            "assert _py_eval_profile_env_lockdown(profile_tier=1, downgrade_env_mask=1, is_loopback_bind=True, breakglass_lease_verified=False) == 2"
        ),
    ),
    (
        "legal_hold_interlock_disabled",
        "core/cross_domain_coupling.py",
        "if self._legal_hold_active and dom in",
        "if False and dom in",
        (
            "from aetheris_microbrains.core.cross_domain_coupling import CrossDomainCouplingBus; "
            "b = CrossDomainCouplingBus(); b.set_wave5_governance_and_airspace_alarms(legal_hold_active=True); "
            "v = b.check_coupling('cloud_sre', 'delete_bucket', {}); "
            "assert v is not None and not v.allowed"
        ),
    ),
    (
        "indoubt_atomic_retry_double_claim",
        "core/shared_security_state.py",
        'if st == "RETRY_IN_FLIGHT":\n                    conn.execute("COMMIT")',
        'if False:\n                    conn.execute("COMMIT")',
        (
            "import tempfile; from aetheris_microbrains.core.shared_security_state import SharedSecurityStateStore; "
            "td = tempfile.mkdtemp(); s = SharedSecurityStateStore(td, profile='strict'); "
            "s.latch_in_doubt_mutation('k1', target_entity='e1', tool_name='w', intent_sha256='a'); "
            "s.reconcile_in_doubt_via_read_probe('k1', observed_applied=False); "
            "assert s.evaluate_in_doubt_retry('k1')['allowed'] is True; "
            "assert s.evaluate_in_doubt_retry('k1')['allowed'] is False"
        ),
    ),
    (
        "indoubt_strict_capacity_evicts_active",
        "core/shared_security_state.py",
        "if active_cnt >= self.max_rows:",
        "if False:",
        (
            "import tempfile; from aetheris_microbrains.core.shared_security_state import SharedSecurityStateStore; "
            "td = tempfile.mkdtemp(); s = SharedSecurityStateStore(td, max_rows=64, profile='strict'); "
            "[s.latch_in_doubt_mutation(f'k{i}', target_entity=f'e{i}', tool_name='w', intent_sha256='a') for i in range(64)]; "
            "r = s.latch_in_doubt_mutation('k_overflow', target_entity='e_ov', tool_name='w', intent_sha256='a'); "
            "assert r['ok'] is False and r.get('capacity_exhausted') is True"
        ),
    ),
    (
        "kitting_capacity_silent_truncation",
        "core/temporal_epoch_exposure_quarantine_and_eval_auditor.py",
        "if len(task_ids) > 8 or len(inventory_rows) > 16:",
        "if False:",
        (
            "from aetheris_microbrains.core.temporal_epoch_exposure_quarantine_and_eval_auditor import JointResourceContentionAndDisentanglementSupervisor; "
            "r = JointResourceContentionAndDisentanglementSupervisor().evaluate_kitting(task_ids=[f't{i}' for i in range(9)], inventory_rows=[]); "
            "assert r['allowed'] is False and r.get('capacity_limit_exceeded') is True"
        ),
    ),
)


def run_mutation_controls() -> Tuple[int, int]:
    killed = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        mut_pkg = root / "aetheris_microbrains"
        shutil.copytree(PKG_DIR, mut_pkg, ignore=shutil.ignore_patterns("__pycache__", "tests", "experimental"))
        for name, rel, before, after, probe in MUTATIONS:
            target = mut_pkg / rel
            orig = target.read_text(encoding="utf-8")
            if before not in orig:
                raise RuntimeError(f"Mutation target missing for {name}: {before!r} in {rel}")
            target.write_text(orig.replace(before, after, 1), encoding="utf-8")
            try:
                env = dict(os.environ)
                env["PYTHONPATH"] = str(root)
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(root)!r}); {probe}"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode == 0:
                    raise RuntimeError(f"SURVIVED mutant {name}! Probe passed despite security weakening.")
                print(f"KILLED mutant {name}")
                killed += 1
            finally:
                target.write_text(orig, encoding="utf-8")
    return killed, len(MUTATIONS)


def main() -> int:
    killed, total = run_mutation_controls()
    print(f"decision_engine_mutations: killed={killed}/{total}")
    return 0 if killed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
