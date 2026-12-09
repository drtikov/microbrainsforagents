"""Fault-injection / chaos tests for the runtime assurance architecture.

The RTA is the last line of defense: it must keep producing a finite,
conservative output under delays, NaN states, crashing monitors and a
disappearing platform hold hook.
"""

from __future__ import annotations

import time

import numpy as np

from aetheris_microbrains.core.runtime_assurance import (
    RecoveryFunction,
    RuntimeAssuranceArchitecture,
    SafetyMonitor,
)


def test_recovery_delay_completes_within_budget():
    def slow_recovery(state):
        time.sleep(0.05)
        return [0.0, 0.0]

    rta = RuntimeAssuranceArchitecture([SafetyMonitor("hard", lambda s: -1.0)], RecoveryFunction(slow_recovery))
    t0 = time.perf_counter()
    out = rta.step([0.0], [1.0, 1.0])
    elapsed = time.perf_counter() - t0
    assert out.mode == "recovery"
    assert elapsed < 2.0
    assert np.all(np.isfinite(out.action))


def test_nan_state_and_monitor_fail_closed():
    rta = RuntimeAssuranceArchitecture(
        [SafetyMonitor("nan_monitor", lambda s: float("nan"))],
        RecoveryFunction(lambda s: [0.0]),
    )
    out = rta.step([float("nan")], [1.0])
    assert out.mode in ("recovery", "hold")
    assert np.all(np.isfinite(out.action))


def test_hold_hook_disappears_mid_session():
    calls = {"n": 0}

    def flaky_hold(state):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("hold hook gone")
        return [0.1, 0.1]

    def crash_recovery(state):
        raise RuntimeError("recovery down")

    rta = RuntimeAssuranceArchitecture(
        [SafetyMonitor("hard", lambda s: -1.0)],
        RecoveryFunction(crash_recovery),
        hold_action=flaky_hold,
    )
    first = rta.step([0.0], [1.0, 1.0])
    assert first.mode == "hold"
    assert first.stop_mode == "validated_hold"
    second = rta.step([0.0], [1.0, 1.0])
    assert second.mode == "hold"
    assert second.stop_mode == "zero_hold_unvalidated"
    assert np.all(np.isfinite(second.action))


def test_randomized_fault_injection_invariants():
    rng = np.random.default_rng(0)
    for _ in range(40):
        hard_fail = bool(rng.integers(0, 2))
        monitor_crash = bool(rng.integers(0, 2))
        recovery_crash = bool(rng.integers(0, 2))
        if monitor_crash:
            monitors = [SafetyMonitor("crash", lambda s: (_ for _ in ()).throw(RuntimeError("monitor crash")))]
        elif hard_fail:
            monitors = [SafetyMonitor("hard", lambda s: -1.0)]
        else:
            monitors = [SafetyMonitor("ok", lambda s: 1.0)]

        def recovery(state, crash=recovery_crash):
            if crash:
                raise RuntimeError("recovery down")
            return [0.0, 0.0]

        rta = RuntimeAssuranceArchitecture(monitors, RecoveryFunction(recovery))
        out = rta.step([0.0], [0.5, 0.5])
        assert np.all(np.isfinite(out.action))
        hard_failed = any(m.hard and not r.ok for m, r in zip(monitors, out.monitor_results))
        if hard_failed:
            assert out.mode in ("recovery", "hold")
        if recovery_crash and hard_failed:
            assert out.mode == "hold"
            assert out.stop_mode == "zero_hold_unvalidated"
