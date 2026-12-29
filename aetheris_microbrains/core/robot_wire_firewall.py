"""Zero-trust DDS / Unitree LowCmd wire firewall & impedance resonance interlock (pure stdlib).

Mirrors `rust/aetheris-rt-core/src/dds_wire_firewall.rs`:
  - Publisher session ID + monotonic `lease_generation` fencing
  - 64-bit sliding anti-replay sequence window
  - Per-joint kp/kd slew-rate limiting coupled to a discrete passivity energy tank
  - Bilateral load-cell stance verification for active locomotion/manipulation mode switches
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence


class SlidingReplayWindow64:
    """Zero-allocation-style 64-bit sliding anti-replay sequence bitmap."""

    def __init__(self) -> None:
        self.highest_seq: int = 0
        self.bitmap: int = 0
        self.initialized: bool = False

    def accept(self, seq: int) -> bool:
        if isinstance(seq, bool) or not isinstance(seq, int) or seq <= 0:
            return False
        if not self.initialized:
            self.highest_seq = seq
            self.bitmap = 1
            self.initialized = True
            return True
        if seq > self.highest_seq:
            shift = seq - self.highest_seq
            if shift >= 64:
                self.bitmap = 1
            else:
                self.bitmap = ((self.bitmap << shift) | 1) & ((1 << 64) - 1)
            self.highest_seq = seq
            return True
        delta = self.highest_seq - seq
        if delta >= 64:
            return False
        mask = 1 << delta
        if self.bitmap & mask:
            return False
        self.bitmap |= mask
        return True


class RobotWireFirewall:
    """Filters low-level actuator packets against rogue publishers, replay, gain chatter, and unsafe mode switches."""

    def __init__(
        self,
        *,
        enrolled_publisher_id: str,
        min_lease_generation: int = 1,
        max_dkp_per_tick: float = 10.0,
        max_dkd_per_tick: float = 1.0,
        tank_energy_j: float = 2.0,
        tank_floor_j: float = 0.25,
        tank_cap_j: float = 5.0,
        min_stance_fz_n: float = 40.0,
        max_switch_omega_rad_s: float = 0.5,
    ) -> None:
        self.enrolled_publisher_id = str(enrolled_publisher_id).strip()
        if not self.enrolled_publisher_id:
            raise ValueError("enrolled_publisher_id must be non-empty")
        self.min_lease_generation = int(min_lease_generation)
        self.max_dkp_per_tick = float(max_dkp_per_tick)
        self.max_dkd_per_tick = float(max_dkd_per_tick)
        self.tank_energy_j = float(tank_energy_j)
        self.tank_floor_j = float(tank_floor_j)
        self.tank_cap_j = float(tank_cap_j)
        self.min_stance_fz_n = float(min_stance_fz_n)
        self.max_switch_omega_rad_s = float(max_switch_omega_rad_s)
        self.replay_window = SlidingReplayWindow64()
        self._prev_kp: Optional[List[float]] = None
        self._prev_kd: Optional[List[float]] = None
        self.current_mode: int = 0

    def filter_low_cmd(
        self,
        *,
        publisher_id: str,
        lease_generation: int,
        seq: int,
        kp_req: Sequence[float],
        kd_req: Sequence[float],
        pos_err_rad: Sequence[float],
        requested_mode: int = 0,
        left_fz_n: float = 0.0,
        right_fz_n: float = 0.0,
        base_omega_rad_s: float = 0.0,
        dissipated_in_j: float = 0.0,
    ) -> Dict[str, Any]:
        """Validate publisher identity, replay window, impedance slew, passivity tank, and mode transition."""
        n = len(kp_req)
        if n == 0 or len(kd_req) != n or len(pos_err_rad) != n:
            return {"accepted": False, "reason": "mismatched_joint_dimensions", "safe_damping": True}

        if str(publisher_id).strip() != self.enrolled_publisher_id:
            return {"accepted": False, "reason": "rogue_publisher_rejected", "safe_damping": True}
        if int(lease_generation) < self.min_lease_generation:
            return {"accepted": False, "reason": "stale_lease_generation", "safe_damping": True}
        if not self.replay_window.accept(int(seq)):
            return {"accepted": False, "reason": "replay_or_out_of_window_seq", "safe_damping": True}

        for seq_vals in (kp_req, kd_req, pos_err_rad):
            if any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(float(v))
                for v in seq_vals
            ):
                return {"accepted": False, "reason": "nonfinite_command", "safe_damping": True}

        # Stance-verified mode-switch interlock (0 = safe damping always allowed)
        req_m = int(requested_mode)
        if req_m != 0 and req_m != self.current_mode:
            if (
                float(left_fz_n) < self.min_stance_fz_n
                or float(right_fz_n) < self.min_stance_fz_n
                or abs(float(base_omega_rad_s)) > self.max_switch_omega_rad_s
            ):
                return {
                    "accepted": False,
                    "reason": "stance_interlock_rejected_mode_switch",
                    "safe_damping": False,
                    "current_mode": self.current_mode,
                }
        self.current_mode = req_m
        self.min_lease_generation = int(lease_generation)

        if self._prev_kp is None or len(self._prev_kp) != n:
            self._prev_kp = [max(0.0, float(v)) for v in kp_req]
            self._prev_kd = [max(0.0, float(v)) for v in kd_req]
            return {
                "accepted": True,
                "slew_clamped": False,
                "tank_frozen": False,
                "kp_out": list(self._prev_kp),
                "kd_out": list(self._prev_kd),
                "mode": self.current_mode,
                "tank_energy_j": round(self.tank_energy_j, 6),
                "reason": "ok_initialized",
            }

        slew_clamped = False
        kp_clamped: List[float] = []
        kd_clamped: List[float] = []
        req_energy_j = 0.0
        for i in range(n):
            kpr = max(0.0, float(kp_req[i]))
            kpp = self._prev_kp[i]
            dkp = kpr - kpp
            if abs(dkp) > self.max_dkp_per_tick:
                slew_clamped = True
                kpr = kpp + (self.max_dkp_per_tick if dkp > 0 else -self.max_dkp_per_tick)
                dkp = kpr - kpp
            kp_clamped.append(kpr)
            if dkp > 0.0:
                err = float(pos_err_rad[i])
                req_energy_j += 0.5 * dkp * err * err

            kdr = max(0.0, float(kd_req[i]))
            kdp = self._prev_kd[i]
            dkd = kdr - kdp
            if abs(dkd) > self.max_dkd_per_tick:
                slew_clamped = True
                kdr = kdp + (self.max_dkd_per_tick if dkd > 0 else -self.max_dkd_per_tick)
            kd_clamped.append(kdr)

        avail_top = min(self.tank_cap_j, self.tank_energy_j + max(0.0, float(dissipated_in_j)))
        avail_extract = max(0.0, avail_top - self.tank_floor_j)
        tank_frozen = False
        if req_energy_j > avail_extract:
            tank_frozen = True
            self.tank_energy_j = self.tank_floor_j
            kp_out = [min(kp_clamped[i], self._prev_kp[i]) for i in range(n)]
        else:
            self.tank_energy_j = avail_top - req_energy_j
            kp_out = kp_clamped

        self._prev_kp = kp_out
        self._prev_kd = kd_clamped
        return {
            "accepted": True,
            "slew_clamped": slew_clamped,
            "tank_frozen": tank_frozen,
            "kp_out": list(kp_out),
            "kd_out": list(kd_clamped),
            "mode": self.current_mode,
            "tank_energy_j": round(self.tank_energy_j, 6),
            "reason": "tank_frozen_stiffness" if tank_frozen else ("slew_clamped" if slew_clamped else "ok"),
        }
