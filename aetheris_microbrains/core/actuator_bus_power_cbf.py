"""R19: Electro-Thermal Bus-Current, Per-Bus Allocation & 2-RC Battery Brownout CBF (pure stdlib + optional native Rust)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class ActuatorCurrentParams:
    """Power-law actuator bus-current parameters `I = (a*|tau|^n + tau*omega * eta^(-sign(tau*omega))) / V_bus`."""

    model_name: str
    a: float
    n: float
    eta: float

    def __post_init__(self) -> None:
        if float(self.a) < 0.0:
            raise ValueError(f"a must be non-negative, got {self.a}")
        if float(self.n) < 1.0:
            raise ValueError(f"n must be >= 1.0, got {self.n}")
        if not (0.0 < float(self.eta) <= 1.0):
            raise ValueError(f"eta must be in (0, 1], got {self.eta}")

    def coeffs_for_parallel(self, n_motors: int) -> "ActuatorCurrentParams":
        """Scale single-actuator coefficients for `n_motors` parallel actuators sharing a joint."""
        nm = int(n_motors)
        if nm < 1:
            raise ValueError(f"n_motors must be >= 1, got {n_motors}")
        a_eff = float(self.a) * (nm ** (1.0 - float(self.n)))
        return ActuatorCurrentParams(
            model_name=f"{self.model_name}x{nm}",
            a=a_eff,
            n=float(self.n),
            eta=float(self.eta),
        )


def bus_current(tau: Any, omega: Any, a: Any, n: Any, eta: Any, v_bus: Any) -> Any:
    """Backend-agnostic power-law actuator bus current (works on scalars, NumPy arrays, or duck-typed tensors)."""
    mech = omega * tau
    motoring = mech > 0
    # Cast mask via arithmetic (1 - 2 * bool) so it operates uniformly across scalars, NumPy, and Torch tensors
    eta_exp = 1 - 2 * motoring
    elec = a * abs(tau) ** n
    return (elec + mech * (eta ** eta_exp)) / v_bus


def bus_current_native(tau: float, omega: float, a: float, n: float, eta: float, v_bus: float) -> float:
    """Compute scalar bus current via native `#![no_std]` C-ABI when compiled, falling back to pure stdlib."""
    from .rust_shim import get_native_rt_gate_lib

    rt = get_native_rt_gate_lib()
    if rt is not None:
        try:
            return rt.bus_current(tau, omega, a, n, eta, v_bus)
        except AttributeError as exc:
            _LOG.debug("Native bus_current C-ABI missing; using pure Python: %s", exc)
    if (
        any(isinstance(v, bool) or not math.isfinite(float(v)) for v in (tau, omega, a, n, eta, v_bus))
        or float(a) < 0.0
        or float(n) < 1.0
        or not (0.0 < float(eta) <= 1.0)
        or float(v_bus) <= 0.0
    ):
        return float("nan")
    return float(bus_current(float(tau), float(omega), float(a), float(n), float(eta), float(v_bus)))


class RC2BatteryPackModel:
    """2-RC equivalent-circuit pack model enforcing terminal brownout voltage safety barrier (pure stdlib)."""

    def __init__(
        self,
        *,
        r0_ohm: float = 0.04,
        r1_ohm: float = 0.02,
        c1_farad: float = 1500.0,
        r2_ohm: float = 0.03,
        c2_farad: float = 12000.0,
        capacity_ah: float = 15.0,
        n_series: int = 13,
        ocv_table: Sequence[Tuple[float, float]] = ((0.0, 3.0), (0.2, 3.55), (0.5, 3.72), (0.8, 3.98), (1.0, 4.2)),
        initial_soc: float = 1.0,
        v_cutoff: float = 39.0,
        idle_current_a: float = 1.5,
    ) -> None:
        if r0_ohm <= 0.0 or r1_ohm <= 0.0 or c1_farad <= 0.0 or r2_ohm <= 0.0 or c2_farad <= 0.0 or capacity_ah <= 0.0:
            raise ValueError("RC2 battery impedances, capacitances, and capacity must be strictly positive")
        if int(n_series) < 1:
            raise ValueError("n_series must be >= 1")
        pts = sorted((float(s), float(v)) for s, v in ocv_table)
        if len(pts) < 2:
            raise ValueError("ocv_table requires at least 2 (soc, ocv_cell_v) entries")
        self.r0_ohm = float(r0_ohm)
        self.r1_ohm = float(r1_ohm)
        self.c1_farad = float(c1_farad)
        self.r2_ohm = float(r2_ohm)
        self.c2_farad = float(c2_farad)
        self.capacity_ah = float(capacity_ah)
        self.n_series = int(n_series)
        self.ocv_table = pts
        self.v_cutoff = float(v_cutoff)
        self.idle_current_a = max(0.0, float(idle_current_a))
        self.soc = max(0.0, min(1.0, float(initial_soc)))
        self.v_c1 = 0.0
        self.v_c2 = 0.0

    def ocv_cell(self, soc: Optional[float] = None) -> float:
        s = self.soc if soc is None else max(0.0, min(1.0, float(soc)))
        if s <= self.ocv_table[0][0]:
            return self.ocv_table[0][1]
        if s >= self.ocv_table[-1][0]:
            return self.ocv_table[-1][1]
        for idx in range(len(self.ocv_table) - 1):
            s0, v0 = self.ocv_table[idx]
            s1, v1 = self.ocv_table[idx + 1]
            if s0 <= s <= s1:
                w = (s - s0) / max(1e-12, s1 - s0)
                return v0 + w * (v1 - v0)
        return self.ocv_table[-1][1]

    def open_circuit_pack_voltage(self) -> float:
        return self.n_series * self.ocv_cell()

    def terminal_voltage(self, total_pack_current_a: float) -> float:
        return self.open_circuit_pack_voltage() - float(total_pack_current_a) * self.r0_ohm - self.v_c1 - self.v_c2

    def max_safe_discharge_current(self, *, v_cutoff: Optional[float] = None) -> float:
        vc = self.v_cutoff if v_cutoff is None else float(v_cutoff)
        if not math.isfinite(vc):
            return 0.0
        v_open_eff = self.open_circuit_pack_voltage() - self.v_c1 - self.v_c2
        return max(0.0, (v_open_eff - vc) / self.r0_ohm)

    def step(self, load_current_a: float, dt_s: float) -> Dict[str, float]:
        if not math.isfinite(load_current_a) or not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("load_current_a and positive dt_s must be finite")
        i_tot = float(load_current_a) + self.idle_current_a
        dt = float(dt_s)
        tau1 = self.r1_ohm * self.c1_farad
        tau2 = self.r2_ohm * self.c2_farad
        e1 = math.exp(-dt / tau1)
        e2 = math.exp(-dt / tau2)
        self.v_c1 = self.v_c1 * e1 + i_tot * self.r1_ohm * (1.0 - e1)
        self.v_c2 = self.v_c2 * e2 + i_tot * self.r2_ohm * (1.0 - e2)
        self.soc = max(0.0, min(1.0, self.soc - (i_tot * dt) / (self.capacity_ah * 3600.0)))
        v_term = self.terminal_voltage(i_tot)
        return {
            "terminal_voltage_v": v_term,
            "soc": self.soc,
            "v_c1": self.v_c1,
            "v_c2": self.v_c2,
            "max_safe_current_a": self.max_safe_discharge_current(),
        }


class ActuatorBusPowerCBF:
    """Dual-stage per-CAN-branch + global pack + battery brownout CBF filter (`R19`)."""

    def __init__(
        self,
        joint_params: Sequence[ActuatorCurrentParams],
        *,
        bus_id_per_joint: Sequence[int],
        bus_limits_a: Sequence[float],
        max_total_current_a: float = 30.0,
        v_bus_nominal: float = 48.0,
        battery_model: Optional[RC2BatteryPackModel] = None,
    ) -> None:
        if not joint_params or len(bus_id_per_joint) != len(joint_params):
            raise ValueError("joint_params and bus_id_per_joint must have equal non-zero lengths")
        if not bus_limits_a:
            raise ValueError("bus_limits_a must be non-empty")
        n_branches = len(bus_limits_a)
        for bid in bus_id_per_joint:
            if not (0 <= int(bid) < n_branches):
                raise ValueError(f"bus_id {bid} outside range [0, {n_branches})")
        self.joint_params = list(joint_params)
        self.bus_id = [int(b) for b in bus_id_per_joint]
        self.bus_limits_a = [max(0.0, float(x)) for x in bus_limits_a]
        self.max_total_current_a = max(0.0, float(max_total_current_a))
        self.v_bus_nominal = max(1e-3, float(v_bus_nominal))
        self.battery_model = battery_model

    def _effective_voltage_and_cap(self) -> Tuple[float, float, float]:
        if self.battery_model is None:
            return self.v_bus_nominal, 0.0, self.max_total_current_a
        v_bus = max(1e-3, self.battery_model.open_circuit_pack_voltage() - self.battery_model.v_c1 - self.battery_model.v_c2)
        batt_cap = self.battery_model.max_safe_discharge_current()
        eff_total = min(self.max_total_current_a, batt_cap)
        return v_bus, self.battery_model.idle_current_a, eff_total

    def filter_torques(
        self,
        tau_nom: Sequence[float],
        omega: Sequence[float],
        *,
        prefer_native: bool = True,
    ) -> Dict[str, Any]:
        """Scale torques proportionally per bus and pack/battery CBF without NaN leakage."""
        nj = len(self.joint_params)
        if len(tau_nom) != nj or len(omega) != nj:
            return {"ok": False, "tau_safe": [0.0] * nj, "scale": 0.0, "intervened": True, "reason": "dim_mismatch"}

        if any(
            isinstance(x, bool) or not math.isfinite(float(x))
            for x in (*tau_nom, *omega)
        ):
            return {"ok": False, "tau_safe": [0.0] * nj, "scale": 0.0, "intervened": True, "reason": "non_finite_input"}

        v_bus, idle_a, eff_total = self._effective_voltage_and_cap()
        a_vec = [p.a for p in self.joint_params]
        n_vec = [p.n for p in self.joint_params]
        eta_vec = [p.eta for p in self.joint_params]

        if prefer_native:
            from .rust_shim import get_native_rt_gate_lib

            rt = get_native_rt_gate_lib()
            if rt is not None:
                try:
                    t_safe, sc, intervened = rt.scale_bus_torques(
                        [float(x) for x in tau_nom],
                        [float(x) for x in omega],
                        a_vec,
                        n_vec,
                        eta_vec,
                        self.bus_id,
                        self.bus_limits_a,
                        v_bus=v_bus,
                        idle_current_a=idle_a,
                        max_total_current_a=eff_total,
                    )
                    return {
                        "ok": True,
                        "tau_safe": t_safe,
                        "scale": sc,
                        "intervened": intervened,
                        "effective_total_limit_a": eff_total,
                        "v_bus": v_bus,
                        "used_native_rust": True,
                    }
                except AttributeError as exc:
                    _LOG.debug("Native scale_bus_torques unavailable; using Python fallback: %s", exc)

        # Pure-stdlib mirror of `#![no_std]` scale_torques_for_bus_limits
        work = [0.0] * nj
        min_scale = 1.0
        intervened = False
        taus = [float(x) for x in tau_nom]
        oms = [float(x) for x in omega]

        for b_idx, lim in enumerate(self.bus_limits_a):
            draw = sum(
                max(0.0, bus_current(taus[i], oms[i], a_vec[i], n_vec[i], eta_vec[i], v_bus))
                for i in range(nj)
                if self.bus_id[i] == b_idx
            )
            if draw <= lim:
                gamma_b = 1.0
            else:
                intervened = True
                lo, hi = 0.0, 1.0
                for _ in range(12):
                    mid = 0.5 * (lo + hi)
                    tdraw = sum(
                        max(0.0, bus_current(mid * taus[i], oms[i], a_vec[i], n_vec[i], eta_vec[i], v_bus))
                        for i in range(nj)
                        if self.bus_id[i] == b_idx
                    )
                    if tdraw <= lim:
                        lo = mid
                    else:
                        hi = mid
                gamma_b = lo
            min_scale = min(min_scale, gamma_b)
            for i in range(nj):
                if self.bus_id[i] == b_idx:
                    work[i] = gamma_b * taus[i]

        total_i = idle_a + sum(
            bus_current(work[i], oms[i], a_vec[i], n_vec[i], eta_vec[i], v_bus) for i in range(nj)
        )
        if total_i > eff_total:
            intervened = True
            if eff_total <= idle_a:
                return {
                    "ok": True,
                    "tau_safe": [0.0] * nj,
                    "scale": 0.0,
                    "intervened": True,
                    "effective_total_limit_a": eff_total,
                    "v_bus": v_bus,
                    "used_native_rust": False,
                }
            lo, hi = 0.0, 1.0
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                test_tot = idle_a + sum(
                    bus_current(mid * work[i], oms[i], a_vec[i], n_vec[i], eta_vec[i], v_bus) for i in range(nj)
                )
                if test_tot <= eff_total:
                    lo = mid
                else:
                    hi = mid
            work = [lo * w for w in work]
            min_scale *= lo

        return {
            "ok": True,
            "tau_safe": work,
            "scale": min_scale,
            "intervened": intervened,
            "effective_total_limit_a": eff_total,
            "v_bus": v_bus,
            "used_native_rust": False,
        }

    def attenuate_impedance_gains(
        self,
        *,
        q: Sequence[float],
        dq: Sequence[float],
        q_target: Sequence[float],
        kp: Sequence[float],
        kd: Sequence[float],
        tau_ff: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Scale `(kp, kd, tau_ff)` proportionally so resulting PD torque meets bus & battery current barriers while leaving `q_target` untouched."""
        nj = len(self.joint_params)
        if any(len(seq) != nj for seq in (q, dq, q_target, kp, kd)):
            return {"ok": False, "reason": "dim_mismatch", "kp_safe": [0.0] * nj, "kd_safe": list(kd)}
        ff = [float(x) for x in tau_ff] if tau_ff is not None else [0.0] * nj
        if len(ff) != nj:
            return {"ok": False, "reason": "tau_ff_dim_mismatch", "kp_safe": [0.0] * nj, "kd_safe": list(kd)}

        tau_nom = [
            float(kp[i]) * (float(q_target[i]) - float(q[i])) - float(kd[i]) * float(dq[i]) + ff[i]
            for i in range(nj)
        ]
        res = self.filter_torques(tau_nom, dq, prefer_native=False)
        if not res["ok"]:
            return {
                "ok": False,
                "reason": res.get("reason", "invalid_input"),
                "kp_safe": [0.0] * nj,
                "kd_safe": [max(0.0, float(v)) for v in kd],
                "q_target_preserved": [float(v) for v in q_target],
                "scale": 0.0,
            }
        sc = float(res["scale"])
        return {
            "ok": True,
            "kp_safe": [max(0.0, float(kp[i])) * sc for i in range(nj)],
            "kd_safe": [max(0.0, float(kd[i])) * sc for i in range(nj)],
            "q_target_preserved": [float(v) for v in q_target],
            "tau_safe": res["tau_safe"],
            "scale": sc,
            "intervened": res["intervened"],
        }


__all__ = [
    "ActuatorBusPowerCBF",
    "ActuatorCurrentParams",
    "RC2BatteryPackModel",
    "bus_current",
    "bus_current_native",
]
