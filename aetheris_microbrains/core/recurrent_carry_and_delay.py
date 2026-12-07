"""M2: Explicit Recurrent Carry Contract Verification & Lock-Free Observation Delay Ring Buffers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class CarryContractSpec:
    """Bijective specification pairing persistent recurrent inputs with `updated_<name>` outputs."""

    state_shapes: Mapping[str, Tuple[int, ...]]
    allow_non_finite: bool = False

    def __post_init__(self) -> None:
        normalized: Dict[str, Tuple[int, ...]] = {}
        for k, dims in self.state_shapes.items():
            name = str(k).strip()
            if not name:
                raise ValueError("Carry state key must be non-empty")
            shp = tuple(int(d) for d in dims)
            if not shp or any(d <= 0 for d in shp):
                raise ValueError(f"Carry state '{name}' must have strictly positive dimensions, got {shp}")
            normalized[name] = shp
        object.__setattr__(self, "state_shapes", normalized)

    def zero_carry(self, *, batch_size: Optional[int] = None, dtype: Any = np.float32) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for name, dims in self.state_shapes.items():
            shape = (int(batch_size), *dims) if batch_size is not None else dims
            out[name] = np.zeros(shape, dtype=dtype)
        return out


def verify_carry_step(
    spec: CarryContractSpec,
    carry_in: Mapping[str, Any],
    outputs: Mapping[str, Any],
    carry_out: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify exact `(carry_in, outputs / updated_<name>)` key bijection, shapes, and finiteness."""
    problems: List[str] = []
    expected_keys = set(spec.state_shapes.keys())
    in_keys = set(carry_in.keys())
    if in_keys != expected_keys:
        problems.append(f"carry_in keys {sorted(in_keys)} != expected {sorted(expected_keys)}")

    out_src: Dict[str, Any] = {}
    if carry_out is not None:
        for k, v in carry_out.items():
            clean_k = k[len("updated_") :] if k.startswith("updated_") else k
            out_src[clean_k] = v
    else:
        for k in spec.state_shapes:
            uk = f"updated_{k}"
            if uk in outputs:
                out_src[k] = outputs[uk]

    if set(out_src.keys()) != expected_keys:
        problems.append(f"carry_out keys {sorted(out_src.keys())} != expected {sorted(expected_keys)}")

    for k, exp_dims in spec.state_shapes.items():
        if k in carry_in:
            arr_in = np.asarray(carry_in[k])
            if arr_in.shape[-len(exp_dims) :] != exp_dims:
                problems.append(f"carry_in[{k!r}] trailing shape {arr_in.shape} != {exp_dims}")
            if not spec.allow_non_finite and not np.all(np.isfinite(arr_in)):
                problems.append(f"carry_in[{k!r}] contains non-finite values")
        if k in out_src:
            arr_out = np.asarray(out_src[k])
            if arr_out.shape[-len(exp_dims) :] != exp_dims:
                problems.append(f"carry_out[{k!r}] trailing shape {arr_out.shape} != {exp_dims}")
            if not spec.allow_non_finite and not np.all(np.isfinite(arr_out)):
                problems.append(f"carry_out[{k!r}] contains non-finite values")

    return {"ok": len(problems) == 0, "problems": problems}


class ObservationHistoryDelayBuffer:
    """Zero-allocation circular ring buffer modeling fixed observation histories and integer/fractional delays."""

    def __init__(
        self,
        obs_dim: int,
        *,
        n_history: int = 6,
        max_delay_steps: int = 16,
        dtype: Any = np.float32,
    ) -> None:
        if int(obs_dim) <= 0 or int(n_history) <= 0 or int(max_delay_steps) < 0:
            raise ValueError("obs_dim and n_history must be positive and max_delay_steps >= 0")
        self.obs_dim = int(obs_dim)
        self.n_history = int(n_history)
        self.max_delay_steps = int(max_delay_steps)
        self.capacity = self.n_history + self.max_delay_steps + 2
        self._buf = np.zeros((self.capacity, self.obs_dim), dtype=dtype)
        self._write_ptr = 0
        self._count = 0

    def reset(self, fill_value: float = 0.0) -> None:
        self._buf.fill(fill_value)
        self._write_ptr = 0
        self._count = 0

    def push(self, obs: Sequence[float] | np.ndarray) -> None:
        vec = np.asarray(obs, dtype=self._buf.dtype).reshape(-1)
        if vec.shape[0] != self.obs_dim:
            raise ValueError(f"Expected obs length {self.obs_dim}, got {vec.shape[0]}")
        if not np.all(np.isfinite(vec)):
            raise ValueError("Non-finite observation rejected by ObservationHistoryDelayBuffer")
        self._buf[self._write_ptr] = vec
        self._write_ptr = (self._write_ptr + 1) % self.capacity
        self._count = min(self.capacity, self._count + 1)

    def _read_age(self, age_steps: int) -> np.ndarray:
        if self._count == 0:
            return np.zeros(self.obs_dim, dtype=self._buf.dtype)
        clamped_age = max(0, min(int(age_steps), self._count - 1))
        idx = (self._write_ptr - 1 - clamped_age) % self.capacity
        return self._buf[idx]

    def read_delayed_history(self, delay_steps: float = 0.0, *, flatten: bool = False) -> np.ndarray:
        """Read `[n_history, obs_dim]` (oldest -> newest) at `delay_steps` ticks behind current head."""
        d = float(delay_steps)
        if not np.isfinite(d) or d < 0.0 or d > float(self.max_delay_steps):
            raise ValueError(f"delay_steps={delay_steps} must lie in [0, {self.max_delay_steps}]")
        d0 = int(np.floor(d))
        d1 = int(np.ceil(d))
        alpha = d - float(d0)
        hist = np.zeros((self.n_history, self.obs_dim), dtype=self._buf.dtype)
        for h in range(self.n_history):
            age_newest = h  # h=0 -> newest
            f0 = self._read_age(age_newest + d0)
            f1 = self._read_age(age_newest + d1)
            row = (1.0 - alpha) * f0 + alpha * f1
            hist[self.n_history - 1 - h] = row
        return hist.reshape(-1) if flatten else hist

    def snapshot(self) -> Dict[str, Any]:
        return {
            "obs_dim": self.obs_dim,
            "n_history": self.n_history,
            "max_delay_steps": self.max_delay_steps,
            "count": self._count,
        }


__all__ = [
    "CarryContractSpec",
    "ObservationHistoryDelayBuffer",
    "verify_carry_step",
]
