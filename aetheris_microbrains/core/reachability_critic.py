"""Hamilton-Jacobi style reachability critic on a discretized grid.

Computes the maximal controlled-invariant safe set for a low-dimensional system
by viability-kernel iteration:

``K_0 = safe states``, ``K_{k+1} = { x in K_k : exists u, forall d, f(x,u,d) in K_k }``

The resulting grid is a conservative safety critic that can be used as an MPC
terminal invariant, a VLA escalation signal, or an oracle to measure how
conservative a CBF is.  Discretization is explicit: a grid cell is only
considered safe when *every* nearest-neighbor successor under the chosen
control is safe, and leaving the grid is treated as unsafe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class DoubleIntegratorGrid:
    x_lo: float = -2.0
    x_hi: float = 2.0
    v_lo: float = -2.0
    v_hi: float = 2.0
    nx: int = 61
    nv: int = 61

    def __post_init__(self) -> None:
        if not (self.x_lo < self.x_hi and self.v_lo < self.v_hi):
            raise ValueError("grid bounds must be increasing")
        if self.nx < 3 or self.nv < 3:
            raise ValueError("grid needs at least 3 points per axis")

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.nx, self.nv)

    def xs(self) -> np.ndarray:
        return np.linspace(self.x_lo, self.x_hi, self.nx)

    def vs(self) -> np.ndarray:
        return np.linspace(self.v_lo, self.v_hi, self.nv)

    def dx(self) -> float:
        return (self.x_hi - self.x_lo) / (self.nx - 1)

    def dv(self) -> float:
        return (self.v_hi - self.v_lo) / (self.nv - 1)


class HJReachability1D:
    """Viability kernel for a 1-D position / velocity system."""

    def __init__(
        self,
        grid: DoubleIntegratorGrid,
        *,
        u_max: float = 1.0,
        disturbance: float = 0.0,
        dt: float = 0.05,
        obstacle_centers: Sequence[float] = (1.0,),
        obstacle_radius: float = 0.15,
        n_controls: int = 9,
    ):
        if u_max <= 0:
            raise ValueError("u_max must be positive")
        self.grid = grid
        self.u_max = float(u_max)
        self.disturbance = max(0.0, float(disturbance))
        self.dt = float(dt)
        self.obstacle_centers = tuple(float(c) for c in obstacle_centers)
        self.obstacle_radius = float(obstacle_radius)
        self.n_controls = max(3, int(n_controls))
        self.safe: Optional[np.ndarray] = None
        self.margin_grid: Optional[np.ndarray] = None
        self.iterations = 0

    # -- geometry ----------------------------------------------------------
    def failure_mask(self) -> np.ndarray:
        X, _V = np.meshgrid(self.grid.xs(), self.grid.vs(), indexing="ij")
        mask = np.zeros(self.grid.shape, dtype=bool)
        for c in self.obstacle_centers:
            mask |= np.abs(X - c) <= self.obstacle_radius
        return mask

    def _clamp_index(self, values: np.ndarray, lo: float, hi: float, n: int) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.rint((values - lo) / (hi - lo) * (n - 1)).astype(np.int64)
        inside = (idx >= 0) & (idx < n)
        return np.clip(idx, 0, n - 1), inside

    # -- viability kernel --------------------------------------------------
    def compute(self, max_iters: int = 200) -> np.ndarray:
        X, V = np.meshgrid(self.grid.xs(), self.grid.vs(), indexing="ij")
        safe = ~self.failure_mask()
        controls = np.linspace(-self.u_max, self.u_max, self.n_controls)
        disturbances = [-self.disturbance, self.disturbance] if self.disturbance > 0 else [0.0]
        it = 0
        for it in range(max_iters):
            any_u_safe = np.zeros(self.grid.shape, dtype=bool)
            for u in controls:
                all_d_safe = np.ones(self.grid.shape, dtype=bool)
                for d in disturbances:
                    x_next = X + V * self.dt
                    v_next = V + (u + d) * self.dt
                    ix, ok_x = self._clamp_index(x_next, self.grid.x_lo, self.grid.x_hi, self.grid.nx)
                    iv, ok_v = self._clamp_index(v_next, self.grid.v_lo, self.grid.v_hi, self.grid.nv)
                    succ_safe = safe[ix, iv] & ok_x & ok_v
                    all_d_safe &= succ_safe
                any_u_safe |= all_d_safe
            new_safe = safe & any_u_safe
            self.iterations = it + 1
            if np.array_equal(new_safe, safe):
                break
            safe = new_safe
        self.safe = safe
        self.margin_grid = self._signed_distance_steps(safe)
        return safe

    def _signed_distance_steps(self, safe: np.ndarray) -> np.ndarray:
        """BFS distance (in cells) from the safe/unsafe boundary, positive when safe."""
        dist = np.full(safe.shape, np.inf, dtype=np.float64)
        frontier: List[Tuple[int, int]] = []
        nx, nv = safe.shape
        for i in range(nx):
            for j in range(nv):
                if not safe[i, j]:
                    dist[i, j] = 0.0
                    frontier.append((i, j))
        level = 0.0
        while frontier:
            level += 1.0
            nxt: List[Tuple[int, int]] = []
            for i, j in frontier:
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < nx and 0 <= nj < nv and np.isinf(dist[ni, nj]):
                        dist[ni, nj] = level
                        nxt.append((ni, nj))
            frontier = nxt
        return np.where(safe, dist, -np.where(np.isinf(dist), 1.0, dist + 1.0))

    def _require_computed(self) -> None:
        if self.safe is None or self.margin_grid is None:
            raise RuntimeError("call compute() first")

    def is_safe(self, x: float, v: float) -> bool:
        self._require_computed()
        ix, ok_x = self._clamp_index(np.array([x]), self.grid.x_lo, self.grid.x_hi, self.grid.nx)
        iv, ok_v = self._clamp_index(np.array([v]), self.grid.v_lo, self.grid.v_hi, self.grid.nv)
        if not (ok_x[0] and ok_v[0]):
            return False
        safe = self.safe
        if safe is None:  # explicit fail-closed guard (never an assert)
            raise RuntimeError("reachability kernel not computed")
        return bool(safe[ix[0], iv[0]])

    def margin(self, x: float, v: float) -> float:
        """Signed grid-step margin: > 0 safe, <= 0 unsafe."""
        self._require_computed()
        ix, ok_x = self._clamp_index(np.array([x]), self.grid.x_lo, self.grid.x_hi, self.grid.nx)
        iv, ok_v = self._clamp_index(np.array([v]), self.grid.v_lo, self.grid.v_hi, self.grid.nv)
        if not (ok_x[0] and ok_v[0]):
            return -1.0
        margin_grid = self.margin_grid
        if margin_grid is None:  # explicit fail-closed guard (never an assert)
            raise RuntimeError("reachability margin not computed")
        dx, dv = self.grid.dx(), self.grid.dv()
        return float(margin_grid[ix[0], iv[0]] * min(dx, dv))

    def compare_with_cbf(
        self,
        h_fn: Callable[[float, float], float],
        *,
        n_samples: int = 2000,
        seed: int = 0,
    ) -> Dict[str, int]:
        """Count where a CBF and the reachability critic disagree."""
        self._require_computed()
        rng = np.random.default_rng(seed)
        xs = rng.uniform(self.grid.x_lo, self.grid.x_hi, n_samples)
        vs = rng.uniform(self.grid.v_lo, self.grid.v_hi, n_samples)
        stats = {"agree_safe": 0, "agree_unsafe": 0, "cbf_unsound": 0, "cbf_conservative": 0}
        for x, v in zip(xs, vs):
            hj = self.is_safe(float(x), float(v))
            cbf = float(h_fn(float(x), float(v))) >= 0.0
            if hj and cbf:
                stats["agree_safe"] += 1
            elif not hj and not cbf:
                stats["agree_unsafe"] += 1
            elif cbf and not hj:
                stats["cbf_unsound"] += 1
            else:
                stats["cbf_conservative"] += 1
        return stats

    def to_dict(self) -> Dict[str, object]:
        self._require_computed()
        safe = self.safe
        if safe is None:  # explicit fail-closed guard (never an assert)
            raise RuntimeError("reachability kernel not computed")
        return {
            "grid": {
                "x": [self.grid.x_lo, self.grid.x_hi, self.grid.nx],
                "v": [self.grid.v_lo, self.grid.v_hi, self.grid.nv],
            },
            "u_max": self.u_max,
            "disturbance": self.disturbance,
            "iterations": self.iterations,
            "safe_cells": int(safe.sum()),
            "total_cells": int(safe.size),
            "safe_ratio": round(float(safe.mean()), 4),
        }
