"""Interval-bounds verification and CEGIS-style synthesis for neural CBFs.

Implements the verification half of the neural-CBF loop:

* interval arithmetic and interval forward/backward passes through ReLU nets,
* symbolic derivative bounds (interval Jacobian through activation masks),
* a sound per-box CBF condition check:
  ``exists u in [u_lo, u_hi] : Lf h + Lg h u + alpha h >= 0``
  proved when the *lower* bound of the best achievable derivative is >= 0, and
  refuted when the *upper* bound is < 0,
* branch-and-bound over the state domain to shrink the undecided region.

Bounds are deliberately conservative: a box is never reported ``certified``
unless every quantity involved is an over-approximation of the true set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Protocol, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Interval arithmetic
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Interval:
    lo: np.ndarray
    hi: np.ndarray

    def __post_init__(self) -> None:
        lo = np.asarray(self.lo, dtype=np.float64)
        hi = np.asarray(self.hi, dtype=np.float64)
        lo, hi = np.broadcast_arrays(lo, hi)
        if np.any(lo > hi + 1e-12):
            raise ValueError("interval lo must be <= hi")
        object.__setattr__(self, "lo", np.array(lo, dtype=np.float64))
        object.__setattr__(self, "hi", np.array(hi, dtype=np.float64))

    @classmethod
    def constant(cls, value: Sequence[float] | np.ndarray | float) -> "Interval":
        arr = np.asarray(value, dtype=np.float64)
        return cls(arr, arr)

    @classmethod
    def point(cls, value: float) -> "Interval":
        return cls(np.array(value), np.array(value))

    @classmethod
    def eye(cls, n: int) -> "Interval":
        return cls(np.eye(n), np.eye(n))

    def __add__(self, other: "Interval") -> "Interval":
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other: "Interval") -> "Interval":
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def __neg__(self) -> "Interval":
        return Interval(-self.hi, -self.lo)

    def __mul__(self, other: "Interval") -> "Interval":
        a, b = self.lo, self.hi
        c, d = other.lo, other.hi
        lo = np.minimum(np.minimum(a * c, a * d), np.minimum(b * c, b * d))
        hi = np.maximum(np.maximum(a * c, a * d), np.maximum(b * c, b * d))
        return Interval(lo, hi)

    def __rmul__(self, scalar: float) -> "Interval":
        return self * Interval.constant(scalar)

    def __matmul__(self, other: "Interval") -> "Interval":
        if self.lo.ndim == 1 and other.lo.ndim == 1:
            if self.lo.shape != other.lo.shape:
                raise ValueError("dot product dimension mismatch")
            prod = self * other
            return Interval(np.array(prod.lo.sum()), np.array(prod.hi.sum()))
        if self.lo.ndim == 1 and other.lo.ndim == 2:
            row = Interval(self.lo[None, :], self.hi[None, :])
            res = row @ other
            return Interval(res.lo[0], res.hi[0])
        if self.lo.ndim == 2 and other.lo.ndim == 1:
            a, b, c, d = self.lo, self.hi, other.lo, other.hi
            prods_lo = np.stack([a * c, a * d, b * c, b * d], axis=0)
            prods_hi = prods_lo
            return Interval(prods_lo.min(axis=0).sum(axis=1), prods_hi.max(axis=0).sum(axis=1))
        if self.lo.ndim == 2 and other.lo.ndim == 2:
            cols = []
            for j in range(other.lo.shape[1]):
                col = Interval(other.lo[:, j], other.hi[:, j])
                cols.append((self @ col).lo)
            lo = np.stack(cols, axis=1)
            cols_hi = []
            for j in range(other.lo.shape[1]):
                col = Interval(other.lo[:, j], other.hi[:, j])
                cols_hi.append((self @ col).hi)
            return Interval(lo, np.stack(cols_hi, axis=1))
        raise TypeError("interval matmul supports 2D@1D and 2D@2D")

    def relu(self) -> "Interval":
        return Interval(np.maximum(0.0, self.lo), np.maximum(0.0, self.hi))

    def scalar(self) -> "Interval":
        return Interval(np.array(float(self.lo.reshape(-1)[0])), np.array(float(self.hi.reshape(-1)[0])))

    def row(self, i: int) -> "Interval":
        return Interval(self.lo[i], self.hi[i])

    def width(self) -> np.ndarray:
        return self.hi - self.lo


# ---------------------------------------------------------------------------
# ReLU networks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReLULayer:
    W: np.ndarray
    b: np.ndarray

    def __post_init__(self) -> None:
        W = np.asarray(self.W, dtype=np.float64)
        b = np.asarray(self.b, dtype=np.float64).flatten()
        if W.ndim != 2 or W.shape[0] != b.shape[0]:
            raise ValueError("layer weight/bias shape mismatch")
        object.__setattr__(self, "W", W)
        object.__setattr__(self, "b", b)

    def affine_interval(self, inp: Interval) -> Interval:
        return Interval(self.W, self.W) @ inp + Interval.constant(self.b)


class ReLUNetwork:
    """Small fully-connected ReLU network with interval semantics."""

    def __init__(self, layers: Sequence[ReLULayer]):
        if not layers:
            raise ValueError("network needs at least one layer")
        for prev, nxt in zip(layers, layers[1:]):
            if prev.W.shape[0] != nxt.W.shape[1]:
                raise ValueError("layer dimensions do not chain")
        self.layers = list(layers)

    @property
    def in_dim(self) -> int:
        return int(self.layers[0].W.shape[1])

    @property
    def out_dim(self) -> int:
        return int(self.layers[-1].W.shape[0])

    def forward(self, x: Sequence[float]) -> np.ndarray:
        z = np.asarray(x, dtype=np.float64).flatten()
        if z.shape != (self.in_dim,):
            raise ValueError("input dimension mismatch")
        for layer in self.layers:
            z = np.maximum(0.0, layer.W @ z + layer.b)
        return z

    def interval_forward(self, box: Interval) -> Interval:
        z = box
        for layer in self.layers:
            z = layer.affine_interval(z).relu()
        return z

    def jacobian_interval(self, box: Interval) -> Interval:
        """Interval over all Jacobians d h / d x for x in ``box`` (symbolic bounds)."""
        J = Interval.eye(self.in_dim)
        z = box
        for layer in self.layers:
            pre = layer.affine_interval(z)
            J_pre = Interval(layer.W, layer.W) @ J
            mask_lo = (pre.lo > 0).astype(np.float64)
            mask_hi = (pre.hi > 0).astype(np.float64)
            mask = Interval(mask_lo[:, None], mask_hi[:, None])
            J = mask * J_pre
            z = pre.relu()
        return J


# ---------------------------------------------------------------------------
# Barrier / dynamics oracles
# ---------------------------------------------------------------------------

class BarrierOracle(Protocol):
    def h_interval(self, box: Interval) -> Interval: ...
    def grad_interval(self, box: Interval) -> Interval: ...


class DynamicsOracle(Protocol):
    def f_interval(self, box: Interval) -> Interval: ...
    def g_interval(self, box: Interval) -> Interval: ...


class ReLUNetworkBarrier:
    """Scalar-output ReLU network used as a candidate CBF."""

    def __init__(self, network: ReLUNetwork):
        if network.out_dim != 1:
            raise ValueError("barrier network must have a scalar output")
        self.network = network

    def h_interval(self, box: Interval) -> Interval:
        return self.network.interval_forward(box).scalar()

    def grad_interval(self, box: Interval) -> Interval:
        return self.network.jacobian_interval(box).row(0)


class AnalyticBarrier:
    """Adapter for closed-form barriers with interval implementations (tests / KAN)."""

    def __init__(self, h_interval_fn, grad_interval_fn):
        self._h = h_interval_fn
        self._grad = grad_interval_fn

    def h_interval(self, box: Interval) -> Interval:
        return self._h(box)

    def grad_interval(self, box: Interval) -> Interval:
        return self._grad(box)


class LinearDynamicsOracle:
    """xdot = A x + B u with interval state boxes."""

    def __init__(self, A: np.ndarray, B: np.ndarray):
        self.A = np.asarray(A, dtype=np.float64)
        self.B = np.asarray(B, dtype=np.float64)

    def f_interval(self, box: Interval) -> Interval:
        return Interval(self.A, self.A) @ box

    def g_interval(self, box: Interval) -> Interval:
        return Interval.constant(self.B)


# ---------------------------------------------------------------------------
# Per-box verification
# ---------------------------------------------------------------------------

@dataclass
class BoxResult:
    status: str  # "certified" | "counterexample" | "unknown" | "outside"
    h_lo: float
    h_hi: float
    best_lower: float
    best_upper: float
    box_lo: np.ndarray
    box_hi: np.ndarray

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "h": [round(self.h_lo, 6), round(self.h_hi, 6)],
            "best_derivative": [round(self.best_lower, 6), round(self.best_upper, 6)],
        }


def verify_box(
    barrier: BarrierOracle,
    dynamics: DynamicsOracle,
    box: Interval,
    *,
    alpha: float = 1.0,
    u_lo: Sequence[float] = (-1.0,),
    u_hi: Sequence[float] = (1.0,),
) -> BoxResult:
    """Sound CBF condition check on one state box."""
    u_lo_arr = np.asarray(u_lo, dtype=np.float64).flatten()
    u_hi_arr = np.asarray(u_hi, dtype=np.float64).flatten()
    if u_lo_arr.shape != u_hi_arr.shape or np.any(u_lo_arr > u_hi_arr):
        raise ValueError("invalid control box")
    h = barrier.h_interval(box)
    h_lo = float(np.asarray(h.lo).reshape(-1)[0])
    h_hi = float(np.asarray(h.hi).reshape(-1)[0])
    if h_hi < 0.0:
        return BoxResult("outside", h_lo, h_hi, 0.0, 0.0, box.lo, box.hi)
    gh = barrier.grad_interval(box)
    f = dynamics.f_interval(box)
    g = dynamics.g_interval(box)
    Lf = gh @ f
    Lg = gh @ g
    if Lg.lo.shape != u_lo_arr.shape:
        raise ValueError("control dimension mismatch between Lg h and u box")
    lower_sum = 0.0
    upper_sum = 0.0
    for j, (a, b) in enumerate(zip(u_lo_arr, u_hi_arr)):
        lo, hi = float(Lg.lo[j]), float(Lg.hi[j])
        lower_sum += max(min(lo * a, hi * a), min(lo * b, hi * b))
        upper_sum += max(max(lo * a, hi * a), max(lo * b, hi * b))
    lf_lo = float(np.asarray(Lf.lo).reshape(-1)[0])
    lf_hi = float(np.asarray(Lf.hi).reshape(-1)[0])
    best_lower = lf_lo + lower_sum + alpha * h_lo
    best_upper = lf_hi + upper_sum + alpha * h_hi
    if best_lower >= 0.0:
        status = "certified"
    elif best_upper < 0.0:
        status = "counterexample"
    else:
        status = "unknown"
    return BoxResult(status, h_lo, h_hi, best_lower, best_upper, box.lo, box.hi)


# ---------------------------------------------------------------------------
# Branch and bound
# ---------------------------------------------------------------------------

@dataclass
class VerificationReport:
    certified: List[BoxResult] = field(default_factory=list)
    counterexamples: List[BoxResult] = field(default_factory=list)
    unknown: List[BoxResult] = field(default_factory=list)
    outside: int = 0
    boxes_processed: int = 0

    @property
    def certified_ratio(self) -> float:
        decided = len(self.certified) + len(self.unknown) + len(self.counterexamples)
        return len(self.certified) / decided if decided else 0.0

    def to_dict(self) -> dict:
        return {
            "certified": len(self.certified),
            "counterexamples": len(self.counterexamples),
            "unknown": len(self.unknown),
            "outside": self.outside,
            "boxes_processed": self.boxes_processed,
            "certified_ratio": round(self.certified_ratio, 4),
        }


class BranchAndBoundVerifier:
    """Split undecided boxes on the widest dimension until certified or bounded."""

    def __init__(
        self,
        barrier: BarrierOracle,
        dynamics: DynamicsOracle,
        *,
        alpha: float = 1.0,
        u_lo: Sequence[float] = (-1.0,),
        u_hi: Sequence[float] = (1.0,),
        max_depth: int = 6,
        max_boxes: int = 4096,
        min_width: float = 1e-3,
    ):
        self.barrier = barrier
        self.dynamics = dynamics
        self.alpha = float(alpha)
        self.u_lo = tuple(float(v) for v in u_lo)
        self.u_hi = tuple(float(v) for v in u_hi)
        self.max_depth = int(max_depth)
        self.max_boxes = int(max_boxes)
        self.min_width = float(min_width)

    def verify(self, domain_lo: Sequence[float], domain_hi: Sequence[float]) -> VerificationReport:
        lo = np.asarray(domain_lo, dtype=np.float64).flatten()
        hi = np.asarray(domain_hi, dtype=np.float64).flatten()
        if lo.shape != hi.shape or np.any(lo > hi):
            raise ValueError("invalid domain box")
        report = VerificationReport()
        stack: List[Tuple[np.ndarray, np.ndarray, int]] = [(lo, hi, 0)]
        while stack and report.boxes_processed < self.max_boxes:
            b_lo, b_hi, depth = stack.pop()
            report.boxes_processed += 1
            res = verify_box(
                self.barrier, self.dynamics, Interval(b_lo, b_hi),
                alpha=self.alpha, u_lo=self.u_lo, u_hi=self.u_hi,
            )
            if res.status == "outside":
                report.outside += 1
            elif res.status == "certified":
                report.certified.append(res)
            elif res.status == "counterexample":
                report.counterexamples.append(res)
            elif depth >= self.max_depth or float(np.max(b_hi - b_lo)) <= self.min_width:
                report.unknown.append(res)
            else:
                axis = int(np.argmax(b_hi - b_lo))
                mid = 0.5 * (b_lo[axis] + b_hi[axis])
                left_hi = b_hi.copy()
                left_hi[axis] = mid
                right_lo = b_lo.copy()
                right_lo[axis] = mid
                stack.append((right_lo, b_hi.copy(), depth + 1))
                stack.append((b_lo.copy(), left_hi, depth + 1))
        return report
