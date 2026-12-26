"""Compare candidate router deltas on seeded synthetic inputs without changing the live router."""

from __future__ import annotations
from copy import copy
import time
from typing import Dict, Optional, Any

import numpy as np

from .wsp_substrate import CPUMicroRouter


class InMemoryABProbe:
    """
    In-memory evaluation battery for candidate weight mutations.
    """

    def __init__(self, router: CPUMicroRouter, n_probes: int = 5, seed: int = 42):
        if n_probes < 1:
            raise ValueError("n_probes must be positive")
        self.router = router
        self.n_probes = n_probes
        self.rng = np.random.default_rng(seed)

        # Fixed validation benchmark vectors
        self.benchmark_tasks = [
            self.rng.standard_normal(router.d_in).astype(np.float32) for _ in range(n_probes)
        ]
        # Benchmark ground truth baseline routes under base weights
        self.baseline_routes = [
            router.route_decision(x) for x in self.benchmark_tasks
        ]

    def evaluate_candidate_patch(
        self,
        candidate_delta_W1: np.ndarray,
        candidate_delta_W2: np.ndarray,
        v_attractor: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Temporarily overlays candidate deltas in-memory, evaluates performance,
        and returns a pass/fail decision with metrics.
        """
        candidate = copy(self.router)
        for name, value in (("delta_W1", candidate_delta_W1), ("delta_W2", candidate_delta_W2)):
            value = np.asarray(value, dtype=np.float32)
            if value.shape != getattr(candidate, name).shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid candidate {name}")
            setattr(candidate, name, value.copy())

        t0 = time.perf_counter()
        candidate_routes = []
        for x in self.benchmark_tasks:
            candidate_routes.append(candidate.route_decision(x))
        t1 = time.perf_counter()

        eval_time_ms = (t1 - t0) * 1000

        # Measure agreement with the reference routes.
        agreements = sum(1 for c, b in zip(candidate_routes, self.baseline_routes) if c == b)
        stability_ratio = agreements / len(self.baseline_routes)

        # Check attractor suppression if attractor vector provided
        attractor_suppressed = residual_projection = baseline_projection = None
        if v_attractor is not None:
            v = np.asarray(v_attractor, dtype=float).flatten()
            norm = np.linalg.norm(v)
            if not np.isfinite(norm) or norm == 0 or len(v) not in self.router.W1_base.shape:
                raise ValueError("Invalid attractor direction")
            v /= norm

            def projection(weights):
                proj = v @ weights if len(v) == weights.shape[0] else weights @ v
                return float(np.mean(np.abs(proj)))

            baseline_projection = projection(self.router.W1_effective)
            residual_projection = projection(candidate.W1_effective)
            attractor_suppressed = residual_projection < baseline_projection

        passed = stability_ratio >= 0.4 and attractor_suppressed is not False and eval_time_ms < 5.0

        return {
            "passed": passed,
            "stability_ratio": round(stability_ratio, 2),
            "attractor_suppressed": attractor_suppressed,
            "residual_projection": residual_projection,
            "baseline_projection": baseline_projection,
            "eval_time_ms": round(eval_time_ms, 3),
            "probes_evaluated": self.n_probes,
        }

