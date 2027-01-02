"""
Aetheris Hyperdimensional Vector Symbolic Architecture (HD-VSA) Engine.
Inspired by Kanerva (Hyperdimensional Computing) and holographic reduced representations (2025-2026).
Enables zero-shot tool composition and memory binding via algebraic vector operations:
- Binding: circular convolution or elementwise multiply (x * y)
- Bundling: normalized superposition (x + y)
- Clean-up: nearest neighbor cosine resonance in < 1 microsecond.
"""

from __future__ import annotations
import hashlib
import time
from typing import Any, Dict, List, Optional, Union
import numpy as np

from .vector_space_contract import VectorSpaceDescriptor

class HyperdimensionalVSAEngine:
    """Performs holographic composition and algebraic binding of symbolic tool vectors."""

    _instance: Optional[HyperdimensionalVSAEngine] = None

    def __init__(self, hd_dim: int = 128):
        self.hd_dim = int(hd_dim)
        self.space_descriptor = VectorSpaceDescriptor(
            space_id=f"aetheris.hrr_{self.hd_dim}",
            revision=2,
            dimension=self.hd_dim,
            algebra_kind="HRR_CIRCULAR_REAL",
            dtype="float32",
            metric="cosine",
            normalization="unit_l2",
            authority_class="advisory_only",
        )
        self.symbol_memory: Dict[str, np.ndarray] = {}

    @classmethod
    def get_instance(cls) -> HyperdimensionalVSAEngine:
        if cls._instance is None:
            cls._instance = HyperdimensionalVSAEngine()
        return cls._instance

    def get_or_create_symbol(self, name: str) -> np.ndarray:
        """Generates or retrieves a deterministic bipolar hypervector (-1 or +1) for a symbol."""
        if name in self.symbol_memory:
            return self.symbol_memory[name]

        # Generate deterministic pseudo-random bipolar vector
        vec = np.zeros(self.hd_dim, dtype=np.float32)
        for i in range(self.hd_dim):
            h = int(hashlib.sha256(f"{name}_{i}".encode()).hexdigest(), 16)
            vec[i] = 1.0 if (h % 2 == 0) else -1.0

        # Normalize
        norm = np.linalg.norm(vec)
        vec = vec / norm
        self.symbol_memory[name] = vec
        return vec

    def bind_symbols(self, vec_a: np.ndarray, vec_b: np.ndarray) -> np.ndarray:
        """
        Binding operator (association / role-filler binding):
        Uses circular convolution in frequency domain for reversible associative binding.
        """
        fft_a = np.fft.fft(vec_a)
        fft_b = np.fft.fft(vec_b)
        bound = np.fft.ifft(fft_a * fft_b).real.astype(np.float32)
        norm = np.linalg.norm(bound)
        return bound / (norm if norm > 1e-9 else 1.0)

    def unbind_symbols(self, composite: np.ndarray, key_vec: np.ndarray) -> np.ndarray:
        """
        Approximate inverse of circular convolution via circular correlation:
        unbind(c, b) = IFFT(FFT(c) * conj(FFT(b)))
        """
        fft_c = np.fft.fft(composite)
        fft_k = np.fft.fft(key_vec)
        unbound = np.fft.ifft(fft_c * np.conj(fft_k)).real.astype(np.float32)
        norm = float(np.linalg.norm(unbound))
        return unbound / (norm if norm > 1e-9 else 1.0)

    def bundle_symbols(self, vectors: List[np.ndarray]) -> np.ndarray:
        """
        Bundling operator (set superposition):
        Superimposes multiple vectors: V_bundled = norm(sum(v_i)).
        """
        if not vectors:
            return np.zeros(self.hd_dim, dtype=np.float32)
        total = np.sum(vectors, axis=0)
        norm = np.linalg.norm(total)
        return total / (norm if norm > 1e-9 else 1.0)

    def compose_tool_pipeline(self, tool_names: List[str], role_tags: List[str]) -> Dict[str, Any]:
        """Composes an order-sensitive multi-step tool pipeline into one holographic hypervector."""
        if not tool_names or not role_tags or len(tool_names) != len(role_tags):
            raise ValueError("tool_names and role_tags must be non-empty and have equal length")
        t0 = time.perf_counter()
        bound_pairs = []
        step_keys = []
        for step_idx, (t, r) in enumerate(zip(tool_names, role_tags)):
            v_t = self.get_or_create_symbol(t)
            v_r = self.get_or_create_symbol(r)
            v_pos_role = np.roll(v_r, shift=(step_idx * 7) % self.hd_dim)
            bound = self.bind_symbols(v_t, v_pos_role)
            bound_pairs.append(bound)
            step_keys.append((step_idx, t, r, v_pos_role))

        holographic_representation = self.bundle_symbols(bound_pairs)

        step_resonances: List[Dict[str, Any]] = []
        resonances: Dict[str, float] = {}
        for step_idx, t, r, v_pos_role in step_keys:
            vt = self.get_or_create_symbol(t)
            unbound = self.unbind_symbols(holographic_representation, v_pos_role)
            cos = round(float(np.dot(unbound, vt)), 4)
            step_resonances.append({"step": step_idx, "tool": t, "role": r, "resonance": cos})
            resonances[t] = max(resonances.get(t, -1.0), cos)

        return {
            "status": "composed_success",
            "tools_bundled": list(tool_names),
            "roles_bound": list(role_tags),
            "hd_dim": self.hd_dim,
            "space_digest": self.space_descriptor.descriptor_digest(),
            "holographic_vector": holographic_representation.tolist(),
            "step_resonances": step_resonances,
            "constituent_resonances": resonances,
            "authority": False,
            "composition_latency_us": round((time.perf_counter() - t0) * 1e6, 2),
        }

    def factorize_resonator(
        self,
        composite_vec: Union[List[float], np.ndarray],
        candidate_tools: List[str],
        candidate_roles: List[str],
        max_iters: int = 15,
        noise_std: float = 0.03,
        beta: float = 12.0,
        top_k_factors: int = 1,
    ) -> Dict[str, Any]:
        """
        Resonator Network Factorization with Explaining-Away, strict dimension validation,
        and runner-up `ambiguity_gap` reporting (zero silent padding or truncation).
        """
        t0 = time.perf_counter()
        if not candidate_tools or not candidate_roles:
            return {"status": "skipped_empty_codebook", "authority": False}

        s = np.asarray(composite_vec, dtype=np.float32)
        if s.ndim != 1 or int(s.size) != self.hd_dim:
            raise ValueError(f"composite_vec dimension {s.shape} does not match hd_dim={self.hd_dim}")
        if not bool(np.all(np.isfinite(s))):
            raise ValueError("composite_vec contains non-finite values")
        s_norm = float(np.linalg.norm(s))
        if s_norm <= 1e-9:
            raise ValueError("composite_vec has zero norm")
        s = s / s_norm

        t_mat = np.stack([self.get_or_create_symbol(t) for t in candidate_tools], axis=0)
        r_mat = np.stack([self.get_or_create_symbol(r) for r in candidate_roles], axis=0)

        s_residual = s.copy()
        decoded_factors: List[Dict[str, Any]] = []
        n_factors = max(1, int(top_k_factors))

        for factor_idx in range(n_factors):
            rng = np.random.RandomState(42 + factor_idx)
            t_hat = np.mean(t_mat, axis=0) + float(noise_std) * rng.randn(self.hd_dim).astype(np.float32)
            r_hat = np.mean(r_mat, axis=0) + float(noise_std) * rng.randn(self.hd_dim).astype(np.float32)
            t_hat /= (np.linalg.norm(t_hat) + 1e-9)
            r_hat /= (np.linalg.norm(r_hat) + 1e-9)

            converged = False
            iters = 0
            sims_t = np.zeros(len(candidate_tools), dtype=np.float32)
            sims_r = np.zeros(len(candidate_roles), dtype=np.float32)

            for k in range(max(1, int(max_iters))):
                iters = k + 1
                q_t = self.unbind_symbols(s_residual, r_hat)
                sims_t = np.dot(t_mat, q_t)
                exp_t = np.exp(beta * (sims_t - np.max(sims_t)))
                w_t = exp_t / (np.sum(exp_t) + 1e-9)
                t_next = np.dot(w_t, t_mat)
                t_next /= (np.linalg.norm(t_next) + 1e-9)

                q_r = self.unbind_symbols(s_residual, t_next)
                sims_r = np.dot(r_mat, q_r)
                exp_r = np.exp(beta * (sims_r - np.max(sims_r)))
                w_r = exp_r / (np.sum(exp_r) + 1e-9)
                r_next = np.dot(w_r, r_mat)
                r_next /= (np.linalg.norm(r_next) + 1e-9)

                if float(np.dot(t_next, t_hat)) > 0.9995 and float(np.dot(r_next, r_hat)) > 0.9995:
                    t_hat, r_hat = t_next, r_next
                    converged = True
                    break
                t_hat, r_hat = t_next, r_next

            sorted_t = np.sort(sims_t)[::-1]
            sorted_r = np.sort(sims_r)[::-1]
            best_t_idx = int(np.argmax(sims_t))
            best_r_idx = int(np.argmax(sims_r))
            gap_t = float(sorted_t[0] - sorted_t[1]) if len(sorted_t) > 1 else float(sorted_t[0])
            gap_r = float(sorted_r[0] - sorted_r[1]) if len(sorted_r) > 1 else float(sorted_r[0])
            decoded_factors.append({
                "tool": candidate_tools[best_t_idx],
                "role": candidate_roles[best_r_idx],
                "tool_resonance": round(float(sims_t[best_t_idx]), 4),
                "role_resonance": round(float(sims_r[best_r_idx]), 4),
                "tool_ambiguity_gap": round(gap_t, 4),
                "role_ambiguity_gap": round(gap_r, 4),
                "ambiguous": bool(gap_t < 0.05 or gap_r < 0.05),
                "iterations": iters,
                "converged": converged,
            })

            if factor_idx + 1 < n_factors:
                bound_est = self.bind_symbols(t_mat[best_t_idx], r_mat[best_r_idx])
                proj = float(np.dot(s_residual, bound_est))
                s_residual = s_residual - proj * bound_est
                res_norm = float(np.linalg.norm(s_residual))
                if res_norm > 1e-9:
                    s_residual = s_residual / res_norm

        primary = decoded_factors[0]
        return {
            "status": "resonator_factorized",
            "best_tool": primary["tool"],
            "best_role": primary["role"],
            "tool_resonance": primary["tool_resonance"],
            "role_resonance": primary["role_resonance"],
            "tool_ambiguity_gap": primary["tool_ambiguity_gap"],
            "role_ambiguity_gap": primary["role_ambiguity_gap"],
            "ambiguous": primary["ambiguous"],
            "iterations_used": primary["iterations"],
            "converged": primary["converged"],
            "decoded_factors": decoded_factors,
            "authority": False,
            "latency_us": round((time.perf_counter() - t0) * 1e6, 2),
        }

