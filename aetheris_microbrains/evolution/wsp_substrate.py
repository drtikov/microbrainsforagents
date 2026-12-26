"""
Aetheris Weight-Space Programming (WSP) Substrate.
Lightweight, CPU-native neural network substrate for rapid triage,
tool routing, and direct zero-gradient weight-space surgical manipulation.
Runs purely on NumPy / PyTorch CPU with zero GPU requirement (< 10 MB RAM, < 1ms inference).
"""

from __future__ import annotations
import os
import tempfile
from pathlib import Path
from typing import Dict, Any

import numpy as np

from ..core.atomic import atomic_replace


def save_arrays(path: Path, **arrays: Any) -> None:
    """Only publish a complete archive, including when a write fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, **arrays)
        atomic_replace(filename, str(path))
    finally:
        Path(filename).unlink(missing_ok=True)


STORE_DIR = Path("memory/store")
BASE_WEIGHTS_FILE = STORE_DIR / "wsp_base_weights.npz"
ACTIVE_PATCHES_FILE = STORE_DIR / "wsp_active_patches.npz"
WSP_LEDGER_FILE = STORE_DIR / "wsp_ledger.jsonl"


class CPUMicroRouter:
    """
    Lightweight 2-layer perceptron running on CPU.
    Input: d_in dimensional feature vector (representing task/intent embedding)
    Hidden: d_hidden dimensional representation with ReLU
    Output: d_out dimensional logits (representing tool/decision routing)
    """

    def __init__(self, d_in: int = 128, d_hidden: int = 64, d_out: int = 16, seed: int = 42):
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.rng = np.random.default_rng(seed)

        # Base weights (immutable reference)
        self.W1_base: np.ndarray = self._init_weights(d_in, d_hidden)
        self.b1_base: np.ndarray = np.zeros(d_hidden, dtype=np.float32)
        self.W2_base: np.ndarray = self._init_weights(d_hidden, d_out)
        self.b2_base: np.ndarray = np.zeros(d_out, dtype=np.float32)

        # Active delta patches (W_effective = W_base + delta)
        self.delta_W1: np.ndarray = np.zeros_like(self.W1_base)
        self.delta_b1: np.ndarray = np.zeros_like(self.b1_base)
        self.delta_W2: np.ndarray = np.zeros_like(self.W2_base)
        self.delta_b2: np.ndarray = np.zeros_like(self.b2_base)

        self._ensure_storage()
        self.load_or_initialize()

    def _init_weights(self, fan_in: int, fan_out: int) -> np.ndarray:
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        return self.rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)

    def _ensure_storage(self) -> None:
        STORE_DIR.mkdir(parents=True, exist_ok=True)

    def load_or_initialize(self) -> None:
        """Loads base weights and active patches if they exist, or saves initial base state."""
        def read_arrays(path, expected):
            with np.load(path, allow_pickle=False) as data:
                values = [data[key] for key in expected]
            for value, reference in zip(values, expected.values()):
                if (value.shape != reference.shape or value.dtype != reference.dtype
                        or not np.isfinite(value).all()):
                    raise ValueError(f"Incompatible router weights in {path.name}")
            return values

        if BASE_WEIGHTS_FILE.exists():
            self.W1_base, self.b1_base, self.W2_base, self.b2_base = read_arrays(
                BASE_WEIGHTS_FILE, dict(W1=self.W1_base, b1=self.b1_base, W2=self.W2_base, b2=self.b2_base)
            )
        elif ACTIVE_PATCHES_FILE.exists():
            raise ValueError("Cannot load patches without their base weights")
        else:
            self.save_base_weights()

        if ACTIVE_PATCHES_FILE.exists():
            self.delta_W1, self.delta_b1, self.delta_W2, self.delta_b2 = read_arrays(
                ACTIVE_PATCHES_FILE, dict(delta_W1=self.delta_W1, delta_b1=self.delta_b1,
                                          delta_W2=self.delta_W2, delta_b2=self.delta_b2)
            )

    def save_base_weights(self) -> None:
        """Saves base weights to disk."""
        save_arrays(
            BASE_WEIGHTS_FILE,
            W1=self.W1_base,
            b1=self.b1_base,
            W2=self.W2_base,
            b2=self.b2_base,
        )

    def save_active_patches(self) -> None:
        """Saves active delta patches to disk."""
        save_arrays(
            ACTIVE_PATCHES_FILE,
            delta_W1=self.delta_W1,
            delta_b1=self.delta_b1,
            delta_W2=self.delta_W2,
            delta_b2=self.delta_b2,
        )

    def commit_patches(self, **updates: np.ndarray) -> None:
        """Stage a replacement and publish in memory only after a successful write."""
        arrays = {key: getattr(self, key) for key in ("delta_W1", "delta_W2", "delta_b1", "delta_b2")}
        for key, value in updates.items():
            value = np.asarray(value, dtype=np.float32)
            if key not in arrays or value.shape != arrays[key].shape or not np.isfinite(value).all():
                raise ValueError("Invalid patch array")
            arrays[key] = value.copy()
        save_arrays(ACTIVE_PATCHES_FILE, **arrays)
        for key, value in arrays.items():
            setattr(self, key, value)

    def reset_patches(self) -> None:
        """Roll back all active patches to base state."""
        self.commit_patches(
            delta_W1=np.zeros_like(self.W1_base), delta_b1=np.zeros_like(self.b1_base),
            delta_W2=np.zeros_like(self.W2_base), delta_b2=np.zeros_like(self.b2_base),
        )

    @property
    def W1_effective(self) -> np.ndarray:
        return self.W1_base + self.delta_W1

    @property
    def b1_effective(self) -> np.ndarray:
        return self.b1_base + self.delta_b1

    @property
    def W2_effective(self) -> np.ndarray:
        return self.W2_base + self.delta_W2

    @property
    def b2_effective(self) -> np.ndarray:
        return self.b2_base + self.delta_b2

    def forward(self, x: np.ndarray, use_patches: bool = True) -> np.ndarray:
        """
        Forward inference on CPU (< 0.1ms).
        x: (batch_size, d_in) or (d_in,)
        """
        x_in = np.asarray(x, dtype=np.float32)
        single = x_in.ndim == 1
        if single:
            x_in = x_in[np.newaxis, :]

        if use_patches:
            W1, b1 = self.W1_effective, self.b1_effective
            W2, b2 = self.W2_effective, self.b2_effective
        else:
            W1, b1 = self.W1_base, self.b1_base
            W2, b2 = self.W2_base, self.b2_base

        # Layer 1: ReLU(x @ W1 + b1)
        h = np.maximum(0.0, np.matmul(x_in, W1) + b1)
        # Layer 2: logits = h @ W2 + b2
        logits = np.matmul(h, W2) + b2
        return logits.squeeze(0) if single else logits

    def route_decision(self, feature_vec: np.ndarray) -> int:
        """Returns the top predicted routing category index."""
        logits = self.forward(feature_vec, use_patches=True)
        return int(np.argmax(logits))


class ROMEAssociativeMemory:
    """
    Linear Associative Key-Value Memory Matrix.
    W_mem in R^{d_out x d_in} where Memory output y = W_mem @ k
    Supports Rank-One Model Editing (ROME) closed-form zero-gradient updates:
        Delta W = (v - W @ k) @ (C^{-1} @ k)^T / (k^T @ C^{-1} @ k)
    """

    def __init__(self, d_key: int = 64, d_val: int = 64, seed: int = 42):
        self.d_key = d_key
        self.d_val = d_val
        rng = np.random.default_rng(seed)
        self.W_mem = rng.standard_normal((d_val, d_key), dtype=np.float32) * 0.05
        # Covariance matrix C initialized to Identity * lambda
        self.C_inv = np.eye(d_key, dtype=np.float32)

    def retrieve(self, key_vector: np.ndarray) -> np.ndarray:
        """Associative recall: y = W_mem @ k."""
        k = np.asarray(key_vector, dtype=np.float32)
        return np.matmul(self.W_mem, k)

    def apply_rome_edit(self, key: np.ndarray, target_val: np.ndarray) -> Dict[str, Any]:
        """
        Closed-form Rank-One Model Edit (ROME).
        Surgically binds `key` -> `target_val` exactly without modifying other orthogonal concepts.
        """
        k = np.asarray(key, dtype=np.float32).reshape(-1, 1)  # (d_key, 1)
        v = np.asarray(target_val, dtype=np.float32).reshape(-1, 1)  # (d_val, 1)

        if (k.shape != (self.d_key, 1) or v.shape != (self.d_val, 1)
                or not np.isfinite(k).all() or not np.isfinite(v).all() or not np.any(k)):
            raise ValueError("Invalid associative memory input")
        # Current prediction
        curr_v = np.matmul(self.W_mem, k)
        err = v - curr_v  # (d_val, 1)

        # Closed form update: Delta W = err @ (C_inv @ k)^T / (k^T @ C_inv @ k)
        c_k = np.matmul(self.C_inv, k)  # (d_key, 1)
        denom = max(float(np.matmul(k.T, c_k)[0, 0]), 1e-6)

        delta_W = np.matmul(err, c_k.T) / denom

        # Apply surgical update
        self.W_mem += delta_W

        # Update covariance inverse via Sherman-Morrison and maintain symmetry / PD floor
        self.C_inv -= np.matmul(c_k, c_k.T) / (1.0 + denom)
        self.C_inv = (
            0.5 * (self.C_inv + self.C_inv.T)
            + 1e-6 * np.eye(self.d_key, dtype=np.float32)
        ).astype(np.float32)

        # Verify recall error
        new_v = np.matmul(self.W_mem, k)
        residual_norm = float(np.linalg.norm(v - new_v))

        return {
            "status": "success",
            "residual_norm": residual_norm,
            "delta_norm": float(np.linalg.norm(delta_W)),
            "delta_max": float(np.max(np.abs(delta_W))),
        }
