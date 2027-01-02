"""Tier-0 Typed Vector Space Algebra & Cross-Space Contamination Firewall (pure stdlib).

Implements `vector-space-contract/1`, separating authoritative physical spline
control vectors (`PHYSICAL_SPLINE_CANONICAL_I64`) from non-authoritative
visual, retrieval, VSA, Count-Sketch, and bit-packed HDC vector spaces
(`authority_class != "control_certified_candidate"`).

Zero NumPy, zero bare `assert` statements (safe under `python -O`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Dict, FrozenSet, Optional, Sequence, Tuple

SCHEMA_VERSION = "vector-space-contract/1"

VALID_ALGEBRA_KINDS: FrozenSet[str] = frozenset({
    "PHYSICAL_SPLINE_CANONICAL_I64",
    "VISUAL_BOTTLENECK_LATENT",
    "BIPOLAR_PACKED_BITS",
    "HRR_CIRCULAR_REAL",
    "WEIGHT_COUNTSKETCH_REAL",
    "DENSE_UNIT_EMBEDDING",
})

ALLOWED_OPERATORS_BY_ALGEBRA: Dict[str, FrozenSet[str]] = {
    "PHYSICAL_SPLINE_CANONICAL_I64": frozenset({
        "two_segment_certify",
        "interval_bus_certify",
        "bernstein_sample",
        "local_c1_brake",
        "canonical_digest",
    }),
    "VISUAL_BOTTLENECK_LATENT": frozenset({
        "norm_check",
        "l1_delta",
        "cosine_diversity",
        "streaming_digest",
    }),
    "BIPOLAR_PACKED_BITS": frozenset({
        "xor_bind",
        "majority_bundle",
        "hamming_popcount",
    }),
    "HRR_CIRCULAR_REAL": frozenset({
        "fft_circular_bind",
        "wiener_unbind",
        "superposition_bundle",
        "cosine",
    }),
    "WEIGHT_COUNTSKETCH_REAL": frozenset({
        "signed_countsketch_upsert",
        "signed_countsketch_subtract",
        "hadamard_bind",
        "cosine",
    }),
    "DENSE_UNIT_EMBEDDING": frozenset({
        "cosine",
        "dot_unit",
    }),
}

ALGEBRA_KIND_CODES: Dict[str, int] = {
    "PHYSICAL_SPLINE_CANONICAL_I64": 0,
    "VISUAL_BOTTLENECK_LATENT": 1,
    "BIPOLAR_PACKED_BITS": 2,
    "HRR_CIRCULAR_REAL": 3,
    "WEIGHT_COUNTSKETCH_REAL": 4,
    "DENSE_UNIT_EMBEDDING": 5,
}

OPERATOR_CODES: Dict[str, int] = {
    "two_segment_certify": 0,
    "interval_bus_certify": 1,
    "bernstein_sample": 2,
    "local_c1_brake": 3,
    "canonical_digest": 4,
    "norm_check": 10,
    "l1_delta": 11,
    "cosine_diversity": 12,
    "streaming_digest": 13,
    "xor_bind": 20,
    "majority_bundle": 21,
    "hamming_popcount": 22,
    "fft_circular_bind": 30,
    "wiener_unbind": 31,
    "superposition_bundle": 32,
    "signed_countsketch_upsert": 40,
    "signed_countsketch_subtract": 41,
    "hadamard_bind": 42,
    "cosine": 50,
    "dot_unit": 51,
}

AUTHORITY_CLASS_CODES: Dict[str, int] = {
    "advisory_only": 0,
    "advisory_observation": 1,
    "control_certified_candidate": 2,
}

VERDICT_REASONS: Dict[int, str] = {
    0: "vector_space_operation_allowed",
    1: "invalid_vector_space_descriptor",
    2: "cross_space_id_or_revision_mismatch",
    3: "cross_space_dimension_mismatch",
    4: "operator_forbidden_for_algebra_kind",
    5: "advisory_vector_cannot_claim_control_authority",
    6: "non_finite_or_invalid_vector_payload",
    7: "zero_norm_vector_rejected",
}


def _is_finite_real(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


@dataclass(frozen=True)
class VectorSpaceDescriptor:
    """Immutable schema binding identity, algebra, units, and authority class of a vector space."""

    space_id: str
    revision: int
    dimension: int
    algebra_kind: str
    dtype: str = "float32"
    metric: str = "cosine"
    unit_frame: str = "dimensionless"
    normalization: str = "none"
    producer_revision: str = "v1"
    authority_class: str = "advisory_only"

    def __post_init__(self) -> None:
        sid = str(self.space_id or "").strip()
        if not sid:
            raise ValueError("space_id must be non-empty")
        if int(self.revision) < 1:
            raise ValueError(f"revision must be >= 1, got {self.revision}")
        if int(self.dimension) < 1:
            raise ValueError(f"dimension must be >= 1, got {self.dimension}")
        kind = str(self.algebra_kind or "").strip()
        if kind not in VALID_ALGEBRA_KINDS:
            raise ValueError(f"unsupported algebra_kind: {kind!r}")
        auth = str(self.authority_class or "").strip()
        if auth not in AUTHORITY_CLASS_CODES:
            raise ValueError(f"unsupported authority_class: {auth!r}")
        if auth == "control_certified_candidate" and kind != "PHYSICAL_SPLINE_CANONICAL_I64":
            raise ValueError(f"algebra_kind {kind!r} cannot hold control_certified_candidate authority")
        if kind == "PHYSICAL_SPLINE_CANONICAL_I64" and str(self.unit_frame or "").strip() in ("", "dimensionless"):
            raise ValueError("PHYSICAL_SPLINE_CANONICAL_I64 requires explicit physical unit_frame")
        if kind == "DENSE_UNIT_EMBEDDING" and str(self.normalization or "").strip() != "unit_l2":
            raise ValueError("DENSE_UNIT_EMBEDDING requires normalization='unit_l2'")
        if kind == "BIPOLAR_PACKED_BITS" and int(self.dimension) % 32 != 0:
            raise ValueError(f"BIPOLAR_PACKED_BITS dimension must be a multiple of 32, got {self.dimension}")

    @property
    def algebra_kind_code(self) -> int:
        return ALGEBRA_KIND_CODES[self.algebra_kind]

    @property
    def authority_class_code(self) -> int:
        return AUTHORITY_CLASS_CODES[self.authority_class]

    @property
    def tag_u32(self) -> int:
        return int(self.descriptor_digest()[:8], 16)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "space_id": str(self.space_id),
            "revision": int(self.revision),
            "dimension": int(self.dimension),
            "algebra_kind": str(self.algebra_kind),
            "dtype": str(self.dtype),
            "metric": str(self.metric),
            "unit_frame": str(self.unit_frame),
            "normalization": str(self.normalization),
            "producer_revision": str(self.producer_revision),
            "authority_class": str(self.authority_class),
        }

    @classmethod
    def from_mapping(cls, data: Dict[str, Any]) -> "VectorSpaceDescriptor":
        return cls(
            space_id=str(data["space_id"]),
            revision=int(data.get("revision", 1)),
            dimension=int(data["dimension"]),
            algebra_kind=str(data["algebra_kind"]),
            dtype=str(data.get("dtype", "float32")),
            metric=str(data.get("metric", "cosine")),
            unit_frame=str(data.get("unit_frame", "dimensionless")),
            normalization=str(data.get("normalization", "none")),
            producer_revision=str(data.get("producer_revision", "v1")),
            authority_class=str(data.get("authority_class", "advisory_only")),
        )

    def descriptor_digest(self) -> str:
        canon = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(canon).hexdigest()

    def validate_operation(
        self,
        op: str,
        other: Optional["VectorSpaceDescriptor"] = None,
        *,
        require_control_authority: bool = False,
    ) -> Dict[str, Any]:
        op_name = str(op or "").strip()
        if require_control_authority and self.authority_class != "control_certified_candidate":
            return {
                "ok": False,
                "verdict": 5,
                "reason": VERDICT_REASONS[5],
                "schema": SCHEMA_VERSION,
                "authority": False,
            }
        allowed_ops = ALLOWED_OPERATORS_BY_ALGEBRA.get(self.algebra_kind, frozenset())
        if op_name not in allowed_ops:
            return {
                "ok": False,
                "verdict": 4,
                "reason": f"{VERDICT_REASONS[4]}:{op_name}",
                "schema": SCHEMA_VERSION,
                "authority": False,
            }
        if other is not None:
            if (
                self.space_id != other.space_id
                or self.revision != other.revision
                or self.algebra_kind != other.algebra_kind
                or self.producer_revision != other.producer_revision
                or self.unit_frame != other.unit_frame
                or self.dtype != other.dtype
                or self.metric != other.metric
                or self.normalization != other.normalization
                or self.authority_class != other.authority_class
            ):
                return {
                    "ok": False,
                    "verdict": 2,
                    "reason": VERDICT_REASONS[2],
                    "schema": SCHEMA_VERSION,
                    "authority": False,
                }
            if self.dimension != other.dimension:
                return {
                    "ok": False,
                    "verdict": 3,
                    "reason": VERDICT_REASONS[3],
                    "schema": SCHEMA_VERSION,
                    "authority": False,
                }
            if require_control_authority and other.authority_class != "control_certified_candidate":
                return {
                    "ok": False,
                    "verdict": 5,
                    "reason": VERDICT_REASONS[5],
                    "schema": SCHEMA_VERSION,
                    "authority": False,
                }
        return {
            "ok": True,
            "verdict": 0,
            "reason": VERDICT_REASONS[0],
            "schema": SCHEMA_VERSION,
            "authority": self.authority_class == "control_certified_candidate" and require_control_authority,
        }

    def validate_vector_1d(
        self,
        vec: Sequence[Any],
        *,
        allow_zero_norm: bool = False,
        require_unit_norm: bool = True,
        unit_norm_tol: float = 1e-3,
    ) -> Tuple[bool, str]:
        if isinstance(vec, (str, bytes, dict)):
            return False, "invalid_container_type"
        try:
            length = len(vec)
        except TypeError:
            return False, "sequence_has_no_length"
        if self.algebra_kind == "BIPOLAR_PACKED_BITS":
            expected_words = self.dimension // 32
            if length != expected_words:
                return False, f"packed_word_dim_mismatch:{length}!={expected_words}"
            for item in vec:
                if isinstance(item, bool) or not isinstance(item, int) or item < 0 or item > 0xFFFF_FFFF:
                    return False, "invalid_u32_word"
            return True, "ok"
        if length != self.dimension:
            return False, f"dim_mismatch:{length}!={self.dimension}"
        sq = 0.0
        for item in vec:
            if not _is_finite_real(item):
                return False, "non_finite_component"
            fv = float(item)
            sq += fv * fv
        if not allow_zero_norm and sq <= 1e-24:
            return False, "zero_norm_vector"
        if self.normalization == "unit_l2" and require_unit_norm and sq > 1e-24:
            norm = math.sqrt(sq)
            if abs(norm - 1.0) > float(unit_norm_tol):
                return False, "vector_not_unit_l2_normalized"
        return True, "ok"


def validate_vector_space_compatibility_pure(
    *,
    lhs_tag: int,
    rhs_tag: int,
    lhs_dim: int,
    rhs_dim: int,
    lhs_rev: int,
    rhs_rev: int,
    algebra_kind_code: int,
    op_code: int,
    authority_class_code: int,
    require_control_authority: bool,
) -> Tuple[int, bool]:
    """Pure-integer reference mirroring `#![no_std]` Rust `eval_vector_space_compatibility`."""
    if lhs_dim == 0 or rhs_dim == 0 or lhs_rev == 0 or rhs_rev == 0 or algebra_kind_code > 5:
        return 1, False
    if require_control_authority and (authority_class_code != 2 or algebra_kind_code != 0):
        return 5, False
    if lhs_tag != rhs_tag or lhs_rev != rhs_rev:
        return 2, False
    if lhs_dim != rhs_dim:
        return 3, False
    op_allowed = False
    if algebra_kind_code == 0:
        op_allowed = op_code in (0, 1, 2, 3, 4)
    elif algebra_kind_code == 1:
        op_allowed = op_code in (10, 11, 12, 13)
    elif algebra_kind_code == 2:
        op_allowed = op_code in (20, 21, 22)
    elif algebra_kind_code == 3:
        op_allowed = op_code in (30, 31, 32, 50)
    elif algebra_kind_code == 4:
        op_allowed = op_code in (40, 41, 42, 50)
    elif algebra_kind_code == 5:
        op_allowed = op_code in (50, 51)
    if not op_allowed:
        return 4, False
    return 0, True


__all__ = [
    "ALGEBRA_KIND_CODES",
    "ALLOWED_OPERATORS_BY_ALGEBRA",
    "AUTHORITY_CLASS_CODES",
    "OPERATOR_CODES",
    "SCHEMA_VERSION",
    "VALID_ALGEBRA_KINDS",
    "VERDICT_REASONS",
    "VectorSpaceDescriptor",
    "validate_vector_space_compatibility_pure",
]
