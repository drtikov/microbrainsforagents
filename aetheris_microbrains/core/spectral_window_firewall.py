"""Spectral & Windowed Feature Extraction Firewall (pure stdlib).

Refuses invalid time-series inputs before FFT, envelope, or spectral peak claims
and deterministically audits coherent window normalization:
  1. :class:`ContiguousSamplingAuditor`: Rejects short windows, ``None``/boolean/
     non-finite samples, non-monotonic timestamps, gapped/jittered sampling,
     suspected zero-imputed dropout runs inside active AC signals, Nyquist
     aliasing, and insufficient Rayleigh bin resolution.
  2. :class:`CoherentWindowNormalizer`: Pure-stdlib window weights (``rectangular``,
     ``hann``, ``hamming``, ``blackman``), exact coherent-gain amplitude scaling
     (``sum(w)``, never naive ``N``), and single-bin DC-removed Goertzel/DFT check.

Zero NumPy, zero bare ``assert`` statements (safe under ``python -O``).
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

NumericLike = Union[Decimal, int, float, str]

SUPPORTED_WINDOWS: Tuple[str, ...] = ("rectangular", "hann", "hamming", "blackman")


def _dec(val: NumericLike, *, label: str = "value") -> Decimal:
    if isinstance(val, bool):
        raise ValueError(f"{label} must not be boolean")
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise ValueError(f"{label} must be finite Decimal")
        return val
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"{label} must be finite float")
        return Decimal(str(val))
    if isinstance(val, str):
        try:
            d = Decimal(val.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{label} invalid decimal: {val!r}") from exc
        if not d.is_finite():
            raise ValueError(f"{label} must be finite decimal")
        return d
    raise ValueError(f"{label} unsupported numeric type: {type(val).__name__}")


def _is_finite_real(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    if isinstance(val, Decimal):
        return val.is_finite()
    if isinstance(val, int):
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    return False


def _window_weights(n: int, window_kind: str) -> List[float]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("window length n must be positive integer")
    kind = str(window_kind or "").strip().lower()
    if kind not in SUPPORTED_WINDOWS:
        raise ValueError(f"unsupported window_kind: {window_kind!r}")
    if n == 1 or kind == "rectangular":
        return [1.0] * n
    denom = float(n - 1)
    if kind == "hann":
        return [0.5 * (1.0 - math.cos(2.0 * math.pi * i / denom)) for i in range(n)]
    if kind == "hamming":
        return [0.54 - 0.46 * math.cos(2.0 * math.pi * i / denom) for i in range(n)]
    # blackman
    return [
        0.42
        - 0.5 * math.cos(2.0 * math.pi * i / denom)
        + 0.08 * math.cos(4.0 * math.pi * i / denom)
        for i in range(n)
    ]


class ContiguousSamplingAuditor:
    """Validates raw time-series contiguity, finiteness, Nyquist, and resolution."""

    @staticmethod
    def audit_series(
        timestamps_s: Sequence[Any],
        values: Sequence[Any],
        *,
        max_jitter_ratio: NumericLike = "0.05",
        target_max_freq_hz: Optional[NumericLike] = None,
        required_freq_resolution_hz: Optional[NumericLike] = None,
        forbid_zero_run_length: int = 4,
        min_samples: int = 8,
    ) -> Dict[str, Any]:
        """Audit a raw timestamped series before spectral/feature extraction."""
        jitter_lim = _dec(max_jitter_ratio, label="max_jitter_ratio")
        if jitter_lim < Decimal("0"):
            raise ValueError("max_jitter_ratio must be >= 0")
        if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 2:
            raise ValueError("min_samples must be int >= 2")
        if (
            isinstance(forbid_zero_run_length, bool)
            or not isinstance(forbid_zero_run_length, int)
            or forbid_zero_run_length < 0
        ):
            raise ValueError("forbid_zero_run_length must be int >= 0")

        if len(timestamps_s) != len(values):
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "status": "LENGTH_MISMATCH",
                "reason": "timestamps_and_values_length_mismatch",
            }
        n = len(values)
        if n < min_samples:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "status": "INSUFFICIENT_SAMPLES",
                "reason": "insufficient_sample_count",
                "sample_count": n,
                "min_samples": min_samples,
            }

        ts_dec: List[Decimal] = []
        val_dec: List[Decimal] = []
        for idx, (t_raw, v_raw) in enumerate(zip(timestamps_s, values)):
            if not _is_finite_real(t_raw) or not _is_finite_real(v_raw):
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "status": "NULL_OR_NONFINITE_SAMPLE",
                    "reason": "null_or_nonfinite_sample_in_window",
                    "first_invalid_index": idx,
                }
            ts_dec.append(_dec(t_raw, label=f"timestamps_s[{idx}]"))
            val_dec.append(_dec(v_raw, label=f"values[{idx}]"))

        dts: List[Decimal] = []
        for idx in range(1, n):
            dt = ts_dec[idx] - ts_dec[idx - 1]
            if dt <= Decimal("0"):
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "status": "NON_MONOTONIC_TIMESTAMPS",
                    "reason": "non_monotonic_timestamps",
                    "first_invalid_index": idx,
                }
            dts.append(dt)

        sorted_dts = sorted(dts)
        mid = len(sorted_dts) // 2
        if len(sorted_dts) % 2 == 1:
            dt_med = sorted_dts[mid]
        else:
            dt_med = (sorted_dts[mid - 1] + sorted_dts[mid]) / Decimal("2")

        fs_hz = Decimal("1") / dt_med
        max_rel_jitter = max(abs(dt - dt_med) / dt_med for dt in dts)
        if max_rel_jitter > jitter_lim:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "status": "GAPPED_OR_NONUNIFORM_SERIES",
                "reason": "gapped_time_series_refused_for_spectral_extraction",
                "sample_count": n,
                "median_dt_s": str(dt_med.quantize(Decimal("0.000001"))),
                "effective_fs_hz": str(fs_hz.quantize(Decimal("0.0001"))),
                "max_relative_jitter": str(max_rel_jitter.quantize(Decimal("0.0001"))),
                "max_jitter_ratio": str(jitter_lim),
            }

        # Check suspected zero-imputed dropout runs inside an otherwise nonzero AC signal
        if forbid_zero_run_length > 0:
            has_nonzero = any(v != Decimal("0") for v in val_dec)
            if has_nonzero:
                run_len = 0
                for idx, v in enumerate(val_dec):
                    if v == Decimal("0"):
                        run_len += 1
                        if run_len >= forbid_zero_run_length:
                            return {
                                "authority": False,
                                "ok": False,
                                "decision": "deny",
                                "status": "ZERO_IMPUTED_DROPOUT",
                                "reason": "suspected_zero_imputed_dropout_run",
                                "run_end_index": idx,
                                "run_length": run_len,
                                "sample_count": n,
                            }
                    else:
                        run_len = 0

        nyquist_hz = fs_hz / Decimal("2")
        if target_max_freq_hz is not None:
            f_tgt = _dec(target_max_freq_hz, label="target_max_freq_hz")
            if f_tgt <= Decimal("0"):
                raise ValueError("target_max_freq_hz must be > 0")
            if f_tgt >= nyquist_hz:
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "status": "NYQUIST_VIOLATION",
                    "reason": "nyquist_aliasing_target_exceeds_half_sampling_rate",
                    "target_max_freq_hz": str(f_tgt),
                    "nyquist_hz": str(nyquist_hz.quantize(Decimal("0.0001"))),
                    "effective_fs_hz": str(fs_hz.quantize(Decimal("0.0001"))),
                }

        rayleigh_hz = fs_hz / Decimal(n)
        if required_freq_resolution_hz is not None:
            req_res = _dec(required_freq_resolution_hz, label="required_freq_resolution_hz")
            if req_res <= Decimal("0"):
                raise ValueError("required_freq_resolution_hz must be > 0")
            if rayleigh_hz > req_res:
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "status": "INSUFFICIENT_RESOLUTION",
                    "reason": "window_too_short_for_frequency_resolution",
                    "rayleigh_bin_hz": str(rayleigh_hz.quantize(Decimal("0.0001"))),
                    "required_freq_resolution_hz": str(req_res),
                    "sample_count": n,
                    "effective_fs_hz": str(fs_hz.quantize(Decimal("0.0001"))),
                }

        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "status": "CONTIGUOUS_WINDOW_VALID",
            "reason": "contiguous_uniform_sampling_verified",
            "sample_count": n,
            "median_dt_s": str(dt_med.quantize(Decimal("0.000001"))),
            "effective_fs_hz": str(fs_hz.quantize(Decimal("0.0001"))),
            "nyquist_hz": str(nyquist_hz.quantize(Decimal("0.0001"))),
            "rayleigh_bin_hz": str(rayleigh_hz.quantize(Decimal("0.0001"))),
            "max_relative_jitter": str(max_rel_jitter.quantize(Decimal("0.0001"))),
        }


class CoherentWindowNormalizer:
    """Deterministic coherent window gain normalizer and single-bin DFT verifier."""

    @staticmethod
    def window_stats(n: int, window_kind: str = "hann") -> Dict[str, Any]:
        weights = _window_weights(n, window_kind)
        w_sum = sum(weights)
        if w_sum <= 0.0:
            raise ValueError("window sum must be strictly positive")
        w_sq_sum = sum(w * w for w in weights)
        return {
            "window_kind": str(window_kind).strip().lower(),
            "length": n,
            "window_sum": w_sum,
            "coherent_gain": w_sum / float(n),
            "energy_gain": w_sq_sum / float(n),
            "weights": weights,
        }

    @classmethod
    def verify_amplitude_scaling(
        cls,
        *,
        raw_dft_magnitude: NumericLike,
        n_samples: int,
        window_kind: str,
        claimed_peak_amplitude: NumericLike,
        single_sided: bool = True,
        rel_tol: NumericLike = "0.02",
    ) -> Dict[str, Any]:
        """Verify that DFT magnitude is scaled by ``sum(w)`` rather than naive ``N``."""
        raw_mag = _dec(raw_dft_magnitude, label="raw_dft_magnitude")
        claimed = _dec(claimed_peak_amplitude, label="claimed_peak_amplitude")
        tol = _dec(rel_tol, label="rel_tol")
        if raw_mag < Decimal("0") or claimed < Decimal("0") or tol < Decimal("0"):
            raise ValueError("magnitudes and tolerance must be non-negative")
        if not isinstance(single_sided, bool):
            raise ValueError("single_sided must be bool")

        stats = cls.window_stats(n_samples, window_kind)
        scale = Decimal("2") if single_sided else Decimal("1")
        w_sum = Decimal(str(stats["window_sum"]))
        n_dec = Decimal(n_samples)
        expected_amp = (scale * raw_mag) / w_sum
        naive_amp = (scale * raw_mag) / n_dec

        if expected_amp == Decimal("0"):
            ok = claimed == Decimal("0")
            rel_err = Decimal("0") if ok else Decimal("1")
        else:
            rel_err = abs(claimed - expected_amp) / expected_amp
            ok = rel_err <= tol

        if ok:
            return {
                "authority": False,
                "ok": True,
                "decision": "allow",
                "status": "WINDOW_SCALING_VERIFIED",
                "reason": "coherent_window_sum_scaling_verified",
                "expected_peak_amplitude": str(expected_amp.quantize(Decimal("0.000001"))),
                "naive_unnormalized_amplitude": str(naive_amp.quantize(Decimal("0.000001"))),
                "claimed_peak_amplitude": str(claimed),
                "coherent_gain": round(stats["coherent_gain"], 6),
                "relative_error": str(rel_err.quantize(Decimal("0.0001"))),
            }

        naive_match = (
            naive_amp > Decimal("0")
            and abs(claimed - naive_amp) / naive_amp <= max(tol, Decimal("0.03"))
            and stats["window_kind"] != "rectangular"
        )
        return {
            "authority": False,
            "ok": False,
            "decision": "deny",
            "status": "WINDOW_SCALING_INVALID",
            "reason": (
                "window_coherent_gain_normalization_missing"
                if naive_match
                else "dft_amplitude_scaling_mismatch"
            ),
            "expected_peak_amplitude": str(expected_amp.quantize(Decimal("0.000001"))),
            "naive_unnormalized_amplitude": str(naive_amp.quantize(Decimal("0.000001"))),
            "claimed_peak_amplitude": str(claimed),
            "coherent_gain": round(stats["coherent_gain"], 6),
            "relative_error": str(rel_err.quantize(Decimal("0.0001"))),
        }

    @classmethod
    def evaluate_coherent_dft_bin(
        cls,
        values: Sequence[float],
        *,
        fs_hz: float,
        target_freq_hz: float,
        window_kind: str = "hann",
        remove_dc: bool = True,
    ) -> Dict[str, Any]:
        """Exact pure-stdlib single-bin DFT peak amplitude using ``1 / sum(w)`` scaling."""
        n = len(values)
        if n < 2:
            raise ValueError("values must have length >= 2")
        if not math.isfinite(fs_hz) or fs_hz <= 0.0:
            raise ValueError("fs_hz must be finite and > 0")
        if not math.isfinite(target_freq_hz) or target_freq_hz <= 0.0 or target_freq_hz >= fs_hz / 2.0:
            raise ValueError("target_freq_hz must lie strictly inside (0, fs_hz / 2)")

        xs = [float(v) for v in values]
        if any(not math.isfinite(x) for x in xs):
            raise ValueError("values must be finite numbers")
        if remove_dc:
            mean_x = sum(xs) / float(n)
            xs = [x - mean_x for x in xs]

        stats = cls.window_stats(n, window_kind)
        weights = stats["weights"]
        w_sum = stats["window_sum"]
        omega = 2.0 * math.pi * target_freq_hz / fs_hz

        re_acc = 0.0
        im_acc = 0.0
        for idx, (x, w) in enumerate(zip(xs, weights)):
            xw = x * w
            ang = omega * idx
            re_acc += xw * math.cos(ang)
            im_acc -= xw * math.sin(ang)

        raw_mag = math.hypot(re_acc, im_acc)
        single_sided_peak = (2.0 * raw_mag) / w_sum
        return {
            "window_kind": stats["window_kind"],
            "n_samples": n,
            "target_freq_hz": target_freq_hz,
            "raw_dft_magnitude": round(raw_mag, 8),
            "single_sided_peak_amplitude": round(single_sided_peak, 8),
            "coherent_gain": round(stats["coherent_gain"], 8),
            "window_sum": round(w_sum, 8),
        }


__all__ = [
    "CoherentWindowNormalizer",
    "ContiguousSamplingAuditor",
    "SUPPORTED_WINDOWS",
]
