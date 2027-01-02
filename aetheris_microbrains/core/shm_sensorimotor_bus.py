"""Pure-stdlib POSIX/Windows shared-memory 1 kHz sensorimotor bus with Seqlock framing.

Provides ``SharedMemorySensorimotorBus`` backed by ``multiprocessing.shared_memory.SharedMemory``
and fixed-size binary ``struct`` slots protected by even/odd Seqlock sequence counters:

- Writer increments slot ``seq`` from even to odd before updating ``timestamp_ns``,
  ``state``, ``u_nominal``, ``u_filtered``, ``min_barrier_slack``, ``tank_energy``,
  and ``watchdog_scale``, then increments ``seq`` to the next even number.
- Reader loops until ``seq1 == seq2`` and ``(seq1 & 1) == 0`` (and the header
  ``head_index`` remained unchanged across the read), ensuring lock-free torn-read
  immunity without kernel mutexes in the 1 kHz control path.
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import hmac
import math
import struct
import time
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

from .rust_shim import NativeRTGateLib

_MAGIC = b"ASMB"
_FORMAT_VERSION = 1
_FORMAT_VERSION_V2 = 2
_V2_AUTH_SUFFIX = struct.Struct("<IIQI16s")  # bus_epoch, lease_gen, deadline_mono_ns, taint_mask, tag16

# Header: magic(4s), version(I), state_dim(I), control_dim(I), capacity(I), reserved(I), head_index(Q)
_HEADER_STRUCT = struct.Struct("<4sIIIIIQ")
_HEADER_SIZE = _HEADER_STRUCT.size  # 32 bytes

# Slot prefix: seq(Q), frame_index(Q), timestamp_ns(Q), min_barrier_slack(d), tank_energy(d), watchdog_scale(d)
_SLOT_SEQ_STRUCT = struct.Struct("<Q")
_SLOT_META_STRUCT = struct.Struct("<QQddd")


def _validate_finite_vector(vec: Sequence[float], expected_dim: int, label: str) -> Tuple[float, ...]:
    if isinstance(vec, (str, bytes)):
        raise TypeError(f"{label} must be a sequence of numbers, not {type(vec).__name__}")
    out = []
    for item in vec:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"{label} elements must be finite numbers, got {type(item).__name__}")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"{label} contains non-finite value")
        out.append(val)
    if len(out) != expected_dim:
        raise ValueError(f"{label} length {len(out)} != expected {expected_dim}")
    return tuple(out)


def _validate_finite_scalar(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a finite number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{label} must be finite")
    return val


class SharedMemorySensorimotorBus:
    """Lock-free Seqlock shared-memory ring bus for 1 kHz sensorimotor telemetry."""

    def __init__(
        self,
        name: Optional[str] = None,
        *,
        state_dim: Optional[int] = None,
        control_dim: Optional[int] = None,
        capacity: int = 16,
        create: bool = True,
        unlink_on_exit: bool = False,
        use_native_atomic: bool = True,
        auth_key: Optional[bytes] = None,
        bus_epoch: int = 1,
        min_lease_generation: int = 1,
    ) -> None:
        self._closed = False
        self._unlinked = False
        self._unlink_on_exit = bool(unlink_on_exit)
        self._created = bool(create)
        self.use_native_atomic = bool(use_native_atomic)
        if auth_key is not None and len(auth_key) < 16:
            raise ValueError("auth_key must be at least 16 bytes for ASMB v2")
        self._auth_key: Optional[bytes] = bytes(auth_key) if auth_key is not None else None
        self.bus_epoch: int = int(bus_epoch)
        self._min_lease_generation: int = int(min_lease_generation)
        self._last_verified_frame_index: int = 0
        self.format_version: int = _FORMAT_VERSION_V2 if self._auth_key is not None else _FORMAT_VERSION

        if create:
            eff_state_dim = 6 if state_dim is None else int(state_dim)
            eff_control_dim = 3 if control_dim is None else int(control_dim)
            eff_capacity = int(capacity)
            if eff_state_dim < 1 or eff_control_dim < 1 or eff_capacity < 1:
                raise ValueError("state_dim, control_dim, and capacity must be >= 1")
            self.state_dim = eff_state_dim
            self.control_dim = eff_control_dim
            self.capacity = eff_capacity
            self._payload_struct = struct.Struct(
                f"<QQddd{self.state_dim}d{self.control_dim}d{self.control_dim}d"
            )
            extra_auth = _V2_AUTH_SUFFIX.size if self._auth_key is not None else 0
            self.slot_size = _SLOT_SEQ_STRUCT.size + self._payload_struct.size + extra_auth
            self.total_bytes = _HEADER_SIZE + self.capacity * self.slot_size

            self._shm = SharedMemory(name=name, create=True, size=self.total_bytes)
            buf = self._shm.buf
            buf[: self.total_bytes] = b"\x00" * self.total_bytes
            _HEADER_STRUCT.pack_into(
                buf,
                0,
                _MAGIC,
                self.format_version,
                self.state_dim,
                self.control_dim,
                self.capacity,
                0,
                0,
            )
        else:
            if not name:
                raise ValueError("name must be provided when create=False")
            self._shm = SharedMemory(name=name, create=False)
            buf = self._shm.buf
            if len(buf) < _HEADER_SIZE:
                self._shm.close()
                raise ValueError("Shared memory segment smaller than bus header")
            magic, ver, hdr_sdim, hdr_cdim, hdr_cap, _reserved, _head = _HEADER_STRUCT.unpack_from(buf, 0)
            if magic != _MAGIC:
                self._shm.close()
                raise ValueError(f"Invalid sensorimotor bus magic: {magic!r}")
            if ver not in (_FORMAT_VERSION, _FORMAT_VERSION_V2):
                self._shm.close()
                raise ValueError(f"Unsupported sensorimotor bus version: {ver}")
            if self._auth_key is not None and ver != _FORMAT_VERSION_V2:
                self._shm.close()
                raise ValueError("ASMB v2 auth_key requires format version 2 segment")
            self.format_version = int(ver)
            if state_dim is not None and int(state_dim) != hdr_sdim:
                self._shm.close()
                raise ValueError(f"state_dim mismatch: requested {state_dim}, header has {hdr_sdim}")
            if control_dim is not None and int(control_dim) != hdr_cdim:
                self._shm.close()
                raise ValueError(f"control_dim mismatch: requested {control_dim}, header has {hdr_cdim}")
            self.state_dim = int(hdr_sdim)
            self.control_dim = int(hdr_cdim)
            self.capacity = int(hdr_cap)
            self._payload_struct = struct.Struct(
                f"<QQddd{self.state_dim}d{self.control_dim}d{self.control_dim}d"
            )
            extra_auth_ro = _V2_AUTH_SUFFIX.size if self.format_version == _FORMAT_VERSION_V2 else 0
            self.slot_size = _SLOT_SEQ_STRUCT.size + self._payload_struct.size + extra_auth_ro
            self.total_bytes = _HEADER_SIZE + self.capacity * self.slot_size
            if len(buf) < self.total_bytes:
                self._shm.close()
                raise ValueError("Shared memory segment smaller than expected slot layout")

        self.name: str = self._shm.name

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("SharedMemorySensorimotorBus is closed")

    def _slot_offset(self, slot_idx: int) -> int:
        return _HEADER_SIZE + slot_idx * self.slot_size

    def _read_head_index(self) -> int:
        return int(_HEADER_STRUCT.unpack_from(self._shm.buf, 0)[6])

    def _get_native_atomic_lib(self) -> Optional[NativeRTGateLib]:
        if not self.use_native_atomic:
            return None
        native = NativeRTGateLib.get()
        if native is not None and native.has_atomic_asmb:
            return native
        return None

    def _compute_v2_tag16(
        self,
        *,
        lease_generation: int,
        slot_seq: int,
        frame_index: int,
        deadline_mono_ns: int,
        taint_mask: int,
        payload_bytes: bytes,
    ) -> bytes:
        if self._auth_key is None:
            raise RuntimeError("ASMB v2 auth_key is not configured")
        p_digest = hashlib.sha256(payload_bytes).digest()
        meta = struct.pack(
            "<IIQQQI",
            self.bus_epoch,
            int(lease_generation),
            int(slot_seq),
            int(frame_index),
            int(deadline_mono_ns),
            int(taint_mask),
        ) + p_digest
        return hmac.new(self._auth_key, meta, hashlib.sha256).digest()[:16]

    def publish_frame(
        self,
        *,
        state: Sequence[float],
        u_nominal: Sequence[float],
        u_filtered: Sequence[float],
        min_barrier_slack: float = 0.0,
        tank_energy: float = 1.0,
        watchdog_scale: float = 1.0,
        timestamp_ns: Optional[int] = None,
        lease_generation: int = 1,
        deadline_mono_ns: Optional[int] = None,
        taint_mask: int = 0,
    ) -> Dict[str, Any]:
        """Write one sensorimotor frame into the next slot using an even/odd Seqlock."""
        self._ensure_open()

        state_tup = _validate_finite_vector(state, self.state_dim, "state")
        u_nom_tup = _validate_finite_vector(u_nominal, self.control_dim, "u_nominal")
        u_filt_tup = _validate_finite_vector(u_filtered, self.control_dim, "u_filtered")
        slack_f = _validate_finite_scalar(min_barrier_slack, "min_barrier_slack")
        tank_f = _validate_finite_scalar(tank_energy, "tank_energy")
        wd_f = _validate_finite_scalar(watchdog_scale, "watchdog_scale")
        ts_ns = int(time.time_ns() if timestamp_ns is None else timestamp_ns)
        if ts_ns < 0:
            raise ValueError("timestamp_ns must be non-negative")

        native = self._get_native_atomic_lib() if self._auth_key is None else None
        if native is not None:
            raw_view = (ctypes.c_uint8 * self.total_bytes).from_buffer(self._shm.buf)
            try:
                res = native.asmb_atomic_write(
                    ctypes.addressof(raw_view),
                    self.total_bytes,
                    ts_ns,
                    slack_f,
                    tank_f,
                    wd_f,
                    state_tup,
                    u_nom_tup,
                    u_filt_tup,
                )
            finally:
                del raw_view
            if res.get("ok"):
                next_head = self._read_head_index()
                slot_idx = (next_head - 1) % self.capacity if next_head > 0 else 0
                return {
                    "seq": int(res["seq"]),
                    "frame_index": next_head,
                    "slot_index": slot_idx,
                    "timestamp_ns": ts_ns,
                    "state": list(state_tup),
                    "u_nominal": list(u_nom_tup),
                    "u_filtered": list(u_filt_tup),
                    "min_barrier_slack": slack_f,
                    "tank_energy": tank_f,
                    "watchdog_scale": wd_f,
                }

        buf = self._shm.buf
        prev_head = self._read_head_index()
        next_head = prev_head + 1
        slot_idx = (next_head - 1) % self.capacity
        slot_off = self._slot_offset(slot_idx)

        cur_seq = int(_SLOT_SEQ_STRUCT.unpack_from(buf, slot_off)[0])
        odd_seq = cur_seq + 1 if (cur_seq & 1) == 0 else cur_seq + 2
        even_seq = odd_seq + 1

        # 1. Mark slot write-in-progress (odd sequence number)
        _SLOT_SEQ_STRUCT.pack_into(buf, slot_off, odd_seq)

        # 2. Write fixed-width binary payload (+ optional ASMB v2 HMAC-SHA256 tag16)
        self._payload_struct.pack_into(
            buf,
            slot_off + _SLOT_SEQ_STRUCT.size,
            next_head,
            ts_ns,
            slack_f,
            tank_f,
            wd_f,
            *state_tup,
            *u_nom_tup,
            *u_filt_tup,
        )
        eff_deadline = (
            int(time.monotonic_ns() + 50_000_000)
            if deadline_mono_ns is None
            else int(deadline_mono_ns)
        )
        if self._auth_key is not None:
            p_start = slot_off + _SLOT_SEQ_STRUCT.size
            p_end = p_start + self._payload_struct.size
            tag16 = self._compute_v2_tag16(
                lease_generation=lease_generation,
                slot_seq=even_seq,
                frame_index=next_head,
                deadline_mono_ns=eff_deadline,
                taint_mask=taint_mask,
                payload_bytes=bytes(buf[p_start:p_end]),
            )
            _V2_AUTH_SUFFIX.pack_into(
                buf,
                p_end,
                self.bus_epoch,
                int(lease_generation),
                eff_deadline,
                int(taint_mask),
                tag16,
            )

        # 3. Publish completed frame (even sequence number), then advance header index
        _SLOT_SEQ_STRUCT.pack_into(buf, slot_off, even_seq)
        struct.pack_into("<Q", buf, _HEADER_SIZE - 8, next_head)

        return {
            "seq": even_seq,
            "frame_index": next_head,
            "slot_index": slot_idx,
            "timestamp_ns": ts_ns,
            "state": list(state_tup),
            "u_nominal": list(u_nom_tup),
            "u_filtered": list(u_filt_tup),
            "min_barrier_slack": slack_f,
            "tank_energy": tank_f,
            "watchdog_scale": wd_f,
        }

    def read_latest(self, max_retries: int = 1024) -> Optional[Dict[str, Any]]:
        """Read the latest consistent frame via Seqlock retry (`seq1 == seq2` and even)."""
        self._ensure_open()
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")

        native = self._get_native_atomic_lib() if self._auth_key is None else None
        if native is not None:
            head_before = self._read_head_index()
            if head_before == 0:
                return None
            raw_view = (ctypes.c_uint8 * self.total_bytes).from_buffer(self._shm.buf)
            try:
                frame = native.asmb_atomic_read(
                    ctypes.addressof(raw_view),
                    self.total_bytes,
                    self.state_dim,
                    self.control_dim,
                    max_retries=min(int(max_retries), 4096),
                )
            except ValueError:
                frame = None
            finally:
                del raw_view
            if frame is not None:
                frame_idx = int(frame["frame_index"])
                return {
                    "seq": int(frame["seq"]),
                    "frame_index": frame_idx,
                    "slot_index": (frame_idx - 1) % self.capacity if frame_idx > 0 else 0,
                    "timestamp_ns": int(frame["timestamp_ns"]),
                    "state": frame["state"],
                    "u_nominal": frame["u_nominal"],
                    "u_filtered": frame["u_filtered"],
                    "min_barrier_slack": float(frame["min_barrier_slack"]),
                    "tank_energy": float(frame["tank_energy"]),
                    "watchdog_scale": float(frame["watchdog_scale"]),
                }
            # For large retry budgets (e.g. cross-thread contention), fall through to stdlib retry loop
            # rather than returning prematurely after sub-millisecond Rust spins.
            if int(max_retries) <= 4096:
                raise RuntimeError(f"Seqlock read failed to observe consistent frame after {max_retries} retries")

        buf = self._shm.buf
        sdim = self.state_dim
        cdim = self.control_dim

        for _ in range(max_retries):
            head_before = self._read_head_index()
            if head_before == 0:
                return None

            slot_idx = (head_before - 1) % self.capacity
            slot_off = self._slot_offset(slot_idx)

            seq1 = int(_SLOT_SEQ_STRUCT.unpack_from(buf, slot_off)[0])
            if seq1 == 0 or (seq1 & 1) != 0:
                continue

            raw_tuple = self._payload_struct.unpack_from(buf, slot_off + _SLOT_SEQ_STRUCT.size)
            seq2 = int(_SLOT_SEQ_STRUCT.unpack_from(buf, slot_off)[0])
            head_after = self._read_head_index()

            if seq1 != seq2 or (seq1 & 1) != 0 or head_after != head_before:
                continue

            frame_index = int(raw_tuple[0])
            timestamp_ns = int(raw_tuple[1])
            min_barrier_slack = float(raw_tuple[2])
            tank_energy = float(raw_tuple[3])
            watchdog_scale = float(raw_tuple[4])

            pos_end = 5 + sdim
            unom_end = pos_end + cdim
            ufilt_end = unom_end + cdim

            return {
                "seq": seq1,
                "frame_index": frame_index,
                "slot_index": slot_idx,
                "timestamp_ns": timestamp_ns,
                "state": [float(v) for v in raw_tuple[5:pos_end]],
                "u_nominal": [float(v) for v in raw_tuple[pos_end:unom_end]],
                "u_filtered": [float(v) for v in raw_tuple[unom_end:ufilt_end]],
                "min_barrier_slack": min_barrier_slack,
                "tank_energy": tank_energy,
                "watchdog_scale": watchdog_scale,
            }

        raise RuntimeError(f"Seqlock read failed to observe consistent frame after {max_retries} retries")

    def read_latest_authenticated(
        self,
        *,
        now_mono_ns: Optional[int] = None,
        max_retries: int = 1024,
    ) -> Dict[str, Any]:
        """Verify ASMB v2 HMAC-SHA256 tag, epoch, lease generation, replay watermark, and deadline."""
        self._ensure_open()

        def _safe_hold(reason: str) -> Dict[str, Any]:
            return {
                "authenticated": False,
                "safe_hold_engaged": True,
                "reject_reason": reason,
                "u_filtered": [0.0] * self.control_dim,
                "watchdog_scale": 0.0,
                "taint_mask": 0,
            }

        if self._auth_key is None or self.format_version != _FORMAT_VERSION_V2:
            return _safe_hold("asmb_v2_auth_key_required")

        now_ns = int(time.monotonic_ns() if now_mono_ns is None else now_mono_ns)
        buf = self._shm.buf
        sdim = self.state_dim
        cdim = self.control_dim

        for _ in range(max_retries):
            head_before = self._read_head_index()
            if head_before == 0:
                return _safe_hold("no_frame_published")
            slot_idx = (head_before - 1) % self.capacity
            slot_off = self._slot_offset(slot_idx)
            seq1 = int(_SLOT_SEQ_STRUCT.unpack_from(buf, slot_off)[0])
            if seq1 == 0 or (seq1 & 1) != 0:
                continue
            p_start = slot_off + _SLOT_SEQ_STRUCT.size
            p_end = p_start + self._payload_struct.size
            raw_payload_bytes = bytes(buf[p_start:p_end])
            raw_tuple = self._payload_struct.unpack(raw_payload_bytes)
            b_epoch, lease_gen, deadline_ns, taint_mask, tag16 = _V2_AUTH_SUFFIX.unpack_from(buf, p_end)
            seq2 = int(_SLOT_SEQ_STRUCT.unpack_from(buf, slot_off)[0])
            head_after = self._read_head_index()
            if seq1 != seq2 or (seq1 & 1) != 0 or head_after != head_before:
                continue

            frame_index = int(raw_tuple[0])
            if int(b_epoch) != self.bus_epoch:
                return _safe_hold("epoch_mismatch")
            if int(lease_gen) < self._min_lease_generation:
                return _safe_hold("stale_lease_generation")
            if frame_index <= self._last_verified_frame_index:
                return _safe_hold("frame_replay_or_out_of_order")
            if now_ns > int(deadline_ns):
                return _safe_hold("deadline_expired")
            expected = self._compute_v2_tag16(
                lease_generation=lease_gen,
                slot_seq=seq1,
                frame_index=frame_index,
                deadline_mono_ns=deadline_ns,
                taint_mask=taint_mask,
                payload_bytes=raw_payload_bytes,
            )
            if not hmac.compare_digest(expected, tag16):
                return _safe_hold("mac_invalid")

            self._last_verified_frame_index = frame_index
            self._min_lease_generation = int(lease_gen)
            pos_end = 5 + sdim
            unom_end = pos_end + cdim
            ufilt_end = unom_end + cdim
            return {
                "authenticated": True,
                "safe_hold_engaged": False,
                "reject_reason": "",
                "seq": seq1,
                "frame_index": frame_index,
                "slot_index": slot_idx,
                "bus_epoch": int(b_epoch),
                "lease_generation": int(lease_gen),
                "deadline_mono_ns": int(deadline_ns),
                "taint_mask": int(taint_mask),
                "timestamp_ns": int(raw_tuple[1]),
                "min_barrier_slack": float(raw_tuple[2]),
                "tank_energy": float(raw_tuple[3]),
                "watchdog_scale": float(raw_tuple[4]),
                "state": [float(v) for v in raw_tuple[5:pos_end]],
                "u_nominal": [float(v) for v in raw_tuple[pos_end:unom_end]],
                "u_filtered": [float(v) for v in raw_tuple[unom_end:ufilt_end]],
            }
        return _safe_hold("seqlock_contention_exhausted")

    def close(self) -> None:
        """Close this handle to the shared-memory segment."""
        if not self._closed:
            try:
                self._shm.close()
            except BufferError:
                gc.collect()
                self._shm.close()
            self._closed = True

    def unlink(self) -> None:
        """Unlink (destroy) the underlying shared-memory segment."""
        if not self._unlinked:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
            self._unlinked = True

    def __enter__(self) -> "SharedMemorySensorimotorBus":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
        if self._unlink_on_exit:
            self.unlink()


ASUP_MAGIC = b"ASUP"
# Layout: magic(4s), seq(Q), last_beat_ns(Q), status(I), timeout_ms(d) -> 32 bytes
ASUP_FRAME_STRUCT = struct.Struct("<4sQQId")
ASUP_FRAME_BYTES = ASUP_FRAME_STRUCT.size


def encode_asup_frame(
    *,
    seq: int,
    last_beat_ns: int,
    status: int = 0,
    timeout_ms: float = 50.0,
) -> bytes:
    """Encode a 32-byte Seqlock ASUP heartbeat frame for ``aetheris-rt-supervisor``."""
    ttl = _validate_finite_scalar(timeout_ms, "timeout_ms")
    if ttl <= 0.0:
        raise ValueError("timeout_ms must be positive")
    return ASUP_FRAME_STRUCT.pack(
        ASUP_MAGIC,
        int(seq) & 0xFFFFFFFFFFFFFFFF,
        int(last_beat_ns) & 0xFFFFFFFFFFFFFFFF,
        int(status) & 0xFFFFFFFF,
        ttl,
    )


def decode_asup_frame(buf: bytes) -> Optional[Dict[str, Any]]:
    """Decode a 32-byte ASUP frame; returns ``None`` on bad magic, size, or odd Seqlock seq."""
    if len(buf) < ASUP_FRAME_BYTES or buf[:4] != ASUP_MAGIC:
        return None
    magic, seq, last_beat_ns, status, timeout_ms = ASUP_FRAME_STRUCT.unpack_from(buf, 0)
    if magic != ASUP_MAGIC or (seq & 1) == 1:
        return None
    return {
        "seq": seq,
        "last_beat_ns": last_beat_ns,
        "status": status,
        "timeout_ms": timeout_ms,
    }


class SupervisorHeartbeatWriter:
    """Pure-stdlib Seqlock writer for the out-of-process ``aetheris-rt-supervisor``."""

    def __init__(self, path: Union[str, Path], *, timeout_ms: float = 50.0) -> None:
        self.path = Path(path)
        self.timeout_ms = _validate_finite_scalar(timeout_ms, "timeout_ms")
        if self.timeout_ms <= 0.0:
            raise ValueError("timeout_ms must be positive")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._closed = False
        # Pre-seed an initial even-seq frame before opening r+b for in-place Seqlock writes.
        init_frame = encode_asup_frame(
            seq=0,
            last_beat_ns=time.time_ns(),
            status=0,
            timeout_ms=self.timeout_ms,
        )
        with open(self.path, "wb") as f:
            f.write(init_frame)
            f.flush()
        self._fh = open(self.path, "r+b")

    def beat(self, *, status: int = 0, timestamp_ns: Optional[int] = None) -> int:
        """Publish a consistent even-seq ASUP frame using odd-then-even Seqlock writes."""
        if self._closed:
            raise RuntimeError("SupervisorHeartbeatWriter is closed")
        ts_ns = time.time_ns() if timestamp_ns is None else int(timestamp_ns)
        odd_seq = self._seq + 1
        even_seq = self._seq + 2

        odd_bytes = encode_asup_frame(
            seq=odd_seq,
            last_beat_ns=ts_ns,
            status=status,
            timeout_ms=self.timeout_ms,
        )
        self._fh.seek(0)
        self._fh.write(odd_bytes)
        self._fh.flush()

        even_bytes = encode_asup_frame(
            seq=even_seq,
            last_beat_ns=ts_ns,
            status=status,
            timeout_ms=self.timeout_ms,
        )
        self._fh.seek(0)
        self._fh.write(even_bytes)
        self._fh.flush()

        self._seq = even_seq
        return even_seq

    def close(self) -> None:
        if not self._closed:
            self._fh.close()
            self._closed = True

    def __enter__(self) -> "SupervisorHeartbeatWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


_APFX_MAGIC = b"APFX"
_APFX_VERSION = 1
_APFX_META_STRUCT = struct.Struct("<4sIQQQddII")


class CertifiedPrefixSlot:
    """Lock-free Seqlock shared-memory slot for a certified VLA action-chunk prefix.

    Bridges 20-50 Hz Python VLA prefix certification to a 1 kHz real-time consumer:
    if ``now_ns`` exceeds ``t_issued_ns + k_safe * step_dt_ns``, ``sample_at``
    immediately transitions to smooth posture damping ``-fallback_kd * dq``.
    """

    def __init__(
        self,
        name: Optional[str] = None,
        *,
        max_steps: int = 16,
        control_dim: int = 12,
        generation: Optional[int] = None,
        create: bool = True,
        unlink_on_exit: bool = False,
    ) -> None:
        self._closed = False
        self._unlinked = False
        self._created = bool(create)
        self._unlink_on_exit = bool(unlink_on_exit)
        self.max_steps = max(1, int(max_steps))
        self.control_dim = max(1, int(control_dim))
        self._vec_count = self.max_steps * self.control_dim
        self.generation = generation
        if generation is not None and not 0 < generation < 2**64:
            raise ValueError("invalid prefix generation")
        extension = "Q" if generation is not None else ""
        self._payload_struct = struct.Struct(f"<4sIQQQddII{extension}{self._vec_count}d")
        self.total_bytes = _SLOT_SEQ_STRUCT.size + self._payload_struct.size
        if create:
            self._shm = SharedMemory(name=name, create=True, size=self.total_bytes)
            buf = self._shm.buf
            buf[: self.total_bytes] = b"\x00" * self.total_bytes
        else:
            self._shm = SharedMemory(name=name, create=False)
            if self._shm.size < self.total_bytes:
                self._shm.close()
                raise ValueError("prefix slot layout mismatch")
        self.name = self._shm.name

    def write_prefix(
        self,
        waypoints: Sequence[Sequence[float]],
        *,
        t_issued_ns: int,
        step_dt_ns: int,
        min_barrier_slack: float = 0.0,
        fallback_kd: float = 2.0,
    ) -> int:
        if self._closed:
            raise RuntimeError("CertifiedPrefixSlot is closed")
        k_safe = len(waypoints)
        if k_safe > self.max_steps:
            raise ValueError(f"k_safe={k_safe} exceeds max_steps={self.max_steps}")
        t_ns = int(t_issued_ns)
        dt_ns = int(step_dt_ns)
        if t_ns < 0 or dt_ns <= 0:
            raise ValueError("t_issued_ns must be >= 0 and step_dt_ns > 0")
        slack = _validate_finite_scalar(min_barrier_slack, "min_barrier_slack")
        kd = _validate_finite_scalar(fallback_kd, "fallback_kd")
        if kd < 0.0:
            raise ValueError("fallback_kd must be >= 0")

        flat = [0.0] * self._vec_count
        for i, wp in enumerate(waypoints):
            vec = _validate_finite_vector(wp, self.control_dim, f"waypoint[{i}]")
            base = i * self.control_dim
            flat[base : base + self.control_dim] = vec

        buf = self._shm.buf
        cur_seq = _SLOT_SEQ_STRUCT.unpack_from(buf, 0)[0]
        odd_seq = (cur_seq + 1) | 1
        even_seq = odd_seq + 1
        _SLOT_SEQ_STRUCT.pack_into(buf, 0, odd_seq)
        self._payload_struct.pack_into(
            buf,
            _SLOT_SEQ_STRUCT.size,
            _APFX_MAGIC,
            _APFX_VERSION if self.generation is None else _APFX_VERSION + 1,
            t_ns,
            dt_ns,
            k_safe,
            slack,
            kd,
            self.max_steps,
            self.control_dim,
            *((self.generation,) if self.generation is not None else ()),
            *flat,
        )
        _SLOT_SEQ_STRUCT.pack_into(buf, 0, even_seq)
        return even_seq

    def read_prefix(self, *, max_retries: int = 8) -> Optional[Dict[str, Any]]:
        if self._closed:
            raise RuntimeError("CertifiedPrefixSlot is closed")
        buf = self._shm.buf
        for _ in range(max(1, int(max_retries))):
            s1 = _SLOT_SEQ_STRUCT.unpack_from(buf, 0)[0]
            if s1 == 0 or (s1 & 1):
                continue
            raw = self._payload_struct.unpack_from(buf, _SLOT_SEQ_STRUCT.size)
            s2 = _SLOT_SEQ_STRUCT.unpack_from(buf, 0)[0]
            if s1 != s2:
                continue
            magic, version, t_ns, dt_ns, k_safe, slack, kd, max_s, c_dim = raw[:9]
            if magic != _APFX_MAGIC or version != _APFX_VERSION + int(self.generation is not None):
                return None
            if c_dim != self.control_dim or max_s != self.max_steps or k_safe > max_s:
                return None
            if self.generation is not None and raw[9] != self.generation:
                return None
            flat = raw[9 + int(self.generation is not None):]
            wps = [
                list(flat[i * c_dim : (i + 1) * c_dim])
                for i in range(int(k_safe))
            ]
            return {
                "seq": int(s2),
                "t_issued_ns": int(t_ns),
                "step_dt_ns": int(dt_ns),
                "k_safe": int(k_safe),
                "min_barrier_slack": float(slack),
                "fallback_kd": float(kd),
                "waypoints": wps,
                **({"generation": self.generation} if self.generation is not None else {}),
            }
        return None

    def sample_at(self, now_ns: int, current_dq: Sequence[float]) -> Dict[str, Any]:
        dq = [float(v) for v in current_dq]
        snap = self.read_prefix()
        if snap is None or snap["k_safe"] <= 0 or snap["step_dt_ns"] <= 0:
            kd = snap["fallback_kd"] if snap is not None else 2.0
            return {
                "mode": "posture_damping",
                "step_index": None,
                "action": [-kd * v for v in dq],
                "min_barrier_slack": snap["min_barrier_slack"] if snap else None,
                "reason": "stale_or_uninitialized",
            }
        elapsed = int(now_ns) - snap["t_issued_ns"]
        horizon = snap["k_safe"] * snap["step_dt_ns"]
        if 0 <= elapsed < horizon:
            idx = elapsed // snap["step_dt_ns"]
            return {
                "mode": "certified_prefix",
                "step_index": int(idx),
                "action": list(snap["waypoints"][idx]),
                "min_barrier_slack": snap["min_barrier_slack"],
                "reason": "ok",
            }
        kd = snap["fallback_kd"]
        return {
            "mode": "posture_damping",
            "step_index": None,
            "action": [-kd * v for v in dq],
            "min_barrier_slack": snap["min_barrier_slack"],
            "reason": "prefix_exhausted" if elapsed >= horizon else "clock_before_issue",
        }

    def close(self, *, unlink: Optional[bool] = None) -> None:
        if not self._closed:
            self._shm.close()
            self._closed = True
        should_unlink = self._unlink_on_exit if unlink is None else bool(unlink)
        if should_unlink and not self._unlinked:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
            self._unlinked = True

    def __enter__(self) -> "CertifiedPrefixSlot":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def benchmark_asmb_v2_rt_latency(iterations: int = 1000) -> Dict[str, Any]:
    """Measure publish + authenticated-read round-trip latency distribution in microseconds."""
    n = max(10, int(iterations))
    key = b"asmb-v2-rt-latency-bench-key-32!"
    bus = SharedMemorySensorimotorBus(
        state_dim=6, control_dim=3, capacity=16, auth_key=key, unlink_on_exit=True
    )
    samples_us = []
    state = [0.1, -0.2, 0.3, 0.0, 0.1, -0.1]
    u_nom = [1.0, -0.5, 0.2]
    u_flt = [0.8, -0.4, 0.2]
    try:
        for _ in range(n):
            t0 = time.perf_counter_ns()
            bus.publish_frame(state=state, u_nominal=u_nom, u_filtered=u_flt, lease_generation=1)
            res = bus.read_latest_authenticated()
            t1 = time.perf_counter_ns()
            if not res.get("authenticated"):
                raise RuntimeError(f"ASMB v2 auth failed during benchmark: {res.get('reject_reason')}")
            samples_us.append((t1 - t0) / 1000.0)
    finally:
        bus.close()
    samples_us.sort()
    def _pct(p: float) -> float:
        idx = min(len(samples_us) - 1, max(0, int(len(samples_us) * p) - 1))
        return round(samples_us[idx], 3)
    return {
        "iterations": n,
        "p50_us": _pct(0.50),
        "p95_us": _pct(0.95),
        "p99_us": _pct(0.99),
        "max_us": round(samples_us[-1], 3),
        "meets_1khz_budget": _pct(0.99) < 1000.0,
    }


_APFX_V3_MAGIC = b"APF3"
_APFX_V3_VERSION = 3
_APFX_V3_PER_ACT_FLOATS = 20  # q_p[6], tau_ff_p[6], tail_p[6], kp_mid, kd_mid


class CertifiedSplineTokenSlot:
    """Lock-free Seqlock `APFX v3` shared-memory slot for `20 Hz -> 1 kHz` Bernstein spline tokens.

    Carries up to `128` electric actuators with active `[0, 50 ms]` degree-5 Bernstein
    position/feedforward splines, impedance `(kp, kd)`, committed `[50 ms, 250 ms]`
    zero-velocity braking tail, and optional 16-byte HMAC-SHA256 authentication.
    """

    def __init__(
        self,
        name: Optional[str] = None,
        *,
        n_actuators: int = 100,
        active_dt_ns: int = 50_000_000,
        tail_dt_ns: int = 200_000_000,
        auth_key: Optional[bytes] = None,
        bus_epoch: int = 1,
        generation: int = 1,
        create: bool = True,
        unlink_on_exit: bool = False,
    ) -> None:
        if n_actuators < 1 or n_actuators > 128:
            raise ValueError(f"n_actuators must be in [1, 128], got {n_actuators}")
        if active_dt_ns <= 0 or tail_dt_ns <= 0:
            raise ValueError("active_dt_ns and tail_dt_ns must be positive")
        if auth_key is not None and len(auth_key) < 16:
            raise ValueError("auth_key must be at least 16 bytes for APFX v3")
        self._closed = False
        self._unlinked = False
        self._created = bool(create)
        self._unlink_on_exit = bool(unlink_on_exit)
        self.n_actuators = int(n_actuators)
        self.active_dt_ns = int(active_dt_ns)
        self.tail_dt_ns = int(tail_dt_ns)
        self._auth_key: Optional[bytes] = bytes(auth_key) if auth_key is not None else None
        self.bus_epoch = int(bus_epoch) & 0xFFFF_FFFF
        self.generation = int(generation) & 0xFFFF_FFFF_FFFF_FFFF
        self._float_count = self.n_actuators * _APFX_V3_PER_ACT_FLOATS
        self._hdr_struct = struct.Struct("<4sIIQQQQQId16s")
        self._payload_struct = struct.Struct(f"<{self._float_count}d")
        self.total_bytes = _SLOT_SEQ_STRUCT.size + self._hdr_struct.size + self._payload_struct.size
        if create:
            self._shm = SharedMemory(name=name, create=True, size=self.total_bytes)
            self._shm.buf[: self.total_bytes] = b"\x00" * self.total_bytes
        else:
            self._shm = SharedMemory(name=name, create=False)
            if self._shm.size < self.total_bytes:
                self._shm.close()
                raise ValueError("APFX v3 spline token slot layout mismatch")
        self.name = self._shm.name

    def _compute_tag16(
        self,
        *,
        seq: int,
        t_issued_ns: int,
        active_dt_ns: int,
        tail_dt_ns: int,
        authority_q16: int,
        payload_bytes: bytes,
    ) -> bytes:
        if self._auth_key is None:
            return b"\x00" * 16
        p_digest = hashlib.sha256(payload_bytes).digest()
        meta = struct.pack(
            "<IIQQQQQI",
            self.bus_epoch,
            _APFX_V3_VERSION,
            self.generation,
            int(seq),
            int(t_issued_ns),
            int(active_dt_ns),
            int(tail_dt_ns),
            int(authority_q16),
        ) + p_digest
        return hmac.new(self._auth_key, meta, hashlib.sha256).digest()[:16]

    def write_spline_token(
        self,
        channels: Sequence[Any],
        *,
        t_issued_ns: int,
        authority_q16: int = 65_536,
        fallback_kd: float = 2.0,
    ) -> int:
        if self._closed:
            raise RuntimeError("CertifiedSplineTokenSlot is closed")
        if len(channels) != self.n_actuators:
            raise ValueError(f"expected {self.n_actuators} channels, got {len(channels)}")
        if int(t_issued_ns) < 0:
            raise ValueError("t_issued_ns must be >= 0")
        kd_fb = _validate_finite_scalar(fallback_kd, "fallback_kd")
        if kd_fb < 0.0:
            raise ValueError("fallback_kd must be >= 0")

        flat: list[float] = []
        for ch in channels:
            flat.extend(_validate_finite_vector(ch.q_p, 6, "q_p"))
            flat.extend(_validate_finite_vector(ch.tau_ff_p, 6, "tau_ff_p"))
            flat.extend(_validate_finite_vector(ch.tail_p, 6, "tail_p"))
            kp_mid = 0.5 * (float(ch.kp_knots[1]) + float(ch.kp_knots[2]))
            kd_mid = 0.5 * (float(ch.kd_knots[1]) + float(ch.kd_knots[2]))
            flat.append(_validate_finite_scalar(kp_mid, "kp_mid"))
            flat.append(_validate_finite_scalar(kd_mid, "kd_mid"))
        payload_bytes = self._payload_struct.pack(*flat)

        buf = self._shm.buf
        cur_seq = _SLOT_SEQ_STRUCT.unpack_from(buf, 0)[0]
        odd_seq = (cur_seq + 1) | 1
        even_seq = odd_seq + 1
        tag16 = self._compute_tag16(
            seq=even_seq,
            t_issued_ns=int(t_issued_ns),
            active_dt_ns=self.active_dt_ns,
            tail_dt_ns=self.tail_dt_ns,
            authority_q16=int(authority_q16),
            payload_bytes=payload_bytes,
        )
        _SLOT_SEQ_STRUCT.pack_into(buf, 0, odd_seq)
        self._hdr_struct.pack_into(
            buf,
            _SLOT_SEQ_STRUCT.size,
            _APFX_V3_MAGIC,
            _APFX_V3_VERSION,
            self.n_actuators,
            self.generation,
            int(t_issued_ns),
            self.active_dt_ns,
            self.tail_dt_ns,
            self.bus_epoch,
            int(authority_q16) & 0xFFFF_FFFF,
            kd_fb,
            tag16,
        )
        p_off = _SLOT_SEQ_STRUCT.size + self._hdr_struct.size
        buf[p_off : p_off + len(payload_bytes)] = payload_bytes
        _SLOT_SEQ_STRUCT.pack_into(buf, 0, even_seq)
        return even_seq

    def read_spline_token(self, *, max_retries: int = 8) -> Optional[Dict[str, Any]]:
        if self._closed:
            raise RuntimeError("CertifiedSplineTokenSlot is closed")
        buf = self._shm.buf
        p_off = _SLOT_SEQ_STRUCT.size + self._hdr_struct.size
        p_len = self._payload_struct.size
        for _ in range(max(1, int(max_retries))):
            s1 = _SLOT_SEQ_STRUCT.unpack_from(buf, 0)[0]
            if s1 == 0 or (s1 & 1):
                continue
            hdr = self._hdr_struct.unpack_from(buf, _SLOT_SEQ_STRUCT.size)
            payload_bytes = bytes(buf[p_off : p_off + p_len])
            s2 = _SLOT_SEQ_STRUCT.unpack_from(buf, 0)[0]
            if s1 != s2:
                continue
            magic, ver, n_act, gen, t_ns, a_dt, t_dt, epoch, auth_q16, kd_fb, tag16 = hdr
            if magic != _APFX_V3_MAGIC or ver != _APFX_V3_VERSION or n_act != self.n_actuators:
                return None
            if epoch != self.bus_epoch or gen != self.generation:
                return None
            if self._auth_key is not None:
                exp = self._compute_tag16(
                    seq=s2,
                    t_issued_ns=t_ns,
                    active_dt_ns=a_dt,
                    tail_dt_ns=t_dt,
                    authority_q16=auth_q16,
                    payload_bytes=payload_bytes,
                )
                if not hmac.compare_digest(exp, tag16):
                    return None
            flat = self._payload_struct.unpack(payload_bytes)
            return {
                "seq": int(s2),
                "n_actuators": int(n_act),
                "t_issued_ns": int(t_ns),
                "active_dt_ns": int(a_dt),
                "tail_dt_ns": int(t_dt),
                "authority_q16": int(auth_q16),
                "fallback_kd": float(kd_fb),
                "flat": flat,
            }
        return None

    def sample_1khz(self, now_ns: int, current_dq: Sequence[float]) -> Dict[str, Any]:
        from .high_dim_action_token_arbiter import eval_bernstein5_and_deriv

        dq = [float(v) for v in current_dq]
        n = self.n_actuators
        snap = self.read_spline_token()
        if snap is None or snap["active_dt_ns"] <= 0 or snap["tail_dt_ns"] <= 0:
            kd = snap["fallback_kd"] if snap is not None else 2.0
            return {
                "mode": "balanced_zero_vel_hold",
                "reason": "stale_or_unauthenticated_apfx_v3",
                "q_des": [0.0] * n,
                "dq_des": [0.0] * n,
                "tau_ff": [-kd * (dq[i] if i < len(dq) else 0.0) for i in range(n)],
                "kp": [0.0] * n,
                "kd": [kd] * n,
            }
        flat = snap["flat"]
        elapsed = int(now_ns) - snap["t_issued_ns"]
        active_ns = snap["active_dt_ns"]
        tail_ns = snap["tail_dt_ns"]
        kd_fb = snap["fallback_kd"]

        if 0 <= elapsed < active_ns:
            s = float(elapsed) / float(active_ns)
            dur_s = float(active_ns) / 1e9
            q_out, dq_out, tau_out, kp_out, kd_out = [], [], [], [], []
            for j in range(n):
                b = j * _APFX_V3_PER_ACT_FLOATS
                qv, dqv = eval_bernstein5_and_deriv(flat[b : b + 6], s, dur_s)
                tv, _ = eval_bernstein5_and_deriv(flat[b + 6 : b + 12], s, dur_s)
                q_out.append(qv)
                dq_out.append(dqv)
                tau_out.append(tv)
                kp_out.append(flat[b + 18])
                kd_out.append(flat[b + 19])
            return {
                "mode": "active_bernstein_50ms",
                "reason": "ok",
                "authority_q16": snap["authority_q16"],
                "q_des": q_out,
                "dq_des": dq_out,
                "tau_ff": tau_out,
                "kp": kp_out,
                "kd": kd_out,
            }
        if active_ns <= elapsed < active_ns + tail_ns:
            s_t = float(elapsed - active_ns) / float(tail_ns)
            dur_t = float(tail_ns) / 1e9
            q_out, dq_out, kp_out, kd_out = [], [], [], []
            for j in range(n):
                b = j * _APFX_V3_PER_ACT_FLOATS
                qv, dqv = eval_bernstein5_and_deriv(flat[b + 12 : b + 18], s_t, dur_t)
                q_out.append(qv)
                dq_out.append(dqv)
                kp_out.append(flat[b + 18])
                kd_out.append(max(kd_fb, flat[b + 19]))
            return {
                "mode": "certified_braking_tail_200ms",
                "reason": "token_deadline_exceeded_riding_tail",
                "authority_q16": snap["authority_q16"],
                "q_des": q_out,
                "dq_des": dq_out,
                "tau_ff": [0.0] * n,
                "kp": kp_out,
                "kd": kd_out,
            }
        q_hold = [flat[j * _APFX_V3_PER_ACT_FLOATS + 17] for j in range(n)]
        return {
            "mode": "balanced_zero_vel_hold",
            "reason": "tail_completed_holding_pose",
            "authority_q16": snap["authority_q16"],
            "q_des": q_hold,
            "dq_des": [0.0] * n,
            "tau_ff": [-kd_fb * (dq[i] if i < len(dq) else 0.0) for i in range(n)],
            "kp": [flat[j * _APFX_V3_PER_ACT_FLOATS + 18] for j in range(n)],
            "kd": [max(kd_fb, flat[j * _APFX_V3_PER_ACT_FLOATS + 19]) for j in range(n)],
        }

    def close(self, *, unlink: Optional[bool] = None) -> None:
        if not self._closed:
            self._shm.close()
            self._closed = True
        should_unlink = self._unlink_on_exit if unlink is None else bool(unlink)
        if should_unlink and not self._unlinked:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
            self._unlinked = True

    def __enter__(self) -> "CertifiedSplineTokenSlot":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


_APFX_V4_MAGIC = b"APF4"
_APFX_V4_VERSION = 4
_APFX_V4_PER_ACT_I64 = 26
_APFX_V4_SEQ_AND_STOP_STRUCT = struct.Struct("<QQ")
_APFX_V4_HDR_STRUCT = struct.Struct("<4sHHIQQQQIIQ32s32s16s")


class CertifiedCanonicalCommandSlotV4:
    """Lossless `APFX v4` Seqlock + `stop_generation` revocation latch for `CanonicalCommand`.

    Carries all 26 exact `int64` control fields per actuator (`active_p[6]`, `tail_p[6]`,
    `tau_ff[6]`, `kp[4]`, `kd[4]`, `208 B/actuator`, `20,800 B` @ `100` actuators),
    `profile_digest32`, `joint_order_digest32`, `expiry_mono_ns`, `damping_owner`,
    monotonic `stop_generation` revocation latch, and 128-bit HMAC-SHA256.
    """

    def __init__(
        self,
        *,
        n_actuators: int = 100,
        active_dt_ns: int = 50_000_000,
        tail_dt_ns: int = 200_000_000,
        auth_key: Optional[bytes] = None,
        bus_epoch: int = 1,
        generation: int = 1,
        profile_digest32: bytes = b"\x00" * 32,
        joint_order_digest32: bytes = b"\x00" * 32,
        fallback_kd_m_nms_rad: int = 2_000,
        shm_name: Optional[str] = None,
        create: bool = True,
        unlink_on_exit: Optional[bool] = None,
    ) -> None:
        if int(n_actuators) < 1 or int(n_actuators) > 128:
            raise ValueError(f"n_actuators must be in [1, 128], got {n_actuators}")
        self.n_actuators = int(n_actuators)
        self.active_dt_ns = max(1_000_000, int(active_dt_ns))
        self.tail_dt_ns = max(1_000_000, int(tail_dt_ns))
        self.bus_epoch = int(bus_epoch) & 0xFFFF_FFFF_FFFF_FFFF
        self.generation = int(generation) & 0xFFFF
        self.profile_digest32 = bytes(profile_digest32).ljust(32, b"\x00")[:32]
        self.joint_order_digest32 = bytes(joint_order_digest32).ljust(32, b"\x00")[:32]
        self.fallback_kd_m_nms_rad = max(0, int(fallback_kd_m_nms_rad))
        self._auth_key = bytes(auth_key) if auth_key is not None else None
        self._payload_struct = struct.Struct(f"<{self.n_actuators * _APFX_V4_PER_ACT_I64}q")
        total_bytes = _APFX_V4_SEQ_AND_STOP_STRUCT.size + _APFX_V4_HDR_STRUCT.size + self._payload_struct.size
        self._total_bytes = total_bytes
        self._create = bool(create)
        self._unlink_on_exit = self._create if unlink_on_exit is None else bool(unlink_on_exit)
        self._shm = SharedMemory(name=shm_name, create=self._create, size=total_bytes)
        self.name = self._shm.name
        self._closed = False
        self._unlinked = False
        # Reader-side monotonic verified snapshot cache (survives overlapping odd writes cleanly).
        self._reader_last_seq: int = 0
        self._reader_last_stop_gen: int = 0
        self._reader_cached_snap: Optional[Dict[str, Any]] = None
        if self._create:
            self._shm.buf[:total_bytes] = b"\x00" * total_bytes

    def _compute_tag16(
        self,
        *,
        seq: int,
        stop_gen_at_issue: int,
        t_issued_ns: int,
        expiry_ns: int,
        active_dt_ns: int,
        tail_dt_ns: int,
        authority_q16: int,
        damping_owner_code: int,
        kd_fb_m: int,
        payload_bytes: bytes,
    ) -> bytes:
        if self._auth_key is None:
            return b"\x00" * 16
        p_digest = hashlib.sha256(payload_bytes).digest()
        meta = struct.pack(
            "<4sHHIQQQQQIIQ",
            _APFX_V4_MAGIC,
            _APFX_V4_VERSION,
            self.generation,
            self.n_actuators,
            self.bus_epoch,
            int(seq),
            int(stop_gen_at_issue),
            int(t_issued_ns),
            int(expiry_ns),
            int(active_dt_ns),
            int(tail_dt_ns),
            (int(authority_q16) & 0xFFFF_FFFF) | ((int(damping_owner_code) & 0xFF) << 32) | ((int(kd_fb_m) & 0xFFFFFF) << 40),
        ) + self.profile_digest32 + self.joint_order_digest32 + p_digest
        return hmac.new(self._auth_key, meta, hashlib.sha256).digest()[:16]

    def publish_canonical_command(
        self,
        canonical_cmd: Any,
        *,
        t_issued_ns: int,
        expiry_ns: Optional[int] = None,
    ) -> int:
        if self._closed:
            raise RuntimeError("CertifiedCanonicalCommandSlotV4 is closed")
        joints = canonical_cmd.joints
        if len(joints) != self.n_actuators:
            raise ValueError(f"expected {self.n_actuators} joints, got {len(joints)}")
        t_ns = int(t_issued_ns)
        if t_ns < 0:
            raise ValueError("t_issued_ns must be >= 0")
        a_dt = int(canonical_cmd.active_duration_ms) * 1_000_000
        t_dt = int(canonical_cmd.tail_duration_ms) * 1_000_000
        exp_ns = int(expiry_ns) if expiry_ns is not None else (t_ns + a_dt + t_dt)
        auth_q16 = int(canonical_cmd.authority_scale_q16) & 0xFFFF_FFFF
        owner_code = 1 if str(getattr(canonical_cmd, "damping_owner", "pd_kd_only")) == "feedforward_damping" else 0
        payload_bytes = b"".join(jc.pack_26q() for jc in joints)
        if len(payload_bytes) != self._payload_struct.size:
            raise ValueError("canonical payload byte length mismatch")

        buf = self._shm.buf
        cur_seq, cur_stop_gen = _APFX_V4_SEQ_AND_STOP_STRUCT.unpack_from(buf, 0)
        odd_seq = (cur_seq + 1) | 1
        even_seq = odd_seq + 1
        tag16 = self._compute_tag16(
            seq=even_seq,
            stop_gen_at_issue=cur_stop_gen,
            t_issued_ns=t_ns,
            expiry_ns=exp_ns,
            active_dt_ns=a_dt,
            tail_dt_ns=t_dt,
            authority_q16=auth_q16,
            damping_owner_code=owner_code,
            kd_fb_m=self.fallback_kd_m_nms_rad,
            payload_bytes=payload_bytes,
        )
        packed_meta = (
            (auth_q16 & 0xFFFF_FFFF)
            | ((owner_code & 0xFF) << 32)
            | ((self.fallback_kd_m_nms_rad & 0xFFFFFF) << 40)
        )
        _APFX_V4_SEQ_AND_STOP_STRUCT.pack_into(buf, 0, odd_seq, cur_stop_gen)
        self._hdr_into(
            buf,
            _APFX_V4_MAGIC,
            _APFX_V4_VERSION,
            self.n_actuators,
            self.generation,
            self.bus_epoch,
            int(cur_stop_gen),
            t_ns,
            exp_ns,
            a_dt,
            t_dt,
            packed_meta,
            self.profile_digest32,
            self.joint_order_digest32,
            tag16,
        )
        p_off = _APFX_V4_SEQ_AND_STOP_STRUCT.size + _APFX_V4_HDR_STRUCT.size
        buf[p_off : p_off + len(payload_bytes)] = payload_bytes
        _APFX_V4_SEQ_AND_STOP_STRUCT.pack_into(buf, 0, even_seq, cur_stop_gen)
        return even_seq

    @staticmethod
    def _hdr_into(
        buf: Any,
        magic: bytes,
        ver: int,
        n_act: int,
        gen: int,
        epoch: int,
        stop_gen_at_issue: int,
        t_ns: int,
        exp_ns: int,
        a_dt: int,
        t_dt: int,
        packed_meta: int,
        prof_d: bytes,
        j_d: bytes,
        tag16: bytes,
    ) -> None:
        # Layout: <4sHHIQQQQQIIQ32s32s16s
        _APFX_V4_HDR_STRUCT.pack_into(
            buf,
            _APFX_V4_SEQ_AND_STOP_STRUCT.size,
            magic,
            ver,
            gen,
            n_act,
            epoch,
            stop_gen_at_issue,
            t_ns,
            exp_ns,
            a_dt,
            t_dt,
            packed_meta,
            prof_d,
            j_d,
            tag16,
        )

    def revoke_active_slot(self) -> int:
        """Atomically increment `stop_generation` so readers revoke active authority immediately."""
        if self._closed:
            raise RuntimeError("CertifiedCanonicalCommandSlotV4 is closed")
        buf = self._shm.buf
        cur_seq, cur_stop_gen = _APFX_V4_SEQ_AND_STOP_STRUCT.unpack_from(buf, 0)
        new_stop_gen = cur_stop_gen + 1
        _APFX_V4_SEQ_AND_STOP_STRUCT.pack_into(buf, 0, cur_seq, new_stop_gen)
        return int(new_stop_gen)

    @property
    def stop_generation(self) -> int:
        if self._closed:
            return self._reader_last_stop_gen
        _, cur_stop_gen = _APFX_V4_SEQ_AND_STOP_STRUCT.unpack_from(self._shm.buf, 0)
        return int(cur_stop_gen)

    def read_canonical_command(self, *, max_retries: int = 8) -> Optional[Dict[str, Any]]:
        from .high_dim_action_token_arbiter import CanonicalJointCommand

        if self._closed:
            raise RuntimeError("CertifiedCanonicalCommandSlotV4 is closed")
        buf = self._shm.buf
        p_off = _APFX_V4_SEQ_AND_STOP_STRUCT.size + _APFX_V4_HDR_STRUCT.size
        p_len = self._payload_struct.size
        for _ in range(max(1, int(max_retries))):
            s1, sg1 = _APFX_V4_SEQ_AND_STOP_STRUCT.unpack_from(buf, 0)
            if s1 == 0 or (s1 & 1):
                continue
            hdr = _APFX_V4_HDR_STRUCT.unpack_from(buf, _APFX_V4_SEQ_AND_STOP_STRUCT.size)
            payload_bytes = bytes(buf[p_off : p_off + p_len])
            s2, sg2 = _APFX_V4_SEQ_AND_STOP_STRUCT.unpack_from(buf, 0)
            if s1 != s2:
                continue
            magic, ver, gen, n_act, epoch, sg_issue, t_ns, exp_ns, a_dt, t_dt, packed_meta, prof_d, j_d, tag16 = hdr
            if magic != _APFX_V4_MAGIC or ver != _APFX_V4_VERSION or n_act != self.n_actuators:
                return None
            if epoch != self.bus_epoch or gen != self.generation:
                return None
            if prof_d != self.profile_digest32 or j_d != self.joint_order_digest32:
                return None
            auth_q16 = packed_meta & 0xFFFF_FFFF
            owner_code = (packed_meta >> 32) & 0xFF
            kd_fb_m = (packed_meta >> 40) & 0xFFFFFF
            if self._auth_key is not None:
                exp = self._compute_tag16(
                    seq=s2,
                    stop_gen_at_issue=sg_issue,
                    t_issued_ns=t_ns,
                    expiry_ns=exp_ns,
                    active_dt_ns=a_dt,
                    tail_dt_ns=t_dt,
                    authority_q16=auth_q16,
                    damping_owner_code=owner_code,
                    kd_fb_m=kd_fb_m,
                    payload_bytes=payload_bytes,
                )
                if not hmac.compare_digest(exp, tag16):
                    return None
            # Reject monotonic rollback to older sequence.
            if s2 < self._reader_last_seq:
                return self._reader_cached_snap
            vals = self._payload_struct.unpack(payload_bytes)
            joints = []
            for j in range(n_act):
                b = j * _APFX_V4_PER_ACT_I64
                joints.append(
                    CanonicalJointCommand(
                        joint_index=j,
                        active_p_urad=vals[b : b + 6],  # type: ignore[arg-type]
                        tail_p_urad=vals[b + 6 : b + 12],  # type: ignore[arg-type]
                        tau_ff_m_nm=vals[b + 12 : b + 18],  # type: ignore[arg-type]
                        kp_m_nm_rad=vals[b + 18 : b + 22],  # type: ignore[arg-type]
                        kd_m_nms_rad=vals[b + 22 : b + 26],  # type: ignore[arg-type]
                    )
                )
            live_sg = max(sg1, sg2)
            revoked = live_sg > sg_issue
            snap = {
                "seq": int(s2),
                "stop_generation": int(live_sg),
                "stop_generation_at_issue": int(sg_issue),
                "revoked": bool(revoked),
                "n_actuators": int(n_act),
                "t_issued_ns": int(t_ns),
                "expiry_ns": int(exp_ns),
                "active_dt_ns": int(a_dt),
                "tail_dt_ns": int(t_dt),
                "authority_q16": int(auth_q16),
                "damping_owner": "feedforward_damping" if owner_code == 1 else "pd_kd_only",
                "fallback_kd_m_nms_rad": int(kd_fb_m),
                "joints": tuple(joints),
                "wire_sha256": hashlib.sha256(payload_bytes).hexdigest(),
            }
            self._reader_last_seq = int(s2)
            self._reader_last_stop_gen = int(live_sg)
            self._reader_cached_snap = snap
            return snap
        return self._reader_cached_snap

    def sample_1khz(
        self,
        now_ns: int,
        current_dq: Sequence[float],
        *,
        current_q: Optional[Sequence[float]] = None,
        q_min: Optional[Sequence[float]] = None,
        q_max: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        from .high_dim_action_token_arbiter import sample_canonical_command_1khz

        snap = self.read_canonical_command()
        if snap is None:
            kd_fb = float(self.fallback_kd_m_nms_rad) / 1000.0
            return {
                "mode": "balanced_zero_vel_hold",
                "phase": "balanced_zero_vel_hold",
                "reason": "stale_or_unauthenticated_apfx_v4",
                "q_des": [0.0] * self.n_actuators,
                "dq_des": [0.0] * self.n_actuators,
                "tau_ff": [0.0] * self.n_actuators,
                "kp": [0.0] * self.n_actuators,
                "kd": [kd_fb] * self.n_actuators,
            }
        # Refresh live stop_generation even if cached snapshot was reused during odd write.
        live_revoked = bool(snap["revoked"]) or (self.stop_generation > snap["stop_generation_at_issue"])
        return sample_canonical_command_1khz(
            snap["joints"],
            elapsed_ns=int(now_ns) - int(snap["t_issued_ns"]),
            active_dt_ns=int(snap["active_dt_ns"]),
            tail_dt_ns=int(snap["tail_dt_ns"]),
            authority_q16=int(snap["authority_q16"]),
            fallback_kd_m_nms_rad=int(snap["fallback_kd_m_nms_rad"]),
            damping_owner=str(snap["damping_owner"]),
            revoked=live_revoked,
            current_q=current_q,
            current_dq=current_dq,
            q_min=q_min,
            q_max=q_max,
        )

    def close(self, *, unlink: Optional[bool] = None) -> None:
        if not self._closed:
            self._shm.close()
            self._closed = True
        should_unlink = self._unlink_on_exit if unlink is None else bool(unlink)
        if should_unlink and not self._unlinked:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
            self._unlinked = True

    def __enter__(self) -> "CertifiedCanonicalCommandSlotV4":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "ASUP_FRAME_BYTES",
    "ASUP_MAGIC",
    "CertifiedCanonicalCommandSlotV4",
    "CertifiedPrefixSlot",
    "CertifiedSplineTokenSlot",
    "SharedMemorySensorimotorBus",
    "SupervisorHeartbeatWriter",
    "benchmark_asmb_v2_rt_latency",
    "decode_asup_frame",
    "encode_asup_frame",
]
