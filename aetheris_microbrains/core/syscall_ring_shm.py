"""Mini-OS 12: Zero-Copy Shared-Memory ``SyscallRing`` matching `#![no_std]` ``SyscallFrame`` (pure stdlib).

Binary wire layout per slot (total 72 bytes, matching `SyscallFrame::BYTE_LEN == 64` + 8-byte seqlock header):
- Offset `0..8`   : `seq: uint64` (odd while writer mutates payload; even when consistent)
- Offset `8..72`  : `SyscallFrame` (`<HHB3sQQQQQqQ` = 64 bytes little-endian)

File header (16 bytes):
- `0..4`  : magic `b"ASYS"`
- `4..8`  : version `uint32` (`1`)
- `8..12` : slot_count `uint32`
- `12..16`: reserved `uint32` (`0`)
"""

from __future__ import annotations

from dataclasses import dataclass
import mmap
from pathlib import Path
import struct
from typing import Any, Optional, Tuple, Union


_HEADER_STRUCT = struct.Struct("<4sIII")
_SEQ_STRUCT = struct.Struct("<Q")
_FRAME_STRUCT = struct.Struct("<HHB3sQQQQQqQ")
_MAGIC = b"ASYS"
_VERSION = 1
_HEADER_SIZE = _HEADER_STRUCT.size  # 16 bytes
_SLOT_STRIDE = _SEQ_STRUCT.size + _FRAME_STRUCT.size  # 8 + 64 = 72 bytes


@dataclass(frozen=True)
class SyscallFrameRecord:
    """Python mirror of `#![no_std]` `aetheris_rt_core::micro_os::SyscallFrame`."""

    op: int
    flags: int = 0
    sched_class: int = 0
    session_hash: int = 0
    arg0: int = 0
    arg1: int = 0
    arg2: int = 0
    arg3: int = 0
    result: int = 0
    seq_tag: int = 0

    def encode(self) -> bytes:
        return _FRAME_STRUCT.pack(
            int(self.op) & 0xFFFF,
            int(self.flags) & 0xFFFF,
            int(self.sched_class) & 0xFF,
            b"\x00\x00\x00",
            int(self.session_hash) & 0xFFFFFFFFFFFFFFFF,
            int(self.arg0) & 0xFFFFFFFFFFFFFFFF,
            int(self.arg1) & 0xFFFFFFFFFFFFFFFF,
            int(self.arg2) & 0xFFFFFFFFFFFFFFFF,
            int(self.arg3) & 0xFFFFFFFFFFFFFFFF,
            int(self.result),
            int(self.seq_tag) & 0xFFFFFFFFFFFFFFFF,
        )

    @classmethod
    def decode(cls, payload: bytes) -> "SyscallFrameRecord":
        if len(payload) != _FRAME_STRUCT.size:
            raise ValueError(f"Expected {_FRAME_STRUCT.size}-byte SyscallFrame, got {len(payload)}")
        op, flags, sched_class, _res, sess_h, a0, a1, a2, a3, result, seq_tag = _FRAME_STRUCT.unpack(payload)
        return cls(
            op=op,
            flags=flags,
            sched_class=sched_class,
            session_hash=sess_h,
            arg0=a0,
            arg1=a1,
            arg2=a2,
            arg3=a3,
            result=result,
            seq_tag=seq_tag,
        )


class SharedSyscallRing:
    """Lock-free seqlock-guarded shared-memory ring buffer for low-latency Mini-OS syscalls."""

    def __init__(self, path: Union[str, Path], slots: int, fh: Any, mm: mmap.mmap) -> None:
        self.path = Path(path)
        self.slots = int(slots)
        self._fh = fh
        self._mm = mm

    @classmethod
    def create_or_open(cls, path: Union[str, Path], n_slots: int = 16) -> "SharedSyscallRing":
        n = max(1, int(n_slots))
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        total_size = _HEADER_SIZE + n * _SLOT_STRIDE

        exists = target.is_file() and target.stat().st_size >= total_size
        mode = "r+b" if exists else "w+b"
        fh = target.open(mode)
        if not exists:
            fh.write(_HEADER_STRUCT.pack(_MAGIC, _VERSION, n, 0))
            fh.write(b"\x00" * (n * _SLOT_STRIDE))
            fh.flush()
        mm = mmap.mmap(fh.fileno(), total_size)
        magic, ver, count, _ = _HEADER_STRUCT.unpack_from(mm, 0)
        if magic != _MAGIC or ver != _VERSION or count < 1:
            mm.close()
            fh.close()
            raise ValueError(f"Corrupt SharedSyscallRing header in {target}")
        return cls(target, count, fh, mm)

    def _slot_offset(self, slot_idx: int) -> int:
        if slot_idx < 0 or slot_idx >= self.slots:
            raise IndexError(f"slot_idx {slot_idx} out of range [0, {self.slots})")
        return _HEADER_SIZE + slot_idx * _SLOT_STRIDE

    def write_frame(self, slot_idx: int, frame: SyscallFrameRecord) -> int:
        """Write ``frame`` into ``slot_idx`` using even->odd->even seqlock protocol."""
        off = self._slot_offset(slot_idx)
        cur_seq = _SEQ_STRUCT.unpack_from(self._mm, off)[0]
        next_odd = (cur_seq + 1) if (cur_seq & 1) == 0 else (cur_seq + 2)
        next_even = next_odd + 1
        _SEQ_STRUCT.pack_into(self._mm, off, next_odd)
        payload = frame.encode()
        self._mm[off + _SEQ_STRUCT.size : off + _SLOT_STRIDE] = payload
        _SEQ_STRUCT.pack_into(self._mm, off, next_even)
        return next_even

    def read_frame(self, slot_idx: int, max_retries: int = 8) -> Optional[Tuple[int, SyscallFrameRecord]]:
        """Read ``slot_idx`` verifying consistent even sequence counters (returns None on torn read)."""
        off = self._slot_offset(slot_idx)
        for _ in range(max(1, int(max_retries))):
            seq1 = _SEQ_STRUCT.unpack_from(self._mm, off)[0]
            if (seq1 & 1) != 0:
                continue
            payload = bytes(self._mm[off + _SEQ_STRUCT.size : off + _SLOT_STRIDE])
            seq2 = _SEQ_STRUCT.unpack_from(self._mm, off)[0]
            if seq1 == seq2:
                return seq1, SyscallFrameRecord.decode(payload)
        return None

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None  # type: ignore[assignment]
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "SharedSyscallRing":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
