"""Versioned flight-data packs for reproducible robot replay.

A pack is a directory with a canonical ``manifest.json``, a ``frames.jsonl``
recording and an optional ``policy.lock.json`` that pins the Policy IR digest.
``verify_pack`` fails closed on missing files, hash mismatches, frame-count
drift and unsafe manifest paths (absolute or ``..``), so a pack can be shared
as regression evidence without trusting its contents.

Packs are plain JSON: they can be replayed by ``aetheris robo-replay`` or read
by any downstream tool.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .ed25519_and_uri_guard import (
    ed25519_public_key_from_seed,
    ed25519_sign,
    ed25519_verify,
)

PACK_SCHEMA = "aetheris-flight-data-pack/v1"


class FlightDataPackError(ValueError):
    """A pack is malformed, incomplete or has been tampered with."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _contained(root: Path, candidate: Path) -> bool:
    """True only when ``candidate`` is a non-symlink path resolving inside ``root``."""
    try:
        if candidate.is_symlink():
            return False
        return candidate.resolve().is_relative_to(root.resolve())
    except OSError:
        return False


def _read_bytes_checked(root: Path, candidate: Path) -> bytes:
    """Re-validate containment, then read, refusing symlinks where the OS allows.

    ``O_NOFOLLOW`` closes the check/open race on POSIX. On Windows the flag is
    unavailable, so the containment check plus the post-open fstat narrow (but
    do not eliminate) the TOCTOU window - documented residual risk.
    """
    if not _contained(root, candidate):
        raise FlightDataPackError(f"path not contained in pack: {candidate}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(candidate), flags)
    except OSError as exc:
        raise FlightDataPackError(f"cannot open {candidate.name}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise FlightDataPackError(f"not a regular file: {candidate.name}")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            return handle.read()
    finally:
        os.close(fd)


@dataclass(frozen=True)
class FlightDataPackManifest:
    schema: str
    robot: str
    policy_version: str
    created_at_s: float
    frame_count: int
    frames_sha256: str
    files: Tuple[Tuple[str, str], ...] = ()
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "robot": self.robot,
            "policy_version": self.policy_version,
            "created_at_s": self.created_at_s,
            "frame_count": self.frame_count,
            "frames_sha256": self.frames_sha256,
            "files": [{"name": name, "sha256": digest} for name, digest in self.files],
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FlightDataPackManifest":
        return cls(
            schema=str(data.get("schema", "")),
            robot=str(data.get("robot", "")),
            policy_version=str(data.get("policy_version", "")),
            created_at_s=float(data.get("created_at_s", 0.0)),
            frame_count=int(data.get("frame_count", -1)),
            frames_sha256=str(data.get("frames_sha256", "")),
            files=tuple(
                (str(entry.get("name", "")), str(entry.get("sha256", "")))
                for entry in (data.get("files") or [])
                if isinstance(entry, Mapping)
            ),
            notes=str(data.get("notes", "")),
        )


def create_pack(
    directory: Union[str, Path],
    frames: Sequence[Mapping[str, Any]],
    *,
    robot: str,
    policy_version: str,
    notes: str = "",
    created_at_s: Optional[float] = None,
    policy_digest: Optional[str] = None,
    signing_seed: Optional[bytes] = None,
    signer_id: str = "operator",
) -> FlightDataPackManifest:
    """Write a pack and return its manifest (idempotent directory creation).

    When ``signing_seed`` is given, the manifest is signed with Ed25519 so a
    consumer can establish *authorship*, not just file integrity.
    """
    if not str(robot).strip():
        raise FlightDataPackError("robot must be non-empty")
    if not str(policy_version).strip():
        raise FlightDataPackError("policy_version must be non-empty")
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)

    lines = [_canonical(dict(frame)) for frame in frames]
    frames_text = "\n".join(lines) + ("\n" if lines else "")
    frames_bytes = frames_text.encode("utf-8")
    (target / "frames.jsonl").write_bytes(frames_bytes)
    files: List[Tuple[str, str]] = [("frames.jsonl", _sha256_bytes(frames_bytes))]

    if policy_digest:
        lock = {
            "policy_version": str(policy_version),
            "policy_ir_sha256": str(policy_digest),
        }
        lock_bytes = json.dumps(lock, indent=2, sort_keys=True).encode("utf-8")
        (target / "policy.lock.json").write_bytes(lock_bytes)
        files.append(("policy.lock.json", _sha256_bytes(lock_bytes)))

    manifest = FlightDataPackManifest(
        schema=PACK_SCHEMA,
        robot=str(robot),
        policy_version=str(policy_version),
        created_at_s=float(time.time() if created_at_s is None else created_at_s),
        frame_count=len(lines),
        frames_sha256=_sha256_bytes(frames_bytes),
        files=tuple(files),
        notes=str(notes),
    )
    payload = manifest.to_dict()
    if signing_seed is not None:
        public_key = ed25519_public_key_from_seed(signing_seed)
        signature = ed25519_sign(signing_seed, _canonical(payload).encode("utf-8"))
        payload["signature"] = {
            "algorithm": "ed25519",
            "signer_id": str(signer_id),
            "public_key": bytes(public_key).hex(),
            "signature": bytes(signature).hex(),
        }
    (target / "manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8",
    )
    return manifest


def verify_pack(
    directory: Union[str, Path],
    *,
    trusted_keys: Optional[Mapping[str, bytes]] = None,
    require_signature: bool = False,
) -> Dict[str, Any]:
    """Fail-closed integrity check; returns ``{ok, problems, manifest, signed, signature_trusted}``.

    A manifest signature proves authorship only when ``trusted_keys`` maps the
    signer id to a key; an embedded key alone proves integrity, not identity.
    """
    target = Path(directory)
    manifest_path = target / "manifest.json"
    if not manifest_path.is_file():
        return {"ok": False, "problems": ["missing_manifest"], "manifest": None}
    if not _contained(target, manifest_path):
        return {"ok": False, "problems": ["unsafe_manifest_path"], "manifest": None}
    try:
        data = json.loads(_read_bytes_checked(target, manifest_path))
    except (OSError, FlightDataPackError, json.JSONDecodeError) as exc:
        return {"ok": False, "problems": [f"unreadable_manifest:{exc}"], "manifest": None}
    if not isinstance(data, Mapping):
        return {"ok": False, "problems": ["manifest_not_an_object"], "manifest": None}
    problems: List[str] = []
    data = dict(data)
    signature_block = data.pop("signature", None)
    signature_trusted = False
    if signature_block is not None:
        try:
            signer_id = str(signature_block["signer_id"])
            embedded_key = bytes.fromhex(str(signature_block["public_key"]))
            signature = bytes.fromhex(str(signature_block["signature"]))
        except (KeyError, TypeError, ValueError):
            problems.append("malformed_manifest_signature")
        else:
            if signature_block.get("algorithm") != "ed25519":
                problems.append("unsupported_manifest_signature_algorithm")
            elif not ed25519_verify(embedded_key, _canonical(data).encode("utf-8"), signature):
                problems.append("manifest_signature_invalid")
            elif trusted_keys is not None:
                trusted = trusted_keys.get(signer_id)
                if trusted is None:
                    problems.append("manifest_signer_untrusted")
                elif bytes(trusted) != embedded_key:
                    problems.append("manifest_key_mismatch")
                else:
                    signature_trusted = True
    elif require_signature:
        problems.append("unsigned_pack")
    if data.get("schema") != PACK_SCHEMA:
        problems.append(f"unsupported_schema:{data.get('schema')!r}")
    for key in ("robot", "policy_version", "frames_sha256"):
        if not str(data.get(key) or "").strip():
            problems.append(f"missing_field:{key}")
    if not isinstance(data.get("frame_count"), int) or int(data["frame_count"]) < 0:
        problems.append("invalid_frame_count")
    if not (isinstance(data.get("created_at_s"), (int, float)) and math.isfinite(float(data["created_at_s"]))):
        problems.append("invalid_created_at_s")

    files = data.get("files") or []
    if not isinstance(files, list) or not files:
        problems.append("missing_files_index")
        files = []
    indexed = set()
    for entry in files:
        if not isinstance(entry, Mapping):
            problems.append("invalid_files_entry")
            continue
        name = str(entry.get("name") or "")
        digest = str(entry.get("sha256") or "")
        indexed.add(name)
        rel = Path(name)
        if not name or rel.is_absolute() or ".." in rel.parts:
            problems.append(f"unsafe_manifest_path:{name}")
            continue
        file_path = target / rel
        if not file_path.is_file():
            problems.append(f"missing_file:{name}")
            continue
        try:
            raw = _read_bytes_checked(target, file_path)
        except (OSError, FlightDataPackError):
            # A symlink (or resolving path) escaping the pack must never be read.
            problems.append(f"unsafe_file_path:{name}")
            continue
        if _sha256_bytes(raw) != digest:
            problems.append(f"hash_mismatch:{name}")

    frames_path = target / "frames.jsonl"
    if "frames.jsonl" not in indexed and not any(p.startswith("unsafe_manifest_path:frames.jsonl") for p in problems):
        problems.append("frames_not_indexed")
    if frames_path.is_file() and not _contained(target, frames_path):
        problems.append("unsafe_frames_path")
    elif frames_path.is_file():
        try:
            frames_bytes = _read_bytes_checked(target, frames_path)
        except (OSError, FlightDataPackError):
            frames_bytes = b""
            problems.append("unsafe_frames_path")
        if _sha256_bytes(frames_bytes) != str(data.get("frames_sha256")):
            problems.append("frames_sha256_mismatch")
        count = len([line for line in frames_bytes.decode("utf-8", errors="replace").splitlines() if line.strip()])
        if count != data.get("frame_count"):
            problems.append(f"frame_count_mismatch:{count}!={data.get('frame_count')}")
    return {
        "ok": not problems,
        "problems": problems,
        "manifest": dict(data),
        "signed": signature_block is not None,
        "signature_trusted": signature_trusted,
    }


def load_pack(
    directory: Union[str, Path],
    *,
    trusted_keys: Optional[Mapping[str, bytes]] = None,
    require_signature: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Verify, then return ``(manifest, frames)``; raises on any problem."""
    report = verify_pack(directory, trusted_keys=trusted_keys, require_signature=require_signature)
    if not report["ok"]:
        raise FlightDataPackError("; ".join(report["problems"]))
    target = Path(directory)
    frames_path = target / "frames.jsonl"
    raw = _read_bytes_checked(target, frames_path)
    frames = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    return report["manifest"], frames


def export_flight_pack_to_atif_v2(
    directory: Union[str, Path],
    archive_path: Union[str, Path],
    *,
    seal: bool = True,
    hmac_key: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Export a verified flight-data pack into a portable Proof-Carrying ATIF v2.0 archive."""
    from .atif_attestation import AtifBranchMerkleSealer
    from .atif_cyber_physical_extensions import build_robotics_apfx_canonical_extension
    from .atif_v2_engine import AtifEventStreamWriter, consolidate_atif_events, iter_atif_records, pack_atif_archive
    import io as _io

    manifest, frames = load_pack(directory)
    buf = _io.BytesIO()
    writer = AtifEventStreamWriter(buf)
    tid = f"flight-{manifest.get('robot', 'robot')}"
    writer.write_event(
        event_id="ev-0",
        session_id=tid,
        trajectory_id=tid,
        payload_kind="trajectory",
        payload={"agent": {"name": str(manifest.get("robot") or "robot")}},
    )
    for idx, frame in enumerate(frames, 1):
        ext = build_robotics_apfx_canonical_extension(
            session_id=str(frame.get("session_id") or tid),
            revision=int(frame.get("revision") or 1),
            ticket_seq=int(frame.get("ticket_seq") or idx),
            apfx_v4_digest=str(frame.get("apfx_v4_digest") or manifest.get("frames_sha256") or ""),
            dof_count=int(frame.get("dof_count") or 128),
            capture_point_dcm_margin_mm=int(frame.get("capture_point_dcm_margin_mm") or 0),
            latent_cbf_margin_q16=int(frame.get("latent_cbf_margin_q16") or 0),
            split_anchor_e_wealth_q16=int(frame.get("split_anchor_e_wealth_q16") or 65_536),
            estop_latched=bool(frame.get("estop_latched", False)),
        )
        aid = f"ctrl_{idx}"
        writer.write_event(
            event_id=f"ev-{idx}",
            session_id=tid,
            trajectory_id=tid,
            payload_kind="step",
            response_id=f"tick_{idx}",
            payload={
                "source": "agent",
                "content": [{"type": "action", "action_id": aid}],
                "actions": [{"action_id": aid, "type": "tool", "name": "apfx_v4_step", "canonical": ext}],
            },
        )
    consolidated = consolidate_atif_events(list(iter_atif_records(buf.getvalue())))
    if seal:
        consolidated.append(AtifBranchMerkleSealer(hmac_key=hmac_key).seal(consolidated))
    return pack_atif_archive(consolidated, archive_path)
