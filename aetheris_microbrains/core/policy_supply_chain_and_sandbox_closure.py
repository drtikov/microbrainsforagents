"""Live Supply-Chain, Policy-IR Schema, Capability OS Sandbox & Native Attestation Closure.

Pure-stdlib, assert-free Tier-0 module wiring previously test-only/unreferenced
lifecycle primitives into live CLI, Hook, MCP Proxy, and Trust-OS audit execution:
  - `validate_policy_ir` / `PolicyIRSchema` (`core.policy_ir_schema`)
  - `collect_artifacts` / `create_manifest` / `sign_manifest` / `verify_signed_manifest`
    / `verify_artifacts` / `verify_slsa_v1_bundle` (`core.supply_chain`)
  - `sign_boot_manifest` (`core.minios_runtime`)
  - `build_capability_sandbox_command` / `create_capability_domain_proxy` (`core.capability_enforcer`)
  - `probe_native_enforcement` (`core.native_attestation`)
  - `pack_fleet_artifact_note` (`core.ternary_edge_runtime`)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .capability_enforcer import (
    build_capability_sandbox_command,
    compile_sandbox_policy_from_token,
    create_capability_domain_proxy,
)
from .capability_tokens import CapabilityToken
from .minios_runtime import sign_boot_manifest
from .native_attestation import probe_native_enforcement
from .policy_ir_schema import PolicyIRSchema, validate_policy_ir
from .supply_chain import (
    collect_artifacts,
    create_manifest,
    sign_manifest,
    verify_artifacts,
    verify_signed_manifest,
    verify_slsa_v1_bundle,
)

def verify_policy_ir_and_native_enforcement(
    repo_root: Optional[Path] = None,
    *,
    require_native_enforcement: bool = False,
) -> Dict[str, Any]:
    """Validate Policy IR schema contract and report 5-tier native enforcement attestation.

    Separates five distinct evidence levels so artifact discovery is never conflated
    with proven native execution:
      1. ``artifact_present`` — native cdylib/binary discovered with SHA-256 digest
      2. ``library_loaded`` — shared library loaded into process via ``NativeRTCoreBridge``
      3. ``abi_verified`` — ``aetheris_rt_abi_version() == EXPECTED_RT_ABI_VERSION``
      4. ``execution_proven`` — live C-ABI calls incremented ``bridge.call_count``
      5. ``result_verified`` — differential parity against Python reference passed
    """
    from .native_rt_bridge import (
        EXPECTED_RT_ABI_VERSION,
        get_native_rt_bridge,
        verify_native_python_differential_parity,
    )

    ir_path = (Path(repo_root) / "spec" / "policy_ir.json") if repo_root is not None else None
    schema: PolicyIRSchema = validate_policy_ir(ir_path)
    policy_ir_valid = bool(schema.version and schema.protected_exact_basenames)

    native = probe_native_enforcement()
    artifact_present = bool(native.get("native_available") or native.get("artifact_present"))
    bridge = get_native_rt_bridge(repo_root=repo_root)
    library_loaded = bridge is not None
    abi_verified = bool(bridge is not None and int(bridge.abi_version) == int(EXPECTED_RT_ABI_VERSION))

    calls_delta = 0
    parity: Dict[str, Any] = {"native_available": False, "ok": False}
    if bridge is not None:
        calls_before = int(bridge.call_count)
        parity = verify_native_python_differential_parity(repo_root=repo_root)
        calls_delta = int(bridge.call_count) - calls_before
    execution_proven = bool(library_loaded and calls_delta > 0)
    result_verified = bool(library_loaded and parity.get("native_available") and parity.get("ok"))

    tiers = {
        "artifact_present": artifact_present,
        "library_loaded": library_loaded,
        "abi_verified": abi_verified,
        "execution_proven": execution_proven,
        "result_verified": result_verified,
    }
    if all(tiers.values()):
        native_status = "verified"
    elif library_loaded:
        native_status = "failed"
    elif artifact_present:
        native_status = "artifact_only"
    else:
        native_status = "not_verified"

    native_ok = native_status == "verified"
    return {
        "ok": policy_ir_valid and (native_ok if require_native_enforcement else True),
        "policy_ir_valid": policy_ir_valid,
        "policy_ir_version": schema.version,
        "protected_basenames_count": len(schema.protected_exact_basenames),
        "native_enforcement_status": native_status,
        "native_attestation_tiers": tiers,
        "native_execution_calls": calls_delta,
        "native_abi_version": int(bridge.abi_version) if bridge is not None else 0,
        "native_enforcement": native,
    }


def _resolve_release_signing_seed(
    seed32: Optional[bytes],
    *,
    allow_ephemeral_demo_key: bool,
) -> Tuple[Optional[bytes], str]:
    if seed32 is not None:
        raw = bytes(seed32)
        if len(raw) != 32:
            return None, "invalid_seed_length"
        return raw, "explicit_seed"
    env_hex = str(os.getenv("AETHERIS_RELEASE_SIGNING_SEED_HEX") or "").strip()
    if env_hex:
        try:
            env_seed = bytes.fromhex(env_hex)
        except ValueError:
            return None, "invalid_env_seed_hex"
        if len(env_seed) != 32:
            return None, "invalid_env_seed_length"
        return env_seed, "env_seed"
    if allow_ephemeral_demo_key:
        return os.urandom(32), "ephemeral_demo_non_production"
    return None, "missing"


def create_and_verify_signed_release_bundle(
    root_dir: Union[str, Path],
    *,
    version: str = "0.45.0",
    seed32: Optional[bytes] = None,
    allow_ephemeral_demo_key: bool = False,
    patterns: Sequence[str] = ("*.py", "*.json"),
    slsa_bundle: Optional[Mapping[str, Any]] = None,
    require_slsa: bool = False,
) -> Dict[str, Any]:
    """Collect artifacts, sign a release manifest, verify disk parity, boot manifest & tri-state SLSA v1.

    Never derives a hardcoded/predictable default signing key: callers must supply ``seed32``,
    set ``AETHERIS_RELEASE_SIGNING_SEED_HEX``, or opt into ``allow_ephemeral_demo_key=True``
    (which generates a fresh CSPRNG key tagged ``ephemeral_demo_non_production``).
    """
    from .ed25519_and_uri_guard import ed25519_public_key_from_seed

    seed, key_provenance = _resolve_release_signing_seed(
        seed32, allow_ephemeral_demo_key=bool(allow_ephemeral_demo_key)
    )
    if seed is None:
        return {
            "ok": False,
            "reason_code": "release_signing_key_required" if key_provenance == "missing" else f"release_signing_key_{key_provenance}",
            "key_provenance": key_provenance,
            "version": str(version),
            "artifact_count": 0,
            "signature_valid": False,
            "slsa_status": "not_verified",
            "slsa_verified": False,
        }

    root = Path(root_dir)
    rel_files = sorted(
        p.relative_to(root).as_posix()
        for pat in patterns
        for p in root.rglob(pat)
        if p.is_file()
    )
    artifacts = collect_artifacts(root, relative_files=rel_files)
    manifest = create_manifest(root, subject=f"aetheris-{version}", relative_files=rel_files)
    pub32 = ed25519_public_key_from_seed(seed)
    signed = sign_manifest(manifest, seed)
    sig_valid, _ver_manifest, sig_problems = verify_signed_manifest(signed, pub32)
    disk_mismatches = verify_artifacts(root, manifest)

    boot_manifest = {
        "version": str(version),
        "artifact_count": len(artifacts),
        "manifest_sha256": hashlib.sha256(manifest.canonical_payload()).hexdigest(),
    }
    signed_boot = sign_boot_manifest(policy=boot_manifest, root_secret=seed)
    fleet_note = {"meta_json_bytes": len(json.dumps(boot_manifest).encode("utf-8"))}

    slsa_detail: Optional[Dict[str, Any]] = None
    if slsa_bundle is None:
        slsa_status = "not_verified"
        slsa_verified = False
        slsa_gate_ok = not bool(require_slsa)
    else:
        slsa_detail = verify_slsa_v1_bundle(dict(slsa_bundle))
        slsa_verified = bool(slsa_detail.get("ok") or slsa_detail.get("verified"))
        slsa_status = "verified" if slsa_verified else "failed"
        slsa_gate_ok = slsa_verified

    return {
        "ok": bool(sig_valid) and len(disk_mismatches) == 0 and slsa_gate_ok,
        "version": str(version),
        "artifact_count": len(artifacts),
        "signed_manifest": signed,
        "signer_pubkey_hex": pub32.hex(),
        "key_provenance": key_provenance,
        "signature_valid": bool(sig_valid),
        "signature_problems": list(sig_problems),
        "disk_mismatches": list(disk_mismatches),
        "signed_boot_manifest": signed_boot,
        "fleet_artifact_note": fleet_note,
        "slsa_status": slsa_status,
        "slsa_verified": slsa_verified,
        "slsa_detail": slsa_detail,
    }


def compile_capability_sandbox_and_domain_proxy(
    raw_cmd: str,
    token: CapabilityToken,
    *,
    sandbox_mode: str = "auto",
    project_dir: Optional[str] = None,
    connect_timeout: float = 5.0,
    profile: str = "strict",
    require_kernel_sandbox: bool = False,
) -> Dict[str, Any]:
    """Compile capability token into OS sandbox command wrapper and scoped `DomainAllowlistProxy`."""
    policy = compile_sandbox_policy_from_token(token)
    sandbox_cmd = build_capability_sandbox_command(
        raw_cmd,
        token,
        sandbox_mode=sandbox_mode,
        project_dir=project_dir,
        profile=profile,
        require_kernel_sandbox=require_kernel_sandbox,
    )
    proxy = create_capability_domain_proxy(token, connect_timeout=connect_timeout)
    return {
        "policy": policy,
        "sandbox": sandbox_cmd,
        "has_domain_proxy": proxy is not None,
        "domain_proxy": proxy,
    }


def verify_supply_chain_manifest_file(
    manifest_path: Union[str, Path],
    root_dir: Union[str, Path],
    *,
    trusted_pubkeys_hex: Optional[Sequence[str]] = None,
    slsa_bundle_path: Optional[Union[str, Path]] = None,
    require_slsa: bool = False,
) -> Dict[str, Any]:
    """Verify a signed DSSE release manifest JSON against pinned pubkeys, disk artifacts & tri-state SLSA."""
    signed = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    raw_keys: List[str] = [str(k).strip() for k in (trusted_pubkeys_hex or ()) if str(k).strip()]
    env_keys = str(os.getenv("AETHERIS_TRUSTED_RELEASE_PUBKEYS") or "").strip()
    if env_keys:
        raw_keys.extend(k.strip() for k in env_keys.split(",") if k.strip())
    if not raw_keys:
        return {
            "ok": False,
            "signature_valid": False,
            "reason_code": "trusted_release_pubkey_required",
            "signature_problems": ["no trusted release public keys supplied"],
            "disk_mismatches": [],
            "slsa_status": "not_verified",
            "slsa_verified": False,
            "artifact_count": 0,
        }
    try:
        keys = [bytes.fromhex(k) for k in raw_keys]
    except ValueError:
        return {
            "ok": False,
            "signature_valid": False,
            "reason_code": "invalid_trusted_release_pubkey",
            "signature_problems": ["malformed trusted release public key hex"],
            "disk_mismatches": [],
            "slsa_status": "not_verified",
            "slsa_verified": False,
            "artifact_count": 0,
        }

    sig_valid = False
    ver_manifest = None
    problems: List[str] = []
    for pub32 in keys:
        ok, m_obj, probs = verify_signed_manifest(signed, pub32)
        if ok and m_obj is not None:
            sig_valid = True
            ver_manifest = m_obj
            break
        problems.extend(probs)

    mismatches = verify_artifacts(root_dir, ver_manifest) if ver_manifest is not None else ["manifest_unverified"]
    if slsa_bundle_path is None:
        slsa_status = "not_verified"
        slsa_verified = False
        slsa_gate_ok = not bool(require_slsa)
    else:
        slsa_doc = json.loads(Path(slsa_bundle_path).read_text(encoding="utf-8"))
        slsa_res = verify_slsa_v1_bundle(slsa_doc)
        slsa_verified = bool(slsa_res.get("ok") or slsa_res.get("verified"))
        slsa_status = "verified" if slsa_verified else "failed"
        slsa_gate_ok = slsa_verified

    return {
        "ok": sig_valid and len(mismatches) == 0 and slsa_gate_ok,
        "signature_valid": sig_valid,
        "signature_problems": problems,
        "disk_mismatches": list(mismatches),
        "slsa_status": slsa_status,
        "slsa_verified": slsa_verified,
        "artifact_count": len(ver_manifest.artifacts) if ver_manifest is not None else 0,
    }
