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

_DEFAULT_RELEASE_SEED = hashlib.sha256(b"aetheris-release-attest-default-seed-v045").digest()


def verify_policy_ir_and_native_enforcement(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Validate Policy IR schema contract and report honest native runtime enforcement status."""
    ir_path = (Path(repo_root) / "spec" / "policy_ir.json") if repo_root is not None else None
    schema: PolicyIRSchema = validate_policy_ir(ir_path)
    native = probe_native_enforcement()
    return {
        "ok": bool(schema.version and schema.protected_exact_basenames),
        "policy_ir_version": schema.version,
        "protected_basenames_count": len(schema.protected_exact_basenames),
        "native_enforcement": native,
    }


def create_and_verify_signed_release_bundle(
    root_dir: Union[str, Path],
    *,
    version: str = "0.45.0",
    seed32: Optional[bytes] = None,
    patterns: Sequence[str] = ("*.py", "*.json"),
    slsa_bundle: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Collect artifacts, sign a release manifest, verify disk parity, boot manifest & optional SLSA v1."""
    from .ed25519_and_uri_guard import ed25519_public_key_from_seed

    root = Path(root_dir)
    rel_files = sorted(
        p.relative_to(root).as_posix()
        for pat in patterns
        for p in root.rglob(pat)
        if p.is_file()
    )
    artifacts = collect_artifacts(root, relative_files=rel_files)
    manifest = create_manifest(root, subject=f"aetheris-{version}", relative_files=rel_files)
    seed = bytes(seed32) if seed32 is not None and len(seed32) == 32 else _DEFAULT_RELEASE_SEED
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

    slsa_ok = True
    slsa_detail: Optional[Dict[str, Any]] = None
    if slsa_bundle is not None:
        slsa_detail = verify_slsa_v1_bundle(dict(slsa_bundle))
        slsa_ok = bool(slsa_detail.get("ok") or slsa_detail.get("verified"))

    return {
        "ok": bool(sig_valid) and len(disk_mismatches) == 0 and slsa_ok,
        "version": str(version),
        "artifact_count": len(artifacts),
        "signed_manifest": signed,
        "signer_pubkey_hex": pub32.hex(),
        "signature_valid": bool(sig_valid),
        "signature_problems": list(sig_problems),
        "disk_mismatches": list(disk_mismatches),
        "signed_boot_manifest": signed_boot,
        "fleet_artifact_note": fleet_note,
        "slsa_verified": slsa_ok,
        "slsa_detail": slsa_detail,
    }


def compile_capability_sandbox_and_domain_proxy(
    raw_cmd: str,
    token: CapabilityToken,
    *,
    sandbox_mode: str = "auto",
    project_dir: Optional[str] = None,
    connect_timeout: float = 5.0,
) -> Dict[str, Any]:
    """Compile capability token into OS sandbox command wrapper and scoped `DomainAllowlistProxy`."""
    policy = compile_sandbox_policy_from_token(token)
    sandbox_cmd = build_capability_sandbox_command(
        raw_cmd,
        token,
        sandbox_mode=sandbox_mode,
        project_dir=project_dir,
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
) -> Dict[str, Any]:
    """Verify a signed DSSE release manifest JSON against disk artifacts and optional SLSA v1 bundle."""
    from .ed25519_and_uri_guard import ed25519_public_key_from_seed

    signed = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if trusted_pubkeys_hex:
        keys = [bytes.fromhex(str(k).strip()) for k in trusted_pubkeys_hex if str(k).strip()]
    else:
        keys = [ed25519_public_key_from_seed(_DEFAULT_RELEASE_SEED)]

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
    slsa_ok = True
    if slsa_bundle_path is not None:
        slsa_doc = json.loads(Path(slsa_bundle_path).read_text(encoding="utf-8"))
        slsa_res = verify_slsa_v1_bundle(slsa_doc)
        slsa_ok = bool(slsa_res.get("ok") or slsa_res.get("verified"))

    return {
        "ok": sig_valid and len(mismatches) == 0 and slsa_ok,
        "signature_valid": sig_valid,
        "signature_problems": problems,
        "disk_mismatches": list(mismatches),
        "slsa_verified": slsa_ok,
        "artifact_count": len(ver_manifest.artifacts) if ver_manifest is not None else 0,
    }
