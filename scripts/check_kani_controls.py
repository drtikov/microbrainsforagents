"""Native zero-input smoke and isolated mutation controls. Never emits proof evidence."""

from pathlib import Path
import re
import shutil
import subprocess
import tempfile

CORE = Path(__file__).resolve().parents[1] / "rust/aetheris-rt-core"


def native_copy(root):
    shutil.copytree(CORE / "src", root / "src")
    shutil.copyfile(CORE / "Cargo.toml", root / "Cargo.toml")
    count = 0
    for src in (root / "src").rglob("*.rs"):
        code = src.read_text(encoding="utf8")
        if "#[kani::proof]" not in code:
            continue
        count += code.count("#[kani::proof]")
        code = code.replace("#[cfg(kani)]", "#[cfg(test)]").replace(
            "#[kani::proof]", "#[test]"
        )
        code = re.sub(r"#\[kani::unwind\(\d+\)\]", "", code)
        code = code.replace("kani::any::<u8>()", "0u8").replace(
            "kani::any()", "Default::default()"
        )
        # A concrete smoke run cannot establish reachability. Still type-check the guards.
        code = code.replace("kani::cover!", "typecheck_cover!")
        src.write_text(
            "macro_rules! typecheck_cover { ($guard:expr, $id:literal $(,)?) => {{ let _:bool=$guard; }} }\n"
            + code.replace("//!", "//"),
            encoding="utf8",
        )
    return count


def run(root):
    return subprocess.run(
        ["cargo", "test", "--offline", "--lib", "proof_"],
        cwd=root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )


def verify_symbolic_harness_adequacy(core_src_dir: Path) -> int:
    """Reject any `#[kani::proof]` harness with zero `kani::any` bindings or bool-only selectors."""
    offenders = []
    checked = 0
    for src in sorted(core_src_dir.rglob("*.rs")):
        text = src.read_text(encoding="utf8")
        if "#[kani::proof]" not in text:
            continue
        parts = text.split("#[kani::proof]")
        for blk in parts[1:]:
            fn_m = re.search(r"fn\s+([A-Za-z0-9_]+)\s*\(", blk)
            if not fn_m:
                continue
            name = fn_m.group(1)
            checked += 1
            # Extract up to matching brace of the proof function
            open_idx = blk.find("{", fn_m.end())
            if open_idx == -1:
                offenders.append(f"{name}:missing_body")
                continue
            depth = 0
            end_idx = open_idx
            for pos in range(open_idx, len(blk)):
                ch = blk[pos]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end_idx = pos
                        break
            body = blk[open_idx:end_idx]
            typed_anys = re.findall(r"let\s+[^=;]+:\s*([A-Za-z0-9_\[\];\s]+)=\s*kani::any", body)
            raw_any_count = body.count("kani::any")
            if raw_any_count == 0:
                offenders.append(f"{name}:zero_symbolic_inputs")
            elif typed_anys and len(typed_anys) == raw_any_count and all(t.strip() == "bool" for t in typed_anys):
                offenders.append(f"{name}:bool_only_symbolic_inputs")
    if offenders:
        raise RuntimeError("Non-symbolic Kani harness(es) rejected: " + ", ".join(offenders))
    return checked


def verify_fast_lane_sat_tractability(core_src_dir: Path, claims_path: Path | None = None) -> int:
    """Reject `lane == "fast"` Kani harnesses prone to CBMC SAT blowup (F1 / v0.53.0)."""
    import json

    spec_file = claims_path or (CORE.parents[1] / "spec" / "kani_claims.json")
    data = json.loads(spec_file.read_text(encoding="utf8"))
    fast_short = {
        c["harness"].split("::")[-1]
        for c in data.get("claims", [])
        if c.get("lane") == "fast"
    }
    heavy_crypto_fns = (
        "sha256_zero_heap",
        "ed25519_verify_rfc8032",
        "chacha20_poly1305",
    )
    offenders = []
    checked = 0
    for src in sorted(core_src_dir.rglob("*.rs")):
        text = src.read_text(encoding="utf8")
        if "#[kani::proof]" not in text:
            continue
        parts = text.split("#[kani::proof]")
        for blk in parts[1:]:
            fn_m = re.search(r"fn\s+([A-Za-z0-9_]+)\s*\(", blk)
            if not fn_m:
                continue
            name = fn_m.group(1)
            if name not in fast_short:
                continue
            checked += 1
            unwind_m = re.search(r"#\[kani::unwind\((\d+)\)\]", blk[: fn_m.start()])
            if unwind_m and int(unwind_m.group(1)) > 48:
                offenders.append(f"{name}:unwind={unwind_m.group(1)}>48")
            open_idx = blk.find("{", fn_m.end())
            if open_idx == -1:
                continue
            depth = 0
            end_idx = open_idx
            for pos in range(open_idx, len(blk)):
                ch = blk[pos]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end_idx = pos
                        break
            body = blk[open_idx:end_idx]
            has_symbolic_buf = bool(
                re.search(r"kani::any\s*(?:::\s*<[^>]*\[[^>]*\]>)?\s*\(\)", body)
                or re.search(r"raw_[a-z0-9_]*\s*:\s*u(?:8|16|32|64)\s*=\s*kani::any", body)
            )
            if has_symbolic_buf:
                for fn_name in heavy_crypto_fns:
                    if fn_name in body:
                        offenders.append(f"{name}:symbolic_{fn_name}")
    if offenders:
        raise RuntimeError(
            "Fast-lane Kani SAT-tractability violation(s): " + ", ".join(offenders)
        )
    return checked


def main():
    adequate = verify_symbolic_harness_adequacy(CORE / "src")
    print(adequate, "Kani harnesses passed symbolic adequacy check")
    fast_ok = verify_fast_lane_sat_tractability(CORE / "src")
    print(fast_ok, "fast-lane Kani harnesses passed SAT tractability check")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        n = native_copy(root)
        result = run(root)
        if not n or result.returncode or f"{n} passed" not in result.stdout:
            raise RuntimeError(result.stdout)
        print(n, "native harness smoke tests passed")
        cases = [
            (
                "tether_thermal_and_wave",
                "if delay_rate_milli >= 1000 {",
                "if true {",
                "wave_passivity",
            ),
            (
                "tether_thermal_and_wave",
                "if delay_rate_milli >= 1000 {",
                "return true; if delay_rate_milli >= 1000 {",
                "wave_passivity",
            ),
            (
                "trajectory_and_deception",
                "self.transient_breach_latched = true;",
                "self.transient_breach_latched = false;",
                "trajectory_aba",
            ),
            (
                "kinematic_and_topology",
                "lhs >= lo && lhs <= hi",
                "false",
                "topological_fault",
            ),
        ]
        for file, before, after, property_name in cases:
            path = root / "src" / (file + ".rs")
            code = path.read_text(encoding="utf8")
            if code.count(before) != 1:
                raise ValueError(before)
            path.write_text(code.replace(before, after), encoding="utf8")
            result = run(root)
            if result.returncode == 0 or not re.search(
                "test .*::proof_" + property_name + ".* FAILED", result.stdout
            ):
                raise RuntimeError(result.stdout)
            print("Detected", property_name, after)
            path.write_text(code, encoding="utf8")


if __name__ == "__main__":
    main()
