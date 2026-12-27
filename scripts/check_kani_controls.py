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


def main():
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
