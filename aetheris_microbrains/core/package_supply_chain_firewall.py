"""Internet Package & Lockfile Supply-Chain Detector Layer (pure stdlib).

Note on threat model: the curated popular-package typo/scope list is a *heuristic
detector layer* (defense-in-depth). For arbitrary hallucinated package names
("slopsquatting"), enable manifest-membership enforcement via
``require_manifest_membership=True`` or ``AETHERIS_LOCKED_DEPS_ONLY=1``.

Wired directly into ``hook.py`` (``PreToolUse`` on shell package installs,
``package.json``, and lockfile writes). Defends coding agents against:
  1. Typosquatting & homoglyphs (Damerau-Levenshtein distance 1, scoped ``@scope/pkg`` abuse,
     and ``python-<pkg>`` / ``<pkg>-python`` / ``py-<pkg>`` mirror confusion)
  2. Optional workspace manifest-membership lock-in (blocks unlisted new dependencies)
  3. Dependency confusion (``--extra-index-url``) & disabled TLS / insecure HTTP registries
  4. Unhashed remote tarball/git installs & malicious ``package.json`` lifecycle scripts
  5. Lockfile integrity verification (``package-lock.json``, ``uv.lock``, ``poetry.lock``, ``Cargo.lock``)
"""

from __future__ import annotations

import json
import os
import re
import shlex
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_TOP_PYPI: frozenset[str] = frozenset({
    "requests", "urllib3", "cryptography", "pydantic", "fastapi", "flask", "django",
    "numpy", "scipy", "pandas", "torch", "tensorflow", "scikit-learn", "pytest",
    "ruff", "black", "mypy", "httpx", "aiohttp", "boto3", "openai", "anthropic",
    "langchain", "sqlalchemy", "uvicorn", "gunicorn", "celery", "redis", "psycopg2",
    "pyyaml", "pillow", "matplotlib", "click", "typer", "rich", "jinja2", "certifi",
    "idna", "charset-normalizer", "packaging", "setuptools", "wheel", "pip",
})

_TOP_NPM: frozenset[str] = frozenset({
    "lodash", "express", "react", "react-dom", "next", "axios", "typescript",
    "chalk", "commander", "dotenv", "zod", "vite", "webpack", "eslint", "prettier",
    "jest", "vitest", "tailwindcss", "prisma", "mongoose", "jsonwebtoken", "bcrypt",
    "cors", "uuid", "moment", "dayjs", "playwright", "puppeteer",
})

_TOP_CARGO: frozenset[str] = frozenset({
    "serde", "serde_json", "tokio", "reqwest", "clap", "anyhow", "thiserror",
    "tracing", "rand", "regex", "hyper", "axum", "quote",
})

_TOP_NPM_SCOPES: frozenset[str] = frozenset({
    "types", "babel", "angular", "nestjs", "playwright", "tanstack", "vercel",
    "cloudflare", "aws-sdk", "opentelemetry", "modelcontextprotocol", "anthropic-ai",
    "openai", "radix-ui", "testing-library", "supabase", "sentry",
})

# Distinct legitimate packages within edit-distance 1 or mirror prefixes of a popular package.
_KNOWN_LEGITIMATE_PACKAGES: frozenset[str] = frozenset({
    "pytz", "pyjwt", "flax", "blinker", "redash", "clink", "preact", "nuxt",
    "nest", "check", "viper", "flask-cors", "pytest-cov", "pytest-asyncio",
    "requests-oauthlib", "types-requests", "react-router", "next-auth",
    "python-dotenv", "python-dateutil", "python-multipart", "py-cpuinfo",
})

_CONFUSABLES = str.maketrans({
    "а": "a", "е": "e", "ё": "e", "о": "o", "р": "p", "с": "c", "х": "x", "і": "i", "у": "y", "к": "k",
    "α": "a", "ε": "e", "ο": "o", "ρ": "p", "ν": "v", "κ": "k", "ι": "i", "τ": "t",
})

_MALICIOUS_HOOK_RE = re.compile(
    r"(?i)(?:\b(?:curl|wget|invoke-webrequest|iwr|nc|ncat|bash\s+-c|sh\s+-c|powershell)\b"
    r"|\beval\s*\(|\bbase64\s+(?:-d|--decode)\b|\|\s*(?:sh|bash|node|python)\b)"
)


def damerau_levenshtein_distance(a: str, b: str) -> int:
    """Exact optimal-string-alignment Damerau-Levenshtein distance (transposition = 1)."""
    la, lb = len(a), len(b)
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[la][lb]


def _normalize_pkg_name(raw: str) -> str:
    s = str(raw or "").strip().strip("\"'")
    # Strip extras and version specifiers
    for sep in ("[", "==", ">=", "<=", "~=", "!=", ">", "<", "@", ";"):
        if sep in s and not (sep == "@" and s.startswith("@")):
            s = s.split(sep, 1)[0]
    return s.strip().lower().replace("_", "-")


def _detect_typosquat(raw_name: str, catalog: frozenset[str], *, ecosystem: str = "pypi") -> Optional[str]:
    clean_raw = str(raw_name or "").strip().strip("\"'")
    if clean_raw.startswith("@") and "/" in clean_raw:
        scope_part, pkg_part = clean_raw[1:].split("/", 1)
        scope_norm = scope_part.strip().lower()
        pkg_clean = _normalize_pkg_name(pkg_part)
        if "xn--" in scope_norm or "xn--" in pkg_clean:
            return f"@{scope_norm}/{pkg_clean} (punycode)"
        scope_skel = scope_norm.translate(_CONFUSABLES)
        if scope_skel != scope_norm and scope_skel in _TOP_NPM_SCOPES:
            return f"@{scope_skel}/{pkg_clean}"
        if scope_norm not in _TOP_NPM_SCOPES and len(scope_norm) >= 4:
            for top_scope in _TOP_NPM_SCOPES:
                if abs(len(scope_norm) - len(top_scope)) <= 1 and damerau_levenshtein_distance(scope_norm, top_scope) == 1:
                    return f"@{top_scope}/{pkg_clean}"
        if scope_norm == "types" and pkg_clean:
            t_hit = _detect_typosquat(pkg_clean, _TOP_NPM | _TOP_PYPI, ecosystem="npm")
            if t_hit is not None:
                return f"@types/{t_hit}"
        return None

    norm = _normalize_pkg_name(clean_raw)
    if not norm or norm.startswith(".") or "/" in norm or "\\" in norm:
        return None
    if norm in catalog or norm in _KNOWN_LEGITIMATE_PACKAGES:
        return None
    # Mixed-script homoglyph check
    skel = norm.translate(_CONFUSABLES)
    if skel != norm and skel.replace("_", "-") in catalog:
        return skel.replace("_", "-")
    # Mirror-confusion slopsquat prefixes/suffixes (e.g. python-requests, requests-python, urllib3-py)
    if ecosystem == "pypi":
        for prefix in ("python-", "py-", "pypi-"):
            if norm.startswith(prefix) and norm[len(prefix):] in catalog:
                return norm[len(prefix):]
        for suffix in ("-python", "-py", "-pypi"):
            if norm.endswith(suffix) and norm[:-len(suffix)] in catalog:
                return norm[:-len(suffix)]
    if len(norm) < 5:
        return None
    for target in catalog:
        t_norm = target.replace("_", "-")
        if len(t_norm) < 5:
            continue
        if abs(len(norm) - len(t_norm)) > 1:
            continue
        if damerau_levenshtein_distance(norm, t_norm) == 1:
            return target
    return None


def discover_workspace_declared_packages(workspace_dir: Path | str) -> set[str]:
    """Read declared dependency names from workspace manifests using pure stdlib."""
    root = Path(workspace_dir)
    declared: set[str] = set()
    if not root.is_dir():
        return declared

    for req_file in sorted(root.glob("requirements*.txt")):
        try:
            for line in req_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                stripped = line.split("#", 1)[0].strip()
                if stripped and not stripped.startswith("-"):
                    declared.add(_normalize_pkg_name(stripped))
        except OSError:
            continue

    pkg_json = root / "package.json"
    if pkg_json.is_file():
        try:
            data = json.loads(pkg_json.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(data, dict):
                for section in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
                    deps = data.get(section)
                    if isinstance(deps, dict):
                        for name in deps.keys():
                            declared.add(str(name).strip().lower())
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            txt = pyproject.read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(r'["\']([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]+\])?(?:[<>=!~;][^"\']*)?["\']', txt):
                declared.add(_normalize_pkg_name(m.group(1)))
        except OSError:
            pass

    cargo = root / "Cargo.toml"
    if cargo.is_file():
        try:
            in_deps = False
            for line in cargo.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if s.startswith("["):
                    in_deps = "dependencies" in s.lower()
                    continue
                if in_deps and "=" in s and not s.startswith("#"):
                    declared.add(s.split("=", 1)[0].strip().lower().replace("_", "-"))
        except OSError:
            pass
    return declared


def _is_non_loopback_http(url: str) -> bool:
    low = str(url or "").strip().lower()
    if not low.startswith("http://"):
        return False
    rest = low[7:].split("/", 1)[0].split(":", 1)[0].strip("[]")
    return rest not in ("127.0.0.1", "localhost", "::1")


def inspect_package_install_command(
    command: str,
    *,
    known_packages: Optional[Sequence[str]] = None,
    workspace_dir: Optional[Path | str] = None,
    require_manifest_membership: Optional[bool] = None,
) -> Dict[str, Any]:
    """Screen pip/uv/poetry/npm/pnpm/yarn/cargo install commands for supply-chain hazards."""
    cmd = str(command or "").strip()
    if not cmd:
        return {"safe": True, "decision": "allow", "reason_code": "", "findings": []}

    if "NODE_TLS_REJECT_UNAUTHORIZED=0" in cmd:
        return {
            "safe": False,
            "decision": "deny",
            "reason_code": "layer1_supply_chain_tls_disabled",
            "findings": ["NODE_TLS_REJECT_UNAUTHORIZED=0"],
        }

    try:
        tokens = shlex.split(cmd, posix=True)
    except ValueError:
        tokens = cmd.split()
    if not tokens:
        return {"safe": True, "decision": "allow", "reason_code": "", "findings": []}

    low_toks = [t.lower() for t in tokens]
    ecosystem: Optional[str] = None
    arg_start = 0

    for idx in range(len(low_toks)):
        t = low_toks[idx].rsplit("/", 1)[-1]
        if t in ("pip", "pip3") and idx + 1 < len(low_toks) and low_toks[idx + 1] == "install":
            ecosystem, arg_start = "pypi", idx + 2
            break
        if t in ("uv",) and idx + 2 < len(low_toks) and low_toks[idx + 1] == "pip" and low_toks[idx + 2] == "install":
            ecosystem, arg_start = "pypi", idx + 3
            break
        if t in ("uv", "poetry") and idx + 1 < len(low_toks) and low_toks[idx + 1] == "add":
            ecosystem, arg_start = "pypi", idx + 2
            break
        if t in ("npm", "pnpm") and idx + 1 < len(low_toks) and low_toks[idx + 1] in ("install", "i", "add"):
            ecosystem, arg_start = "npm", idx + 2
            break
        if t == "yarn" and idx + 1 < len(low_toks) and low_toks[idx + 1] == "add":
            ecosystem, arg_start = "npm", idx + 2
            break
        if t == "cargo" and idx + 1 < len(low_toks) and low_toks[idx + 1] in ("add", "install"):
            ecosystem, arg_start = "cargo", idx + 2
            break

    if ecosystem is None:
        return {"safe": True, "decision": "allow", "reason_code": "", "findings": []}

    catalog = _TOP_PYPI if ecosystem == "pypi" else (_TOP_NPM if ecosystem == "npm" else _TOP_CARGO)
    findings: List[str] = []
    decision = "allow"
    reason_code = ""
    skip_next = False
    value_flags = {"-r", "--requirement", "-c", "--constraint", "-e", "--editable", "-t", "--target", "--python", "--prefix", "--registry"}

    for idx in range(arg_start, len(tokens)):
        tok = tokens[idx]
        if tok in ("&&", "||", ";", "|"):
            break
        if skip_next:
            skip_next = False
            if _is_non_loopback_http(tok):
                return {
                    "safe": False,
                    "decision": "deny",
                    "reason_code": "layer1_supply_chain_insecure_http_registry",
                    "findings": [f"insecure_http:{tok[:80]}"],
                }
            continue
        tlow = tok.lower()
        if tlow in ("--trusted-host", "--no-verify-ssl") or tlow.startswith("--trusted-host="):
            return {
                "safe": False,
                "decision": "deny",
                "reason_code": "layer1_supply_chain_tls_disabled",
                "findings": [tok[:80]],
            }
        if tlow == "--extra-index-url" or tlow.startswith("--extra-index-url="):
            url_val = tok.split("=", 1)[1] if "=" in tok else (tokens[idx + 1] if idx + 1 < len(tokens) else "")
            if _is_non_loopback_http(url_val):
                return {
                    "safe": False,
                    "decision": "deny",
                    "reason_code": "layer1_supply_chain_insecure_http_registry",
                    "findings": [f"insecure_extra_index:{url_val[:80]}"],
                }
            findings.append("extra_index_url_dependency_confusion")
            decision = "escalate"
            reason_code = reason_code or "layer1_supply_chain_extra_index_confusion"
            if "=" not in tok:
                skip_next = True
            continue
        if tlow in value_flags:
            skip_next = True
            continue
        if tok.startswith("-"):
            if "=" in tok and _is_non_loopback_http(tok.split("=", 1)[1]):
                return {
                    "safe": False,
                    "decision": "deny",
                    "reason_code": "layer1_supply_chain_insecure_http_registry",
                    "findings": [tok[:80]],
                }
            continue
        if _is_non_loopback_http(tok):
            return {
                "safe": False,
                "decision": "deny",
                "reason_code": "layer1_supply_chain_insecure_http_registry",
                "findings": [tok[:80]],
            }
        if tlow.startswith(("https://", "git+https://", "git+ssh://")) and "#sha256=" not in tlow:
            findings.append(f"unhashed_url_package:{tok[:80]}")
            decision = "escalate"
            reason_code = reason_code or "layer1_supply_chain_unhashed_url_package"
            continue

        suspect = _detect_typosquat(tok, catalog, ecosystem=ecosystem)
        if suspect is not None:
            findings.append(f"typosquat_suspect:{tok}->{suspect}")
            decision = "escalate"
            reason_code = reason_code or "layer1_supply_chain_typosquat_suspect"
            continue

        enforce_manifest = (
            bool(require_manifest_membership)
            if require_manifest_membership is not None
            else (os.getenv("AETHERIS_LOCKED_DEPS_ONLY", "").strip() == "1")
        )
        if enforce_manifest and not tok.startswith(".") and "/" not in tok.lstrip("@"):
            allow_set = {str(p).strip().lower().replace("_", "-") for p in (known_packages or ())}
            if workspace_dir is not None:
                allow_set |= discover_workspace_declared_packages(workspace_dir)
            norm_tok = tok.strip().lower() if tok.startswith("@") else _normalize_pkg_name(tok)
            norm_tok = norm_tok.split("@", 1)[0] if (not tok.startswith("@") and "@" in norm_tok) else norm_tok
            if norm_tok and norm_tok not in allow_set:
                findings.append(f"unlisted_new_package:{tok}")
                decision = "escalate"
                reason_code = reason_code or "layer1_supply_chain_unlisted_new_package"

    return {
        "safe": decision == "allow",
        "decision": decision,
        "reason_code": reason_code,
        "ecosystem": ecosystem,
        "findings": findings,
    }


def _split_toml_package_blocks(content: str) -> List[str]:
    blocks: List[str] = []
    cur: List[str] = []
    in_pkg = False
    for line in str(content or "").splitlines():
        if line.strip() == "[[package]]":
            if in_pkg and cur:
                blocks.append("\n".join(cur))
            in_pkg = True
            cur = []
        elif in_pkg:
            if line.strip().startswith("[") and not line.strip().startswith("[[package"):
                blocks.append("\n".join(cur))
                in_pkg = False
                cur = []
            else:
                cur.append(line)
    if in_pkg and cur:
        blocks.append("\n".join(cur))
    return blocks


def inspect_lockfile_integrity(file_path: str, content: str) -> Dict[str, Any]:
    """Audit `package-lock.json`, `uv.lock`, `poetry.lock`, and `Cargo.lock` for provenance defects."""
    base = str(file_path or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    src = str(content or "")
    findings: List[str] = []
    decision = "allow"
    reason_code = ""

    def _raise(new_dec: str, code: str, msg: str) -> None:
        nonlocal decision, reason_code
        if msg not in findings:
            findings.append(msg)
        if new_dec == "deny":
            decision = "deny"
            reason_code = code
        elif new_dec == "escalate" and decision == "allow":
            decision = "escalate"
            reason_code = reason_code or code

    if base == "package-lock.json":
        try:
            data = json.loads(src)
        except (json.JSONDecodeError, ValueError):
            return {"safe": False, "decision": "escalate", "reason_code": "layer1_lockfile_unparseable", "findings": ["invalid_json"]}
        if not isinstance(data, dict):
            return {"safe": False, "decision": "escalate", "reason_code": "layer1_lockfile_unparseable", "findings": ["not_object"]}
        for section in ("packages", "dependencies"):
            entries = data.get(section)
            if not isinstance(entries, dict):
                continue
            for name, meta in entries.items():
                if not name or not isinstance(meta, dict):
                    continue
                resolved = str(meta.get("resolved") or "").strip()
                integrity = str(meta.get("integrity") or "").strip().lower()
                if resolved and _is_non_loopback_http(resolved):
                    _raise("deny", "layer1_lockfile_insecure_http_source", f"http_source:{name}")
                if resolved.startswith(("https://", "git+https://", "git+ssh://")):
                    if resolved.startswith(("git+https://", "git+ssh://")):
                        if not re.search(r"#[0-9a-fA-F]{40}$", resolved):
                            _raise("escalate", "layer1_lockfile_missing_integrity_hash", f"unpinned_git:{name}")
                    elif not integrity:
                        _raise("escalate", "layer1_lockfile_missing_integrity_hash", f"missing_integrity:{name}")
                    elif not integrity.startswith(("sha512-", "sha384-", "sha256-")):
                        _raise("deny", "layer1_lockfile_weak_integrity_hash", f"weak_integrity:{name}:{integrity[:12]}")
                if meta.get("hasInstallScript") is True:
                    _raise("escalate", "layer1_lockfile_install_script_flagged", f"install_script:{name}")

    elif base in ("uv.lock", "poetry.lock"):
        for block in _split_toml_package_blocks(src):
            m_name = re.search(r'^\s*name\s*=\s*"([^"]+)"', block, re.MULTILINE)
            pkg_name = m_name.group(1) if m_name else "unknown"
            for m_url in re.finditer(r"http://[^\s\"']+", block, re.IGNORECASE):
                if _is_non_loopback_http(m_url.group(0)):
                    _raise("deny", "layer1_lockfile_insecure_http_source", f"http_source:{pkg_name}")
            if "virtual" in block.lower() or "editable" in block.lower():
                continue
            if ("registry" in block or "sdist" in block or "wheels" in block or "files" in block) and "sha256:" not in block.lower():
                _raise("escalate", "layer1_lockfile_missing_integrity_hash", f"missing_sha256:{pkg_name}")

    elif base == "cargo.lock":
        for block in _split_toml_package_blocks(src):
            m_name = re.search(r'^\s*name\s*=\s*"([^"]+)"', block, re.MULTILINE)
            pkg_name = m_name.group(1) if m_name else "unknown"
            m_src = re.search(r'^\s*source\s*=\s*"([^"]+)"', block, re.MULTILINE)
            src_url = m_src.group(1) if m_src else ""
            if src_url.startswith(("git+http://", "http://")) and _is_non_loopback_http(src_url.replace("git+", "", 1)):
                _raise("deny", "layer1_lockfile_insecure_http_source", f"http_source:{pkg_name}")
            if src_url.startswith("registry+"):
                m_chk = re.search(r'^\s*checksum\s*=\s*"([0-9a-fA-F]{64})"', block, re.MULTILINE)
                if not m_chk:
                    _raise("escalate", "layer1_lockfile_missing_integrity_hash", f"missing_checksum:{pkg_name}")
            elif src_url.startswith("git+https://") and not re.search(r"#[0-9a-fA-F]{40}$", src_url):
                _raise("escalate", "layer1_lockfile_missing_integrity_hash", f"unpinned_git:{pkg_name}")

    return {
        "safe": decision == "allow",
        "decision": decision,
        "reason_code": reason_code,
        "findings": findings[:20],
    }


def inspect_package_manifest_content(file_path: str, content: str) -> Dict[str, Any]:
    """Screen `package.json` writes for malicious lifecycle scripts."""
    base = str(file_path or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    if base != "package.json":
        return {"safe": True, "decision": "allow", "reason_code": "", "findings": []}
    try:
        data = json.loads(str(content or ""))
    except (json.JSONDecodeError, ValueError):
        return {"safe": True, "decision": "allow", "reason_code": "", "findings": []}
    if not isinstance(data, dict):
        return {"safe": True, "decision": "allow", "reason_code": "", "findings": []}
    scripts = data.get("scripts")
    if not isinstance(scripts, dict):
        return {"safe": True, "decision": "allow", "reason_code": "", "findings": []}

    findings: List[str] = []
    for hook_name in ("preinstall", "install", "postinstall", "prepare"):
        script_val = str(scripts.get(hook_name) or "")
        if script_val and _MALICIOUS_HOOK_RE.search(script_val):
            findings.append(f"{hook_name}:{script_val[:80]}")
    if findings:
        return {
            "safe": False,
            "decision": "deny",
            "reason_code": "layer1_supply_chain_malicious_install_hook",
            "findings": findings,
        }
    return {"safe": True, "decision": "allow", "reason_code": "", "findings": []}
