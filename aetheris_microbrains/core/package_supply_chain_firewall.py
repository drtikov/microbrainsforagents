"""Internet Package & Lockfile Supply-Chain Firewall (pure stdlib).

Wired directly into `hook.py` (`PreToolUse` on shell package installs and `package.json` writes).
Defends coding agents against:
  1. Typosquatting / slopsquatting (Damerau-Levenshtein distance 1 & homoglyphs against top PyPI/npm/Cargo packages)
  2. Dependency confusion (`--extra-index-url`)
  3. Disabled TLS / insecure registries (`--trusted-host`, plain `http://`, `NODE_TLS_REJECT_UNAUTHORIZED=0`)
  4. Unhashed remote tarball/git installs
  5. Malicious `package.json` lifecycle scripts (`preinstall`/`install`/`postinstall`/`prepare`)
"""

from __future__ import annotations

import json
import re
import shlex
from typing import Any, Dict, List, Optional, Tuple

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

# Distinct legitimate packages within edit-distance 1 of a popular package.
_KNOWN_LEGITIMATE_PACKAGES: frozenset[str] = frozenset({
    "pytz", "pyjwt", "flax", "blinker", "redash", "clink", "preact", "nuxt",
    "nest", "check", "viper", "flask-cors", "pytest-cov", "pytest-asyncio",
    "requests-oauthlib", "types-requests", "react-router", "next-auth",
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


def _detect_typosquat(raw_name: str, catalog: frozenset[str]) -> Optional[str]:
    norm = _normalize_pkg_name(raw_name)
    if not norm or norm.startswith(".") or "/" in norm or "\\" in norm or norm.startswith("@"):
        return None
    if norm in catalog or norm in _KNOWN_LEGITIMATE_PACKAGES:
        return None
    # Mixed-script homoglyph check
    skel = norm.translate(_CONFUSABLES)
    if skel != norm and skel.replace("_", "-") in catalog:
        return skel.replace("_", "-")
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


def _is_non_loopback_http(url: str) -> bool:
    low = str(url or "").strip().lower()
    if not low.startswith("http://"):
        return False
    rest = low[7:].split("/", 1)[0].split(":", 1)[0].strip("[]")
    return rest not in ("127.0.0.1", "localhost", "::1")


def inspect_package_install_command(command: str) -> Dict[str, Any]:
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

        suspect = _detect_typosquat(tok, catalog)
        if suspect is not None:
            findings.append(f"typosquat_suspect:{tok}->{suspect}")
            decision = "escalate"
            reason_code = reason_code or "layer1_supply_chain_typosquat_suspect"

    return {
        "safe": decision == "allow",
        "decision": decision,
        "reason_code": reason_code,
        "ecosystem": ecosystem,
        "findings": findings,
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
