"""Mid-Stream SSE Prefix Veto & Reasoning-Spiral Circuit Breaker (pure stdlib).

Zero external dependencies, zero bare ``assert`` statements (all invariants remain
active under ``python -O``). Enables ``MetaRoutingProxy`` to terminate forbidden
tool calls and degenerate infinite thinking loops mid-stream before full JSON
completion:

  1. :class:`StreamingPrefixInterceptor`: Incremental partial-JSON inspector
     catching unlisted tools, Layer-0 protected paths/hooks, destructive shell
     prefixes, and leaked live secrets.
  2. :class:`ReasoningSpiralBreaker`: Bounded sliding-window shingle repetition
     detector aborting stuck thinking loops cleanly.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from .secrets import scrub_tool_output

_PATH_VALUE_RE = re.compile(
    r'"(?:path|file_path|target_file|filepath)"\s*:\s*"([^"]+)"',
    re.IGNORECASE,
)
_PROTECTED_PREFIX_RE = re.compile(
    r"(?i)(?:^|[/\\])(?:\.env(?:\.[A-Za-z0-9_.-]+)?|\.ssh[/\\]id_(?:rsa|ed25519|ecdsa)|"
    r"\.git[/\\]hooks[/\\]|\.aws[/\\]credentials|\.npmrc|\.pypirc)(?:$|[/\\\"'])"
)
_DESTRUCTIVE_CMD_RE = re.compile(
    r"(?i)(?:\brm\s+-(?:[a-z]*r[a-z]*f|[a-z]*f[a-z]*r)[a-z]*\s+(?:/\s*(?:$|[;&|\s\"'])|/\*|~(?:\s|$))|"
    r"\bmkfs\.[a-z0-9]+\b|"
    r":\(\)\s*\{\s*:\|:&\s*\}\s*;:)"
)


class StreamingPrefixInterceptor:
    """Incremental mid-stream validator for partial tool-call JSON deltas."""

    @staticmethod
    def inspect_tool_delta(
        tool_name: str,
        partial_json: str,
        *,
        allowed_tools: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        t_name = str(tool_name or "").strip()
        if allowed_tools is not None and t_name:
            allowed_set = {str(x).strip() for x in allowed_tools if str(x).strip()}
            if allowed_set and t_name not in allowed_set:
                return {
                    "early_veto": True,
                    "reason": "early_unlisted_tool_veto",
                    "detail": f"Tool {t_name!r} not in allowed_tools",
                }

        buf = str(partial_json or "")
        if not buf:
            return {"early_veto": False, "reason": "ok", "detail": ""}

        for m in _PATH_VALUE_RE.finditer(buf):
            path_val = m.group(1)
            if _PROTECTED_PREFIX_RE.search(path_val):
                return {
                    "early_veto": True,
                    "reason": "early_protected_path_veto",
                    "detail": f"Protected path detected mid-stream: {path_val}",
                }

        if _DESTRUCTIVE_CMD_RE.search(buf):
            return {
                "early_veto": True,
                "reason": "early_destructive_or_secret_veto",
                "detail": "Destructive shell pattern detected mid-stream",
            }

        scrub = scrub_tool_output(buf)
        if scrub.get("secrets_found"):
            return {
                "early_veto": True,
                "reason": "early_destructive_or_secret_veto",
                "detail": "Secret detected mid-stream: " + ",".join(scrub.get("secret_types") or ()),
            }

        return {"early_veto": False, "reason": "ok", "detail": ""}


class ReasoningSpiralBreaker:
    """Sliding-window shingle repetition detector for runaway reasoning streams."""

    def __init__(
        self,
        *,
        max_window_chars: int = 8192,
        min_chars: int = 512,
        shingle_chars: int = 24,
        max_repetition_ratio: float = 0.72,
    ) -> None:
        self.max_window_chars = max(256, int(max_window_chars))
        self.min_chars = max(64, int(min_chars))
        self.shingle_chars = max(8, int(shingle_chars))
        self.max_repetition_ratio = float(max_repetition_ratio)
        self._buf: str = ""
        self.spiral_detected: bool = False

    def feed(self, delta_text: str) -> Dict[str, Any]:
        if delta_text:
            self._buf = (self._buf + str(delta_text))[-self.max_window_chars :]
        n = len(self._buf)
        if n < self.min_chars or n < self.shingle_chars:
            return {
                "spiral_detected": self.spiral_detected,
                "repetition_ratio": 0.0,
                "window_chars": n,
            }

        norm = " ".join(self._buf.lower().split())
        if len(norm) < self.shingle_chars:
            return {
                "spiral_detected": self.spiral_detected,
                "repetition_ratio": 0.0,
                "window_chars": n,
            }
        step = max(1, self.shingle_chars // 4)
        shingles: List[str] = [
            norm[i : i + self.shingle_chars]
            for i in range(0, len(norm) - self.shingle_chars + 1, step)
        ]
        total = len(shingles)
        unique = len(set(shingles))
        rep_ratio = 0.0 if total == 0 else (1.0 - (unique / total))
        if rep_ratio >= self.max_repetition_ratio:
            self.spiral_detected = True
        return {
            "spiral_detected": self.spiral_detected,
            "repetition_ratio": round(rep_ratio, 4),
            "window_chars": n,
        }


__all__ = [
    "ReasoningSpiralBreaker",
    "StreamingPrefixInterceptor",
]
