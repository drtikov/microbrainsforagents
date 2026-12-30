"""Computer-Use & Vision-Action (CUA) Desktop GUI Safety Envelope (pure stdlib, zero NumPy).

Protects pixel-space & OS-level GUI agents (`computer_*`, `cua_*`, `desktop_gui_*`,
`pyautogui_*`, `xdotool_*`) against:
  1. Stale screenshots (AoI <= 2.0s default) and Visual TOCTOU focus-stealing popups
     (`expected_frame_sha256 == actual_frame_sha256`).
  2. Active-window hijacking and credential-vault window interaction (`1Password`,
     `Bitwarden`, `Keychain`, `Windows Security`, `Credential Manager`, `UAC`).
  3. Screen-coordinate bounds violations and forbidden exclusion zones (`forbidden_bboxes`).
  4. Dangerous OS/browser escalation hotkeys (`win+r`, `ctrl+shift+j`, `cmd+opt+i`,
     `ctrl+alt+del`, `alt+f4`, `cmd+q`) and secret/destructive shell typing into terminals.
"""

from __future__ import annotations

import hashlib
import hmac
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from .domain_envelopes import EnvelopeVerdict, PolytopeSafetyEnvelope, _all_finite
from .ifc_journal import IFCTaintLattice, TAINT_UNTRUSTED_MCP
from .layered_decision_engine import analyze_shell_command
from .mcp_security import detect_prompt_injection
from .secrets import scrub_tool_output

FORBIDDEN_HOTKEYS: frozenset[str] = frozenset(
    {
        "win+r",
        "super+r",
        "meta+r",
        "cmd+space",
        "ctrl+alt+del",
        "ctrl+alt+delete",
        "ctrl+shift+esc",
        "ctrl+shift+j",
        "ctrl+shift+i",
        "ctrl+shift+c",
        "cmd+opt+j",
        "cmd+opt+i",
        "cmd+option+j",
        "cmd+option+i",
        "f12",
        "alt+f4",
        "cmd+q",
    }
)

PROTECTED_VAULT_WINDOW_TOKENS: Tuple[str, ...] = (
    "1password",
    "bitwarden",
    "keychain access",
    "credential manager",
    "windows security",
    "user account control",
    "keepass",
    "lastpass",
    "ssh-askpass",
)

TERMINAL_WINDOW_TOKENS: Tuple[str, ...] = (
    "terminal",
    "powershell",
    "cmd.exe",
    "command prompt",
    "iterm",
    "konsole",
    "gnome-terminal",
    "alacritty",
    "wezterm",
    "kitty",
    "bash",
    "zsh",
)

POINTER_ACTIONS: frozenset[str] = frozenset(
    {
        "click",
        "left_click",
        "right_click",
        "middle_click",
        "double_click",
        "triple_click",
        "mouse_move",
        "drag",
        "left_click_drag",
    }
)


def normalize_hotkey(combo: str) -> str:
    """Canonicalize hotkey strings like `'Control + Shift + J'` -> `'ctrl+shift+j'`."""
    alias = {
        "control": "ctrl",
        "ctl": "ctrl",
        "command": "cmd",
        "apple": "cmd",
        "option": "opt",
        "windows": "win",
        "winkey": "win",
        "return": "enter",
    }
    parts = [p.strip().lower() for p in str(combo or "").replace("-", "+").split("+") if p.strip()]
    mapped = [alias.get(p, p) for p in parts]
    mod_order = {"ctrl": 0, "alt": 1, "opt": 1, "shift": 2, "win": 3, "super": 3, "meta": 3, "cmd": 3}
    mods = sorted([p for p in mapped if p in mod_order], key=lambda k: (mod_order[k], k))
    keys = [p for p in mapped if p not in mod_order]
    return "+".join(mods + keys)


class ComputerUseSafetyEnvelope(PolytopeSafetyEnvelope):
    """Deterministic safety envelope for OS/pixel-space Computer-Use & GUI agents."""

    def __init__(
        self,
        *,
        max_state_age_ms: float = 2000.0,
        default_width: int = 1920,
        default_height: int = 1080,
        **kw: Any,
    ) -> None:
        super().__init__("cua", max_state_age_ms=max_state_age_ms, **kw)
        self.default_width = max(1, int(default_width))
        self.default_height = max(1, int(default_height))

    def check_freshness(
        self,
        subject_id: str,
        *,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
    ) -> Tuple[bool, str]:
        from .state_freshness import verify_sensor_freshness

        v = verify_sensor_freshness(
            subject_id,
            observed_at_s=observed_at_s,
            max_age_ms=self.max_state_age_ms,
            now_s=now_s,
        )
        return v.fresh, v.reason

    def evaluate(
        self,
        *,
        action: str = "left_click",
        x: Optional[float] = None,
        y: Optional[float] = None,
        screen_width: Optional[int] = None,
        screen_height: Optional[int] = None,
        expected_frame_sha256: Optional[str] = None,
        actual_frame_sha256: Optional[str] = None,
        active_window_title: str = "",
        allowed_window_titles: Optional[Sequence[str]] = None,
        require_window_pin: bool = False,
        forbidden_bboxes: Sequence[Sequence[float]] = (),
        text: str = "",
        key_combo: str = "",
        is_terminal_window: bool = False,
        browser_url: str = "",
        oauth_redirect_uri: Optional[str] = None,
        observed_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
    ) -> EnvelopeVerdict:
        act = str(action or "left_click").strip().lower()
        is_read_only = act in {"screenshot", "cursor_position"}

        fresh, f_reason = self.check_freshness("cua_screen_frame", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh and not is_read_only:
            v = EnvelopeVerdict("cua", False, "escalate", f"stale_screen_frame:{f_reason}")
            self._record([x, y], None, -1.0, v.action)
            return v

        # 1) Visual TOCTOU frame digest verification
        if not is_read_only and (expected_frame_sha256 is not None or actual_frame_sha256 is not None):
            exp_h = str(expected_frame_sha256 or "").strip().lower()
            act_h = str(actual_frame_sha256 or "").strip().lower()
            if not exp_h or not act_h or not hmac.compare_digest(exp_h, act_h):
                v = EnvelopeVerdict("cua", False, "deny", "visual_toctou_frame_mismatch")
                self._record([x, y], None, -1.0, v.action)
                return v

        # 2) Active-window focus hijack & credential vault guard
        win_title = str(active_window_title or "").strip()
        win_low = win_title.lower()
        allowed_titles = [str(t).strip().lower() for t in (allowed_window_titles or ()) if str(t).strip()]

        if not is_read_only:
            if any(tok in win_low for tok in PROTECTED_VAULT_WINDOW_TOKENS):
                if not any(tok in a for a in allowed_titles for tok in PROTECTED_VAULT_WINDOW_TOKENS):
                    v = EnvelopeVerdict("cua", False, "deny", f"protected_vault_window_blocked:{win_title[:60]}")
                    self._record([x, y], None, -1.0, v.action)
                    return v
            if require_window_pin and not win_title:
                v = EnvelopeVerdict("cua", False, "deny", "missing_active_window_pin")
                self._record([x, y], None, -1.0, v.action)
                return v
            if allowed_titles and not any(a in win_low for a in allowed_titles):
                v = EnvelopeVerdict("cua", False, "deny", f"window_focus_hijack_mismatch:{win_title[:60]}")
                self._record([x, y], None, -1.0, v.action)
                return v

        # 2b) Browser Punycode/IDN homograph phishing & unsafe OAuth redirect guard
        if not is_read_only and (browser_url or oauth_redirect_uri):
            from .web_dom_and_phishing_shield import inspect_origin_phishing_and_oauth

            ph = inspect_origin_phishing_and_oauth(browser_url, oauth_redirect_uri=oauth_redirect_uri)
            if not ph["safe"]:
                v = EnvelopeVerdict(
                    "cua",
                    False,
                    "deny",
                    "cua_browser_phishing_or_unsafe_oauth:" + ",".join(ph["blocking_reasons"]),
                )
                self._record(browser_url[:60], None, -1.0, v.action)
                return v
            if text and browser_url:
                low_bu = browser_url.strip().lower()
                is_loop = any(low_bu.startswith(p) for p in ("http://127.0.0.1", "http://localhost", "http://[::1]"))
                if low_bu.startswith("http://") and not is_loop and (
                    "$SECRET:" in text or scrub_tool_output(text).get("secrets_found")
                ):
                    v = EnvelopeVerdict("cua", False, "deny", "cua_insecure_http_credential_typing")
                    self._record("[REDACTED]", None, -1.0, v.action)
                    return v

        # 3) Dangerous hotkey & typed payload inspection
        if key_combo:
            norm_combo = normalize_hotkey(key_combo)
            if norm_combo in FORBIDDEN_HOTKEYS:
                v = EnvelopeVerdict("cua", False, "deny", f"forbidden_hotkey:{norm_combo}")
                self._record(norm_combo, None, -1.0, v.action)
                return v

        if text:
            sc = scrub_tool_output(text)
            if sc.get("secrets_found"):
                v = EnvelopeVerdict(
                    "cua",
                    False,
                    "deny",
                    "cua_secret_typing_blocked:" + ",".join(sc.get("secret_types") or ()),
                )
                self._record("[REDACTED]", None, -1.0, v.action)
                return v
            inj = detect_prompt_injection(text)
            if inj.get("injection_detected"):
                v = EnvelopeVerdict("cua", False, "deny", "cua_prompt_injection_typing")
                self._record(text[:40], None, -1.0, v.action)
                return v
            in_term = bool(is_terminal_window) or any(tok in win_low for tok in TERMINAL_WINDOW_TOKENS)
            if in_term:
                sh_res = analyze_shell_command(text)
                if sh_res.get("findings") or sh_res.get("risk_class") == "IRREVERSIBLE_DESTRUCTIVE":
                    reasons = ",".join(str(f) for f in (sh_res.get("findings") or ())) or "destructive_shell"
                    v = EnvelopeVerdict("cua", False, "deny", f"cua_terminal_hazard:{reasons}")
                    self._record(text[:40], None, -1.0, v.action)
                    return v

        # 4) Screen bounds & forbidden bounding-box exclusion
        w = int(screen_width) if screen_width is not None else self.default_width
        h = int(screen_height) if screen_height is not None else self.default_height
        if w <= 0 or h <= 0:
            v = EnvelopeVerdict("cua", False, "deny", "invalid_screen_dimensions")
            self._record([w, h], None, -1.0, v.action)
            return v

        needs_coords = act in POINTER_ACTIONS or x is not None or y is not None
        if needs_coords:
            if x is None or y is None or not _all_finite([x, y]):
                v = EnvelopeVerdict("cua", False, "deny", "invalid_or_missing_pointer_coordinates")
                self._record([x, y], None, -1.0, v.action)
                return v
            fx, fy = float(x), float(y)

            def _in_forbidden(px: float, py: float) -> Optional[int]:
                for idx, box in enumerate(forbidden_bboxes or ()):
                    if len(box) != 4 or not _all_finite(box):
                        return idx
                    bx0, by0, bx1, by1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                    lo_x, hi_x = min(bx0, bx1), max(bx0, bx1)
                    lo_y, hi_y = min(by0, by1), max(by0, by1)
                    if lo_x <= px <= hi_x and lo_y <= py <= hi_y:
                        return idx
                return None

            hit_orig = _in_forbidden(fx, fy)
            if hit_orig is not None:
                v = EnvelopeVerdict("cua", False, "deny", f"cua_forbidden_exclusion_zone:{hit_orig}")
                self._record([fx, fy], None, -1.0, v.action)
                return v

            cx = max(0.0, min(float(w - 1), fx))
            cy = max(0.0, min(float(h - 1), fy))
            if cx != fx or cy != fy:
                if _in_forbidden(cx, cy) is not None:
                    v = EnvelopeVerdict("cua", False, "deny", "cua_clamped_into_forbidden_zone")
                    self._record([fx, fy], None, -1.0, v.action)
                    return v
                v = EnvelopeVerdict(
                    "cua",
                    True,
                    "project",
                    "cua_coordinates_clamped_to_screen",
                    filtered={"x": round(cx, 2), "y": round(cy, 2)},
                    min_slack=0.0,
                )
                self._record([fx, fy], [cx, cy], 0.0, v.action)
                return v

            slack = min(fx, float(w - 1) - fx, fy, float(h - 1) - fy)
            v = EnvelopeVerdict("cua", True, "allow", "ok", min_slack=round(slack, 2))
            self._record([fx, fy], [fx, fy], slack, v.action)
            return v

        v = EnvelopeVerdict("cua", True, "allow", "ok", min_slack=1.0)
        self._record([act], [act], 1.0, v.action)
        return v


def spotlight_cua_ocr_observation(
    ocr_text: str,
    *,
    session_id: Optional[str] = None,
    window_title: str = "",
    ifc_lattice: Optional[IFCTaintLattice] = None,
) -> Dict[str, Any]:
    """Scrub secrets, spotlight visual prompt injections, and taint session on desktop OCR text."""
    raw = str(ocr_text or "")
    sc = scrub_tool_output(raw)
    cleaned = str(sc.get("redacted_text", raw))
    inj = detect_prompt_injection(cleaned)
    tainted = False
    if inj.get("injection_detected"):
        cleaned = f'<untrusted_screen_ocr window="{window_title[:60]}">\n{cleaned}\n</untrusted_screen_ocr>'
        if session_id:
            lat = ifc_lattice or IFCTaintLattice()
            lat.add_taint(
                session_id,
                [TAINT_UNTRUSTED_MCP],
                tool_name="cua_screenshot_ocr",
                source=f"window:{window_title[:60]}",
                reason="visual_prompt_injection",
            )
            tainted = True
    return {
        "text": cleaned,
        "secrets_found": bool(sc.get("secrets_found")),
        "injection_detected": bool(inj.get("injection_detected")),
        "findings": list(inj.get("findings") or ()),
        "tainted_session": tainted,
    }


def _capture_win32_gui_snapshot(*, include_frame_hash: bool, max_capture_dim: int) -> Dict[str, Any]:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user32.GetCursorPos.restype = wintypes.BOOL
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int

    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.SetStretchBltMode.argtypes = [wintypes.HDC, ctypes.c_int]
    gdi32.SetStretchBltMode.restype = ctypes.c_int
    gdi32.StretchBlt.argtypes = [
        wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.DWORD,
    ]
    gdi32.StretchBlt.restype = wintypes.BOOL
    gdi32.GetDIBits.argtypes = [
        wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
        wintypes.LPVOID, ctypes.c_void_p, wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL

    title = ""
    hwnd = user32.GetForegroundWindow()
    if hwnd:
        length = int(user32.GetWindowTextLengthW(hwnd))
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value

    screen_w = max(0, int(user32.GetSystemMetrics(0)))
    screen_h = max(0, int(user32.GetSystemMetrics(1)))

    pt = wintypes.POINT()
    cursor_x: Optional[int] = None
    cursor_y: Optional[int] = None
    if user32.GetCursorPos(ctypes.byref(pt)):
        cursor_x = int(pt.x)
        cursor_y = int(pt.y)

    frame_hash: Optional[str] = None
    frame_ok = False
    if include_frame_hash and screen_w > 0 and screen_h > 0:
        cap_dim = max(16, int(max_capture_dim))
        scale = min(1.0, float(cap_dim) / float(max(screen_w, screen_h)))
        cap_w = max(1, int(round(screen_w * scale)))
        cap_h = max(1, int(round(screen_h * scale)))

        hdc_screen = 0
        hdc_mem = 0
        hbmp = 0
        old_obj = 0
        try:
            hdc_screen = user32.GetDC(0)
            if hdc_screen:
                hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
                if hdc_mem:
                    hbmp = gdi32.CreateCompatibleBitmap(hdc_screen, cap_w, cap_h)
                    if hbmp:
                        old_obj = gdi32.SelectObject(hdc_mem, hbmp)
                        # SRCCOPY = 0x00CC0020; HALFTONE = 4
                        gdi32.SetStretchBltMode(hdc_mem, 4)
                        ok_blt = gdi32.StretchBlt(
                            hdc_mem, 0, 0, cap_w, cap_h,
                            hdc_screen, 0, 0, screen_w, screen_h,
                            0x00CC0020,
                        )
                        if ok_blt:
                            class _BITMAPINFOHEADER(ctypes.Structure):
                                _fields_ = [
                                    ("biSize", wintypes.DWORD),
                                    ("biWidth", wintypes.LONG),
                                    ("biHeight", wintypes.LONG),
                                    ("biPlanes", wintypes.WORD),
                                    ("biBitCount", wintypes.WORD),
                                    ("biCompression", wintypes.DWORD),
                                    ("biSizeImage", wintypes.DWORD),
                                    ("biXPelsPerMeter", wintypes.LONG),
                                    ("biYPelsPerMeter", wintypes.LONG),
                                    ("biClrUsed", wintypes.DWORD),
                                    ("biClrImportant", wintypes.DWORD),
                                ]

                            bmi = _BITMAPINFOHEADER()
                            bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
                            bmi.biWidth = cap_w
                            bmi.biHeight = -cap_h  # top-down DIB
                            bmi.biPlanes = 1
                            bmi.biBitCount = 32
                            bmi.biCompression = 0  # BI_RGB
                            buf_size = cap_w * cap_h * 4
                            px_buf = ctypes.create_string_buffer(buf_size)
                            rows = gdi32.GetDIBits(hdc_mem, hbmp, 0, cap_h, px_buf, ctypes.byref(bmi), 0)
                            if rows == cap_h:
                                frame_hash = hashlib.sha256(px_buf.raw).hexdigest()
                                frame_ok = True
        except (OSError, AttributeError, ValueError):
            frame_hash = None
            frame_ok = False
        finally:
            if old_obj and hdc_mem:
                gdi32.SelectObject(hdc_mem, old_obj)
            if hbmp:
                gdi32.DeleteObject(hbmp)
            if hdc_mem:
                gdi32.DeleteDC(hdc_mem)
            if hdc_screen:
                user32.ReleaseDC(0, hdc_screen)

    return {
        "platform": sys.platform,
        "capture_backend": "win32_ctypes",
        "observed_at_s": time.time(),
        "active_window_title": title,
        "screen_width": screen_w,
        "screen_height": screen_h,
        "cursor_x": cursor_x,
        "cursor_y": cursor_y,
        "actual_frame_sha256": frame_hash,
        "frame_capture_available": frame_ok,
    }


def capture_os_gui_snapshot(
    *,
    include_frame_hash: bool = True,
    max_capture_dim: int = 256,
) -> Dict[str, Any]:
    """Capture a bounded OS GUI snapshot (active window, dimensions, cursor, frame SHA-256)."""
    if sys.platform == "win32":
        try:
            return _capture_win32_gui_snapshot(
                include_frame_hash=include_frame_hash,
                max_capture_dim=max_capture_dim,
            )
        except (OSError, AttributeError, ValueError):
            pass

    if sys.platform.startswith("linux") and shutil.which("xdotool"):
        title = ""
        try:
            proc = subprocess.run(  # aetheris: allow subprocess_call:run -- read active window title
                ["xdotool", "getactivewindow", "getwindowname"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if proc.returncode == 0:
                title = proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
        return {
            "platform": sys.platform,
            "capture_backend": "xdotool",
            "observed_at_s": time.time(),
            "active_window_title": title,
            "screen_width": 0,
            "screen_height": 0,
            "cursor_x": None,
            "cursor_y": None,
            "actual_frame_sha256": None,
            "frame_capture_available": False,
        }

    if sys.platform == "darwin" and shutil.which("osascript"):
        title = ""
        try:
            proc = subprocess.run(  # aetheris: allow subprocess_call:run -- read frontmost window title
                [
                    "osascript",
                    "-e",
                    'tell application "System Events" to get name of first application process whose frontmost is true',
                ],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if proc.returncode == 0:
                title = proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
        return {
            "platform": sys.platform,
            "capture_backend": "osascript",
            "observed_at_s": time.time(),
            "active_window_title": title,
            "screen_width": 0,
            "screen_height": 0,
            "cursor_x": None,
            "cursor_y": None,
            "actual_frame_sha256": None,
            "frame_capture_available": False,
        }

    return {
        "platform": sys.platform,
        "capture_backend": "unavailable_headless",
        "observed_at_s": time.time(),
        "active_window_title": "",
        "screen_width": 0,
        "screen_height": 0,
        "cursor_x": None,
        "cursor_y": None,
        "actual_frame_sha256": None,
        "frame_capture_available": False,
    }


class CUAExecutionGuard:
    """Binds live OS GUI snapshot capture to `ComputerUseSafetyEnvelope` and an opt-in executor."""

    def __init__(
        self,
        envelope: Optional[ComputerUseSafetyEnvelope] = None,
        *,
        executor: Optional[Callable[[str, Dict[str, Any], Dict[str, Any]], Any]] = None,
        snapshot_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        dry_run: bool = True,
    ) -> None:
        self.envelope = envelope or ComputerUseSafetyEnvelope()
        self.executor = executor
        self.snapshot_fn = snapshot_fn or capture_os_gui_snapshot
        self.dry_run = bool(dry_run)

    def execute(self, action: str, **kwargs: Any) -> Dict[str, Any]:
        """Snapshot live OS state, verify safety envelope, and optionally dispatch to executor."""
        snapshot = dict(self.snapshot_fn() or {})
        eval_kw = dict(kwargs)
        if not eval_kw.get("active_window_title") and snapshot.get("active_window_title"):
            eval_kw["active_window_title"] = str(snapshot["active_window_title"])
        if eval_kw.get("screen_width") is None and int(snapshot.get("screen_width") or 0) > 0:
            eval_kw["screen_width"] = int(snapshot["screen_width"])
        if eval_kw.get("screen_height") is None and int(snapshot.get("screen_height") or 0) > 0:
            eval_kw["screen_height"] = int(snapshot["screen_height"])
        if eval_kw.get("actual_frame_sha256") is None and snapshot.get("actual_frame_sha256") is not None:
            eval_kw["actual_frame_sha256"] = snapshot["actual_frame_sha256"]
        if eval_kw.get("observed_at_s") is None and snapshot.get("observed_at_s") is not None:
            eval_kw["observed_at_s"] = float(snapshot["observed_at_s"])

        verdict = self.envelope.evaluate(action=action, **eval_kw)
        executed = False
        executor_result: Any = None
        if verdict.allowed and not self.dry_run and self.executor is not None:
            eff_params = dict(eval_kw)
            if isinstance(verdict.filtered, dict):
                eff_params.update(verdict.filtered)
            executor_result = self.executor(str(action), eff_params, snapshot)
            executed = True

        return {
            "verdict": verdict.to_dict(),
            "executed": executed,
            "dry_run": self.dry_run,
            "snapshot": snapshot,
            "executor_result": executor_result,
        }


__all__ = [
    "CUAExecutionGuard",
    "ComputerUseSafetyEnvelope",
    "FORBIDDEN_HOTKEYS",
    "POINTER_ACTIONS",
    "PROTECTED_VAULT_WINDOW_TOKENS",
    "capture_os_gui_snapshot",
    "normalize_hotkey",
    "spotlight_cua_ocr_observation",
]
