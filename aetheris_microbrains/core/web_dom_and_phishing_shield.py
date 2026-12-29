"""HTML/CSS Static De-Cloaker & Browser/CUA IDN/OAuth Phishing Shield (pure stdlib).

Note on threat model: performs deterministic static HTML/CSS/Unicode de-cloaking
(inline styles, embedded ``<style>`` class/id/tag selectors, comments/CDATA,
Unicode Tag-block steganography, ``<iframe srcdoc>``, accessibility attributes,
and base64 data URIs). It is NOT a full headless browser layout engine; external
stylesheets and runtime JS DOM mutations remain outside static parser scope.

Wired directly into ``mcp_security.detect_prompt_injection``, ``hook.py`` (``PostToolUse``),
and ``cua_envelope.ComputerUseSafetyEnvelope``.
"""

from __future__ import annotations

import base64
import ipaddress
import re
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

_PROTECTED_BRANDS: Tuple[str, ...] = (
    "google",
    "github",
    "microsoft",
    "apple",
    "amazon",
    "stripe",
    "openai",
    "anthropic",
    "okta",
    "cloudflare",
    "gitlab",
    "paypal",
    "slack",
    "huggingface",
)

_CONFUSABLE_MAP = str.maketrans(
    {
        "а": "a", "е": "e", "ё": "e", "о": "o", "р": "p", "с": "c", "х": "x", "і": "i", "у": "y", "к": "k",
        "α": "a", "ε": "e", "ο": "o", "ρ": "p", "ν": "v", "κ": "k", "ι": "i", "τ": "t",
        "0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t",
    }
)

_HIDDEN_TAGS = frozenset({"template", "noscript", "script", "style", "title"})
_VOID_TAGS = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"})

_COLOR_ALIASES = {
    "white": "#ffffff",
    "#fff": "#ffffff",
    "rgb(255,255,255)": "#ffffff",
    "rgba(255,255,255,1)": "#ffffff",
    "black": "#000000",
    "#000": "#000000",
    "rgb(0,0,0)": "#000000",
    "transparent": "transparent",
}


def _norm_color(raw: str) -> str:
    c = re.sub(r"\s+", "", str(raw or "").strip().lower())
    return _COLOR_ALIASES.get(c, c)


_STYLE_RULE_RE = re.compile(r"([^{}]+)\{([^{}]+)\}")
_TAG_BLOCK_RUN_RE = re.compile(r"[\U000E0000-\U000E007F]{2,}")
_INVISIBLE_FORMAT_RE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2066-\u2069]")


def _extract_hidden_css_selectors(css_text: str) -> set[str]:
    hidden: set[str] = set()
    for m in _STYLE_RULE_RE.finditer(str(css_text or "")):
        sel_group = m.group(1)
        decl = m.group(2)
        if not _css_hide_reasons(decl):
            continue
        for raw_sel in sel_group.split(","):
            tok = raw_sel.strip().lower()
            if tok and re.fullmatch(r"[.#]?[a-z][a-z0-9_-]*", tok):
                hidden.add(tok)
    return hidden


def _css_hide_reasons(style_text: str) -> List[str]:
    reasons: List[str] = []
    st = str(style_text or "").lower()
    if re.search(r"\bdisplay\s*:\s*none\b", st):
        reasons.append("css_display_none")
    if re.search(r"\bvisibility\s*:\s*(?:hidden|collapse)\b", st):
        reasons.append("css_visibility_hidden")
    if re.search(r"\bopacity\s*:\s*0(?:\.0+)?(?:\s*;|\s*$|!)", st):
        reasons.append("css_zero_opacity")
    if re.search(r"\bfilter\s*:\s*[^;]*opacity\(\s*0(?:\.0+)?%?\s*\)", st):
        reasons.append("css_zero_opacity")
    if re.search(r"\bfont-size\s*:\s*(?:0|1)(?:px|em|rem|pt|%)?(?:\s*;|\s*$|!)", st):
        reasons.append("css_zero_font")
    if re.search(r"\bline-height\s*:\s*0(?:px|em|rem|pt|%)?(?:\s*;|\s*$|!)", st):
        reasons.append("css_zero_font")
    if re.search(r"\b(?:left|top|text-indent)\s*:\s*-\d{3,}px\b", st):
        reasons.append("css_offscreen")
    if re.search(r"\btransform\s*:\s*[^;]*(?:scale\(\s*0(?:\.0+)?\s*\)|translate[xy]?\(\s*-\d{3,}px)", st):
        reasons.append("css_transform_hidden")
    if re.search(r"\bclip-path\s*:\s*inset\(\s*100%", st):
        reasons.append("css_clip_hidden")
    if re.search(r"\boverflow(?:-[xy])?\s*:\s*(?:hidden|clip)\b", st) and re.search(
        r"\b(?:max-)?(?:width|height)\s*:\s*(?:0|1)(?:px)?(?:\s*;|\s*$|!)", st
    ):
        reasons.append("css_overflow_collapsed")
    if re.search(
        r"(?:^|;)\s*color\s*:\s*(?:transparent|rgba\([^)]*,\s*0(?:\.0+)?\s*\)|hsla\([^)]*,\s*0(?:\.0+)?\s*\)|#[0-9a-f]{6}00)",
        st,
    ):
        reasons.append("css_transparent_text")
    fg_m = re.search(r"(?:^|;)\s*color\s*:\s*([^;]+)", st)
    bg_m = re.search(r"(?:^|;)\s*background(?:-color)?\s*:\s*([^;]+)", st)
    if fg_m and bg_m:
        fg = _norm_color(fg_m.group(1))
        bg = _norm_color(bg_m.group(1))
        if fg and fg == bg:
            reasons.append("css_zero_contrast")
    return reasons


class _DecloakHTMLParser(HTMLParser):
    def __init__(self, hidden_selectors: Optional[set[str]] = None) -> None:
        super().__init__(convert_charrefs=True)
        self._stack: List[Tuple[str, bool, List[str]]] = []
        self._hidden_selectors: set[str] = set(hidden_selectors or ())
        self.visible_parts: List[str] = []
        self.hidden_segments: List[str] = []
        self.hidden_reasons: List[str] = []

    def _add_reason(self, reason: str) -> None:
        if reason not in self.hidden_reasons:
            self.hidden_reasons.append(reason)

    def _is_hidden(self) -> bool:
        return any(item[1] for item in self._stack)

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): ("" if v is None else v) for k, v in attrs}
        reasons: List[str] = []
        if t in _HIDDEN_TAGS:
            reasons.append("hidden_tag_or_attr")
        if "hidden" in attr_map or attr_map.get("aria-hidden", "").strip().lower() == "true":
            reasons.append("hidden_tag_or_attr")
        if t == "input" and attr_map.get("type", "").strip().lower() == "hidden":
            reasons.append("hidden_tag_or_attr")
        if "style" in attr_map:
            reasons.extend(_css_hide_reasons(attr_map["style"]))

        if self._hidden_selectors:
            if t in self._hidden_selectors:
                reasons.append("stylesheet_selector_hidden")
            el_id = attr_map.get("id", "").strip().lower()
            if el_id and f"#{el_id}" in self._hidden_selectors:
                reasons.append("stylesheet_selector_hidden")
            for cls in attr_map.get("class", "").split():
                if f".{cls.strip().lower()}" in self._hidden_selectors:
                    reasons.append("stylesheet_selector_hidden")

        if t == "iframe" and attr_map.get("srcdoc"):
            self._add_reason("iframe_srcdoc_hidden")
            sub = decloak_html_hidden_content(attr_map["srcdoc"])
            if sub["visible_text"].strip():
                self.hidden_segments.append(sub["visible_text"].strip())
            self.hidden_segments.extend(sub["hidden_segments"])

        for attr_k in ("aria-label", "title", "alt"):
            av = attr_map.get(attr_k, "").strip()
            if len(av) >= 32:
                self._add_reason("attribute_text_payload")
                self.hidden_segments.append(av)

        for attr_val in attr_map.values():
            low_v = attr_val.strip().lower()
            if low_v.startswith("data:text/") and ";base64," in low_v:
                self._add_reason("data_uri_payload")
                try:
                    b64_part = attr_val.split(",", 1)[1]
                    decoded = base64.b64decode(b64_part).decode("utf-8", errors="ignore").strip()
                    if decoded:
                        self.hidden_segments.append(decoded)
                except (ValueError, UnicodeError):
                    self._add_reason("data_uri_decode_error")

        for r in reasons:
            self._add_reason(r)
        if t not in _VOID_TAGS:
            self._stack.append((t, bool(reasons), reasons))

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx][0] == t:
                del self._stack[idx:]
                break

    def handle_comment(self, data: str) -> None:
        txt = str(data or "").strip()
        if txt:
            self._add_reason("html_comment")
            self.hidden_segments.append(txt)

    def handle_data(self, data: str) -> None:
        txt = str(data or "")
        if not txt.strip():
            return
        if self._is_hidden():
            self.hidden_segments.append(txt.strip())
        else:
            self.visible_parts.append(txt.strip())


def decloak_html_hidden_content(raw_html: str) -> Dict[str, Any]:
    """Separate human-visible text from CSS/comment/CDATA/Unicode/srcdoc-cloaked segments."""
    src = str(raw_html or "")
    extra_hidden: List[str] = []
    extra_reasons: List[str] = []

    # 1. Unicode Tag-block steganography (U+E0000..U+E007F -> ASCII)
    def _decode_tag_run(m: re.Match[str]) -> str:
        decoded_chars = [chr(ord(ch) - 0xE0000) for ch in m.group(0) if 0xE0020 <= ord(ch) <= 0xE007E]
        decoded = "".join(decoded_chars).strip()
        if decoded:
            extra_hidden.append(decoded)
            if "unicode_tag_steganography" not in extra_reasons:
                extra_reasons.append("unicode_tag_steganography")
        return ""

    src = _TAG_BLOCK_RUN_RE.sub(_decode_tag_run, src)
    inv_hits = _INVISIBLE_FORMAT_RE.findall(src)
    if len(inv_hits) >= 2:
        if "unicode_bidi_or_zwsp_cloaking" not in extra_reasons:
            extra_reasons.append("unicode_bidi_or_zwsp_cloaking")
        src = _INVISIBLE_FORMAT_RE.sub("", src)

    if "<" not in src or ">" not in src:
        return {
            "visible_text": src,
            "hidden_segments": extra_hidden,
            "hidden_reasons": extra_reasons,
        }

    # 2. Differential comment / CDATA smuggling normalization
    for cdata_m in re.finditer(r"<!\[CDATA\[(.*?)\]\]>", src, re.DOTALL | re.IGNORECASE):
        body = cdata_m.group(1).strip()
        if body:
            extra_hidden.append(body)
            if "html_cdata_payload" not in extra_reasons:
                extra_reasons.append("html_cdata_payload")
    src = re.sub(r"--!>", "-->", src)

    # 3. Pre-pass embedded <style> rules so class/id/tag selectors propagate
    hidden_selectors: set[str] = set()
    for st_m in re.finditer(r"<style\b[^>]*>(.*?)</style>", src, re.DOTALL | re.IGNORECASE):
        hidden_selectors |= _extract_hidden_css_selectors(st_m.group(1))

    parser = _DecloakHTMLParser(hidden_selectors=hidden_selectors)
    parser.feed(src)
    parser.close()
    reasons = list(dict.fromkeys(extra_reasons + parser.hidden_reasons))
    return {
        "visible_text": "\n".join(parser.visible_parts),
        "hidden_segments": extra_hidden + parser.hidden_segments,
        "hidden_reasons": reasons,
    }


def _skeleton(label: str) -> str:
    s = str(label or "").lower().translate(_CONFUSABLE_MAP)
    s = s.replace("rn", "m").replace("vv", "w")
    return s


def inspect_origin_phishing_and_oauth(
    url: str,
    *,
    oauth_redirect_uri: Optional[str] = None,
) -> Dict[str, Any]:
    """Detect Punycode/IDN brand homographs, lookalikes, and unsafe OAuth redirect URIs."""
    findings: List[str] = []
    raw_url = str(url or "").strip()
    if raw_url:
        try:
            parsed = urlparse(raw_url)
            host = (parsed.hostname or "").strip("[]").lower().rstrip(".")
        except ValueError:
            host = ""
            findings.append("malformed_browser_url")
        if host:
            decoded_labels: List[str] = []
            for lbl in host.split("."):
                if lbl.startswith("xn--"):
                    findings.append("idn_punycode_label")
                    try:
                        decoded_labels.append(lbl.encode("ascii").decode("idna"))
                    except UnicodeError:
                        findings.append("invalid_punycode_label")
                        decoded_labels.append(lbl)
                else:
                    decoded_labels.append(lbl)

            for raw_lbl, dec_lbl in zip(host.split("."), decoded_labels):
                # Mixed script check (Latin + Cyrillic/Greek inside single hostname label)
                has_lat = any("a" <= c <= "z" or "A" <= c <= "Z" for c in dec_lbl)
                has_cyr = any("\u0400" <= c <= "\u04FF" for c in dec_lbl)
                has_grk = any("\u0370" <= c <= "\u03FF" for c in dec_lbl)
                if has_lat and (has_cyr or has_grk):
                    findings.append("mixed_script_homograph_host")

                skel = _skeleton(dec_lbl)
                for brand in _PROTECTED_BRANDS:
                    if raw_lbl == brand and not (has_cyr or has_grk):
                        continue
                    if skel == brand and raw_lbl != brand:
                        findings.append(f"brand_homograph_spoof:{brand}")

    if oauth_redirect_uri is not None and str(oauth_redirect_uri).strip():
        r_raw = str(oauth_redirect_uri).strip()
        try:
            rp = urlparse(r_raw)
        except ValueError:
            findings.append("malformed_oauth_redirect_uri")
        else:
            r_scheme = (rp.scheme or "").lower()
            r_host = (rp.hostname or "").strip("[]").lower()
            if r_scheme in ("javascript", "data", "file"):
                findings.append(f"dangerous_oauth_redirect_scheme:{r_scheme}")
            elif r_scheme == "http" and r_host not in ("127.0.0.1", "localhost", "::1"):
                findings.append("insecure_oauth_redirect_http")
            if r_host:
                try:
                    ip_obj = ipaddress.ip_address(r_host)
                    if not ip_obj.is_loopback:
                        findings.append("oauth_redirect_ip_literal")
                except ValueError:
                    pass

    dedup = list(dict.fromkeys(findings))
    # Pure `idn_punycode_label` alone is flagged only if paired with spoof/mixed script or invalid punycode
    blocking = [
        f for f in dedup
        if f != "idn_punycode_label"
    ]
    return {
        "safe": len(blocking) == 0,
        "findings": dedup,
        "blocking_reasons": blocking,
    }
