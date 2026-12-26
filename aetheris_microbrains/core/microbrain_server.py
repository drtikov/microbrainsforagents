"""Microbrain HTTP Server - Exposes Aetheris microbrains via FastAPI for DSH integration.

This server runs independently and exposes Aetheris's GPU-accelerated microbrains
via REST API for DSH worker to use for preflight validation, surrogate prefiltering,
and intent classification.
"""
from __future__ import annotations

import asyncio
import hmac
import html
import ipaddress
import json
import logging
import os
import re
import socket
import time
import threading
import yaml
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field


def _list_limit(*field_names: str, max_items: int):
    """Version-compatible validator enforcing a maximum item count on list fields.

    ``Field(max_length=...)`` on ``List[...]`` is Pydantic-v2 only; this helper
    registers the equivalent check under both v1 (``validator``) and v2
    (``field_validator``) so the server module imports in either environment.
    """
    def _limit(value):
        if value is not None and hasattr(value, "__len__") and len(value) > int(max_items):
            raise ValueError(f"{'/'.join(field_names)} exceeds the maximum of {max_items} items")
        return value

    try:
        import pydantic as _pydantic

        _is_v2 = int(str(getattr(_pydantic, "VERSION", "0")).split(".")[0]) >= 2
    except Exception:
        _is_v2 = False
    if _is_v2:
        from pydantic import field_validator

        def _check_v2(cls, value):
            return _limit(value)

        return field_validator(*field_names)(_check_v2)
    from pydantic import validator

    def _check_v1(cls, value):
        return _limit(value)

    return validator(*field_names, allow_reuse=True)(_check_v1)

try:
    from .. import __version__ as _PKG_VERSION
except Exception:
    _PKG_VERSION = "0.17.0"

log = logging.getLogger("microbrain_server")
log.setLevel(logging.INFO)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load config from config.yaml
def _load_microbrain_config() -> Dict[str, Any]:
    """Load microbrain configuration from config.yaml."""
    config_path = PROJECT_ROOT / "config.yaml"
    if config_path.exists():
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
                return config.get("dsh_delegation", {}).get("microbrain", {})
        except Exception as e:
            log.warning(f"Failed to load microbrain config from config.yaml: {e}")
    return {}


# Try to import microbrain components
try:
    from .opencl_microbrain_accelerator import (
        OpenCLMicroBrainAccelerator,
        get_opencl_accelerator,
    )
    from .brain_nursery import AutonomousBrainNursery as BrainNursery
    MICROBRAIN_AVAILABLE = True
except ImportError as e:
    log.warning(f"Microbrain components not available: {e}")
    MICROBRAIN_AVAILABLE = False

# Global accelerator instance
_accelerator: Optional["OpenCLMicroBrainAccelerator"] = None
_brain_lock = threading.Lock()
_available_brains: Dict[str, Any] = {}
_brain_cache: Dict[str, Any] = {}

# Load microbrain config
_microbrain_config = _load_microbrain_config()


# --- Pydantic Models ---

class IntentRequest(BaseModel):
    text: str = Field(..., description="Text to classify")
    top_k: int = Field(3, ge=1, le=10)


class IntentResponse(BaseModel):
    intent: str
    confidence: float
    alternatives: List[Dict[str, Any]] = []
    status: str = "ok"
    source: str = "microbrain"
    error: Optional[str] = None


class ValidationRequest(BaseModel):
    code: str = Field(..., description="Python code to validate")
    check_syntax: bool = True
    check_types: bool = True
    strict_mode: bool = False


class ValidationIssue(BaseModel):
    severity: str
    message: str
    line: Optional[int] = None
    column: Optional[int] = None
    rule: Optional[str] = None


class ValidationResponse(BaseModel):
    success: bool
    issues: List[ValidationIssue] = []
    metrics: Dict[str, Any] = {}


class PrefilterRequest(BaseModel):
    candidates: List[Dict[str, Any]] = Field(
        ..., description="List of candidate envelopes with 'code' field"
    )
    max_results: int = Field(10, ge=1, le=50)
    threshold: float = Field(0.5, ge=0.0, le=1.0)

    _limit_candidates = _list_limit("candidates", max_items=200)


class PrefilterResult(BaseModel):
    candidate_id: str
    score: float
    passed: bool
    reason: str = ""


class PrefilterResponse(BaseModel):
    results: List[PrefilterResult] = []
    filtered_count: int
    total_count: int
    status: str = "ok"
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    accelerator_ready: bool
    available_brains: List[str]
    loaded_brains: List[str]
    gpu_available: bool
    uptime_seconds: float


# --- Server State ---

_start_time = time.time()


# --- Lifecycle ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _accelerator, _available_brains
    _brain_cache.clear()
    
    log.info("Starting Microbrain HTTP Server...")
    
    if MICROBRAIN_AVAILABLE:
        try:
            _accelerator = get_opencl_accelerator()
            log.info(f"OpenCLMicroBrainAccelerator initialized (GPU available: {_accelerator.available})")
        except Exception as e:
            log.warning(f"Failed to initialize accelerator: {e}")
            _accelerator = None
        
        # Discover available brains
        _available_brains = await _discover_brains()
        log.info(f"Available brains: {list(_available_brains.keys())}")
        
        # Load brains specified in config
        brains_to_load = _microbrain_config.get("brains", [])
        for brain_name in brains_to_load:
            try:
                _load_brain(brain_name)
                log.info(f"Preloaded brain: {brain_name}")
            except Exception as e:
                log.warning(f"Failed to preload brain {brain_name}: {e}")
    else:
        log.warning("Microbrain components unavailable; running in degraded fallback mode")
    
    log.info("Microbrain HTTP Server ready")
    yield
    
    log.info("Shutting down Microbrain HTTP Server...")
    if _accelerator:
        try:
            if hasattr(_accelerator, "cleanup"):
                _accelerator.cleanup()
        except (RuntimeError, OSError, AttributeError) as exc:
            log.debug("Accelerator cleanup skipped during shutdown: %s", exc)


_ALIASES = {
    "intent_classifier": "neuro_fast_intent_classifier",
    "syntax_validator": "neuro_code_edit_verifier",
    "type_checker": "neuro_code_edit_verifier",
    "surrogate_prefilter": "neuro_speculative_tool_drafter",
}


async def _discover_brains() -> Dict[str, Any]:
    """Advertise complete registry pairs, including activated user revisions."""
    from ..model_registry import artifacts
    from ..tools.microbrain import _sources

    brains = {}
    for name, folder in _sources().items():
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", name):
            continue
        try:
            meta, weights = artifacts(folder, name)
            if meta.is_file() and weights.is_file():
                brains[name] = {"type": "npz", "meta_file": str(meta), "weight_file": str(weights)}
        except (OSError, ValueError, TypeError, KeyError):
            log.warning("Incomplete registry entry for %s", name)
    for alias, target in _ALIASES.items():
        if target in brains:
            brains[alias] = dict(brains[target], description=f"Alias for {target}")
    return brains


def _load_brain(brain_name: str) -> Any:
    """Load verified weights. Recheck retirement and revision even on a cache hit."""
    from .. import model_registry
    from ..tools.microbrain import _load_brain as load_weights

    name = _ALIASES.get(brain_name, brain_name)
    with _brain_lock:
        create = os.getenv("AETHERIS_ALLOW_DYNAMIC_BRAIN_CREATE") == "1" and brain_name not in _ALIASES
        if create and name not in model_registry.discover():
            name = BrainNursery._normalize_brain_name(name)
        limit = max(1, int(os.getenv("AETHERIS_MAX_CACHED_BRAINS", "64")))
        if name not in _brain_cache and len(_brain_cache) >= limit:
            raise HTTPException(status_code=429, detail="Brain cache capacity limit reached")
        brain = load_weights(name, cache=_brain_cache)
        if brain is None:
            _brain_cache.pop(name, None)
            if (create and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", name)
                    and name not in model_registry.discover() and not model_registry.retired(name)):
                BrainNursery.get_instance().grow_brain_for_domain(name)
                brain = load_weights(name, cache=_brain_cache)
        if brain is None:
            raise LookupError("Model unavailable")
        return brain


# --- FastAPI App ---

app = FastAPI(
    title="Aetheris Microbrain HTTP Server",
    description="HTTP API for Aetheris microbrains (AST/shell preflight, intent, robotics gating)",
    version=_PKG_VERSION,
    lifespan=lifespan,
)


def _is_loopback_address(host: Optional[str], *, allow_testclient: bool = False) -> bool:
    """True if *host* refers to a loopback interface (127.0.0.0/8, ::1, localhost).

    Non-IP hostnames are resolved via DNS and must map solely to loopback IPs
    (fail-closed on resolution errors). `"testclient"` (or missing client host)
    is permitted only when ``allow_testclient=True`` (ASGI TestClient middleware).
    """
    if not host:
        return allow_testclient
    h = str(host).strip().lower().strip("[]")
    if h in {"localhost", "::1"}:
        return True
    if h == "testclient":
        return allow_testclient
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        try:
            infos = socket.getaddrinfo(h, None)
        except OSError:
            return False
        if not infos:
            return False
        try:
            return all(ipaddress.ip_address(str(info[4][0]).split("%")[0]).is_loopback for info in infos)
        except ValueError:
            return False


def _validate_bind_host(host: str) -> Optional[str]:
    """Return a refusal reason when binding *host* would be unsafe without auth.

    Returns None when the bind is acceptable: loopback, or a token is
    configured, or the operator explicitly set AETHERIS_ALLOW_UNAUTHENTICATED=1.
    """
    if _is_loopback_address(host, allow_testclient=False):
        return None
    if str(os.getenv("AETHERIS_SERVER_TOKEN") or "").strip():
        return None
    if os.getenv("AETHERIS_ALLOW_UNAUTHENTICATED") == "1":
        return None
    return (
        f"Refusing to bind non-loopback host {host!r} without authentication. "
        "Set AETHERIS_SERVER_TOKEN to require a bearer token, bind 127.0.0.1, or "
        "set AETHERIS_ALLOW_UNAUTHENTICATED=1 only for isolated local testing."
    )


async def _security_and_size_middleware(request: Request, call_next):
    """Auth + body-budget middleware helper (preserved for direct unit tests)."""
    req_token = str(os.getenv("AETHERIS_SERVER_TOKEN") or "").strip()
    if req_token:
        if request.url.path != "/health":
            auth_hdr = request.headers.get("authorization", "")
            if not auth_hdr.lower().startswith("bearer "):
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)
            supplied = auth_hdr[7:].strip()
            if not hmac.compare_digest(
                supplied.encode("utf-8"), req_token.encode("utf-8")
            ):
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    else:
        allow_unauth = os.getenv("AETHERIS_ALLOW_UNAUTHENTICATED") == "1"
        client_host = getattr(getattr(request, "client", None), "host", None)
        if not allow_unauth and not _is_loopback_address(client_host, allow_testclient=True):
            log.warning(
                "Rejected unauthenticated non-loopback request from %s; set AETHERIS_SERVER_TOKEN to enable remote access",
                client_host,
            )
            return JSONResponse(
                {
                    "detail": "Forbidden: no AETHERIS_SERVER_TOKEN configured; only loopback clients are permitted."
                },
                status_code=403,
            )

    try:
        max_body = int(os.getenv("AETHERIS_SERVER_MAX_BODY_BYTES", "1048576"))
    except (ValueError, TypeError):
        max_body = 1048576

    cl_hdr = request.headers.get("content-length")
    if cl_hdr:
        try:
            cl_int = int(cl_hdr)
            if cl_int < 0:
                return JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
            if cl_int > max_body:
                return JSONResponse({"detail": "Payload too large"}, status_code=413)
        except ValueError:
            return JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)

    if hasattr(request, "stream"):
        chunks: List[bytes] = []
        total_bytes = 0
        async for chunk in request.stream():
            total_bytes += len(chunk)
            if total_bytes > max_body:
                return JSONResponse({"detail": "Payload too large"}, status_code=413)
            chunks.append(chunk)
        request._body = b"".join(chunks)
    else:
        body = await request.body()
        if len(body) > max_body:
            return JSONResponse({"detail": "Payload too large"}, status_code=413)

    return await call_next(request)


class _SecurityAndSizeASGIMiddleware:
    """Pure ASGI auth and streaming body-size middleware (no BaseHTTPMiddleware buffering)."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        raw_headers = scope.get("headers") or ()
        headers: Dict[str, str] = {}
        cl_values: List[str] = []
        for k_bytes, v_bytes in raw_headers:
            k = k_bytes.decode("latin-1").lower()
            v = v_bytes.decode("latin-1")
            if k == "content-length":
                cl_values.append(v.strip())
            if k in headers:
                headers[k] = f"{headers[k]}, {v}"
            else:
                headers[k] = v

        if len(cl_values) > 1 and len(set(cl_values)) > 1:
            resp = JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
            await resp(scope, receive, send)
            return

        # Auth runs BEFORE reading/buffering any request body bytes.
        req_token = str(os.getenv("AETHERIS_SERVER_TOKEN") or "").strip()
        if req_token:
            if scope.get("path", "") != "/health":
                auth_hdr = headers.get("authorization", "")
                if not auth_hdr.lower().startswith("bearer "):
                    resp = JSONResponse({"detail": "Unauthorized"}, status_code=401)
                    await resp(scope, receive, send)
                    return
                supplied = auth_hdr[7:].strip()
                if not hmac.compare_digest(
                    supplied.encode("utf-8"), req_token.encode("utf-8")
                ):
                    resp = JSONResponse({"detail": "Unauthorized"}, status_code=401)
                    await resp(scope, receive, send)
                    return
        else:
            allow_unauth = os.getenv("AETHERIS_ALLOW_UNAUTHENTICATED") == "1"
            client = scope.get("client")
            client_host = client[0] if client else None
            if not allow_unauth and not _is_loopback_address(client_host, allow_testclient=True):
                log.warning(
                    "Rejected unauthenticated non-loopback request from %s; set AETHERIS_SERVER_TOKEN to enable remote access",
                    client_host,
                )
                resp = JSONResponse(
                    {
                        "detail": "Forbidden: no AETHERIS_SERVER_TOKEN configured; only loopback clients are permitted."
                    },
                    status_code=403,
                )
                await resp(scope, receive, send)
                return

        try:
            max_body = int(os.getenv("AETHERIS_SERVER_MAX_BODY_BYTES", "1048576"))
        except (ValueError, TypeError):
            max_body = 1048576

        cl_hdr = headers.get("content-length")
        if cl_hdr:
            try:
                cl_int = int(cl_hdr.strip())
                if cl_int < 0:
                    resp = JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
                    await resp(scope, receive, send)
                    return
                if cl_int > max_body:
                    resp = JSONResponse({"detail": "Payload too large"}, status_code=413)
                    await resp(scope, receive, send)
                    return
            except ValueError:
                resp = JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
                await resp(scope, receive, send)
                return

        method = str(scope.get("method", "GET")).upper()
        if method not in {"POST", "PUT", "PATCH", "DELETE"} and "content-length" not in headers and "transfer-encoding" not in headers:
            await self.app(scope, receive, send)
            return

        chunks: List[bytes] = []
        total_bytes = 0
        more_body = True
        while more_body:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                return
            if msg_type != "http.request":
                continue
            body_chunk = message.get("body", b"")
            if body_chunk:
                total_bytes += len(body_chunk)
                if total_bytes > max_body:
                    resp = JSONResponse({"detail": "Payload too large"}, status_code=413)
                    await resp(scope, receive, send)
                    return
                chunks.append(body_chunk)
            more_body = bool(message.get("more_body", False))

        full_body = b"".join(chunks)
        if full_body:
            ct = headers.get("content-type", "").lower()
            stripped = full_body.lstrip()
            if "json" in ct or stripped.startswith((b"{", b"[")):
                class _NonFiniteJsonError(ValueError):
                    pass

                def _reject_non_finite(_token: str) -> Any:
                    raise _NonFiniteJsonError(_token)

                def _exceeds_json_depth(raw: bytes, max_depth: int = 256) -> bool:
                    depth = 0
                    in_str = False
                    escaped = False
                    for b in raw:
                        if in_str:
                            if escaped:
                                escaped = False
                            elif b == 92:  # '\\'
                                escaped = True
                            elif b == 34:  # '"'
                                in_str = False
                            continue
                        if b == 34:  # '"'
                            in_str = True
                        elif b in (91, 123):  # '[' or '{'
                            depth += 1
                            if depth > max_depth:
                                return True
                        elif b in (93, 125):  # ']' or '}'
                            if depth > 0:
                                depth -= 1
                    return False

                try:
                    if _exceeds_json_depth(full_body):
                        raise RecursionError("JSON nesting depth exceeds 256")
                    json.loads(full_body.decode("utf-8"), parse_constant=_reject_non_finite)
                except (RecursionError, _NonFiniteJsonError):
                    resp = JSONResponse(
                        {"detail": "Invalid JSON: nesting depth exceeded or non-finite constant (NaN/Infinity)"},
                        status_code=400,
                    )
                    await resp(scope, receive, send)
                    return
                except (json.JSONDecodeError, UnicodeDecodeError):
                    # Preserve FastAPI's structured 422 response on ordinary malformed JSON.
                    pass

        body_sent = False

        async def _replay_receive() -> Dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return await receive()

        await self.app(scope, _replay_receive, send)


app.add_middleware(_SecurityAndSizeASGIMiddleware)


@app.get("/health", response_model=HealthResponse)
async def health():
    uptime = time.time() - _start_time
    gpu_available = False
    if _accelerator:
        try:
            gpu_available = bool(getattr(_accelerator, "available", False))
        except (RuntimeError, OSError, AttributeError) as exc:
            log.debug("Accelerator GPU availability check failed: %s", exc)
    
    return HealthResponse(
        status="healthy" if (_accelerator or _available_brains) else "degraded",
        accelerator_ready=_accelerator is not None,
        available_brains=list(_available_brains.keys()),
        loaded_brains=list(_brain_cache.keys()),
        gpu_available=gpu_available,
        uptime_seconds=uptime,
    )


@app.get("/metrics")
async def prometheus_metrics():
    """Prometheus-compatible telemetry endpoint backed by the LIVE MicrobrainTelemetry log.

    Honesty note (2026-11-18): this endpoint previously served hardcoded showcase
    values (coverage 0.985, latencies 0.150-3.476 ms, abstention 0.035/0.015) that
    were not derived from any measurement. All values below are now computed from
    the live telemetry JSONL via ``get_microbrain_telemetry().generate_dashboard()``.
    When no telemetry events exist, an explicit ``microbrain_telemetry_events_total 0``
    counter is emitted and per-domain gauges are omitted rather than invented.
    """
    from fastapi.responses import PlainTextResponse

    uptime = time.time() - _start_time
    gpu_flag = 1 if (_accelerator and getattr(_accelerator, "available", False)) else 0
    lines = [
        "# HELP microbrain_gpu_available OpenCL GPU accelerator availability (1=True, 0=False)",
        "# TYPE microbrain_gpu_available gauge",
        f"microbrain_gpu_available {gpu_flag}",
        "",
        "# HELP microbrain_uptime_seconds Server uptime in seconds",
        "# TYPE microbrain_uptime_seconds counter",
        f"microbrain_uptime_seconds {uptime:.2f}",
        "",
        "# HELP microbrain_loaded_brains Count of microbrains currently loaded in RAM",
        "# TYPE microbrain_loaded_brains gauge",
        f"microbrain_loaded_brains {len(_brain_cache)}",
    ]

    report = None
    try:
        from .microbrain_telemetry import get_microbrain_telemetry

        report = await asyncio.to_thread(get_microbrain_telemetry().generate_dashboard, window_size=100)
    except Exception as exc:
        log.warning("Live telemetry unavailable for /metrics: %s", exc)

    if report is None:
        lines.append("microbrain_telemetry_available 0")
    else:
        lines += [
            "microbrain_telemetry_available 1",
            "# TYPE microbrain_telemetry_events_total counter",
            f"microbrain_telemetry_events_total {report.total_events}",
            "# TYPE microbrain_verified_events_total counter",
            f"microbrain_verified_events_total {report.verified_events}",
        ]
        for metric, value in (
            ("conformal_coverage", report.conformal_empirical_coverage),
            ("conformal_pass_rate", report.conformal_pass_rate),
            ("sliding_window_coverage", report.sliding_window_coverage),
            ("expected_calibration_error", report.expected_calibration_error),
            ("abstention_rate", report.escalation_rate),
            ("ood_shift_ratio", report.ood_shift_ratio),
        ):
            if value is not None:
                lines += [f"# TYPE microbrain_{metric} gauge", f"microbrain_{metric} {value}"]

        for domain, stats in report.domain_breakdown.items():
            label = domain.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
            for metric in ("conformal_coverage", "conformal_pass_rate"):
                if stats[metric] is not None:
                    lines.append(f'microbrain_{metric}{{domain="{label}"}} {stats[metric]}')
            latency = stats["mean_latency_ms"]
            if latency is not None:
                lines.append(f'microbrain_inference_latency_ms{{domain="{label}",stat="mean"}} {latency}')

    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


_HTML_SECURITY_HEADERS: Dict[str, str] = {
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}


@app.get("/dashboard")
async def telemetry_dashboard():
    """Live observability dashboard backed by MicrobrainTelemetry (zero hardcoded showcase numbers)."""
    from fastapi.responses import HTMLResponse

    uptime = time.time() - _start_time
    gpu_available = bool(_accelerator and getattr(_accelerator, "available", False))
    accel_label = "OpenCL GPU (Active)" if gpu_available else "CPU Only (No Active GPU)"

    report = None
    tel_error: Optional[str] = None
    try:
        from .microbrain_telemetry import get_microbrain_telemetry

        report = await asyncio.to_thread(get_microbrain_telemetry().generate_dashboard, window_size=100)
    except Exception as exc:
        log.warning("Dashboard unavailable: %s", exc)
        tel_error = type(exc).__name__

    if tel_error:
        status_banner = f'<div class="warn-banner">Telemetry unavailable: {html.escape(tel_error)}</div>'
    elif report is None or report.total_events == 0:
        status_banner = (
            '<div class="empty-banner">No telemetry events recorded yet &mdash; '
            'gauges omitted rather than fabricated. Live Prometheus feed: '
            '<a href="/metrics">/metrics</a> | Static layout demo: <a href="/demo/dashboard">/demo/dashboard</a></div>'
        )
    else:
        status_banner = (
            f'<div class="ok-banner">Live telemetry active ({report.total_events} events). '
            f'Prometheus: <a href="/metrics">/metrics</a> | Layout demo: <a href="/demo/dashboard">/demo/dashboard</a></div>'
        )

    def display(value, fmt=".1%", unit=""):
        return format(value, fmt) + unit if value is not None else "N/A"

    total_ev = str(report.total_events) if report else "N/A"
    cov_str = display(report.conformal_empirical_coverage if report else None)
    win_str = display(report.sliding_window_coverage if report else None)
    esc_str = display(report.escalation_rate if report else None)
    ece_str = display(report.expected_calibration_error if report else None, ".4f")

    domain_rows = []
    if report and report.total_events > 0 and report.domain_breakdown:
        for dom, st in sorted(report.domain_breakdown.items()):
            domain_rows.append(
                "<tr>"
                f"<td>{html.escape(str(dom))}</td>"
                f"<td>{int(st.get('count', st.get('events', 0)))}</td>"
                f"<td>{display(st.get('conformal_coverage'), '.3f')}</td>"
                f"<td>{display(st.get('mean_latency_ms'), '.3f', ' ms')}</td>"
                "</tr>"
            )
    if not domain_rows:
        domain_rows.append('<tr><td colspan="4">No domain telemetry events recorded yet.</td></tr>')

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Aetheris Microbrains Observability Dashboard</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }}
        .empty-banner {{ background: #1e293b; border: 1px solid #475569; color: #e2e8f0; padding: 10px 16px; border-radius: 6px; margin-bottom: 16px; font-size: 14px; }}
        .ok-banner {{ background: #064e3b; color: #a7f3d0; padding: 10px 16px; border-radius: 6px; margin-bottom: 16px; font-size: 14px; }}
        .warn-banner {{ background: #7f1d1d; color: #fecaca; padding: 10px 16px; border-radius: 6px; margin-bottom: 16px; font-size: 14px; }}
        a {{ color: #38bdf8; }}
        h1 {{ color: #38bdf8; font-size: 24px; margin-bottom: 8px; }}
        .subtitle {{ color: #94a3b8; margin-bottom: 24px; font-size: 14px; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 24px; }}
        .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 18px; }}
        .card-title {{ color: #94a3b8; font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; }}
        .card-value {{ font-size: 24px; font-weight: bold; color: #38bdf8; margin: 8px 0 4px 0; }}
        .card-sub {{ font-size: 12px; color: #cbd5e1; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 13px; }}
        th, td {{ text-align: left; padding: 10px; border-bottom: 1px solid #334155; }}
        th {{ color: #94a3b8; }}
    </style>
</head>
<body>
    <h1>Aetheris Microbrains Observability Dashboard</h1>
    <div class="subtitle">Version {html.escape(_PKG_VERSION)} &bull; Uptime {uptime:.1f}s &bull; Brains loaded: {len(_brain_cache)} / available: {len(_available_brains)}</div>
    {status_banner}
    <div class="grid">
        <div class="card">
            <div class="card-title">Compute Backend</div>
            <div class="card-value">{html.escape(accel_label)}</div>
            <div class="card-sub">Runtime hardware check</div>
        </div>
        <div class="card">
            <div class="card-title">Recorded Events</div>
            <div class="card-value">{total_ev}</div>
            <div class="card-sub">ECE: {ece_str}</div>
        </div>
        <div class="card">
            <div class="card-title">Live Conformal Coverage</div>
            <div class="card-value">{cov_str}</div>
            <div class="card-sub">Sliding window: {win_str}</div>
        </div>
        <div class="card">
            <div class="card-title">Live Abstention Rate</div>
            <div class="card-value">{esc_str}</div>
            <div class="card-sub">Escalated to caller / LLM</div>
        </div>
    </div>
    <div class="card">
        <div class="card-title">Live Domain Breakdown</div>
        <table>
            <thead>
                <tr><th>Domain</th><th>Events</th><th>Conformal Coverage</th><th>Mean Latency</th></tr>
            </thead>
            <tbody>
                {"".join(domain_rows)}
            </tbody>
        </table>
    </div>
</body>
</html>"""
    return HTMLResponse(content=html_content, headers=_HTML_SECURITY_HEADERS)


@app.get("/demo/dashboard")
async def demo_dashboard():
    """Static layout preview page containing illustrative placeholder numbers only.

    Live measurements are served on `/metrics` and `/dashboard`.
    """
    from fastapi.responses import HTMLResponse
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Aetheris Microbrains Static Demo Dashboard</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }
        .demo-banner { background: #7f1d1d; color: #fecaca; padding: 10px 16px; border-radius: 6px; margin-bottom: 16px; font-size: 14px; }
        h1 { color: #38bdf8; font-size: 24px; margin-bottom: 8px; }
        .subtitle { color: #94a3b8; margin-bottom: 24px; font-size: 14px; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-bottom: 24px; }
        .card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 18px; }
        .card-title { color: #94a3b8; font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; }
        .card-value { font-size: 28px; font-weight: bold; color: #38bdf8; margin: 8px 0 4px 0; }
        .card-sub { font-size: 12px; color: #10b981; }
        table { width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 13px; }
        th, td { text-align: left; padding: 10px; border-bottom: 1px solid #334155; }
        th { color: #94a3b8; }
        .badge { background: #064e3b; color: #34d399; padding: 3px 8px; border-radius: 4px; font-size: 11px; }
    </style>
</head>
<body>
    <div class="demo-banner">&#9888; STATIC DEMO CONTENT &mdash; the numbers on this page are illustrative placeholders, not live measurements. Live telemetry: <a style="color:#fecaca" href="/dashboard">/dashboard</a> | Prometheus: <a style="color:#fecaca" href="/metrics">/metrics</a></div>
    <h1>Aetheris Microbrains Observability Stack (Demo Layout)</h1>
    <div class="subtitle">Illustrative UI Preview Only</div>
    <div class="grid">
        <div class="card">
            <div class="card-title">Hardware Accelerator</div>
            <div class="card-value">OpenCL GPU</div>
            <div class="card-sub">Example OpenCL Backend Card</div>
        </div>
        <div class="card">
            <div class="card-title">Intent Triage Latency (Example)</div>
            <div class="card-value">0.28 ms</div>
            <div class="card-sub">Illustrative throughput placeholder</div>
        </div>
        <div class="card">
            <div class="card-title">Empirical Coverage (Example)</div>
            <div class="card-value">98.5%</div>
            <div class="card-sub">Illustrative coverage card</div>
        </div>
        <div class="card">
            <div class="card-title">Selective Abstention Rate (Example)</div>
            <div class="card-value">3.5%</div>
            <div class="card-sub">Illustrative escalation card</div>
        </div>
    </div>
    <div class="card">
        <div class="card-title">Example Microbrain Registry Layout</div>
        <table>
            <thead>
                <tr>
                    <th>Domain</th>
                    <th>Architecture</th>
                    <th>Vocabulary</th>
                    <th>Conformal Basis</th>
                    <th>Status</th>
                </tr>
            </thead>
            <tbody>
                <tr><td>tool_routing_v3</td><td>MoE Top-2 (d=256)</td><td>151 tokens</td><td>synthetic_rule_consistency</td><td><span class="badge">DEMO_ROW</span></td></tr>
                <tr><td>constitutional_guardian</td><td>Analytical (d=128)</td><td>57 tokens</td><td>synthetic_rule_consistency</td><td><span class="badge">DEMO_ROW</span></td></tr>
                <tr><td>tool_failure_classifier</td><td>Analytical (d=128)</td><td>43 tokens</td><td>synthetic_rule_consistency</td><td><span class="badge">DEMO_ROW</span></td></tr>
            </tbody>
        </table>
    </div>
</body>
</html>"""
    return HTMLResponse(content=html_content, headers=_HTML_SECURITY_HEADERS)


@app.post("/microbrain/intent", response_model=IntentResponse)
async def classify_intent(req: IntentRequest):
    """Classify the intent of a text (task classification for DSH)."""
    def _sync_intent() -> IntentResponse:
        tokens = re.findall(r"\w+", req.text.lower())[:16]
        result = {}
        started = time.perf_counter()
        try:
            brain = _load_brain("intent_classifier")
            if tokens and hasattr(brain, "infer_conformal"):
                result = brain.infer_conformal(tokens, top_k=req.top_k)
            elif tokens:
                result = brain.forward(tokens)
            pred = result.get("predicted_token") or result.get("prediction")
            labels = getattr(brain, "per_class_counts", {})
            if (pred and not str(pred).startswith("<") and not result.get("abstained")
                    and (not labels or pred in labels)):
                confidence = result.get("confidence")
                response = IntentResponse(
                    intent=str(pred), confidence=float(confidence or 0.0),
                    alternatives=result.get("alternatives", []),
                    status="ok" if confidence is not None else "ok_uncalibrated",
                )
            else:
                response = IntentResponse(intent=_simple_intent_classify(req.text), confidence=0.0,
                                          status="fallback", source="fallback_keyword")
        except Exception as exc:
            log.warning("Intent classification failed: %s", exc)
            response = IntentResponse(intent=_simple_intent_classify(req.text), confidence=0.0,
                                      status="fallback_on_error", source="fallback_keyword",
                                      error=type(exc).__name__)

        elapsed = (time.perf_counter() - started) * 1000
        try:
            from .microbrain_telemetry import get_microbrain_telemetry

            # Never persist request text or infer correctness from a gate pass.
            get_microbrain_telemetry().record_event(
                domain="fast_intent_classifier", backend="unknown", latency_ms=elapsed,
                action=response.source, confidence=result.get("confidence"),
                conformal_quantile=result.get("conformal_quantile"),
                passed_conformal=not result["abstained"] if "abstained" in result else None,
                escalated=response.source != "microbrain",
            )
        except Exception as exc:
            log.warning("Intent telemetry unavailable: %s", type(exc).__name__)
        return response

    return await asyncio.to_thread(_sync_intent)


def _simple_intent_classify(text: str) -> str:
    """Simple keyword-based intent classification fallback."""
    text_lower = text.lower()
    if any(k in text_lower for k in ["code", "implement", "function", "class", "def ", "import"]):
        return "code_gen"
    elif any(k in text_lower for k in ["research", "paper", "arxiv", "study", "analyze"]):
        return "research"
    elif any(k in text_lower for k in ["debug", "fix", "error", "bug", "fail"]):
        return "debug"
    elif any(k in text_lower for k in ["refactor", "improve", "optimize", "clean"]):
        return "refactor"
    elif any(k in text_lower for k in ["test", "pytest", "unit test", "assert"]):
        return "test"
    return "general"


@app.post("/microbrain/lint", response_model=ValidationResponse)
@app.post("/microbrain/validate", response_model=ValidationResponse, deprecated=True)
async def validate_code(req: ValidationRequest):
    """Validate Python code (syntax + AST type/handler inspection)."""
    from ..evolution.dsh_microbrain_client import lint_python

    result = await asyncio.to_thread(lint_python, req.code, req.check_syntax, req.check_types, req.strict_mode)
    return ValidationResponse(**vars(result))


@app.post("/microbrain/prefilter", response_model=PrefilterResponse)
async def prefilter_candidates(req: PrefilterRequest):
    """Batch prefilter evolution candidates via Python AST security & structural heuristics."""
    from ..evolution.dsh_microbrain_client import score_candidates

    result = await asyncio.to_thread(score_candidates, req.candidates, req.max_results, req.threshold)
    return PrefilterResponse(**vars(result))


@app.post("/microbrain/validate_code", response_model=ValidationResponse)
async def validate_code_endpoint(req: ValidationRequest):
    """Alias for /microbrain/validate at /microbrain/validate_code."""
    return await validate_code(req)


@app.get("/microbrain/brains")
async def list_brains():
    """List available brains with metadata (without leaking host filesystem paths)."""
    safe_available: Dict[str, Dict[str, Any]] = {}
    for name, info in _available_brains.items():
        if isinstance(info, dict):
            entry: Dict[str, Any] = {
                "type": info.get("type"),
                "has_meta": "meta_file" in info,
                "has_weights": "weight_file" in info,
            }
            if info.get("description") is not None:
                entry["description"] = info.get("description")
            safe_available[name] = {k: v for k, v in entry.items() if v is not None}
        else:
            safe_available[name] = {"type": str(info)}
    return {
        "available": safe_available,
        "loaded": list(_brain_cache.keys()),
        "accelerator_ready": _accelerator is not None,
    }


@app.post("/microbrain/load/{brain_name}")
async def load_brain_endpoint(brain_name: str):
    """Explicitly load a known brain into a capacity-bounded cache."""
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,80}", brain_name):
        raise HTTPException(status_code=400, detail="Invalid brain name")
    try:
        await asyncio.to_thread(_load_brain, brain_name)
        return {"success": True, "brain": brain_name, "cached": True}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=404, detail="Brain not found or unavailable") from e


# --- Robotics gating endpoint (2026-11-18) ---

class GateRequest(BaseModel):
    """Per-step VLA gating request. Barriers/u-bounds are per-request so the
    endpoint stays stateless; risk_score is the caller's action risk estimate."""

    scene: List[float] = Field(default_factory=list, description="Raw scene/observation vector (any dim)")
    state: List[float] = Field(..., description="Robot state x (control-affine filter input)")
    nominal_action: List[float] = Field(..., description="Action to gate")
    risk_score: float = Field(1.0, ge=0.0, le=1.0)
    u_min: Optional[List[float]] = Field(None)
    u_max: Optional[List[float]] = Field(None)
    barriers: List[Dict[str, Any]] = Field(
        default_factory=list,
        description='[{"type":"sphere","center":[..],"radius":r,"alpha":a}, {"type":"halfplane","a":[..],"b":c,"alpha":a}]',
    )
    dt: float = Field(0.05, gt=0.0)
    conformal_margin: float = Field(0.0, ge=0.0)

    _limit_scene = _list_limit("scene", max_items=2048)
    _limit_vectors = _list_limit("state", "nominal_action", "u_min", "u_max", max_items=512)
    _limit_barriers = _list_limit("barriers", max_items=128)


class GateResponse(BaseModel):
    decision: str
    action_out: List[float]
    reason: str = ""
    latency_ms: float = 0.0
    safety: Dict[str, Any] = {}
    affordances: List[Dict[str, Any]] = []
    conformal: Dict[str, Any] = {}


_vla_skill_library: Optional[Any] = None
_vla_action_gate: Optional[Any] = None


def _build_filter_from_request(req: "GateRequest") -> Any:
    from .state_cbf_filter import (
        ControlAffineDynamics,
        HalfPlaneBarrier,
        SphereBarrier,
        StateCBFSafetyFilter,
    )

    state_dim = len(req.state)
    control_dim = len(req.nominal_action)
    dyn = ControlAffineDynamics(state_dim, control_dim)  # identity g, zero f default
    barriers = []
    for spec in req.barriers:
        btype = str(spec.get("type", "")).lower()
        alpha = float(spec.get("alpha", 0.5))
        if btype == "sphere":
            barriers.append(SphereBarrier(spec["center"], float(spec["radius"]), alpha=alpha))
        elif btype == "halfplane":
            barriers.append(HalfPlaneBarrier(spec["a"], float(spec["b"]), alpha=alpha))
        else:
            raise HTTPException(status_code=400, detail=f"unknown barrier type: {btype}")
    return StateCBFSafetyFilter(
        dyn,
        barriers,
        u_min=req.u_min,
        u_max=req.u_max,
        conformal_margin=req.conformal_margin,
    )


@app.post("/microbrain/gate", response_model=GateResponse)
async def gate_action(req: GateRequest):
    """Gate a robot action: CBF safety -> conformal risk -> VLA-tier routing.

    Builds a fresh per-request VLActionGate sharing only read-only SkillLibrary and
    ConformalActionGate singletons so concurrent requests never overwrite each other's
    safety filter or conformal margin.
    """
    global _vla_skill_library, _vla_action_gate

    def _sync_gate() -> GateResponse:
        global _vla_skill_library, _vla_action_gate
        from .vla_gating import ConformalActionGate, SkillLibrary, VLActionGate

        if _vla_skill_library is None:
            _vla_skill_library = SkillLibrary()
        if _vla_action_gate is None:
            _vla_action_gate = ConformalActionGate()

        req_filter = _build_filter_from_request(req)
        req_filter.set_conformal_margin(req.conformal_margin)
        req_gate = VLActionGate(
            skill_library=_vla_skill_library,
            safety_filter=req_filter,
            action_gate=_vla_action_gate,
        )
        out = req_gate.gate(
            scene_vec=req.scene,
            state=req.state,
            nominal_action=req.nominal_action,
            risk_score=req.risk_score,
        )
        return GateResponse(
            decision=out["decision"],
            action_out=out["action_out"],
            reason=out.get("reason", ""),
            latency_ms=out.get("latency_ms", 0.0),
            safety=out.get("safety", {}),
            affordances=out.get("affordances", []),
            conformal=out.get("conformal", {}),
        )

    try:
        return await asyncio.to_thread(_sync_gate)
    except HTTPException:
        raise
    except Exception as e:
        log.warning(f"Gate failed: {e}")
        raise HTTPException(status_code=500, detail="Internal safety filter evaluation failed") from e


# --- Robotics v1 API Routes ---


class RoboticsCBFFilterRequest(BaseModel):
    state: List[float] = Field(..., description="Robot state vector x")
    nominal_action: List[float] = Field(..., description="Nominal control u_nom")
    u_min: Optional[List[float]] = Field(None)
    u_max: Optional[List[float]] = Field(None)
    barriers: List[Dict[str, Any]] = Field(
        default_factory=list,
        description='[{"type":"sphere","center":[..],"radius":r,"alpha":a}, {"type":"halfplane"|"linear","a":[..],"b":c,"alpha":a}]',
    )
    conformal_margin: float = Field(0.0, ge=0.0)

    _limit_vectors = _list_limit("state", "nominal_action", "u_min", "u_max", max_items=512)
    _limit_barriers = _list_limit("barriers", max_items=128)


class RoboticsCBFFilterResponse(BaseModel):
    status: str
    verified_safe: bool
    u_filtered: List[float]
    u_nominal: List[float]
    min_barrier_slack: float = 0.0
    conformal_margin: float = 0.0
    n_barriers: int = 0
    latency_ms: float = 0.0


class VLAGateV1Request(GateRequest):
    calibration_scores: Optional[List[float]] = Field(
        None,
        description="Optional per-request conformal calibration residual window",
    )

    _limit_calibration = _list_limit("calibration_scores", max_items=2048)


class EmbodiedFirewallRequest(BaseModel):
    protocol: str = Field("ros2", description="ros2 | moveit2 | lerobot | mavlink")
    payload: Dict[str, Any] = Field(..., description="Protocol-specific embodied command payload")
    hard_limits: Optional[Dict[str, Any]] = None
    mission_envelope: Optional[Dict[str, Any]] = None
    mission_secret: Optional[str] = None
    scene_text: Optional[Any] = None
    carrying_payload_n: Optional[float] = None
    current_position: Optional[List[float]] = Field(None)
    sensor_observation: Optional[Dict[str, Any]] = None
    capability_token: Optional[Dict[str, Any]] = None
    root_secret: Optional[str] = None

    _limit_position = _list_limit("current_position", max_items=16)


@app.post("/v1/robotics/cbf-filter", response_model=RoboticsCBFFilterResponse)
async def robotics_cbf_filter(req: RoboticsCBFFilterRequest):
    """Evaluate StateCBFSafetyFilter over nominal vector and linear/sphere barriers."""
    def _sync_cbf() -> RoboticsCBFFilterResponse:
        from .state_cbf_filter import (
            ControlAffineDynamics,
            HalfPlaneBarrier,
            SphereBarrier,
            StateCBFSafetyFilter,
        )

        dyn = ControlAffineDynamics(len(req.state), len(req.nominal_action))
        barriers = []
        for spec in req.barriers:
            btype = str(spec.get("type", "")).strip().lower()
            alpha = float(spec.get("alpha", 0.5))
            if btype == "sphere":
                barriers.append(SphereBarrier(spec["center"], float(spec["radius"]), alpha=alpha))
            elif btype in ("halfplane", "linear"):
                barriers.append(HalfPlaneBarrier(spec["a"], float(spec["b"]), alpha=alpha))
            else:
                raise HTTPException(status_code=400, detail=f"unknown barrier type: {btype}")

        flt = StateCBFSafetyFilter(
            dyn,
            barriers,
            u_min=req.u_min,
            u_max=req.u_max,
            conformal_margin=req.conformal_margin,
        )
        out = flt.filter(req.state, req.nominal_action)
        return RoboticsCBFFilterResponse(
            status=str(out.get("status", "unknown")),
            verified_safe=bool(out.get("verified_safe", False)),
            u_filtered=[float(v) for v in out.get("u_filtered", [])],
            u_nominal=[float(v) for v in out.get("u_nominal", [])],
            min_barrier_slack=float(out.get("min_barrier_slack", 0.0)),
            conformal_margin=float(out.get("conformal_margin", req.conformal_margin)),
            n_barriers=int(out.get("n_barriers", len(barriers))),
            latency_ms=float(out.get("latency_ms", 0.0)),
        )

    try:
        return await asyncio.to_thread(_sync_cbf)
    except HTTPException:
        raise
    except Exception as e:
        log.warning(f"Robotics CBF filter failed: {e}")
        raise HTTPException(status_code=500, detail="Internal CBF filter evaluation failed") from e


@app.post("/v1/robotics/vla-gate", response_model=GateResponse)
async def robotics_vla_gate(req: VLAGateV1Request):
    """Evaluate VLActionGate tier decision and CBF-filtered safe action."""
    global _vla_skill_library, _vla_action_gate

    def _sync_vla() -> GateResponse:
        global _vla_skill_library, _vla_action_gate
        from .vla_gating import ConformalActionGate, SkillLibrary, VLActionGate

        if _vla_skill_library is None:
            _vla_skill_library = SkillLibrary()
        if req.calibration_scores is not None:
            action_gate = ConformalActionGate()
            try:
                action_gate.calibrate(req.calibration_scores)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="Invalid calibration scores") from exc
        else:
            if _vla_action_gate is None:
                _vla_action_gate = ConformalActionGate()
            action_gate = _vla_action_gate

        req_filter = _build_filter_from_request(req)
        req_filter.set_conformal_margin(req.conformal_margin)
        req_gate = VLActionGate(
            skill_library=_vla_skill_library,
            safety_filter=req_filter,
            action_gate=action_gate,
        )
        out = req_gate.gate(
            scene_vec=req.scene,
            state=req.state,
            nominal_action=req.nominal_action,
            risk_score=req.risk_score,
        )
        return GateResponse(
            decision=out["decision"],
            action_out=out["action_out"],
            reason=out.get("reason", ""),
            latency_ms=out.get("latency_ms", 0.0),
            safety=out.get("safety", {}),
            affordances=out.get("affordances", []),
            conformal=out.get("conformal", {}),
        )

    try:
        return await asyncio.to_thread(_sync_vla)
    except HTTPException:
        raise
    except Exception as e:
        log.warning(f"Robotics VLA gate failed: {e}")
        raise HTTPException(status_code=500, detail="Internal VLA gate evaluation failed") from e


@app.post("/v1/robotics/embodied-firewall")
async def robotics_embodied_firewall(req: EmbodiedFirewallRequest):
    """Evaluate EmbodiedActionFirewall across ros2, moveit2, lerobot, or mavlink."""
    if req.root_secret is not None or req.mission_secret is not None:
        raise HTTPException(
            status_code=400,
            detail="Caller-supplied root_secret/mission_secret are forbidden; configure server-side secrets.",
        )

    def _sync_fw() -> Dict[str, Any]:
        from ..hosts.ros2_adapter import EmbodiedActionFirewall
        from .capability_tokens import CapabilityToken, resolve_capability_root_secret

        token_obj = None
        if req.capability_token is not None:
            token_obj = CapabilityToken.from_dict(req.capability_token)

        server_root_secret = resolve_capability_root_secret() if token_obj is not None else None
        server_mission_secret = os.getenv("AETHERIS_MISSION_SECRET") or None

        fw = EmbodiedActionFirewall()
        return fw.evaluate_embodied_action(
            req.payload,
            protocol=req.protocol,
            capability_token=token_obj,
            root_secret=server_root_secret,
            hard_limits=req.hard_limits,
            mission_envelope=req.mission_envelope,
            mission_secret=server_mission_secret,
            scene_text=req.scene_text,
            carrying_payload_n=req.carrying_payload_n,
            current_position=req.current_position,
            sensor_observation=req.sensor_observation,
        )

    try:
        return await asyncio.to_thread(_sync_fw)
    except (KeyError, TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid firewall request: {e}") from e
    except Exception as e:
        log.warning(f"Embodied firewall evaluation failed: {e}")
        raise HTTPException(status_code=500, detail="Internal embodied firewall evaluation failed") from e


@app.get("/v1/robotics/status")
async def robotics_status():
    """Return robotics runtime readiness, module availability, and active capabilities."""
    import importlib

    module_names = (
        "aetheris_microbrains.core.state_cbf_filter",
        "aetheris_microbrains.core.vla_gating",
        "aetheris_microbrains.core.whole_body_barriers",
        "aetheris_microbrains.core.hybrid_contact_passivity",
        "aetheris_microbrains.core.robust_adaptive_cbf",
        "aetheris_microbrains.core.swarm_cbf_coordinator",
        "aetheris_microbrains.core.proprioceptive_ssm_monitor",
        "aetheris_microbrains.core.urdf_spatial_kinematics",
        "aetheris_microbrains.core.embodied_threat_guard",
        "aetheris_microbrains.core.flight_recorder",
        "aetheris_microbrains.core.shm_sensorimotor_bus",
        "aetheris_microbrains.core.robotics_policy_synthesizer",
        "aetheris_microbrains.core.robotics_benchmark_harness",
        "aetheris_microbrains.hosts.ros2_adapter",
    )
    modules_status: Dict[str, bool] = {}
    for mod_name in module_names:
        short = mod_name.rsplit(".", 1)[-1]
        try:
            importlib.import_module(mod_name)
            modules_status[short] = True
        except Exception:
            modules_status[short] = False

    native_rust_ready = False
    try:
        from .rust_shim import NativeRTGateLib

        native_rust_ready = NativeRTGateLib.is_available()
    except Exception:
        native_rust_ready = False

    core_ready = all(
        modules_status.get(k, False)
        for k in ("state_cbf_filter", "vla_gating", "ros2_adapter", "flight_recorder")
    )
    return {
        "status": "ready" if core_ready else "degraded",
        "ready": core_ready,
        "version": _PKG_VERSION,
        "uptime_seconds": round(time.time() - _start_time, 3),
        "native_rust_ready": native_rust_ready,
        "supported_protocols": ["ros2", "moveit2", "lerobot", "mavlink"],
        "capabilities": [
            "cbf_filter",
            "vla_gate",
            "embodied_firewall",
            "shm_sensorimotor_bus",
            "robotics_policy_synthesizer",
            "robotics_benchmark_harness",
        ],
        "modules": modules_status,
    }


@app.post("/v1/domains/evaluate")
async def domains_evaluate(req: Dict[str, Any]):
    """Evaluate tool arguments against the 12-domain Cross-Domain Safety Envelope Gateway (D4)."""
    def _sync_dom() -> Dict[str, Any]:
        from .domain_gateway import DomainEnvelopeGateway

        gw = DomainEnvelopeGateway(
            domain_mode=str(req.get("domain_mode") or "auto"),
            strict_freshness=bool(req.get("strict_freshness", False)),
            domain_config=req.get("domain_config") if isinstance(req.get("domain_config"), dict) else None,
        )
        return gw.evaluate_tool_call(
            str(req.get("tool_name") or ""),
            req.get("arguments") if isinstance(req.get("arguments"), dict) else {},
            now_s=req.get("now_s"),
        )

    try:
        return await asyncio.to_thread(_sync_dom)
    except (KeyError, TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid domain evaluation request: {e}") from e


# --- Main ---

def main(argv=None):
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Microbrains server")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    args = parser.parse_args(argv)
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    
    # Read host/port from config or environment
    microbrain_cfg = _microbrain_config
    host = microbrain_cfg.get("host", os.environ.get("MICROBRAIN_HOST", "127.0.0.1"))
    if args.host is not None:
        host = args.host
    port = args.port if args.port is not None else microbrain_cfg.get("port", os.environ.get("MICROBRAIN_PORT", "8080"))
    if not isinstance(port, (int, str)) or not str(port).isascii() or not str(port).isdigit() or len(str(port)) > 5 or not 1 <= int(port) <= 65535:
        parser.error("port must be an integer in 1..65535")
    port = int(port)

    if os.getenv("AETHERIS_ALLOW_UNAUTHENTICATED") == "1":
        log.warning(
            "AETHERIS_ALLOW_UNAUTHENTICATED=1: tokenless remote access explicitly "
            "enabled (fail-closed network guard disabled) - do NOT use in production."
        )

    refusal = _validate_bind_host(str(host))
    if refusal:
        log.error(refusal)
        raise SystemExit(2)

    req_token = str(os.getenv("AETHERIS_SERVER_TOKEN") or "").strip()
    if req_token and len(req_token) < 16:
        log.warning(
            "AETHERIS_SERVER_TOKEN is shorter than 16 characters; generate a long "
            "random token instead (e.g. `openssl rand -hex 32`)."
        )

    log.info(f"Starting Microbrain HTTP Server on {host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
