"""Local Interactive Audit Web Dashboard (`aetheris-audit --ui`, stdlib-only).

Loopback-only HTTP + SSE dashboard serving real-time journal decisions, token
ROI metrics, OTLP exports, and token-authenticated pending rule approvals.
"""

from __future__ import annotations

import hmac
import html
import json
import logging
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlsplit

_LOG = logging.getLogger(__name__)

from .directive_vault import DirectiveVault  # noqa: E402
from .economics_ledger import (  # noqa: E402
    read_savings_events,
    summarize_capability_twins,
    summarize_savings,
)
from .ifc_journal import IFCTaintLattice  # noqa: E402
from .otel_exporter import build_otlp_trace_payload  # noqa: E402
from .policy_governance import PendingRuleQueue  # noqa: E402
from .runtime_paths import file_lock, get_state_dir  # noqa: E402


def _collect_pending_directives(directives_path: Optional[str | Path]) -> List[Dict[str, Any]]:
    vault = DirectiveVault(path=directives_path)
    with file_lock(vault.path):
        cards = vault._load_unlocked()
    out: List[Dict[str, Any]] = []
    now = time.time()
    for card in sorted(cards.values(), key=lambda c: c.directive_id):
        metrics = vault.score_card(card, now=now)
        if card.status in {"pending", "stale"} or metrics["disposition"] in {"PENDING", "RECONFIRM"}:
            out.append({**card.to_dict(), **metrics})
    return out


def _collect_domain_summary(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    evaluations = 0
    projections = 0
    min_slack: Optional[float] = None
    by_domain: Dict[str, int] = {}
    for e in entries:
        dom = str(e.get("domain") or "").strip()
        rc = str(e.get("reason_code") or "")
        if dom:
            evaluations += 1
            by_domain[dom] = by_domain.get(dom, 0) + 1
        elif rc.startswith("domain_"):
            evaluations += 1
        if e.get("updatedInput") or e.get("domain_action") == "project" or rc.endswith("_project"):
            projections += 1
        slack = e.get("domain_min_slack")
        if isinstance(slack, (int, float)) and not isinstance(slack, bool):
            val = float(slack)
            min_slack = val if min_slack is None else min(min_slack, val)
    return {
        "evaluations": evaluations,
        "projections": projections,
        "min_slack": round(min_slack, 6) if min_slack is not None else None,
        "by_domain": by_domain,
    }


def _collect_hypervisor_summary(
    entries: List[Dict[str, Any]],
    state_dir: Optional[str | Path],
) -> Dict[str, Any]:
    rollbacks = 0
    loop_trips = 0
    checkpoints = 0
    for e in entries:
        rc = str(e.get("reason_code") or "").lower()
        if e.get("hypervisor_rollback") or e.get("tx_rolled_back") or "rollback" in rc:
            rollbacks += 1
        if e.get("loop_tripped") or "loop" in rc:
            loop_trips += 1
        if e.get("checkpoint_captured"):
            checkpoints += 1
    if state_dir is not None:
        sdir = Path(state_dir)
        if sdir.is_dir():
            for cp_file in sdir.rglob("*_checkpoints.json"):
                try:
                    data = json.loads(cp_file.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and isinstance(data.get("files"), dict):
                        checkpoints += len(data["files"])
                except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
                    _LOG.warning("Skipping unreadable checkpoint file %s: %s", cp_file, exc)
                    continue
    return {
        "rollbacks": rollbacks,
        "checkpoints": checkpoints,
        "loop_trips": loop_trips,
    }


def _collect_router_summary(
    entries: List[Dict[str, Any]],
    economics_path: Optional[str | Path],
    state_dir: Optional[str | Path],
) -> Dict[str, Any]:
    tiers: Dict[str, int] = {}
    posteriors: Dict[str, Dict[str, Any]] = {}

    for e in entries:
        tier = str(e.get("router_tier") or "").strip()
        if tier:
            tiers[tier] = tiers.get(tier, 0) + 1

    events = list(read_savings_events(ledger_path=economics_path))
    if state_dir is not None:
        meta_file = Path(state_dir) / "meta_ledger.jsonl"
        if meta_file.is_file():
            try:
                for line in meta_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    s = line.strip()
                    if s:
                        rec = json.loads(s)
                        if isinstance(rec, dict):
                            events.append(rec)
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                _LOG.warning("Failed reading meta_ledger %s: %s", meta_file, exc)

    for ev in events:
        kind = str(ev.get("event_kind") or "")
        tier = str(ev.get("tier") or ev.get("router_tier") or "").strip()
        if kind == "router_outcome" or tier:
            t_name = tier or str(ev.get("model_id") or "unknown")
            tiers[t_name] = tiers.get(t_name, 0) + 1
            bucket = posteriors.setdefault(t_name, {"alpha": 1.0, "beta": 1.0, "samples": 0})
            bucket["samples"] += 1
            ok = ev.get("success")
            if ok is None:
                ok = not bool(ev.get("abstained") or ev.get("starved"))
            if ok:
                bucket["alpha"] += 1.0
            else:
                bucket["beta"] += 1.0

    for bucket in posteriors.values():
        a = bucket["alpha"]
        b = bucket["beta"]
        bucket["mean"] = round(a / (a + b), 4)

    twins = summarize_capability_twins(ledger_path=economics_path)
    return {
        "total_routed": sum(tiers.values()),
        "tiers": tiers,
        "posteriors": posteriors,
        "twin_count": twins.get("twin_count", 0),
        "twins": twins.get("twins", {}),
    }


def _collect_robotics_summary(state_dir: Optional[str | Path]) -> Dict[str, Any]:
    if state_dir is None:
        return {"present": False, "frames": 0, "summary": None}
    sdir = Path(state_dir)
    if not sdir.is_dir():
        return {"present": False, "frames": 0, "summary": None}

    candidates = sorted(
        [
            p
            for p in sdir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in {".json", ".jsonl"}
            and any(k in p.name.lower() for k in ("asmb", "flight", "robotics"))
        ],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for cand in candidates:
        try:
            if cand.suffix.lower() == ".jsonl":
                lines = [ln.strip() for ln in cand.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                if not lines:
                    continue
                first = json.loads(lines[0])
                return {
                    "present": True,
                    "source": cand.name,
                    "frames": max(0, len(lines) - (1 if isinstance(first, dict) and first.get("record_type") == "header" else 0)),
                    "summary": first,
                }
            data = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {
                    "present": True,
                    "source": cand.name,
                    "frames": int(data.get("frames") or data.get("frame_count") or 0),
                    "summary": data,
                }
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            _LOG.warning("Skipping unreadable flight recorder file %s: %s", cand, exc)
            continue
    return {"present": False, "frames": 0, "summary": None}


def _collect_ifc_taints(state_dir: Path) -> List[Dict[str, Any]]:
    taint_dir = Path(state_dir) / "ifc_taint"
    if not taint_dir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for cand in sorted(taint_dir.glob("*.json")):
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            _LOG.warning("Skipping unreadable IFC taint file %s: %s", cand, exc)
            continue
        if not isinstance(data, dict):
            continue
        taints = [str(t) for t in (data.get("taints") or []) if str(t).strip()]
        if taints:
            out.append(
                {
                    "session_id": str(data.get("session_id") or cand.stem),
                    "taints": taints,
                    "updated_at": data.get("updated_at"),
                }
            )
    return out


def build_dashboard_snapshot(
    *,
    journal_path: Optional[str | Path] = None,
    economics_path: Optional[str | Path] = None,
    pending_path: Optional[str | Path] = None,
    directives_path: Optional[str | Path] = None,
    state_dir: Optional[str | Path] = None,
    limit: int = 200,
) -> Dict[str, Any]:
    """Assemble live audit counts, friction hotspots, token ROI, staged rules, and control-plane state."""
    from ..audit import build_friction_digest, get_journal_entries

    eff_state_dir = Path(state_dir) if state_dir is not None else get_state_dir()
    entries = get_journal_entries(journal_path=journal_path, limit=max(1, int(limit)))
    counts = {"allow": 0, "deny": 0, "escalate": 0, "other": 0}
    latencies = []
    for e in entries:
        dec = str(e.get("shadow_decision") if (e.get("shadow_mode") and e.get("shadow_decision")) else e.get("decision") or "other").lower()
        if dec in counts:
            counts[dec] += 1
        else:
            counts["other"] += 1
        lat = e.get("latency_ms")
        if isinstance(lat, (int, float)):
            latencies.append(float(lat))

    avg_latency_ms = round(sum(latencies) / len(latencies), 3) if latencies else 0.0
    digest = build_friction_digest(entries)
    savings = summarize_savings(ledger_path=economics_path)
    pending = PendingRuleQueue(path=pending_path).list_pending()
    pending_directives = _collect_pending_directives(directives_path)
    domain_summary = _collect_domain_summary(entries)
    hypervisor_summary = _collect_hypervisor_summary(entries, eff_state_dir)
    router_summary = _collect_router_summary(entries, economics_path, eff_state_dir)
    robotics_summary = _collect_robotics_summary(eff_state_dir)
    ifc_taints = _collect_ifc_taints(eff_state_dir)

    return {
        "generated_at": round(time.time(), 3),
        "total_events": len(entries),
        "decisions": counts,
        "avg_latency_ms": avg_latency_ms,
        "savings": savings,
        "friction": digest,
        "pending_rules": pending,
        "pending_directives": pending_directives,
        "domain_summary": domain_summary,
        "hypervisor_summary": hypervisor_summary,
        "router_summary": router_summary,
        "robotics_summary": robotics_summary,
        "ifc_taints": ifc_taints,
        "recent_entries": list(reversed(entries[-50:])),
    }


def render_dashboard_html(api_token: str) -> str:
    """Render self-contained dark-mode Audit Web UI HTML with CSRF API token."""
    esc_token = html.escape(api_token, quote=True)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Aetheris Microbrains — Audit UI</title>
<style>
  body {{ font-family: ui-sans-serif, system-ui, sans-serif; background:#0b1020; color:#e2e8f0; margin:0; padding:24px; }}
  h1 {{ margin:0 0 16px; font-size:20px; color:#f8fafc; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:#141b33; border:1px solid #26314f; border-radius:10px; padding:14px; }}
  .kpi {{ font-size:24px; font-weight:700; margin-top:4px; }}
  .muted {{ font-size:12px; color:#94a3b8; }}
  .allow {{ color:#4ade80; }} .deny {{ color:#f87171; }} .escalate {{ color:#fbbf24; }}
  table {{ width:100%; border-collapse:collapse; background:#141b33; border:1px solid #26314f; border-radius:8px; overflow:hidden; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #1f2947; font-size:13px; }}
  th {{ background:#0f162b; color:#94a3b8; }}
  button {{ background:#2563eb; color:#fff; border:0; border-radius:6px; padding:6px 12px; cursor:pointer; }}
  a.btn {{ color:#60a5fa; text-decoration:none; font-size:13px; }}
</style>
</head>
<body>
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;">
    <h1>Aetheris Microbrains Audit &amp; Telemetry</h1>
    <a class="btn" href="/api/otlp" download="aetheris_otlp.json">Export OTLP JSON</a>
  </div>
  <div class="grid">
    <div class="card"><div class="muted">Events Loaded</div><div class="kpi" id="k-total">-</div></div>
    <div class="card"><div class="muted">Denied</div><div class="kpi deny" id="k-deny">-</div></div>
    <div class="card"><div class="muted">Escalated</div><div class="kpi escalate" id="k-esc">-</div></div>
    <div class="card"><div class="muted">Avg Latency (ms)</div><div class="kpi" id="k-lat">-</div></div>
    <div class="card"><div class="muted">Tokens Preserved</div><div class="kpi allow" id="k-tok">-</div></div>
  </div>
  <div class="grid">
    <div class="card"><div class="muted">Domain Envelopes</div><div class="kpi" id="k-dom">-</div><div class="muted" id="k-dom-sub">-</div></div>
    <div class="card"><div class="muted">Hypervisor</div><div class="kpi" id="k-hv">-</div><div class="muted" id="k-hv-sub">-</div></div>
    <div class="card"><div class="muted">Meta-Router</div><div class="kpi" id="k-rtr">-</div><div class="muted" id="k-rtr-sub">-</div></div>
    <div class="card"><div class="muted">Robotics / ASMB</div><div class="kpi" id="k-rob">-</div><div class="muted" id="k-rob-sub">-</div></div>
  </div>
  <h3>IFC Tainted Sessions</h3>
  <div id="ifc-box" class="card" style="margin-bottom:20px;">Loading...</div>
  <h3>Pending Directives</h3>
  <div id="directives-box" class="card" style="margin-bottom:20px;">Loading...</div>
  <h3>Pending Policy Rules</h3>
  <div id="pending-box" class="card" style="margin-bottom:20px;">Loading...</div>
  <h3>Recent Decisions</h3>
  <table>
    <thead><tr><th>Decision</th><th>Layer</th><th>Tool</th><th>Reason</th><th>Latency</th><th>Preview</th></tr></thead>
    <tbody id="rows"></tbody>
  </table>
<script>
const API_TOKEN = "{esc_token}";
function applySnapshot(s) {{
  document.getElementById("k-total").textContent = s.total_events;
  document.getElementById("k-deny").textContent = s.decisions.deny || 0;
  document.getElementById("k-esc").textContent = s.decisions.escalate || 0;
  document.getElementById("k-lat").textContent = s.avg_latency_ms;
  document.getElementById("k-tok").textContent = (s.savings && s.savings.tokens_preserved) || 0;
  const ds = s.domain_summary || {{}};
  document.getElementById("k-dom").textContent = ds.evaluations || 0;
  document.getElementById("k-dom-sub").textContent = "projections=" + (ds.projections || 0) + " min_slack=" + (ds.min_slack ?? "-");
  const hv = s.hypervisor_summary || {{}};
  document.getElementById("k-hv").textContent = (hv.rollbacks || 0) + " rollbacks";
  document.getElementById("k-hv-sub").textContent = "checkpoints=" + (hv.checkpoints || 0) + " loops=" + (hv.loop_trips || 0);
  const rt = s.router_summary || {{}};
  document.getElementById("k-rtr").textContent = rt.total_routed || 0;
  document.getElementById("k-rtr-sub").textContent = "twins=" + (rt.twin_count || 0) + " tiers=" + Object.keys(rt.tiers || {{}}).length;
  const rb = s.robotics_summary || {{}};
  document.getElementById("k-rob").textContent = rb.present ? ((rb.frames || 0) + " frames") : "idle";
  document.getElementById("k-rob-sub").textContent = rb.source || "no ASMB/flight log";

  const ibox = document.getElementById("ifc-box");
  ibox.textContent = "";
  const ifcs = s.ifc_taints || [];
  if (!ifcs.length) {{ ibox.textContent = "No active IFC session taints."; }}
  ifcs.forEach((item) => {{
    const row = document.createElement("div");
    row.style.margin = "6px 0";
    const span = document.createElement("span");
    span.textContent = item.session_id + " [" + (item.taints || []).join(", ") + "] ";
    const btnDec = document.createElement("button");
    btnDec.textContent = "Declassify";
    btnDec.onclick = async () => {{
      await fetch("/api/ifc/declassify", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json", "X-Aetheris-Token": API_TOKEN }},
        body: JSON.stringify({{ session_id: item.session_id, reason: "audit_ui_operator" }})
      }});
      refresh();
    }};
    row.appendChild(span);
    row.appendChild(btnDec);
    ibox.appendChild(row);
  }});

  const dbox = document.getElementById("directives-box");
  dbox.textContent = "";
  const directives = s.pending_directives || [];
  if (!directives.length) {{ dbox.textContent = "No pending or stale directives."; }}
  directives.forEach((d) => {{
    const row = document.createElement("div");
    row.style.margin = "6px 0";
    const span = document.createElement("span");
    span.textContent = d.directive_id + " [" + (d.status || d.disposition || "pending") + "] — " + (d.guidance || "").slice(0, 80) + " ";
    const btnApp = document.createElement("button");
    btnApp.textContent = "Approve";
    btnApp.style.marginRight = "6px";
    btnApp.onclick = async () => {{
      await fetch("/api/directives/approve", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json", "X-Aetheris-Token": API_TOKEN }},
        body: JSON.stringify({{ directive_id: d.directive_id }})
      }});
      refresh();
    }};
    const btnRej = document.createElement("button");
    btnRej.textContent = "Reject";
    btnRej.style.background = "#dc2626";
    btnRej.onclick = async () => {{
      await fetch("/api/directives/reject", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json", "X-Aetheris-Token": API_TOKEN }},
        body: JSON.stringify({{ directive_id: d.directive_id }})
      }});
      refresh();
    }};
    row.appendChild(span);
    row.appendChild(btnApp);
    row.appendChild(btnRej);
    dbox.appendChild(row);
  }});

  const pbox = document.getElementById("pending-box");
  pbox.textContent = "";
  const pending = s.pending_rules || [];
  if (!pending.length) {{ pbox.textContent = "No pending rules staged."; }}
  pending.forEach((r) => {{
    const row = document.createElement("div");
    row.style.margin = "6px 0";
    const span = document.createElement("span");
    span.textContent = r.id + " — " + (r.reason || "") + " ";
    const btn = document.createElement("button");
    btn.textContent = "Approve";
    btn.onclick = async () => {{
      await fetch("/api/pending-rules/approve", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json", "X-Aetheris-Token": API_TOKEN }},
        body: JSON.stringify({{ rule_id: r.id }})
      }});
      refresh();
    }};
    row.appendChild(span);
    row.appendChild(btn);
    pbox.appendChild(row);
  }});
  const tbody = document.getElementById("rows");
  tbody.textContent = "";
  (s.recent_entries || []).slice(0, 30).forEach((e) => {{
    const tr = document.createElement("tr");
    const d = e.shadow_decision || e.decision || "unknown";
    [d.toUpperCase(), String(e.layer ?? "-"), e.tool || "-", e.reason_code || "-", String(e.latency_ms ?? "-"), (e.payload_preview || "").slice(0, 80)].forEach((txt, i) => {{
      const td = document.createElement("td");
      if (i === 0) td.className = d.toLowerCase();
      td.textContent = txt;
      tr.appendChild(td);
    }});
    tbody.appendChild(tr);
  }});
}}
async function refresh() {{
  const r = await fetch("/api/snapshot");
  if (r.ok) applySnapshot(await r.json());
}}
refresh();
const es = new EventSource("/events");
es.onmessage = (ev) => {{ try {{ applySnapshot(JSON.parse(ev.data)); }} catch (_) {{}} }};
</script>
</body>
</html>
"""


class AuditUIServer:
    """Thread-safe local loopback web dashboard for inspecting decisions and approving staged rules."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8767,
        journal_path: Optional[str | Path] = None,
        economics_path: Optional[str | Path] = None,
        pending_path: Optional[str | Path] = None,
        policy_out_path: Optional[str | Path] = None,
        directives_path: Optional[str | Path] = None,
        state_dir: Optional[str | Path] = None,
        sse_interval_sec: float = 2.0,
        require_read_token: Optional[bool] = None,
    ) -> None:
        from .localhost_daemon_shield import is_loopback_bind_host

        self.host = str(host or "127.0.0.1")
        self.requested_port = int(port)
        self.journal_path = journal_path
        self.economics_path = economics_path
        self.pending_path = pending_path
        self.policy_out_path = policy_out_path
        self.directives_path = directives_path
        self.state_dir = state_dir
        self.sse_interval_sec = max(0.1, float(sse_interval_sec))
        self.api_token = secrets.token_hex(16)
        eff_profile = str(os.getenv("AETHERIS_PROFILE") or "").strip().lower()
        if require_read_token is None:
            self.require_read_token = (not is_loopback_bind_host(self.host)) or (
                eff_profile in ("strict", "prod", "embodied")
            )
        else:
            self.require_read_token = bool(require_read_token)
        if not is_loopback_bind_host(self.host) and not self.require_read_token:
            raise ValueError("Refusing unauthenticated AuditUIServer bind on non-loopback host")
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("AuditUIServer is not running")
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _snapshot(self) -> Dict[str, Any]:
        return build_dashboard_snapshot(
            journal_path=self.journal_path,
            economics_path=self.economics_path,
            pending_path=self.pending_path,
            directives_path=self.directives_path,
            state_dir=self.state_dir,
        )

    def start(self) -> "AuditUIServer":
        if self._httpd is not None:
            return self
        parent = self
        self._stop_event.clear()

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(self, code: int, ctype: str, body: bytes) -> None:
                from .localhost_daemon_shield import apply_zero_trust_response_headers

                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                apply_zero_trust_response_headers(self, include_csp=("text/html" in ctype))
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, code: int, obj: Any) -> None:
                self._send(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode("utf-8"))

            def _has_valid_token(self) -> bool:
                tok = str(self.headers.get("X-Aetheris-Token") or "").strip()
                if tok and hmac.compare_digest(tok, parent.api_token):
                    return True
                auth = str(self.headers.get("Authorization") or "").strip()
                if auth.lower().startswith("bearer "):
                    return hmac.compare_digest(auth[7:].strip(), parent.api_token)
                return False

            def do_GET(self) -> None:
                from .localhost_daemon_shield import enforce_localhost_http_request_shield

                shield = enforce_localhost_http_request_shield(
                    "GET",
                    self.headers,
                    bind_host=parent.host,
                    require_json_post=False,
                    has_valid_auth=self._has_valid_token(),
                )
                if not shield["allowed"]:
                    self._send_json(shield["status"], {"error": shield["reason"]})
                    return
                parsed = urlsplit(self.path)
                route = parsed.path
                if route in {"/", "/index.html"}:
                    self._send(200, "text/html; charset=utf-8", render_dashboard_html(parent.api_token).encode("utf-8"))
                    return
                if parent.require_read_token and route in {"/api/snapshot", "/api/otlp", "/events"}:
                    if not self._has_valid_token():
                        self._send_json(401, {"error": "unauthorized_read_token_required"})
                        return
                if route == "/api/snapshot":
                    self._send_json(200, parent._snapshot())
                    return
                if route == "/api/otlp":
                    from ..audit import get_journal_entries

                    entries = get_journal_entries(journal_path=parent.journal_path, limit=200)
                    self._send_json(200, build_otlp_trace_payload(entries))
                    return
                if route == "/events":
                    from .localhost_daemon_shield import apply_zero_trust_response_headers

                    qs = parse_qs(parsed.query)
                    once = qs.get("once", ["0"])[0] == "1"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    apply_zero_trust_response_headers(self)
                    self.end_headers()
                    try:
                        while not parent._stop_event.is_set():
                            frame = f"data: {json.dumps(parent._snapshot(), ensure_ascii=False)}\n\n".encode("utf-8")
                            self.wfile.write(frame)
                            self.wfile.flush()
                            if once:
                                break
                            parent._stop_event.wait(parent.sse_interval_sec)
                    except OSError:
                        return
                    return
                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                from .localhost_daemon_shield import enforce_localhost_http_request_shield

                route = urlsplit(self.path).path
                length = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(min(max(0, length), 65536)) if length > 0 else b""
                shield = enforce_localhost_http_request_shield(
                    "POST",
                    self.headers,
                    bind_host=parent.host,
                    require_json_post=True,
                    content_length=max(0, length),
                    has_valid_auth=self._has_valid_token(),
                )
                if not shield["allowed"]:
                    self._send_json(shield["status"], {"error": shield["reason"]})
                    return
                if route not in {"/api/pending-rules/approve", "/api/directives/approve", "/api/directives/reject", "/api/ifc/declassify"}:
                    self._send_json(404, {"error": "not_found"})
                    return
                if not self._has_valid_token():
                    self._send_json(403, {"error": "invalid_api_token"})
                    return
                try:
                    body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                    if route == "/api/ifc/declassify":
                        sid = str(body.get("session_id") or "").strip()
                        if not sid:
                            raise ValueError("session_id is required")
                        labels = body.get("labels")
                        reason = str(body.get("reason") or "audit_ui_operator").strip()
                        eff_sd = Path(parent.state_dir) if parent.state_dir is not None else get_state_dir()
                        res = IFCTaintLattice(state_dir=eff_sd).declassify(
                            sid,
                            labels=labels if isinstance(labels, list) else None,
                            reason=reason,
                        )
                        self._send_json(200, {"ok": True, **res})
                        return
                    if route == "/api/pending-rules/approve":
                        rule_id = str(body.get("rule_id") or "").strip()
                        approver = str(body.get("approver") or "audit_ui_operator").strip()
                        rec = PendingRuleQueue(path=parent.pending_path).approve(
                            rule_id,
                            approver=approver,
                            policy_out_path=parent.policy_out_path,
                        )
                        self._send_json(200, {"ok": True, "rule": rec})
                        return

                    directive_id = str(body.get("directive_id") or "").strip()
                    approver = str(body.get("approver") or "audit_ui_operator").strip()
                    vault = DirectiveVault(path=parent.directives_path)
                    if route == "/api/directives/approve":
                        card = vault.approve(directive_id, approver=approver)
                        self._send_json(200, {"ok": True, "directive": card.to_dict()})
                        return
                    with file_lock(vault.path):
                        cards = vault._load_unlocked()
                        card = cards.get(directive_id)
                        if card is None:
                            raise ValueError(f"Directive {directive_id!r} not found")
                        card.status = "archived"
                        cards[directive_id] = card
                        vault._save_unlocked(cards)
                    self._send_json(200, {"ok": True, "directive": card.to_dict()})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

        from .localhost_daemon_shield import configure_exclusive_loopback_server, is_loopback_bind_host

        class _Server(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        if is_loopback_bind_host(self.host):
            configure_exclusive_loopback_server(_Server)
        self._httpd = _Server((self.host, self.requested_port), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except OSError:
                pass
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def __enter__(self) -> "AuditUIServer":
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()


def serve_audit_ui(
    *,
    port: int = 8767,
    journal_path: Optional[str | Path] = None,
    economics_path: Optional[str | Path] = None,
    pending_path: Optional[str | Path] = None,
    policy_out_path: Optional[str | Path] = None,
    directives_path: Optional[str | Path] = None,
    state_dir: Optional[str | Path] = None,
) -> int:
    """Start the local Audit Web UI server until Ctrl+C."""
    srv = AuditUIServer(
        port=port,
        journal_path=journal_path,
        economics_path=economics_path,
        pending_path=pending_path,
        policy_out_path=policy_out_path,
        directives_path=directives_path,
        state_dir=state_dir,
    )
    srv.start()
    print(f"Aetheris Audit Web UI running at {srv.url} (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Audit Web UI stopping.")
    finally:
        srv.stop()
    return 0
