"""Pure-stdlib TCP / UDS JSON-RPC client for `aetheris-kernel` with fail-safe Python fallback.

Discovery metadata is read from ``<state_dir>/aetheris_kernel.json``:
    ``{"port": int, "socket_path": str|None, "pid": int, "auth": str, "version": int}``

When ``aetheris-kernel`` is unavailable and ``fallback_on_unavailable=True``, every
RPC transparently falls back to the pure-stdlib Python subsystems
(``DomainEnvelopeGateway``, ``IFCTaintLattice``, ``ResourceGovernor``, and
``capability_tokens``), returning ``"backend": "python_fallback"`` instead of
``"backend": "rust_kernel"``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Union

from .capability_tokens import (
    CapabilityToken,
    authorize_physical_action,
    verify_capability_and_authorize,
)
from .domain_gateway import DomainEnvelopeGateway
from .ifc_journal import IFCTaintLattice
from .resource_governor import QuotaBudget, ResourceGovernor
from .runtime_paths import get_state_dir

KERNEL_STATE_FILENAME = "aetheris_kernel.json"
_MAX_RPC_LINE_BYTES = 8 * 1024 * 1024


class MicrokernelUnavailableError(RuntimeError):
    """Raised when ``aetheris-kernel`` cannot be reached and fallback is disabled."""


class MicrokernelRPCError(RuntimeError):
    """Raised when ``aetheris-kernel`` returns an explicit JSON-RPC error."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"aetheris-kernel RPC error ({code}): {message}")
        self.code = code
        self.message = message
        self.data = data


def _read_line_from_socket(sock: socket.socket, max_bytes: int = _MAX_RPC_LINE_BYTES) -> str:
    buf = bytearray()
    while len(buf) < max_bytes:
        chunk = sock.recv(65536)
        if not chunk:
            break
        buf.extend(chunk)
        nl = buf.find(b"\n")
        if nl != -1:
            return buf[:nl].decode("utf-8", errors="replace")
    if buf:
        return buf.decode("utf-8", errors="replace")
    raise MicrokernelUnavailableError("aetheris-kernel closed connection without response")


class MicrokernelClient:
    """JSON-RPC client for ``aetheris-kernel`` with local Python fallback."""

    def __init__(
        self,
        state_dir: Optional[Union[str, Path]] = None,
        *,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        socket_path: Optional[Union[str, Path]] = None,
        auth: Optional[str] = None,
        timeout_s: float = 0.5,
        fallback_on_unavailable: bool = True,
        root_secret: Optional[Union[bytes, str]] = None,
        default_budget: Optional[QuotaBudget] = None,
    ) -> None:
        self.state_dir = Path(state_dir) if state_dir is not None else get_state_dir()
        self.host = str(host or "127.0.0.1")
        self.port = int(port) if port is not None else None
        self.socket_path = str(socket_path) if socket_path is not None else None
        self.auth = auth
        self.timeout_s = float(timeout_s)
        self.fallback_on_unavailable = bool(fallback_on_unavailable)
        self.root_secret = root_secret

        self._req_counter = 0
        self._gateways: Dict[str, DomainEnvelopeGateway] = {}
        self._ifc = IFCTaintLattice(state_dir=self.state_dir)
        self._governor = ResourceGovernor(state_dir=self.state_dir, default_budget=default_budget)

    @property
    def kernel_state_path(self) -> Path:
        return self.state_dir / KERNEL_STATE_FILENAME

    def _load_endpoint_info(self) -> Dict[str, Any]:
        if self.socket_path or self.port is not None:
            return {
                "port": self.port,
                "socket_path": self.socket_path,
                "auth": self.auth or "",
                "version": 1,
            }
        path = self.kernel_state_path
        if not path.is_file():
            raise MicrokernelUnavailableError(f"kernel state file not found: {path}")
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise MicrokernelUnavailableError(f"invalid kernel state file: {exc}") from exc
        if not isinstance(info, dict):
            raise MicrokernelUnavailableError("kernel state file must contain a JSON object")
        version = info.get("version")
        if version is not None and str(version) not in ("1", "1.0"):
            raise MicrokernelUnavailableError(f"unsupported kernel protocol version: {version!r}")
        return info

    def _connect_socket(self, info: Mapping[str, Any]) -> socket.socket:
        uds_path = info.get("socket_path")
        if uds_path and hasattr(socket, "AF_UNIX"):
            sock_file = Path(str(uds_path))
            if sock_file.exists():
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.settimeout(self.timeout_s)
                try:
                    sock.connect(str(sock_file))
                    return sock
                except OSError:
                    sock.close()
                    if not info.get("port"):
                        raise

        port_raw = info.get("port")
        if port_raw is None:
            raise MicrokernelUnavailableError("no usable socket_path or port in aetheris_kernel.json")
        port = int(port_raw)
        if port <= 0:
            raise MicrokernelUnavailableError(f"invalid kernel port: {port}")
        sock = socket.create_connection((self.host, port), timeout=self.timeout_s)
        sock.settimeout(self.timeout_s)
        return sock

    def _rpc_call(self, method: str, params: Mapping[str, Any]) -> Dict[str, Any]:
        info = self._load_endpoint_info()
        self._req_counter += 1
        req_id = f"mk-{self._req_counter}-{int(time.time() * 1000)}"
        auth_token = self.auth if self.auth is not None else str(info.get("auth") or "")
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": dict(params),
            "auth": auth_token,
        }
        wire = (json.dumps(payload, separators=(",", ":"), ensure_ascii=True) + "\n").encode("utf-8")

        try:
            with self._connect_socket(info) as sock:
                sock.sendall(wire)
                raw_line = _read_line_from_socket(sock)
        except MicrokernelUnavailableError:
            raise
        except OSError as exc:
            raise MicrokernelUnavailableError(f"aetheris-kernel connection failed: {exc}") from exc

        try:
            resp = json.loads(raw_line)
        except Exception as exc:
            raise MicrokernelUnavailableError(f"invalid JSON-RPC response from kernel: {exc}") from exc
        if not isinstance(resp, dict):
            raise MicrokernelUnavailableError("JSON-RPC response must be an object")

        err = resp.get("error")
        if err is not None:
            if isinstance(err, Mapping):
                raise MicrokernelRPCError(
                    int(err.get("code", -32000)),
                    str(err.get("message", "kernel error")),
                    err.get("data"),
                )
            raise MicrokernelRPCError(-32000, str(err))

        result = resp.get("result")
        if isinstance(result, dict):
            out = dict(result)
        elif result is not None:
            out = {"result": result}
        else:
            out = {k: v for k, v in resp.items() if k not in ("jsonrpc", "id")}
        out["backend"] = "rust_kernel"
        return out

    def _get_gateway(self, domain: Optional[str]) -> DomainEnvelopeGateway:
        mode = str(domain or "auto").strip().lower() or "auto"
        gw = self._gateways.get(mode)
        if gw is None:
            gw = DomainEnvelopeGateway(domain_mode=mode)
            self._gateways[mode] = gw
        return gw

    def ping(self) -> Dict[str, Any]:
        """Check whether ``aetheris-kernel`` is alive and responsive."""
        try:
            res = self._rpc_call("ping", {})
            res.setdefault("ok", True)
            res.setdefault("alive", True)
            return res
        except MicrokernelUnavailableError as exc:
            if not self.fallback_on_unavailable:
                raise
            return {
                "ok": False,
                "alive": False,
                "backend": "python_fallback",
                "reason": str(exc),
            }

    def eval_domain(
        self,
        domain: str,
        tool_name: str,
        args: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate a tool call against a domain polytope safety envelope."""
        arg_dict = dict(args or {})
        try:
            return self._rpc_call(
                "eval_domain",
                {"domain": domain, "tool_name": tool_name, "args": arg_dict},
            )
        except MicrokernelUnavailableError:
            if not self.fallback_on_unavailable:
                raise
            res = self._get_gateway(domain).evaluate_tool_call(tool_name, arg_dict)
            res["backend"] = "python_fallback"
            return res

    def ifc_observe(
        self,
        session_id: str,
        taints: Union[Sequence[str], str, Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """Record observed taint labels (or tool observation) into the session IFC lattice."""
        if isinstance(taints, str):
            norm_taints: Any = [taints]
        elif isinstance(taints, Mapping):
            norm_taints = dict(taints)
        else:
            norm_taints = [str(t) for t in taints]

        try:
            return self._rpc_call(
                "ifc_observe",
                {"session_id": session_id, "taints": norm_taints},
            )
        except MicrokernelUnavailableError:
            if not self.fallback_on_unavailable:
                raise
            if isinstance(taints, Mapping):
                if "taints" in taints or "labels" in taints:
                    labels = taints.get("taints") if "taints" in taints else taints.get("labels")
                    res = self._ifc.add_taint(
                        session_id,
                        labels or [],
                        tool_name=str(taints.get("tool_name") or ""),
                        source=str(taints.get("source") or ""),
                    )
                else:
                    res = self._ifc.observe_post_tool(
                        session_id,
                        str(taints.get("tool_name") or ""),
                        taints.get("tool_input"),
                        taints.get("tool_output"),
                        source=str(taints.get("source") or ""),
                    )
            else:
                res = self._ifc.add_taint(session_id, norm_taints)
            res["backend"] = "python_fallback"
            return res

    def ifc_check(
        self,
        session_id: str,
        tool_name: str,
        args: Any = None,
    ) -> Dict[str, Any]:
        """Check whether ``tool_name`` + ``args`` triggers an IFC lethal-trifecta egress sink."""
        try:
            return self._rpc_call(
                "ifc_check",
                {"session_id": session_id, "tool_name": tool_name, "args": args},
            )
        except MicrokernelUnavailableError:
            if not self.fallback_on_unavailable:
                raise
            res = self._ifc.check_pre_tool(session_id, tool_name, args)
            res["backend"] = "python_fallback"
            return res

    def ifc_declassify(
        self,
        session_id: str,
        labels: Optional[Union[Sequence[str], str]] = None,
    ) -> Dict[str, Any]:
        """Declassify specific taint labels (or all labels when ``labels=None``)."""
        if labels is None:
            rpc_labels: Any = None
        elif isinstance(labels, str):
            rpc_labels = [labels]
        else:
            rpc_labels = [str(lbl) for lbl in labels]

        try:
            return self._rpc_call(
                "ifc_declassify",
                {"session_id": session_id, "labels": rpc_labels},
            )
        except MicrokernelUnavailableError:
            if not self.fallback_on_unavailable:
                raise
            res = self._ifc.declassify(session_id, labels)
            res["backend"] = "python_fallback"
            return res

    def quota_set(
        self,
        session_id: str,
        budget: Union[QuotaBudget, Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """Configure per-session resource budget in ``aetheris-kernel`` (or local fallback)."""
        qb = budget if isinstance(budget, QuotaBudget) else QuotaBudget.from_dict(budget)
        try:
            return self._rpc_call(
                "quota_set",
                {"session_id": session_id, "budget": qb.to_dict()},
            )
        except MicrokernelUnavailableError:
            if not self.fallback_on_unavailable:
                raise
            res = self._governor.set_budget(session_id, qb)
            res["backend"] = "python_fallback"
            return res

    def quota_charge(
        self,
        session_id: str,
        cpu_ms: float = 0.0,
        memory_mb: float = 0.0,
        tokens: int = 0,
        spend_usd: float = 0.0,
        elapsed_ms: Optional[float] = 0.0,
    ) -> Dict[str, Any]:
        """Charge resource usage to ``session_id`` and return preemption verdict."""
        try:
            return self._rpc_call(
                "quota_charge",
                {
                    "session_id": session_id,
                    "cpu_ms": cpu_ms,
                    "memory_mb": memory_mb,
                    "tokens": tokens,
                    "spend_usd": spend_usd,
                    "elapsed_ms": elapsed_ms,
                },
            )
        except MicrokernelUnavailableError:
            if not self.fallback_on_unavailable:
                raise
            res = self._governor.charge(
                session_id,
                cpu_ms=cpu_ms,
                memory_mb=memory_mb,
                tokens=tokens,
                spend_usd=spend_usd,
                elapsed_ms=elapsed_ms,
            )
            res["backend"] = "python_fallback"
            return res

    def verify_capability(
        self,
        token_dict: Union[Mapping[str, Any], CapabilityToken, str],
        action: Union[Mapping[str, Any], str],
        *,
        root_secret: Optional[Union[bytes, str]] = None,
    ) -> Dict[str, Any]:
        """Verify an HMAC-chained capability token and authorize ``action``."""
        if isinstance(token_dict, CapabilityToken):
            tok_payload: Any = token_dict.to_dict()
        elif isinstance(token_dict, str):
            try:
                tok_payload = json.loads(token_dict)
            except Exception:
                tok_payload = None
        elif isinstance(token_dict, Mapping):
            tok_payload = dict(token_dict)
        else:
            tok_payload = None

        action_dict: Dict[str, Any] = (
            {"tool_name": action} if isinstance(action, str) else dict(action or {})
        )
        secret = (
            root_secret
            if root_secret is not None
            else action_dict.get("root_secret")
            if action_dict.get("root_secret") is not None
            else self.root_secret
            if self.root_secret is not None
            else os.getenv("AETHERIS_CAPABILITY_SECRET", "")
        )
        rpc_params: Dict[str, Any] = {"token": tok_payload, "action": action_dict}
        if secret:
            rpc_params["root_secret"] = secret.decode("utf-8", errors="replace") if isinstance(secret, (bytes, bytearray)) else str(secret)

        try:
            return self._rpc_call("verify_capability", rpc_params)
        except MicrokernelUnavailableError:
            if not self.fallback_on_unavailable:
                raise

            if isinstance(token_dict, CapabilityToken):
                token = token_dict
            elif isinstance(tok_payload, Mapping):
                try:
                    token = CapabilityToken.from_dict(tok_payload)
                except Exception:
                    return {
                        "authorized": False,
                        "decision": "deny",
                        "reason": "malformed_capability_token",
                        "backend": "python_fallback",
                    }
            else:
                return {
                    "authorized": False,
                    "decision": "deny",
                    "reason": "malformed_capability_token",
                    "backend": "python_fallback",
                }

            physical_keys = (
                "position",
                "linear_vel_mps",
                "kinetic_energy_j",
                "contact_force_n",
                "actuator",
                "waypoints",
            )
            if "tool_name" not in action_dict and "tool" not in action_dict and any(
                k in action_dict for k in physical_keys
            ):
                res = authorize_physical_action(
                    token,
                    secret,
                    position=action_dict.get("position"),
                    linear_vel_mps=action_dict.get("linear_vel_mps"),
                    kinetic_energy_j=action_dict.get("kinetic_energy_j"),
                    contact_force_n=action_dict.get("contact_force_n"),
                    actuator=action_dict.get("actuator"),
                    now=action_dict.get("now"),
                    waypoints=action_dict.get("waypoints"),
                )
            else:
                res = verify_capability_and_authorize(
                    token,
                    secret,
                    tool_name=str(action_dict.get("tool_name") or action_dict.get("tool") or ""),
                    path=action_dict.get("path"),
                    is_write=bool(action_dict.get("is_write", False)),
                    is_shell=bool(action_dict.get("is_shell", False)),
                    secret_handle=action_dict.get("secret_handle"),
                    domain=action_dict.get("domain"),
                    now=action_dict.get("now"),
                )
            res["backend"] = "python_fallback"
            return res


__all__ = [
    "KERNEL_STATE_FILENAME",
    "MicrokernelClient",
    "MicrokernelRPCError",
    "MicrokernelUnavailableError",
]
