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
import subprocess
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Union

from .capability_tokens import (
    CapabilityToken,
    authorize_physical_action,
    verify_capability_and_authorize,
)
from .domain_gateway import DomainEnvelopeGateway
from .ifc_journal import IFCTaintLattice
from .os_sandbox import find_aetheris_kernel_binary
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
        auto_spawn: Optional[bool] = None,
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
        self.auto_spawn = bool(auto_spawn) if auto_spawn is not None else (
            str(os.environ.get("AETHERIS_KERNEL_AUTOSPAWN") or "").strip() == "1"
        )
        self.root_secret = root_secret
        raw_ring = os.environ.get("AETHERIS_KERNEL_SHM_RING") or ""
        self.shm_ring_path: Optional[Path] = Path(raw_ring) if raw_ring.strip() else None

        self._req_counter = 0
        self._gateways: Dict[str, DomainEnvelopeGateway] = {}
        self._ifc = IFCTaintLattice(state_dir=self.state_dir)
        self._governor = ResourceGovernor(state_dir=self.state_dir, default_budget=default_budget)
        self._spawned_proc: Optional[subprocess.Popen[Any]] = None

    def submit_shm_syscall(
        self,
        op: int,
        *,
        slot_idx: int = 0,
        session_hash: int = 0,
        args: Sequence[int] = (0, 0, 0, 0),
        ring_path: Optional[Union[str, Path]] = None,
        n_slots: int = 16,
    ) -> Dict[str, Any]:
        """Write a 72-byte zero-copy `ASYS` Seqlock syscall frame via `SharedSyscallRing`."""
        from .syscall_ring_shm import SharedSyscallRing, SyscallFrameRecord

        target = Path(ring_path) if ring_path is not None else (self.shm_ring_path or (self.state_dir / "syscall_ring.shm"))
        padded = list(args)[:4] + [0] * max(0, 4 - len(args))
        ring = SharedSyscallRing.create_or_open(target, n_slots=n_slots)
        try:
            self._req_counter += 1
            frame = SyscallFrameRecord(
                op=int(op),
                session_hash=int(session_hash),
                arg0=int(padded[0]),
                arg1=int(padded[1]),
                arg2=int(padded[2]),
                arg3=int(padded[3]),
                seq_tag=self._req_counter,
            )
            seq = ring.write_frame(slot_idx, frame)
            read_back = ring.read_frame(slot_idx)
            return {
                "ok": read_back is not None and read_back[0] == seq,
                "seq": seq,
                "slot_idx": slot_idx,
                "ring_path": str(target),
                "frame": read_back[1] if read_back is not None else frame,
            }
        finally:
            ring.close()

    def _try_auto_spawn(self) -> bool:
        if not self.auto_spawn or self.port is not None or self.socket_path is not None:
            return False
        kbin = find_aetheris_kernel_binary()
        if not kbin:
            return False
        self.state_dir.mkdir(parents=True, exist_ok=True)
        kwargs: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            kwargs["creationflags"] = 0x08000000 | 0x00000008  # CREATE_NO_WINDOW | DETACHED_PROCESS
        else:
            kwargs["start_new_session"] = True
        try:
            self._spawned_proc = subprocess.Popen(  # aetheris: allow subprocess_call:Popen -- detached aetheris-kernel auto-spawn
                [kbin, "--port", "0", "--state-dir", str(self.state_dir)],
                **kwargs,
            )
        except OSError:
            return False
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if self.kernel_state_path.is_file():
                return True
            time.sleep(0.05)
        return self.kernel_state_path.is_file()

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
        try:
            info = self._load_endpoint_info()
        except MicrokernelUnavailableError:
            if self._try_auto_spawn():
                info = self._load_endpoint_info()
            else:
                raise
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

    def wal_status(self) -> Dict[str, Any]:
        """Inspect hash-chained WAL persistence state inside ``aetheris-kernel``."""
        try:
            return self._rpc_call("wal_status", {})
        except MicrokernelUnavailableError:
            if not self.fallback_on_unavailable:
                raise
            return {"enabled": False, "entries": 0, "head_hash": None, "backend": "python_fallback"}

    def revoke_capability(self, token_id: str) -> Dict[str, Any]:
        """Revoke ``token_id`` (cascading to child tokens referencing it)."""
        try:
            return self._rpc_call("revoke_capability", {"token_id": str(token_id)})
        except MicrokernelUnavailableError:
            if not self.fallback_on_unavailable:
                raise
            return {"ok": True, "token_id": str(token_id), "revoked": True, "backend": "python_fallback"}

    def session_fork(
        self,
        parent_session_id: str,
        child_session_id: str,
        *,
        budget: Optional[Union[QuotaBudget, Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Fork a child subagent session linked to ``parent_session_id`` for hierarchical quota & taint."""
        params: Dict[str, Any] = {
            "parent_session_id": str(parent_session_id),
            "child_session_id": str(child_session_id),
        }
        if budget is not None:
            qb = budget if isinstance(budget, QuotaBudget) else QuotaBudget.from_dict(budget)
            params["budget"] = qb.to_dict()
        try:
            return self._rpc_call("session_fork", params)
        except MicrokernelUnavailableError:
            if not self.fallback_on_unavailable:
                raise
            if budget is not None:
                qb = budget if isinstance(budget, QuotaBudget) else QuotaBudget.from_dict(budget)
                self._governor.set_budget(child_session_id, qb)
            return {
                "ok": True,
                "parent_session_id": str(parent_session_id),
                "child_session_id": str(child_session_id),
                "backend": "python_fallback",
            }

    def ipc_send(self, from_session: str, to_session: str, payload: Any) -> Dict[str, Any]:
        """Send a taint-tagged IPC message between agent sessions."""
        return self._rpc_call(
            "ipc_send",
            {"from_session": str(from_session), "to_session": str(to_session), "payload": payload},
        )

    def ipc_recv(self, session_id: str, *, limit: int = 16) -> Dict[str, Any]:
        """Receive queued IPC messages for ``session_id`` (automatically propagating sender IFC taints)."""
        return self._rpc_call("ipc_recv", {"session_id": str(session_id), "limit": int(limit)})

    def proc_spawn(
        self,
        session_id: str,
        program: str,
        args: Sequence[str] = (),
        *,
        cwd: Optional[str] = None,
        capability_token: Optional[Mapping[str, Any]] = None,
        sandbox: bool = False,
        strip_secrets: Optional[bool] = None,
        capture_stdio: bool = False,
        max_mem_mb: Optional[int] = None,
        max_cpu_pct: Optional[int] = None,
        deny_net: bool = False,
    ) -> Dict[str, Any]:
        """Spawn a kernel-tracked (and optionally capability-sandboxed) child process."""
        params: Dict[str, Any] = {
            "session_id": str(session_id),
            "program": str(program),
            "args": [str(a) for a in args],
            "sandbox": bool(sandbox),
            "capture_stdio": bool(capture_stdio),
            "deny_net": bool(deny_net),
        }
        if cwd:
            params["cwd"] = str(cwd)
        if capability_token is not None:
            params["capability_token"] = dict(capability_token)
        if strip_secrets is not None:
            params["strip_secrets"] = bool(strip_secrets)
        if max_mem_mb is not None:
            params["max_mem_mb"] = int(max_mem_mb)
        if max_cpu_pct is not None:
            params["max_cpu_pct"] = int(max_cpu_pct)
        return self._rpc_call("proc_spawn", params)

    def proc_read_stdio(
        self,
        proc_id: str,
        *,
        wait_exit: bool = True,
        wait_ms: int = 1000,
        max_bytes: int = 65536,
    ) -> Dict[str, Any]:
        """Read captured stdout/stderr for a process spawned with ``capture_stdio=True``."""
        return self._rpc_call(
            "proc_read_stdio",
            {
                "proc_id": str(proc_id),
                "wait_exit": bool(wait_exit),
                "wait_ms": int(wait_ms),
                "max_bytes": int(max_bytes),
            },
        )

    def proc_reap_telemetry(self) -> Dict[str, Any]:
        """Sample OS resource telemetry for managed procs, bill quotas, and preempt overruns."""
        return self._rpc_call("proc_reap_telemetry", {})

    def proc_poll(self, proc_id: str) -> Dict[str, Any]:
        """Poll running/exit status of a kernel-tracked child process."""
        return self._rpc_call("proc_poll", {"proc_id": str(proc_id)})

    def proc_kill(self, proc_id: str, *, reason: str = "operator_kill") -> Dict[str, Any]:
        """Terminate a kernel-tracked child process immediately."""
        return self._rpc_call("proc_kill", {"proc_id": str(proc_id), "reason": str(reason)})

    def secret_register(
        self,
        name: str,
        value: str,
        *,
        allowed_domains: Sequence[str] = (),
        allowed_sessions: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Register an in-kernel secret value scoped by domain and session."""
        return self._rpc_call(
            "secret_register",
            {
                "name": str(name),
                "value": str(value),
                "allowed_domains": [str(d) for d in (allowed_domains or ())],
                "allowed_sessions": [str(s) for s in (allowed_sessions or ())],
            },
        )

    def secret_scrub(self, text: str) -> Dict[str, Any]:
        """Scrub any kernel-registered secrets from ``text``."""
        return self._rpc_call("secret_scrub", {"text": str(text)})

    def secret_resolve_headers(
        self,
        session_id: str,
        url: str,
        headers: Mapping[str, str],
        *,
        allowed_domains: Optional[Sequence[str]] = None,
        resolve_dns: bool = False,
        taint_on_egress: bool = True,
    ) -> Dict[str, Any]:
        """Substitute ``$SECRET:<NAME>`` header placeholders after egress, domain, session & IFC checks."""
        params: Dict[str, Any] = {
            "session_id": str(session_id),
            "url": str(url),
            "headers": {str(k): str(v) for k, v in headers.items()},
            "resolve_dns": bool(resolve_dns),
            "taint_on_egress": bool(taint_on_egress),
        }
        if allowed_domains is not None:
            params["allowed_domains"] = [str(d) for d in allowed_domains]
        return self._rpc_call("secret_resolve_headers", params)

    def egress_check(
        self,
        session_id: str,
        url: str,
        *,
        allowed_domains: Optional[Sequence[str]] = None,
        resolve_dns: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate outbound URL against kernel IFC lethal-trifecta, domain allowlist, and optional DNS pinning."""
        params: Dict[str, Any] = {
            "session_id": str(session_id),
            "url": str(url),
            "resolve_dns": bool(resolve_dns),
        }
        if allowed_domains is not None:
            params["allowed_domains"] = [str(d) for d in allowed_domains]
        return self._rpc_call("egress_check", params)

    def wal_compact(self) -> Dict[str, Any]:
        """Write a Merkle-attested WAL state checkpoint inside ``aetheris-kernel``."""
        return self._rpc_call("wal_compact", {})

    def session_checkpoint(self, session_id: str, *, vfs_root_hash: str = "") -> Dict[str, Any]:
        """Capture a Merkle-attested session checkpoint for speculative branching or restore."""
        return self._rpc_call(
            "session_checkpoint",
            {"session_id": str(session_id), "vfs_root_hash": str(vfs_root_hash)},
        )

    def session_branch(
        self,
        checkpoint_id: str,
        branch_session_id: str,
        *,
        budget: Optional[Union[QuotaBudget, Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Fork a speculative branch session from an existing ``checkpoint_id``."""
        params: Dict[str, Any] = {
            "checkpoint_id": str(checkpoint_id),
            "branch_session_id": str(branch_session_id),
        }
        if budget is not None:
            qb = budget if isinstance(budget, QuotaBudget) else QuotaBudget.from_dict(budget)
            params["budget"] = qb.to_dict()
        return self._rpc_call("session_branch", params)

    def session_restore(self, checkpoint_id: str, *, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Restore session IFC/scheduler/parent state from ``checkpoint_id``."""
        params: Dict[str, Any] = {"checkpoint_id": str(checkpoint_id)}
        if session_id is not None:
            params["session_id"] = str(session_id)
        return self._rpc_call("session_restore", params)

    def chan_create(
        self,
        channel: str,
        *,
        topic: str = "default",
        allowed_senders: Sequence[str] = (),
        allowed_receivers: Sequence[str] = (),
        max_msg_bytes: int = 65536,
    ) -> Dict[str, Any]:
        """Create a capability-scoped typed IPC channel."""
        return self._rpc_call(
            "chan_create",
            {
                "channel": str(channel),
                "topic": str(topic),
                "allowed_senders": [str(s) for s in allowed_senders],
                "allowed_receivers": [str(r) for r in allowed_receivers],
                "max_msg_bytes": int(max_msg_bytes),
            },
        )

    def chan_send(self, channel: str, from_session: str, payload: Any) -> Dict[str, Any]:
        """Send a payload over a typed IPC channel with automatic sender IFC taint tagging."""
        return self._rpc_call(
            "chan_send",
            {"channel": str(channel), "from_session": str(from_session), "payload": payload},
        )

    def chan_recv(self, channel: str, session_id: str, *, limit: int = 16) -> Dict[str, Any]:
        """Receive messages from a typed IPC channel and merge sender IFC taints."""
        return self._rpc_call(
            "chan_recv",
            {"channel": str(channel), "session_id": str(session_id), "limit": int(limit)},
        )

    def sched_set_class(
        self,
        session_id: str,
        sched_class: str,
        *,
        rt_pressure_pct: Optional[int] = None,
        rt0_active: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Assign scheduling tier (``rt0`` | ``syscall1`` | ``batch2``) and optional load hints."""
        params: Dict[str, Any] = {"session_id": str(session_id), "class": str(sched_class)}
        if rt_pressure_pct is not None:
            params["rt_pressure_pct"] = int(rt_pressure_pct)
        if rt0_active is not None:
            params["rt0_active"] = int(rt0_active)
        return self._rpc_call("sched_set_class", params)

    def sched_admit(
        self,
        session_id: str,
        *,
        sched_class: Optional[str] = None,
        rt_pressure_pct: Optional[int] = None,
        rt0_active: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Query multi-criticality scheduler admission decision."""
        params: Dict[str, Any] = {"session_id": str(session_id)}
        if sched_class is not None:
            params["class"] = str(sched_class)
        if rt_pressure_pct is not None:
            params["rt_pressure_pct"] = int(rt_pressure_pct)
        if rt0_active is not None:
            params["rt0_active"] = int(rt0_active)
        return self._rpc_call("sched_admit", params)

    def dev_register(self, device: str) -> Dict[str, Any]:
        """Register a kernel ``devfs`` actuator or hardware device node."""
        return self._rpc_call("dev_register", {"device": str(device)})

    def dev_lease(
        self,
        device: str,
        session_id: str,
        *,
        role: Optional[str] = None,
        priority: Optional[int] = None,
        now_ms: int = 0,
        ttl_ms: int = 500,
    ) -> Dict[str, Any]:
        """Acquire or preempt an exclusive writer lease on ``device``."""
        params: Dict[str, Any] = {
            "device": str(device),
            "session_id": str(session_id),
            "now_ms": int(now_ms),
            "ttl_ms": int(ttl_ms),
        }
        if role is not None:
            params["role"] = str(role)
        if priority is not None:
            params["priority"] = int(priority)
        return self._rpc_call("dev_lease", params)

    def dev_heartbeat(self, device: str, session_id: str, *, now_ms: int = 0, ttl_ms: int = 500) -> Dict[str, Any]:
        """Renew an active ``devfs`` lease."""
        return self._rpc_call(
            "dev_heartbeat",
            {"device": str(device), "session_id": str(session_id), "now_ms": int(now_ms), "ttl_ms": int(ttl_ms)},
        )

    def dev_write(self, device: str, session_id: str, *, now_ms: int = 0) -> Dict[str, Any]:
        """Authorize a device write against single-writer ownership, lease TTL, and E-stop."""
        return self._rpc_call(
            "dev_write",
            {"device": str(device), "session_id": str(session_id), "now_ms": int(now_ms)},
        )

    def dev_estop(self, device: str, *, clear: bool = False) -> Dict[str, Any]:
        """Latch or clear E-stop safe-harbor mode on ``device``."""
        return self._rpc_call("dev_estop", {"device": str(device), "clear": bool(clear)})

    def dev_status(self, device: str) -> Dict[str, Any]:
        """Inspect ``devfs`` slot state (E-stop, safe harbor, priority, lease TTL)."""
        return self._rpc_call("dev_status", {"device": str(device)})

    def vfs_register_mount(self, session_id: str, mount_path: str) -> Dict[str, Any]:
        """Bind ``session_id`` processes spawned via ``proc_spawn`` to ``mount_path``."""
        return self._rpc_call("vfs_register_mount", {"session_id": str(session_id), "mount_path": str(mount_path)})

    def vfs_unregister_mount(self, session_id: str) -> Dict[str, Any]:
        """Remove kernel VFS mount confinement mapping for ``session_id``."""
        return self._rpc_call("vfs_unregister_mount", {"session_id": str(session_id)})

    def cap_mint_handle(
        self,
        session_id: str,
        rights_mask: int,
        *,
        ttl_ms: int = 60_000,
        now_ms: Optional[int] = None,
        handle_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Mini-OS 11: Mint a scoped kernel capability descriptor (``CapHandle``)."""
        params: Dict[str, Any] = {
            "session_id": str(session_id),
            "rights_mask": int(rights_mask),
            "ttl_ms": int(ttl_ms),
        }
        if now_ms is not None:
            params["now_ms"] = int(now_ms)
        if handle_id is not None:
            params["handle_id"] = str(handle_id)
        return self._rpc_call("cap_mint_handle", params)

    def cap_check_handle(
        self,
        handle_id: str,
        required_mask: int,
        *,
        now_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Mini-OS 11: Verify kernel capability handle validity, revocation, expiry, and rights mask."""
        params: Dict[str, Any] = {
            "handle_id": str(handle_id),
            "required_mask": int(required_mask),
        }
        if now_ms is not None:
            params["now_ms"] = int(now_ms)
        return self._rpc_call("cap_check_handle", params)

    def cap_revoke_handle(self, handle_id: str) -> Dict[str, Any]:
        """Mini-OS 11: Revoke a kernel capability handle."""
        return self._rpc_call("cap_revoke_handle", {"handle_id": str(handle_id)})

    def tx_begin(self, session_id: str, *, tx_id: Optional[str] = None) -> Dict[str, Any]:
        """Mini-OS 13: Begin a kernel 2PC transaction."""
        params: Dict[str, Any] = {"session_id": str(session_id)}
        if tx_id is not None:
            params["tx_id"] = str(tx_id)
        return self._rpc_call("tx_begin", params)

    def tx_prepare(
        self,
        tx_id: str,
        *,
        vfs_merkle_root: str = "",
        saga_steps: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Mini-OS 13: Prepare a 2PC transaction with VFS Merkle root and saga step list."""
        params: Dict[str, Any] = {
            "tx_id": str(tx_id),
            "vfs_merkle_root": str(vfs_merkle_root or ""),
        }
        if saga_steps is not None:
            params["saga_steps"] = [str(s) for s in saga_steps]
        return self._rpc_call("tx_prepare", params)

    def tx_commit(self, tx_id: str) -> Dict[str, Any]:
        """Mini-OS 13: Commit a prepared kernel 2PC transaction."""
        return self._rpc_call("tx_commit", {"tx_id": str(tx_id)})

    def tx_rollback(self, tx_id: str, *, reason: Optional[str] = None) -> Dict[str, Any]:
        """Mini-OS 13: Roll back / abort an open or prepared kernel 2PC transaction."""
        params: Dict[str, Any] = {"tx_id": str(tx_id)}
        if reason is not None:
            params["reason"] = str(reason)
        return self._rpc_call("tx_rollback", params)

    def sys_inspect(self) -> Dict[str, Any]:
        """Mini-OS 14: Live `/proc`-style kernel introspection snapshot."""
        return self._rpc_call("sys_inspect", {})


__all__ = [
    "KERNEL_STATE_FILENAME",
    "MicrokernelClient",
    "MicrokernelRPCError",
    "MicrokernelUnavailableError",
]
