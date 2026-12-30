"""OS-Level Execution Sandboxing & Domain-Allowlisted Network Proxy (stdlib-only).

Provides two defense-in-depth primitives:
  1. `build_os_sandbox_command(...)`: wraps approved shell commands with
     OS isolation backends (`srt`, Linux `bwrap` / `aetheris-gate` Landlock LSM,
     macOS `sandbox-exec` Seatbelt, Windows `aetheris-gate` Job Object + secret scrub).
  2. `DomainAllowlistProxy`: lightweight loopback HTTP / CONNECT proxy enforcing
     host-level domain allowlisting while rejecting raw IPs, loopback, and metadata URLs.
"""

from __future__ import annotations

import ipaddress
import os
import select
import shlex
import shutil
import socket
import socketserver
import sys
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Tuple, cast
from urllib.parse import urlsplit

_BLOCKED_LITERAL_HOSTS = frozenset({
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
})


class _BlockedResolvedAddressError(PermissionError):
    """Raised when DNS resolves an allowlisted host to a non-public address."""


from .net_canonical_authority import check_ip_egress_canonical, parse_ip_canonical


def _is_disallowed_ip(raw_ip: str) -> bool:
    ip = parse_ip_canonical(str(raw_ip))
    if ip is None:
        return True
    return check_ip_egress_canonical(ip, allow_loopback=False, allow_private=False) is not None


def _resolve_and_pin_public_addrs(
    host: str, port: int
) -> Sequence[Tuple[int, int, int, str, Tuple]]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not infos:
        raise OSError(f"DNS resolution returned no addresses for {host}")
    pinned = []
    for af, socktype, proto, canonname, sockaddr in infos:
        addr_ip = sockaddr[0]
        if _is_disallowed_ip(addr_ip):
            raise _BlockedResolvedAddressError(
                f"allowlisted host {host!r} resolved to disallowed address {addr_ip!r}"
            )
        pinned.append((af, socktype, proto, canonname, sockaddr))
    return pinned


def _connect_pinned_upstream(
    host: str,
    port: int,
    timeout: float,
    *,
    pinned_addrs: Sequence[tuple[int, int, int, str, tuple]] | None = None,
) -> socket.socket:
    """Connect using already-validated DNS results, or resolve and validate once."""
    pinned = pinned_addrs if pinned_addrs is not None else _resolve_and_pin_public_addrs(host, port)
    last_err: Optional[OSError] = None
    for af, socktype, proto, _canonname, sockaddr in pinned:
        sock: Optional[socket.socket] = None
        try:
            sock = socket.socket(af, socktype, proto)
            sock.settimeout(timeout)
            sock.connect(sockaddr)
            return sock
        except OSError as exc:
            last_err = exc
            if sock is not None:
                sock.close()
    if last_err is not None:
        raise last_err
    raise OSError(f"failed to connect to {host}:{port}")


def _is_domain_allowlisted(host: str, allowed_domains: Sequence[str]) -> bool:
    clean = str(host or "").strip().lower().rstrip(".")
    if not clean or clean in _BLOCKED_LITERAL_HOSTS or clean.endswith(".local"):
        return False
    try:
        ipaddress.ip_address(clean.strip("[]"))
        return False  # Never allow raw IP literals via domain allowlist
    except ValueError:
        pass
    for dom in allowed_domains:
        d = str(dom or "").strip().lower().lstrip("*.").rstrip(".")
        if d and (clean == d or clean.endswith("." + d)):
            return True
    return False


def _relay_bidirectional(
    client: socket.socket,
    upstream: socket.socket,
    timeout: float = 5.0,
    *,
    max_tx_bytes: Optional[int] = None,
    max_rx_bytes: Optional[int] = None,
    initial_tx_bytes: int = 0,
) -> Optional[str]:
    sockets = [client, upstream]
    tx_total = int(initial_tx_bytes)
    rx_total = 0
    if max_tx_bytes is not None and tx_total > int(max_tx_bytes):
        return "tx_quota_exceeded"
    try:
        while True:
            readable, _, _ = select.select(sockets, [], [], timeout)
            if not readable:
                break
            for sock in readable:
                data = sock.recv(16384)
                if not data:
                    return None
                if sock is client:
                    tx_total += len(data)
                    if max_tx_bytes is not None and tx_total > int(max_tx_bytes):
                        return "tx_quota_exceeded"
                    upstream.sendall(data)
                else:
                    rx_total += len(data)
                    if max_rx_bytes is not None and rx_total > int(max_rx_bytes):
                        return "rx_quota_exceeded"
                    client.sendall(data)
    except OSError:
        return None
    return None


def _recv_exact(sock: socket.socket, n: int, timeout: float = 5.0) -> bytes:
    prev_timeout = sock.gettimeout()
    sock.settimeout(timeout)
    buf = bytearray()
    try:
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
    except OSError:
        pass
    finally:
        try:
            sock.settimeout(prev_timeout)
        except OSError:
            pass
    return bytes(buf)


def _extract_host_port(request_line: str, headers: Dict[str, str]) -> Tuple[str, int, str]:
    parts = request_line.split()
    method = parts[0].upper() if parts else ""
    target = parts[1] if len(parts) > 1 else ""
    if method == "CONNECT":
        if ":" in target:
            h, p_str = target.rsplit(":", 1)
            try:
                return h.strip("[]"), int(p_str), method
            except ValueError:
                return h.strip("[]"), 443, method
        return target.strip("[]"), 443, method
    if target.startswith(("http://", "https://")):
        parsed = urlsplit(target)
        default_port = 443 if parsed.scheme == "https" else 80
        return str(parsed.hostname or ""), int(parsed.port or default_port), method
    host_hdr = headers.get("host", "")
    if ":" in host_hdr:
        h, p_str = host_hdr.rsplit(":", 1)
        try:
            return h.strip("[]"), int(p_str), method
        except ValueError:
            return h.strip("[]"), 80, method
    return host_hdr.strip("[]"), 80, method


class _AllowlistProxyServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        allowed_domains: Sequence[str],
        connect_timeout: float = 5.0,
        *,
        header_injector: Optional[Callable[[str, Dict[str, str]], Dict[str, str]]] = None,
        unix_socket_path: str | None = None,
        audit_callback: Callable[[dict[str, Any]], object] | None = None,
        token_id: str | None = None,
        allowed_connect_ports: Sequence[int] = (443,),
        verify_tls_sni: bool = True,
        require_tls_connect_only: bool = False,
        max_tx_bytes: int = 10 * 1024 * 1024,
        max_rx_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self.allowed_domains = tuple(str(d).strip().lower() for d in allowed_domains if str(d).strip())
        self.connect_timeout = float(connect_timeout)
        self.header_injector = header_injector
        self.audit_callback = audit_callback
        self.token_id = str(token_id or "").strip()[:128]
        self.allowed_connect_ports = tuple(int(p) for p in allowed_connect_ports)
        self.verify_tls_sni = bool(verify_tls_sni)
        self.require_tls_connect_only = bool(require_tls_connect_only)
        self.max_tx_bytes = max(1, int(max_tx_bytes))
        self.max_rx_bytes = max(1, int(max_rx_bytes))
        unix_path = os.path.abspath(unix_socket_path) if unix_socket_path else None
        self.unix_socket_path = unix_path
        if unix_path is not None:
            af_unix = getattr(socket, "AF_UNIX", None)
            if af_unix is None:
                raise RuntimeError("Unix-domain sockets are unavailable")
            if os.path.lexists(unix_path):
                raise FileExistsError(unix_path)
            if not os.path.isdir(os.path.dirname(unix_path)):
                raise FileNotFoundError(os.path.dirname(unix_path))
            self.address_family = cast(int, af_unix)
            super().__init__(cast(Any, unix_path), _AllowlistProxyHandler)
            os.chmod(unix_path, 0o600)
        else:
            super().__init__(("127.0.0.1", 0), _AllowlistProxyHandler)


def _record_proxy_decision(
    server: _AllowlistProxyServer,
    decision: str,
    reason_code: str,
    host: str,
    port: int,
) -> bool:
    event: dict[str, Any] = {
        "decision": decision,
        "reason_code": reason_code,
        "domain": str(host or "").strip().lower().rstrip("."),
        "port": int(port),
    }
    if server.token_id:
        event["token_id"] = server.token_id
    if server.audit_callback is None:
        return True
    try:
        return server.audit_callback(event) is not False
    except Exception:  # noqa: BLE001 -- audit failures must deny the proxy request
        return False


class _AllowlistProxyHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        server: _AllowlistProxyServer = self.server  # type: ignore[assignment]

        def respond(status: str, reason_code: str, body_text: str) -> None:
            body = body_text.encode("ascii", errors="replace")
            self.wfile.write(
                f"HTTP/1.1 {status}\r\n".encode("ascii")
                + b"Content-Type: text/plain\r\n"
                + f"Content-Length: {len(body)}\r\n".encode("ascii")
                + f"X-Aetheris-Reason: {reason_code}\r\n".encode("ascii")
                + b"Connection: close\r\n\r\n"
                + body
            )
            self.wfile.flush()

        try:
            raw_line_bytes = self.rfile.readline(8192)
            raw_line = raw_line_bytes.decode("latin-1", errors="replace").strip()
            if not raw_line:
                return
            headers: Dict[str, str] = {}
            header_lines = []
            header_bytes_list = [raw_line_bytes]
            for _ in range(100):
                line_b = self.rfile.readline(8192)
                if not line_b:
                    break
                header_bytes_list.append(line_b)
                if line_b in (b"\r\n", b"\n"):
                    break
                line = line_b.decode("latin-1", errors="replace")
                header_lines.append(line)
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            from .http_smuggling_oauth_and_git_shield import verify_http11_header_block

            smug = verify_http11_header_block(b"".join(header_bytes_list))
            if not smug["ok"]:
                audit_ok = _record_proxy_decision(
                    server, "deny", str(smug["reason_code"]), headers.get("host", ""), 0
                )
                respond(
                    "400 Bad Request" if audit_ok else "503 Service Unavailable",
                    str(smug["reason_code"]) if audit_ok else "audit_unavailable",
                    str(smug["reason_code"]) if audit_ok else "audit_unavailable",
                )
                return

            host, port, method = _extract_host_port(raw_line, headers)
            if not _is_domain_allowlisted(host, server.allowed_domains):
                audit_ok = _record_proxy_decision(
                    server, "deny", "domain_not_allowlisted", host, port
                )
                respond(
                    "403 Forbidden" if audit_ok else "503 Service Unavailable",
                    "domain_not_allowlisted" if audit_ok else "audit_unavailable",
                    "domain_not_allowlisted" if audit_ok else "audit_unavailable",
                )
                return

            if method == "CONNECT" and server.allowed_connect_ports and port not in server.allowed_connect_ports:
                audit_ok = _record_proxy_decision(server, "deny", "port_not_allowlisted", host, port)
                respond(
                    "403 Forbidden" if audit_ok else "503 Service Unavailable",
                    "port_not_allowlisted" if audit_ok else "audit_unavailable",
                    "port_not_allowlisted" if audit_ok else "audit_unavailable",
                )
                return

            if method != "CONNECT" and server.require_tls_connect_only:
                audit_ok = _record_proxy_decision(server, "deny", "plain_http_disallowed", host, port)
                respond(
                    "403 Forbidden" if audit_ok else "503 Service Unavailable",
                    "plain_http_disallowed" if audit_ok else "audit_unavailable",
                    "plain_http_disallowed" if audit_ok else "audit_unavailable",
                )
                return

            try:
                pinned_addrs = _resolve_and_pin_public_addrs(host, port)
            except _BlockedResolvedAddressError:
                audit_ok = _record_proxy_decision(
                    server, "deny", "blocked_resolved_address", host, port
                )
                respond(
                    "403 Forbidden" if audit_ok else "503 Service Unavailable",
                    "blocked_resolved_address" if audit_ok else "audit_unavailable",
                    "blocked_resolved_address" if audit_ok else "audit_unavailable",
                )
                return
            except OSError:
                audit_ok = _record_proxy_decision(
                    server, "deny", "dns_resolution_failed", host, port
                )
                respond(
                    "502 Bad Gateway" if audit_ok else "503 Service Unavailable",
                    "dns_resolution_failed" if audit_ok else "audit_unavailable",
                    "dns_resolution_failed" if audit_ok else "audit_unavailable",
                )
                return

            if not _record_proxy_decision(server, "allow", "domain_allowlisted", host, port):
                respond("503 Service Unavailable", "audit_unavailable", "audit_unavailable")
                return

            try:
                upstream_sock = _connect_pinned_upstream(
                    host,
                    port,
                    server.connect_timeout,
                    pinned_addrs=pinned_addrs,
                )
            except OSError:
                respond("502 Bad Gateway", "upstream_connect_failed", "upstream_connect_failed")
                return

            with upstream_sock as upstream:
                initial_tx = 0
                if method == "CONNECT":
                    self.wfile.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                    self.wfile.flush()
                    if server.verify_tls_sni:
                        from .tls_spki_and_http_sig import verify_tls_client_hello_sni

                        hdr5 = _recv_exact(self.connection, 5, timeout=server.connect_timeout)
                        if len(hdr5) < 5 or hdr5[0] != 0x16:
                            _record_proxy_decision(server, "deny", "non_tls_protocol_on_tls_port", host, port)
                            return
                        rec_len = int.from_bytes(hdr5[3:5], "big")
                        if rec_len < 4 or rec_len > 16384:
                            _record_proxy_decision(server, "deny", "malformed_tls_client_hello", host, port)
                            return
                        body_rec = _recv_exact(self.connection, rec_len, timeout=server.connect_timeout)
                        client_hello = hdr5 + body_rec
                        sni_res = verify_tls_client_hello_sni(client_hello, host)
                        if not sni_res["ok"]:
                            _record_proxy_decision(
                                server, "deny", str(sni_res["reason_code"]), host, port
                            )
                            return
                        initial_tx = len(client_hello)
                        if initial_tx > server.max_tx_bytes:
                            _record_proxy_decision(
                                server, "deny", "egress_tunnel_quota_exceeded", host, port
                            )
                            return
                        upstream.sendall(client_hello)
                else:
                    parts = raw_line.split(" ", 2)
                    req_target = parts[1] if len(parts) > 1 else "/"
                    if req_target.startswith(("http://", "https://")):
                        sp = urlsplit(req_target)
                        req_target = (sp.path or "/") + (f"?{sp.query}" if sp.query else "")
                    ver = parts[2] if len(parts) > 2 else "HTTP/1.1"
                    if server.header_injector is not None:
                        injected = server.header_injector(host, dict(headers))
                        if isinstance(injected, dict):
                            fwd_headers = [
                                f"{k}: {v}\r\n"
                                for k, v in injected.items()
                                if str(k).lower() != "proxy-connection"
                            ]
                        else:
                            fwd_headers = [
                                ln for ln in header_lines if not ln.lower().startswith("proxy-connection:")
                            ]
                    else:
                        fwd_headers = [
                            ln for ln in header_lines if not ln.lower().startswith("proxy-connection:")
                        ]
                    fwd_head = f"{method} {req_target} {ver}\r\n" + "".join(fwd_headers) + "\r\n"
                    fwd_bytes = fwd_head.encode("latin-1")
                    initial_tx = len(fwd_bytes)
                    upstream.sendall(fwd_bytes)
                breach = _relay_bidirectional(
                    self.connection,
                    upstream,
                    max_tx_bytes=server.max_tx_bytes,
                    max_rx_bytes=server.max_rx_bytes,
                    initial_tx_bytes=initial_tx,
                )
                if breach is not None:
                    _record_proxy_decision(server, "deny", "egress_tunnel_quota_exceeded", host, port)
        except Exception:
            try:
                self.wfile.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                pass


class DomainAllowlistProxy:
    """Loopback HTTP/CONNECT egress proxy restricting outbound traffic to `allowed_domains`."""

    def __init__(
        self,
        allowed_domains: Sequence[str],
        *,
        connect_timeout: float = 5.0,
        header_injector: Optional[Callable[[str, Dict[str, str]], Dict[str, str]]] = None,
        unix_socket_path: str | None = None,
        audit_callback: Callable[[dict[str, Any]], object] | None = None,
        token_id: str | None = None,
        allowed_connect_ports: Sequence[int] = (443,),
        verify_tls_sni: bool = True,
        require_tls_connect_only: bool = False,
        max_tx_bytes: int = 10 * 1024 * 1024,
        max_rx_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self.allowed_domains = tuple(str(d).strip().lower() for d in allowed_domains if str(d).strip())
        self.connect_timeout = float(connect_timeout)
        self.header_injector = header_injector
        self._unix_socket_path = str(Path(unix_socket_path).resolve()) if unix_socket_path else None
        self._audit_callback = audit_callback
        self._token_id = str(token_id or "").strip()[:128]
        self.allowed_connect_ports = tuple(int(p) for p in allowed_connect_ports)
        self.verify_tls_sni = bool(verify_tls_sni)
        self.require_tls_connect_only = bool(require_tls_connect_only)
        self.max_tx_bytes = max(1, int(max_tx_bytes))
        self.max_rx_bytes = max(1, int(max_rx_bytes))
        self._srv: Optional[_AllowlistProxyServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        if self._srv is None:
            raise RuntimeError("DomainAllowlistProxy is not running")
        if self._unix_socket_path:
            raise RuntimeError("Unix-domain proxy does not expose a TCP port")
        return int(self._srv.server_address[1])

    @property
    def unix_socket_path(self) -> str:
        if self._srv is None or not self._unix_socket_path:
            raise RuntimeError("DomainAllowlistProxy is not running on a Unix socket")
        return self._unix_socket_path

    @property
    def proxy_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def env_overrides(self) -> Dict[str, str]:
        url = self.proxy_url
        return {"HTTP_PROXY": url, "HTTPS_PROXY": url, "ALL_PROXY": url, "NO_PROXY": ""}

    def start(self) -> "DomainAllowlistProxy":
        if self._srv is None:
            self._srv = _AllowlistProxyServer(
                self.allowed_domains,
                connect_timeout=self.connect_timeout,
                header_injector=self.header_injector,
                unix_socket_path=self._unix_socket_path,
                audit_callback=self._audit_callback,
                token_id=self._token_id,
                allowed_connect_ports=self.allowed_connect_ports,
                verify_tls_sni=self.verify_tls_sni,
                require_tls_connect_only=self.require_tls_connect_only,
                max_tx_bytes=self.max_tx_bytes,
                max_rx_bytes=self.max_rx_bytes,
            )
            self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        if self._srv is not None:
            try:
                self._srv.shutdown()
                self._srv.server_close()
            except OSError:
                pass
            self._srv = None
        if self._unix_socket_path and os.path.lexists(self._unix_socket_path):
            try:
                os.unlink(self._unix_socket_path)
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def __enter__(self) -> "DomainAllowlistProxy":
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()


def _find_native_rust_binary(bin_stem: str) -> Optional[str]:
    """Locate a native Rust binary (`aetheris-gate`, `aetheris-kernel`, ...) on PATH, `_bin/`, or repo build dir."""
    try:
        on_path = shutil.which(bin_stem)
    except (AttributeError, OSError):
        on_path = None
    if on_path:
        return on_path
    exe_name = f"{bin_stem}.exe" if os.name == "nt" else bin_stem
    pkg_bin = Path(__file__).resolve().parents[1] / "_bin" / exe_name
    if pkg_bin.is_file():
        return str(pkg_bin)
    repo_bin = Path(__file__).resolve().parents[2] / "rust" / "aetheris-gate" / "target" / "release" / exe_name
    if repo_bin.is_file():
        return str(repo_bin)
    return None


def find_aetheris_gate_binary() -> Optional[str]:
    """Locate the native `aetheris-gate` Rust binary on PATH or in the repo build directory."""
    return _find_native_rust_binary("aetheris-gate")


def find_aetheris_kernel_binary() -> Optional[str]:
    """Locate the native `aetheris-kernel` Rust daemon binary on PATH, `_bin/`, or target/release."""
    return _find_native_rust_binary("aetheris-kernel")


def _win_quote(tok: str) -> str:
    s = str(tok).replace("\r", " ").replace("\n", " ")
    if not s or any(ch in s for ch in (' ', '\t', '"', '&', '|', '<', '>', '^', '%')):
        return '"' + s.replace('"', '""') + '"'
    return s


DEFAULT_MAX_PROCS = 512


class SandboxUnavailableError(PermissionError):
    """Raised when a required OS sandbox backend or limit helper is unavailable."""


def _parse_optional_pos_int(raw: Optional[str], *, default: Optional[int] = None, zero_disables: bool = False) -> Optional[int]:
    if raw is None or str(raw).strip() == "":
        return default
    try:
        val = int(str(raw).strip())
    except ValueError:
        return default
    if zero_disables and val == 0:
        return None
    return val if val > 0 else default


def sandbox_limits_from_env() -> Dict[str, Optional[int]]:
    """Read OS sandbox resource limits from environment variables."""
    return {
        "max_procs": _parse_optional_pos_int(
            os.getenv("AETHERIS_SANDBOX_MAX_PROCS"),
            default=DEFAULT_MAX_PROCS,
            zero_disables=True,
        ),
        "max_mem_mb": _parse_optional_pos_int(
            os.getenv("AETHERIS_SANDBOX_MAX_MEM_MB"),
            default=None,
        ),
        "max_cpu_s": _parse_optional_pos_int(
            os.getenv("AETHERIS_SANDBOX_MAX_CPU_S"),
            default=None,
        ),
    }


def resolve_sandbox_backend(
    sandbox_mode: str = "none",
    *,
    gate_bin: Optional[str] = None,
    platform: Optional[str] = None,
) -> Optional[str]:
    """Resolve `sandbox_mode` to an actually available backend name, or `None`."""
    mode = str(sandbox_mode or "none").strip().lower()
    if mode in {"", "none", "off", "false"}:
        return None
    plat = str(platform or sys.platform).strip().lower()
    if mode == "auto":
        if shutil.which("srt"):
            return "srt"
        if plat.startswith("linux") and shutil.which("bwrap"):
            return "bwrap"
        if plat == "darwin" and shutil.which("sandbox-exec"):
            return "seatbelt"
        if (gate_bin or find_aetheris_gate_binary()) is not None:
            return "aetheris-gate"
        return None
    if mode == "srt":
        return "srt" if shutil.which("srt") else None
    if mode == "bwrap":
        if not plat.startswith("linux"):
            return None
        return "bwrap" if shutil.which("bwrap") else None
    if mode == "seatbelt":
        if plat != "darwin":
            return None
        return "seatbelt" if shutil.which("sandbox-exec") else None
    if mode in {"aetheris-gate", "landlock", "job"}:
        return "aetheris-gate" if (gate_bin or find_aetheris_gate_binary()) is not None else None
    return None


def windows_appcontainer_supported() -> bool:
    """Honest runtime probe for Windows userenv.dll AppContainer support."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        userenv = ctypes.WinDLL("userenv.dll")
        return hasattr(userenv, "CreateAppContainerProfile")
    except OSError:
        return False


def sandbox_capabilities(
    backend: Optional[str],
    *,
    deny_net: bool = False,
    seccomp_profile: Optional[str] = None,
    unshare: bool = False,
    limits_applied: bool = False,
    win_appcontainer: bool = False,
    platform: Optional[str] = None,
) -> FrozenSet[str]:
    """Single source of truth for OS sandbox capabilities enforced by `backend`."""
    plat = str(platform or sys.platform).strip().lower()
    b = str(backend or "").strip().lower()
    if b in {"landlock", "job"}:
        b = "aetheris-gate"
    if b == "bwrap":
        caps = {"filesystem_containment", "user_namespace", "ipc_restriction"}
        if limits_applied:
            caps.add("process_restriction")
        if deny_net:
            caps.add("network_denial")
        # Bubblewrap itself does not install seccomp or Landlock filters here.
        return frozenset(caps)
    if b == "seatbelt":
        caps = {"filesystem_containment"}
        if deny_net:
            caps.add("network_denial")
        return frozenset(caps)
    if b == "srt":
        return frozenset({"filesystem_containment"})
    if b == "aetheris-gate":
        if plat.startswith("linux"):
            caps = {"landlock", "filesystem_containment"}
            if deny_net:
                caps.add("network_denial")
            if seccomp_profile:
                caps.add("seccomp")
            if unshare:
                caps.add("user_namespace")
            return frozenset(caps)
        if plat == "win32":
            # rust/aetheris-gate/src/sandbox.rs on Windows enforces a Job Object by default
            # (kill-on-close, active process limit, optional memory/CPU caps). LowBox AppContainer
            # token isolation is only declared when explicitly requested and verified available.
            caps = {"job_object", "process_restriction"}
            if win_appcontainer and windows_appcontainer_supported():
                caps.add("appcontainer_probe_ok")
                if deny_net:
                    caps.add("appcontainer_net_cap_omitted")
            return frozenset(caps)
        return frozenset()
    return frozenset()


def build_os_sandbox_command(
    raw_cmd: str,
    sandbox_mode: str = "none",
    project_dir: Optional[str] = None,
    *,
    deny_net: bool = False,
    strip_secrets: bool = True,
    gate_bin: Optional[str] = None,
    seccomp_profile: Optional[str] = None,
    max_mem_mb: Optional[int] = None,
    max_cpu_pct: Optional[int] = None,
    max_procs: Optional[int] = None,
    max_cpu_s: Optional[int] = None,
    allow_domains: Optional[Sequence[str]] = None,
    proxy_socket_dir: str | None = None,
    unshare: bool = False,
    harden_workspace_carveouts: bool = False,
    profile: str = "strict",
    require_kernel_sandbox: bool = False,
    writable_globs: Sequence[str] = (),
) -> Optional[str]:
    """Wrap an allowed shell command with OS sandboxing (`srt`, `bwrap`, `seatbelt`, `aetheris-gate`)."""
    backend = resolve_sandbox_backend(sandbox_mode, gate_bin=gate_bin)
    carveouts: Optional[dict[str, Any]] = None
    if harden_workspace_carveouts:
        from .os_capability_boundary_and_toctou_guard import compile_capability_kernel_carveouts

        carveouts = compile_capability_kernel_carveouts(
            str(Path(project_dir or os.getcwd()).resolve()),
            profile=profile,
            writable_globs=writable_globs,
            require_kernel_sandbox=require_kernel_sandbox,
            resolved_backend=backend,
        )
        if not carveouts.get("ok"):
            return None
    if backend is None:
        return None
    clean_domains = tuple(str(d).strip() for d in (allow_domains or ()) if str(d).strip())
    if clean_domains and not proxy_socket_dir and not deny_net:
        # A domain list forwarded as environment/CLI metadata is not egress enforcement.
        return None
    if proxy_socket_dir and (backend != "bwrap" or not deny_net or not clean_domains):
        return None
    if proxy_socket_dir and not Path(proxy_socket_dir).is_dir():
        return None
    resolved_gate: Optional[str] = None
    if backend == "aetheris-gate":
        resolved_gate = gate_bin or find_aetheris_gate_binary()

    if backend == "srt":
        if deny_net:
            # Cannot prove `srt` enforces network denial with this invocation config; fail closed.
            return None
        return f"srt -- /bin/sh -c {shlex.quote(raw_cmd)}"

    proj = str(Path(project_dir or os.getcwd()).resolve())
    quoted_cmd = shlex.quote(raw_cmd)
    if backend == "bwrap":
        limit_flags = []
        if max_procs is not None and int(max_procs) > 0:
            n = int(max_procs)
            limit_flags.append(f"--nproc={n}:{n}")
        if max_mem_mb is not None and int(max_mem_mb) > 0:
            mem_bytes = int(max_mem_mb) * 1024 * 1024
            limit_flags.append(f"--as={mem_bytes}:{mem_bytes}")
        if max_cpu_s is not None and int(max_cpu_s) > 0:
            cpu_s = int(max_cpu_s)
            limit_flags.append(f"--cpu={cpu_s}:{cpu_s}")
        runtime_socket_flags: list[str] = []
        if proxy_socket_dir:
            runtime_socket_flags.extend(["--tmpfs", "/run"])
            var_run = Path("/var/run")
            if var_run.exists() and not var_run.is_symlink():
                runtime_socket_flags.extend(["--tmpfs", "/var/run"])
        argv = []
        if limit_flags:
            prlimit_bin = shutil.which("prlimit")
            if not prlimit_bin:
                return None
            argv.extend([prlimit_bin, *limit_flags, "--"])
        extra_carveout_args = list(carveouts.get("bwrap_extra_args") or ()) if carveouts else []
        argv.extend([
            "bwrap",
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            *runtime_socket_flags,
            "--tmpfs", "/tmp",
            "--bind", proj, proj,
            *extra_carveout_args,
            "--chdir", proj,
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            *(["--unshare-net"] if deny_net else []),
            *(
                ["--ro-bind", str(Path(proxy_socket_dir).resolve()), "/tmp/aetheris-egress"]
                if proxy_socket_dir
                else []
            ),
            "--die-with-parent",
            "--new-session",
            "--", "/bin/sh", "-c", raw_cmd,
        ])
        return " ".join(shlex.quote(tok) for tok in argv)
    if backend == "seatbelt":
        sbpl_proj = proj.replace("\\", "\\\\").replace('"', '\\"')
        net_clause = "(deny network*)" if deny_net else ""
        trailing_carveouts = str(carveouts.get("seatbelt_trailing_rules") or "") if carveouts else ""
        profile = (
            "(version 1)(allow default)"
            f"{net_clause}"
            '(deny file-write* (subpath "/"))'
            f'(allow file-write* (subpath "{sbpl_proj}") (subpath "/tmp") (subpath "/private/tmp") (subpath "/private/var/folders"))'
            f"{trailing_carveouts}"
        )
        return f"sandbox-exec -p {shlex.quote(profile)} /bin/sh -c {quoted_cmd}"
    if backend == "aetheris-gate":
        if resolved_gate is None:
            return None
        flags = ["--cwd", proj, "--rw", proj]
        if strip_secrets:
            flags.append("--strip-secrets")
        if deny_net:
            flags.append("--deny-net")
        if seccomp_profile:
            clean_prof = str(seccomp_profile).strip().lower()
            if clean_prof:
                flags.extend(["--seccomp-profile", clean_prof])
        if max_mem_mb is not None and int(max_mem_mb) > 0:
            flags.extend(["--max-mem-mb", str(int(max_mem_mb))])
        if max_cpu_pct is not None and 1 <= int(max_cpu_pct) <= 100:
            flags.extend(["--max-cpu-pct", str(int(max_cpu_pct))])
        if allow_domains:
            for dom in allow_domains:
                clean_dom = str(dom or "").strip().lower()
                if clean_dom:
                    flags.extend(["--allow-domain", clean_dom])
        if unshare:
            flags.append("--unshare")
        if sys.platform == "win32":
            q_parts = [_win_quote(resolved_gate), "sandbox", *(_win_quote(f) for f in flags), "--", "cmd.exe", "/d", "/s", "/c", _win_quote(raw_cmd)]
            return " ".join(q_parts)
        q_parts = [shlex.quote(resolved_gate), "sandbox", *(shlex.quote(f) for f in flags), "--", "/bin/sh", "-c", quoted_cmd]
        return " ".join(q_parts)
    return None


def build_bridged_egress_command(
    command: Sequence[str],
    *,
    workspace_dir: str,
    proxy_socket_path: str,
    deny_direct_net: bool = True,
    extra_ro_paths: Sequence[str] = (),
    platform: Optional[str] = None,
) -> Optional[List[str]]:
    """Build a Linux `bwrap --unshare-net` command bridging only `proxy_socket_path`.

    Returns ``None`` (fail-closed) when running on a non-Linux platform or when
    ``bwrap`` is unavailable.
    """
    plat = str(platform or sys.platform).strip().lower()
    if not plat.startswith("linux") or not shutil.which("bwrap"):
        return None
    if not command or not proxy_socket_path:
        return None
    ws = str(Path(workspace_dir).resolve())
    sock = str(Path(proxy_socket_path).resolve())
    argv: List[str] = [
        "bwrap",
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
        "--bind", ws, ws,
        "--chdir", ws,
    ]
    for ro in extra_ro_paths:
        ro_p = str(Path(ro).resolve())
        argv.extend(["--ro-bind", ro_p, ro_p])
    argv.extend([
        "--bind", sock, "/run/aetheris-egress.sock",
        "--setenv", "AETHERIS_EGRESS_UDS", "/run/aetheris-egress.sock",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
    ])
    if deny_direct_net:
        argv.append("--unshare-net")
    argv.extend([
        "--die-with-parent",
        "--new-session",
        "--",
        *[str(tok) for tok in command],
    ])
    return argv
