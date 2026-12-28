"""Opt-in mutually authenticated, simulation-only workstation transport."""

import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import secrets
import ssl
import time
from .isaac_inspection import CASES
from ..autonomy.verification import encode

LIMIT = 65536


def missing():
    names = (
        "AETHERIS_HIL_HOST",
        "AETHERIS_HIL_CA",
        "AETHERIS_HIL_CERT",
        "AETHERIS_HIL_KEY",
    )
    return [
        k
        for k in names
        if not os.getenv(k) or (k != names[0] and not Path(os.environ[k]).is_file())
    ]


def context(server):
    purpose = ssl.Purpose.CLIENT_AUTH if server else ssl.Purpose.SERVER_AUTH
    ctx = ssl.create_default_context(purpose, cafile=os.environ["AETHERIS_HIL_CA"])
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_cert_chain(os.environ["AETHERIS_HIL_CERT"], os.environ["AETHERIS_HIL_KEY"])
    return ctx


class Client:
    def __init__(self, seed, case):
        self.ctx = context(False)
        self.session = secrets.token_hex(16)
        self.manifest = self.call("start", dict(seed=seed, case=case), 120)
        self.manifest.update(
            profile="orin-isaac-hil", transport="mTLS", edge="orin-nano"
        )

    def call(self, op, data, timeout):
        conn = http.client.HTTPSConnection(
            os.environ["AETHERIS_HIL_HOST"], context=self.ctx, timeout=timeout
        )
        try:
            conn.request(
                "POST",
                "/inspection",
                body=encode(dict(session=self.session, op=op, data=data)),
            )
            response = conn.getresponse()
            raw = response.read(LIMIT + 1)
            if response.status != 200 or len(raw) > LIMIT:
                raise OSError("workstation unavailable")
            reply = json.loads(raw)
            if reply["session"] != self.session:
                raise ValueError("wrong simulation session")
            return reply["data"]
        except http.client.HTTPException as exc:
            raise OSError("incomplete workstation response") from exc
        finally:
            conn.close()

    def observe(self, request):
        from .jetson_orin_runtime import telemetry

        start = time.monotonic()
        result = self.call("observe", request, 2)
        rtt = round((time.monotonic() - start) * 1000)
        if rtt > request["expires_ms"] - request["issued_ms"]:
            raise TimeoutError("late workstation observation")
        result["transport_ms"] = rtt
        result["health"] = telemetry(rtt)
        return result

    def close(self):
        try:
            self.call("close", {}, 2)
        except OSError:
            pass


class Gateway:
    def __init__(self, factory):
        self.factory = factory
        self.active = None
        self.expires = 0

    def handle(self, session, op, data):
        if type(session) is not str or len(session) != 32:
            raise ValueError("invalid session")
        now = time.monotonic()
        if self.active and now >= self.expires:
            self.engine.close()
            self.active = None
        if op == "start" and self.active is None:
            if type(data["seed"]) is not int or data["case"] not in CASES:
                raise ValueError("invalid scenario")
            self.engine = self.factory(data["seed"], data["case"])
            self.active = session
            self.expires = time.monotonic() + 30
            self.seq = 0
            return self.engine.manifest
        if session != self.active:
            raise ValueError("invalid owner")
        if op == "close":
            self.engine.close()
            self.active = None
            return {}
        if (
            op != "observe"
            or data["seq"] != self.seq + 1
            or self.seq >= 3
            or data["epoch"] != self.engine.manifest["epoch"]
            or data["pose"] not in self.engine.manifest["views"]
        ):
            raise ValueError("invalid observation")
        self.seq += 1
        return self.engine.observe(data)


def gateway_server(address, factory):
    gateway = Gateway(factory)
    tls = context(True)

    class Server(HTTPServer):
        def get_request(self):
            sock, address = super().get_request()
            sock.settimeout(3)
            try:
                return tls.wrap_socket(sock, server_side=True), address
            except OSError:
                sock.close()
                raise

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                self.connection.settimeout(3)
                size = int(self.headers.get("Content-Length", 0))
                if self.path != "/inspection" or not 0 < size <= LIMIT:
                    raise ValueError("invalid request")
                body = json.loads(self.rfile.read(size))
                result = gateway.handle(body["session"], body["op"], body["data"])
                raw = encode(dict(session=body["session"], data=result)).encode()
                if len(raw) > LIMIT:
                    raise ValueError("frame too large")
            except (TypeError, ValueError, KeyError, OSError):
                self.send_error(400)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return Server(address, Handler)


def serve():
    from .inspection_stage import IsaacInspection

    with gateway_server(
        (os.environ["AETHERIS_HIL_BIND"], 8443), IsaacInspection
    ) as server:
        server.serve_forever()


if __name__ == "__main__":
    serve()
