"""Bind the final request. Transport success alone cannot settle an operation."""

import time
import json
from dataclasses import dataclass
from .verification import digest, encode


@dataclass(frozen=True)
class Dispatch:
    store: object
    mission: str
    grant_id: str
    identity: object
    slot: str
    sources: tuple
    pin: str

    def request(self, tool, target, payload):
        grant = self.identity
        return dict(
            tenant=grant.tenant,
            subject=grant.subject,
            audience=grant.audience,
            revision=grant.revision,
            generation=grant.generation,
            tool=tool,
            target=target,
            sources=list(self.sources),
            payload=digest(payload),
            size=len(encode(payload).encode()),
            pin=self.pin,
            issued=time.time(),
        )

    def send(self, tool, target, payload, apply, lookup, *, deduplicate=False):
        payload = json.loads(encode(payload))
        request = self.request(tool, target, payload)
        op, state = self.store.reserve(self.mission, self.grant_id, self.slot, request)
        if state == "settled":
            return state
        if state not in ("reserved", "unknown", "dispatched"):
            raise PermissionError(state)
        if state == "reserved":
            if not self.store.transition(op, state, "dispatched"):
                return "pending"
            try:
                apply(op, payload)
            except OSError:
                self.store.transition(op, "dispatched", "unknown")
            state = "dispatched"
        for attempt in range(3):
            try:
                receipt = lookup(op)
            except OSError:
                continue
            if receipt is not None:
                verified = receipt == dict(
                    operation=op, payload=request["payload"], target=target
                )
                outcome = "settled" if verified else "isolated"
                for before in ("dispatched", "unknown"):
                    if self.store.transition(
                        op, before, outcome, dict(evidence=digest(receipt))
                    ):
                        return outcome
                return "pending"
            self.store.transition(op, "dispatched", "unknown")
            if (
                deduplicate
                and attempt == 0
                and self.store.transition(op, "unknown", "dispatched")
            ):
                try:
                    apply(op, payload)
                except OSError:
                    self.store.transition(op, "dispatched", "unknown")
        self.store.transition(op, "dispatched", "unknown")
        return "unknown"

    def bind_transport(
        self, protocol, destination, tool, target, expected, lookup, current_pin
    ):
        expected_digest = digest(expected)

        def guarded(channel, address, message, transport):
            if (
                address != self.identity.audience
                or (channel, address) != (protocol, destination)
                or digest(message) != expected_digest
                or current_pin() != self.pin
            ):
                raise PermissionError("transport_binding_changed")
            response = []

            def apply(op, payload):
                if current_pin() != self.pin:
                    raise PermissionError("pin_changed")
                response.append(transport(payload["message"]))

            status = self.send(
                tool,
                target,
                dict(protocol=channel, destination=address, message=message),
                apply,
                lookup,
            )
            if status != "settled" or not response:
                raise PermissionError("no_verified_response")
            return response[0]

        return guarded
