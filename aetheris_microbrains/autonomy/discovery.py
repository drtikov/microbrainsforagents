"""Unattended discovery, synthetic consumers and optional batch-pinned adapter shadow."""

from collections import Counter
import tempfile
from pathlib import Path
from .contracts import FIELDS, Contract, discover, fixtures, serve, REJECT
from .verification import digest, encode
from .store import Registry
from .supervisor import Supervisor
from .qualification import decide


def acknowledge(contract, artifact, generation, batch):
    """Run the actual data path over synthetic rows before accepting a mapping."""
    for row in contract.domain():
        actual = serve(contract, artifact, row)
        if encode(actual) != encode(contract.oracle(row)):
            return None
        if contract.version == "native/1" and actual != REJECT:
            if contract.profile == "rsi":
                from ..blackbox.adapters.rsi import _pick
            else:
                from ..blackbox.adapters.ouroboros import _pick
            if encode(_pick(row, (FIELDS[contract.profile],))) != encode(actual):
                return None
    return generation, batch, digest(artifact)


def sweep(service, contracts, consumer=acknowledge):
    service.watchdog()
    inventory = {}
    for c in contracts:
        inventory.setdefault(c.name, {})[c.key] = c
    results = []
    for name, versions in sorted(inventory.items()):
        if len(versions) != 1:
            service.isolate(name, "ambiguous_profile")
            results.append(dict(target=name, state="ambiguous_profile"))
            continue
        results.append(service.process(next(iter(versions.values())), consumer))
    return dict(
        discovered=len(results),
        states=dict(Counter(r["state"] for r in results)),
        targets=results,
        rollout=decide(results),
    )


def demo(fail=False):
    with tempfile.TemporaryDirectory() as d:
        service = Supervisor(Registry(Path(d) / "v2.sqlite"))
        return sweep(service, fixtures(), (lambda *args: None) if fail else acknowledge)


class Shadow:
    """Per-import comparison. No source records or identifiers are persisted."""

    def __init__(self, profile):
        import os

        self.ready = False
        if os.environ.get("AETHERIS_AUTONOMY_SHADOW") != "1":
            return
        self.matched = self.excluded = self.mismatches = 0
        self.field = FIELDS[profile]
        self.contract = Contract("shadow/" + profile, profile, "native/1", "canonical")
        try:
            self.service = Supervisor()
            status = self.service.process(self.contract, acknowledge)
            if status.get("current"):
                self.g = status["generation"]
                self.apply = self.service.pin(self.contract)
                self.ready = True
        except Exception:
            self.ready = False

    def compare(self, row, picked):
        if not self.ready:
            return
        key = self.field
        if key not in row:
            self.excluded += 1
            return
        result = self.apply({key: row[key]})
        if result == REJECT:
            self.excluded += 1
        elif encode(result) == encode({key: picked[key]} if key in picked else {}):
            self.matched += 1
        else:
            self.mismatches += 1

    def finish(self):
        if self.ready:
            try:
                self.service.observe_batch(
                    self.contract, self.g, self.matched, self.excluded, self.mismatches
                )
            except Exception:
                self.ready = False


def inventory(service):
    """Only the exact bundled demo contract is eligible for v1 shadow comparison."""
    from .cli import example
    from .store import load
    from .verification import validate

    yield from discover()
    _, plan = example()
    with service.registry.transaction() as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='targets'"
        ).fetchone():
            return
        rows = db.execute("SELECT * FROM targets WHERE mode='stable'").fetchall()
        for t in rows:
            name = "v1-shadow/" + t["name"]
            try:
                source = load(db, t["stable"])
                if t["plan"] == encode(plan) and validate(plan, source) == t["profile"]:
                    yield Contract(name, "refresh", "positive/1", source)
                    continue
            except ValueError:
                source = None
            yield Contract(name, "unknown", "unsupported", "")


def supervise(once):
    import time

    service = Supervisor()
    while True:
        report = sweep(service, inventory(service))
        if once:
            return report
        time.sleep(2)
