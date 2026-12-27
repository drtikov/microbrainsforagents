"""Trusted runner boundary. No command parsing or execution of agent-supplied strings."""

from dataclasses import dataclass
from pathlib import Path
import time
import uuid

from .. import r30
from .receipts import ERRORS, eligible_text


def run_unittest(suite):
    """Run a fresh host-selected stdlib suite and collect actual test IDs and outcomes."""
    import unittest

    def collect(node):
        if isinstance(node, unittest.TestSuite):
            for child in node:
                yield from collect(child)
        else:
            yield node.id()

    class Recorder(unittest.TestResult):
        def __init__(self):
            super().__init__()
            self.passed = []

        def addSuccess(self, test):
            self.passed.append(test.id())
            super().addSuccess(test)

    collected = tuple(collect(suite))
    result = Recorder()
    suite.run(result)
    failures = result.failures + result.errors
    skipped = result.skipped + result.expectedFailures
    # Unexpected successes, failed setup and unaccounted subtests cannot prove a pass.
    return Result(
        int(not result.wasSuccessful()),
        collected,
        tuple(result.passed),
        tuple(t.id() for t, _ in failures),
        tuple(t.id() for t, _ in skipped),
        excerpt=failures[0][1] if failures else "",
    )


@dataclass(frozen=True)
class Result:
    """Supplied directly by the host runner, never from tool text."""

    exit_code: int
    collected: tuple[str, ...]
    passed: tuple[str, ...]
    failed: tuple[str, ...]
    skipped: tuple[str, ...] = ()
    excerpt: str = ""


@dataclass(frozen=True)
class Verification:
    invocation: str
    verifier: str
    collection: str
    result: str
    started: float
    ended: float
    scope: str | None = None


@dataclass(frozen=True)
class Verifier:
    files: tuple[Path, ...]
    tests: tuple[str, ...]
    environment: str
    policy: str
    runner: str

    def identity(self):
        if (
            not self.files
            or not self.tests
            or not all((self.environment, self.policy, self.runner))
        ):
            raise ValueError("Incomplete verification contract")
        if len(set(self.tests)) != len(self.tests) or not all(self.tests):
            raise ValueError("Expected distinct test IDs")
        from hashlib import sha256

        files = [
            (str(Path(p).resolve()), sha256(Path(p).read_bytes()).hexdigest()) for p in self.files
        ]
        return r30.digest([files, self.tests, self.environment, self.policy, self.runner])

    def classify(self, run):
        expected = sorted(self.tests)
        if (
            sorted(run.collected) != expected
            or sorted(run.passed + run.failed + run.skipped) != expected
        ):
            return "drift"
        if run.skipped:
            return "drift"
        if type(run.exit_code) is int:
            if run.exit_code == 0 and not run.failed:
                return "pass"
            if run.exit_code == 1 and run.failed:
                return "fail"
        return "infrastructure"

    def execute(
        self, runner, *, host=None, session=None, protected=True, scope=None, invocation=None
    ):
        """Call an independently configured runner once. Receipt failure never retries a check."""
        try:
            identity = self.identity()
        except OSError:
            # A missing verifier file invalidates evidence, never the caller's check.
            identity = None
        key = invocation or uuid.uuid4().hex
        capture = "disabled"
        if host is not None and identity is not None:
            try:
                key = host.start(session, identity)
                capture = "started"
            except ERRORS:
                capture = "unavailable"
        elif host is not None:
            capture = "unavailable"
        start = time.time()
        status = "infrastructure"
        try:
            run = runner()
            status = self.classify(run)
            try:
                unchanged = identity is not None and identity == self.identity()
            except OSError:
                unchanged = False
            if not unchanged:
                status = "drift"
        except KeyboardInterrupt:
            status = "cancelled"
            raise
        finally:
            end = time.time()
            if capture == "started":
                try:
                    result = "unsupported" if status == "drift" else status
                    if status == "fail" and not eligible_text(run.excerpt, protected=protected):
                        result = "privacy"
                    elif status == "fail" and not session:
                        result = "missing_session"
                    host.finish(key, result)
                    capture = (
                        host.callback(key, run.excerpt, protected=protected)
                        if result == "fail"
                        else result
                    )
                except ERRORS:
                    capture = "unavailable"
        receipt = Verification(
            key, identity or "", r30.digest(sorted(run.collected)), status, start, end, scope
        )
        return run, receipt, capture
