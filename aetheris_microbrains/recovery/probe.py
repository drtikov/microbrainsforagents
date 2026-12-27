"""Disposable installed-hook probe. Never accepts a caller's workspace or test command."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


def probe(host="claude", repeats=5):
    if host not in ("codex", "claude") or not 1 <= repeats <= 20:
        raise ValueError("Invalid probe settings")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        env = {
            k: v for k, v in os.environ.items() if not k.startswith(("AETHERIS_", "MICROBRAIN_"))
        }
        env.update(
            AETHERIS_STATE_DIR=str(root / "state"),
            PYTHONPATH=str(Path(__file__).resolve().parents[2]),
            PYTHONDONTWRITEBYTECODE="1",
        )
        proc = subprocess.run(
            [sys.executable, "-m", "aetheris_microbrains.recovery.probe", host, str(repeats)],
            cwd=root,
            env=env,
            capture_output=True,
            timeout=300,
        )
        if proc.returncode:
            raise ValueError("Isolated adapter probe failed")
        return json.loads(proc.stdout)


def _worker(host, repeats):
    from .. import r30, r30_shadow as shadow
    from ..core.runtime_paths import get_state_dir
    from ..core.lifecycle_engine import evaluate_post_tool_failure
    from ..hook import evaluate_post_tool_use_payload
    from ..doctor import probe_host_contract
    from .receipts import Host, enroll
    from .readiness import inspect_workspace
    from .verifier import Verifier, run_unittest
    from .study import register

    workspace = Path.cwd() / "fixture"
    if get_state_dir().resolve() != Path.cwd() / "state":
        raise ValueError("Unexpected state directory")
    workspace.mkdir()
    source = workspace / "answer.txt"

    class Check(unittest.TestCase):
        def test_answer(self):
            self.assertEqual(source.read_text(), "42")

    verifier = Verifier(
        (Path(__file__),), (Check("test_answer").id(),), sys.version, "default", "unittest"
    )

    def run():
        return run_unittest(unittest.defaultTestLoader.loadTestsFromTestCase(Check))

    canaries = probe_host_contract(host)
    # Exercise a fixed stdlib candidate. Running the selection tournament would
    # require the optional lab dependencies and change what this probe measures.
    model = r30.tuned_model(shadow.DOMAIN, r30.dataset()[shadow.DOMAIN], "centroid")
    model["trial"] = shadow.make_trial(model["revision"], time.time())
    marker = shadow.marker(workspace)
    marker.parent.mkdir(parents=True, exist_ok=True)
    with marker.open("x", encoding="utf8") as stream:
        json.dump(model, stream)
    capture = Host(workspace, enroll(workspace, host))
    event = "post-tool-use-failure" if host == "claude" else "post-tool-use"
    timings = dict(startup=[], cold=[], warm=[], disabled_cold=[], disabled_warm=[], receipts=[])
    unchanged = True

    def invoke(mode, payload):
        if mode == "cold":
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "aetheris_microbrains.hook",
                    "--event",
                    event,
                    "--host",
                    host,
                ],
                input=json.dumps(payload).encode(),
                cwd=workspace,
                capture_output=True,
                timeout=30,
                check=True,
            )
            return proc.returncode, json.loads(proc.stdout) if proc.stdout.strip() else None
        evaluate = (
            evaluate_post_tool_failure if host == "claude" else evaluate_post_tool_use_payload
        )
        result = evaluate(payload, host=host)
        if result["exit_code"] != 0:
            raise ValueError("Unexpected callback decision")
        return result["exit_code"], result.get("decision"), result.get("hookSpecificOutput")

    def elapsed(start):
        return round((time.perf_counter() - start) * 1000, 3)

    for i in range(repeats):
        start = time.perf_counter()
        subprocess.run(
            [sys.executable, "-c", "pass"],
            cwd=workspace,
            capture_output=True,
            timeout=10,
            check=True,
        )
        timings["startup"].append(elapsed(start))
        for mode in ("cold", "warm"):
            source.write_text("0")
            session = f"{mode}-{i}"
            start = time.perf_counter()
            key = capture.start(session, verifier.identity())
            overhead = elapsed(start)
            failed, receipt, _ = verifier.execute(run)
            start = time.perf_counter()
            capture.finish(key, receipt.result)
            payload = capture.payload(key, failed.excerpt, protected=False)
            overhead += elapsed(start)
            # Only the disposable worker changes state roots. Both paths see the same payload.
            state = os.environ["AETHERIS_STATE_DIR"]
            try:
                os.environ["AETHERIS_STATE_DIR"] = str(Path.cwd() / "disabled")
                start = time.perf_counter()
                baseline = invoke(mode, payload)
                timings["disabled_" + mode].append(elapsed(start))
            finally:
                os.environ["AETHERIS_STATE_DIR"] = state
            start = time.perf_counter()
            enabled = invoke(mode, payload)
            timings[mode].append(elapsed(start))
            unchanged &= baseline == enabled
            start = time.perf_counter()
            capture.record(key, "host_callback", timings[mode][-1])
            timings["receipts"].append(round(overhead + elapsed(start), 3))
            source.write_text("42")
            _, passed, captured = verifier.execute(run, host=capture, session=session)
            if passed.result != "pass" or captured != "pass" or passed.verifier != receipt.verifier:
                raise ValueError("Changed verifier")
    capture.close()
    info = inspect_workspace(workspace)
    study = register(
        workspace, verifier, adapter=host, pairs=2, cutoff=time.time() + 300, budget_ms=10000
    )
    for i in range(4):
        source.write_text("0")
        start = time.perf_counter()
        failed, key = study.run_initial(run, session=str(i), task=str(i), protected=False)
        if not key or study.issue(key) is not None:
            raise ValueError("Rehearsal exposure mismatch")
        study.acknowledge(key, (time.perf_counter() - start) * 1000)
        source.write_text("42")
        passed, recorded = study.run_followup(key, run)
        if not recorded or passed.exit_code:
            raise ValueError("Verification mismatch")
    study.close()
    result = study.report()
    p95 = {k: sorted(v)[math.ceil(0.95 * len(v)) - 1] for k, v in timings.items()}
    return dict(
        ok=unchanged
        and info["capture_fraction"] == 1
        and info.get("matched") == 2 * repeats
        and info.get("results", {}).get("pass") == 2 * repeats
        and result["checks"]["complete"]
        and result["checks"]["latency"]
        and all(a["assigned"] == a["verified"] for a in result["arms"].values())
        and canaries["ok"],
        authority=False,
        synthetic=True,
        architecture=model["architecture"],
        host=host,
        event=event,
        real_host_delivery="unknown",
        response_unchanged=unchanged,
        timing_ms=timings,
        p95_ms=p95,
        receipt_budget_met=p95["receipts"] <= 5,
        canaries=canaries["canaries"],
        matched=info.get("matched"),
        capture_fraction=info["capture_fraction"],
        matching_passes=info.get("results", {}).get("pass"),
        rehearsal=result["checks"]["complete"],
        decision=result["decision"],
    )


if __name__ == "__main__":
    print(json.dumps(_worker(sys.argv[1], int(sys.argv[2]))))
