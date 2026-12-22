"""Opt-in local measurements. Synthetic preload, no production state."""

import sys
import time
import json
import subprocess
from pathlib import Path
from statistics import median
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from threading import Barrier, local
from contextlib import contextmanager
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def imports():
    results = {}
    for module in (
        "hook",
        "sdk",
        "core.articulated_drift_guard",
        "core.industrial_ab_runner",
    ):
        code = f"""import time,sys,json
start=time.perf_counter()
import aetheris_microbrains.{module}
print(json.dumps([(time.perf_counter()-start)*1000, sorted(set(sys.modules)&{{'numpy','mujoco','pydantic','torch'}})]))"""
        rows = [
            json.loads(
                subprocess.check_output([sys.executable, "-B", "-c", code], cwd=ROOT)
            )
            for _ in range(3)
        ]
        results[module] = dict(
            import_ms=round(median(r[0] for r in rows), 3), optional=rows[-1][1]
        )
    return results


def run(root, prior, workers):
    from aetheris_microbrains.blackbox import coordination as c

    limit = {"calls": 10000}
    book = c.Coordinator(
        root / "ledger.db", "bench", limit, {str(i): limit for i in range(workers)}
    )
    with book.transaction() as (db, _):
        cost = json.dumps({"calls": 1})
        db.executemany(
            "INSERT INTO hv_requests VALUES(?,?,?,?,?)",
            [(f"seed-{i}", "0", "historical", cost, cost) for i in range(prior)],
        )
    lock = c.file_lock
    timer = local()

    @contextmanager
    def instrument(path):
        start = time.perf_counter()
        with lock(path):
            timer.wait = (time.perf_counter() - start) * 1000
            yield

    ready = Barrier(workers)

    def worker(i):
        ready.wait()
        rows = []
        for j in range(10):
            key = (str(i), "bench", str(j))
            start = time.perf_counter()
            book.reserve(*key, "probe", {"calls": 1})
            middle = time.perf_counter()
            wait = timer.wait
            book.settle(*key, {"calls": 1})
            rows.append(
                (
                    wait,
                    (middle - start) * 1000 - wait,
                    (time.perf_counter() - middle) * 1000,
                )
            )
        return rows

    with patch.object(c, "file_lock", instrument), ThreadPoolExecutor(workers) as pool:
        rows = sum(pool.map(worker, range(workers)), [])
    assert book.status("0")["parent"]["calls"] == prior + len(rows)
    return dict(
        prior=prior,
        workers=workers,
        **{
            k: round(sorted(v)[int(0.95 * len(v) + 0.999) - 1], 3)
            for k, v in zip(
                (
                    "wait_p95_ms",
                    "admission_inside_lock_p95_ms",
                    "settlement_total_p95_ms",
                ),
                zip(*rows),
            )
        },
    )


if __name__ == "__main__":
    data = {"imports": imports(), "contention": []}
    for size in (1, 100, 1000):
        for count in (1, 2, 8):
            with TemporaryDirectory() as tmp:
                data["contention"].append(run(Path(tmp), size, count))
    print(json.dumps(data, indent=2))
