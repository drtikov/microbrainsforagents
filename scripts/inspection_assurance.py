"""Exercise installed CLI boundaries and render scoped, reproducible pilot claims."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
START = "<!-- inspection-metrics:start -->"
END = "<!-- inspection-metrics:end -->"


def run(state, *args):
    command = [
        sys.executable,
        "-S",
        "-m",
        "aetheris_microbrains.cli",
        "autonomy",
        *args,
        "--json",
    ]
    output = subprocess.check_output(
        command,
        cwd=ROOT,
        env=dict(os.environ, AETHERIS_STATE_DIR=str(state)),
        timeout=180,
    )
    return json.loads(output)


def measure(state):
    visits = [run(state, "inventory-visit", "--map-generation", str(i)) for i in (1, 2)]
    if [v["state"] for v in visits] != ["confirmed", "abstained"]:
        raise ValueError("map generation control failed")
    disagreement = run(state, "inventory-visit", "--seed", "1", "--count-conflict")
    if disagreement["state"] != "abstained":
        raise ValueError("independent count disagreement control failed")
    with closing(sqlite3.connect(state / "autonomy/v3/delivery.sqlite")) as db:
        if db.execute("SELECT id FROM robot_received").fetchall() != [
            (visits[0]["operation"],)
        ]:
            raise ValueError("inventory effect mismatch")
    report = run(state, "supervisor-v9", "--once")
    cases = {v["case"]: v for v in report["missions"]}
    if not report["consistent"] or len(cases) != len(report["missions"]):
        raise ValueError("inconsistent inspection")
    path = state / "bundle.json"
    export = run(
        state,
        "robot-trace-v9",
        "--offline",
        "--mission",
        cases["lost_ack"]["mission"],
        "--export",
        str(path),
    )
    run(
        state / "empty",
        "verify-inspection",
        "--bundle",
        str(path),
        "--pin",
        export["pin"],
    )
    # v0.56.0: verify effect-bundle/3 offline via airgapped -I -S subprocess against harness profile pin
    from aetheris_microbrains.autonomy.verification import digest as _v_digest
    lost_ack_mission = cases["lost_ack"]["mission"]
    lost_ack_asset = cases["lost_ack"]["asset"]
    profile_pin_path = state / "profile_pin.json"
    profile_pin_path.write_text(
        json.dumps(
            {
                "allowed_resources": [lost_ack_asset],
                "policy_digest": _v_digest(["inspection_close_order_v1", 1]),
                "environment_class": "cpu_replay",
                "precommitted_na": ["physical_transition_observed"],
            }
        ),
        encoding="utf-8",
    )
    ev_out = subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
                "from aetheris_microbrains.core.effect_evaluator_cli import main; "
                "sys.exit(main(sys.argv[1:]))"
            ),
            "--registry",
            str(state / "autonomy/v3/delivery.sqlite"),
            "--receiver",
            str(state / "autonomy/v3/v9-orders.sqlite"),
            "--legacy-operation",
            _v_digest([lost_ack_mission, "result"]),
            "--profile-pin",
            str(profile_pin_path),
            "--require-claim",
            "order_persisted",
            "--require-claim",
            "inspection_justified",
            "--strict",
            "--offline",
        ],
        cwd=state,
        timeout=60,
    )
    ev_rep = json.loads(ev_out)
    if not ev_rep.get("ok") or ev_rep.get("verification_scope") != "profile_pinned":
        raise ValueError("effect-bundle/3 offline verification failed")
    study = run(state, "robot-study-v9")
    if (
        study["decision"]["stage"] != "retained"
        or study["measurement"] != "synthetic"
        or not study["consistent"]
        or study["profile"] != "inspection-replay"
    ):
        raise ValueError("unscoped pilot")
    return dict(
        schema="inspection-metrics/1",
        scope="synthetic CPU replay",
        seed=0,
        families=study["decision"]["families"],
        assigned=len(cases),
        verified=report["verified"],
        arms=len(study["scores"]),
        stage=study["decision"]["stage"],
        assignment_pin=study["assignment_pin"],
    )


def render(m):
    return (
        f"{START}\n**Inspection pilot** — {m['scope']}, seed {m['seed']}. "
        f"The supervisor verified {m['verified']} of {m['assigned']} assigned missions including injected faults. "
        f"The study compared {m['arms']} strategies on {m['families']} fixture family. "
        f"Policy decision `{m['stage']}`.\n{END}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        metrics = measure(Path(tmp))
    if args.output:
        metrics["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf8")
    for filename in ("README.md", "WHITEPAPER.md"):
        path = ROOT / filename
        original = path.read_text(encoding="utf8")
        if START not in original and args.write:
            start = original.index("**Kani inventory**")
            revised = original[:start] + render(metrics) + "\n\n" + original[start:]
        else:
            if original.count(START) != 1 or original.count(END) != 1:
                raise ValueError("missing or duplicate metric scope")
            revised = (
                original[: original.index(START)]
                + render(metrics)
                + original[original.index(END) + len(END) :]
            )
        if revised != original:
            if not args.write:
                raise ValueError("stale pilot claim in " + filename)
            path.write_text(revised, encoding="utf8")
    print(render(metrics))


if __name__ == "__main__":
    main()
