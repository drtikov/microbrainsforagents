"""Optional local estimators, bounded inputs and subprocess execution."""

import json
import subprocess
import sys
import os
from .measurement_lab import require, window
from .core.temporal_evidence import finite
from .core.measurement_contract import digest


def information(*, rows, pair, shift=1):
    from .physical_studies import channels

    baseline = channels(rows=rows, pair=pair, shift=shift)
    import numpy as np
    import surd as backend

    require(backend.__version__ == "1.3.0")
    groups = {}
    for r in rows:
        if r["split"] == "evaluation":
            groups.setdefault(r["episode"], []).append(r)
    estimates = {}
    for group, records in groups.items():
        records.sort(key=lambda r: r["cutoff_s"])

        def calculate(samples):
            data = np.array(samples, dtype=int)
            require(
                data.shape[0] >= 16 and data.shape[1] == 3 and set(data[:, 0]) == {0, 1}
            )
            hist = np.zeros((2, 2, 2))
            np.add.at(hist, tuple(data.T), 1)
            shared, joint, mi, residual = backend.surd(hist / hist.sum())
            vals = [
                float(v)
                for v in (
                    shared[(1,)],
                    shared[(2,)],
                    shared[(1, 2)],
                    joint[(1, 2)],
                    mi[(1, 2)],
                    residual,
                )
            ]
            require(
                all(finite(v) and v >= -1e-8 for v in vals) and vals[-1] <= 1 + 1e-8
            )
            return dict(
                zip(
                    (
                        "first_bits",
                        "second_bits",
                        "overlap_bits",
                        "joint_bits",
                        "mutual_bits",
                        "residual_fraction",
                    ),
                    vals,
                )
            )

        require(
            all(
                type(r["channels"][k]) is int and r["channels"][k] in (0, 1)
                for r in records
                for k in pair
            )
        )
        values = [
            (r["target"], *(r["channels"][k] for k in pair)) for r in records[shift:]
        ]
        shifted = [
            (r["target"], *(prev["channels"][k] for k in pair))
            for r, prev in zip(records[shift:], records[:-shift])
        ]
        estimates[group] = dict(
            current=calculate(values), shifted=calculate(shifted), samples=len(values)
        )
    joint = [v["current"]["joint_bits"] for v in estimates.values()]
    return dict(
        authority=False,
        causation_established=False,
        version=backend.__version__,
        baseline=baseline,
        observed_range=[min(joint), max(joint)],
        episodes=estimates,
    )


def electrical(*, phases, timestamps, fs, motor, regime, calibration, limits, rails):
    require(
        isinstance(regime, str)
        and regime
        and isinstance(calibration, str)
        and calibration
    )
    require(
        finite(fs)
        and 0 < fs <= 200000
        and 256 <= len(phases) == len(timestamps) <= 120000
    )
    require(all(len(row) == 3 and all(map(finite, row)) for row in phases))
    require(all(finite(t) for t in timestamps))
    if any(t >= u for t, u in zip(timestamps, timestamps[1:])):
        return dict(
            authority=False,
            status="repeat_measurement",
            acquisition_ok=False,
            reason="nonmonotone_clock",
        )
    require(
        0 < timestamps[-1] - timestamps[0] <= 120
        and set(motor) <= {"pole_pairs", "line_hz", "rotor_bars", "rated_rpm"}
    )
    require(
        type(motor["pole_pairs"]) is int
        and 1 <= motor["pole_pairs"] <= 64
        and motor["line_hz"] in (50, 60)
    )
    require(all(finite(x) and 0 < x <= 100000 for x in motor.values()))
    if "rotor_bars" in motor:
        require(type(motor["rotor_bars"]) is int and motor["rotor_bars"] <= 512)
    # Analyze bounded blocks through the same acquisition checks as the offline window CLI.
    blocks = []
    for start in range(0, len(phases) - 1, 16000):
        end = min(start + 16001, len(phases))
        t = timestamps[end - 1]
        for j in range(3):
            subset = [
                [timestamps[i], phases[i][j], timestamps[i]] for i in range(start, end)
            ]
            obs = dict(
                subject="motor",
                scope=regime,
                revision=calibration,
                clock="device",
                mode="replay",
                observed_at_s=t,
                measurement=dict(phase=j),
            )
            receipt = window(
                observation=obs,
                samples=subset,
                available_s=t,
                profile=dict(period_s=1 / fs, rails=rails, limits={"scalar": limits}),
            )
            blocks.append(
                receipt["supported"]["scalar"] and not receipt["quality"]["clip"]
            )
    report = dict(
        authority=False,
        acquisition_ok=all(blocks),
        blocks=len(blocks),
        regime=regime,
        calibration=calibration,
    )
    if not all(blocks):
        return dict(report, status="repeat_measurement")
    import numpy as np
    import statorscope as backend

    require(backend.__version__ == "0.3.0")
    recording = backend.Recording(
        current=np.asarray(phases, dtype=float),
        fs=fs,
        timestamps=np.asarray(timestamps, dtype=float),
    )
    verdict = backend.diagnose(recording, backend.Motor(**motor))
    return dict(
        report,
        version=backend.__version__,
        status="repeat_measurement"
        if not verdict.clock.trustworthy
        else "inspection"
        if verdict.supported
        else "inconclusive",
        flags=sum(bool(f.detected) for f in verdict.faults),
    )


def isolated(kind, data):
    require(kind in ("information", "electrical"))
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "aetheris_microbrains.diagnostic_adapters",
                kind,
            ],
            input=json.dumps(data, allow_nan=False).encode(),
            capture_output=True,
            timeout=45,
            env=dict(
                os.environ,
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                MPLBACKEND="Agg",
            ),
        )
        if proc.returncode or len(proc.stdout) > 4 << 20:
            raise ValueError
        return json.loads(proc.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return dict(authority=False, status="unavailable", ok=False)


if __name__ == "__main__":
    try:
        payload = json.loads(sys.stdin.buffer.read((16 << 20) + 1))
        output = {"information": information, "electrical": electrical}[sys.argv[1]](
            **payload
        )
        output["input_digest"] = digest(payload)
        print(json.dumps(output, allow_nan=False))
    except ImportError:
        print(
            json.dumps(dict(authority=False, ok=False, status="dependency_unavailable"))
        )
    except Exception:
        print(
            json.dumps(
                dict(authority=False, ok=False, status="unsupported_input_or_backend")
            )
        )
