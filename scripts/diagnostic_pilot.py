"""Regenerate the optional synthetic report in a prepared research environment."""

from aetheris_microbrains.diagnostic_adapters import isolated
import statorscope as s
import random
import json
from pathlib import Path


def main():
    rng = random.Random(137)
    reports = {}
    for kind in ("complement", "clones", "hidden", "noise"):
        rows = []
        for g in range(3):
            for i in range(257):
                a, b, c = (rng.randrange(2) for _ in range(3))
                if kind == "clones":
                    b = a
                y = {"complement": a ^ b, "clones": a, "hidden": a ^ c, "noise": c}[
                    kind
                ]
                rows.append(
                    dict(
                        episode=str(g),
                        split="train" if g == 0 else "evaluation",
                        available_s=i,
                        cutoff_s=i,
                        target_s=i + 1,
                        target=y,
                        history=0,
                        regime="bench",
                        command=0,
                        channels={"a": a, "b": b},
                    )
                )
        r = isolated("information", dict(pair=["a", "b"], rows=rows))
        print(kind, r.get("status", r.get("observed_range")), flush=True)
        reports[kind] = r
    for bar in (None, -38):
        for jitter in (0.0, 0.00005):
            motor = dict(pole_pairs=2, line_hz=50, rotor_bars=28)
            rec, _ = s.synthesize(
                s.Motor(**motor),
                seed=1,
                broken_bar_dbc=bar,
                jitter_rms_s=jitter,
                fs=5000,
                duration_s=8,
            )
            data = dict(
                phases=rec.current.tolist(),
                timestamps=rec.timestamps.tolist(),
                fs=5000,
                motor=motor,
                regime="synthetic",
                calibration="fixture",
                rails=[-10, 10],
                limits=dict(
                    jitter=0.01,
                    missing=0,
                    clip=0,
                    gap_s=0.00021,
                    duration_s=0.01,
                    rate_hz=4950,
                ),
            )
            r = isolated("electrical", data)
            print(bar, jitter, r, flush=True)
            reports[str((bar, jitter))] = r
    Path("docs/OPTIONAL_DIAGNOSTIC_PILOT.json").write_text(
        json.dumps(dict(synthetic=True, authority=False, cases=reports), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
