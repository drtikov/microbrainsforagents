"""Read pinned local metal-forming archives one record at a time."""

from pathlib import Path
import hashlib
import io
import csv
import zipfile
import re
from collections import Counter
from .measurement_lab import require
from .core.measurement_contract import digest


def verify(stream, expected, limit):
    h = hashlib.sha256()
    size = 0
    while part := stream.read(1 << 20):
        size += len(part)
        require(size <= limit)
        h.update(part)
    require(h.hexdigest() == expected)
    stream.seek(0)


def metadata(path, pin):
    with Path(path).open("rb") as f:
        verify(f, pin, 8 << 20)
        table = {}
        for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            idx = int(r["index"])
            require(idx not in table and len(table) < 50000)
            table[idx] = r
    return table


def samples(blob):
    import h5py
    import numpy as np

    with h5py.File(io.BytesIO(blob), "r") as f:
        require(isinstance(f.get("force", getlink=True), h5py.HardLink))
        g = f["force"]
        require(isinstance(g.get("data", getlink=True), h5py.HardLink))
        d = g["data"]
        require(
            not d.is_virtual
            and not d.external
            and d.dtype.kind == "f"
            and d.dtype.itemsize <= 8
            and d.ndim == 2
            and 3 <= d.shape[0] <= 16384
            and d.shape[1] == 8
        )
        require(
            list(g.attrs["columns"])
            == [
                "time",
                "load_cell_1",
                "load_cell_2",
                "load_cell_3",
                "load_cell_4",
                "punch_temp",
                "punch_pos",
                "total_force",
            ]
        )
        require(
            list(g.attrs["units"]) == ["s", "kN", "kN", "kN", "kN", "degC", "mm", "kN"]
        )
        a = d[:].astype(float)
    require(np.isfinite(a).all() and (np.diff(a[:, 0]) > 0).all())
    require(float(np.max(abs(a[:, 1:5].sum(axis=1) - a[:, 7]))) < 0.001)
    end = int(a[:, 6].argmax())
    curve = []
    for row in a[: end + 1]:
        if not curve or row[6] > curve[-1][0]:
            curve.append([float(row[6]), float(row[7]) * 1000])
    require(len(curve) >= 2)
    return dict(
        samples=len(a),
        advancing_samples=len(curve),
        omitted_before_turn=end + 1 - len(curve),
        peak_n=max(y for _, y in curve),
        curve_sha256=digest(curve),
    ), curve


def inventory(*, table, archive, pins, simulation_table=None, include_curves=False):
    records = metadata(table, pins["table"])
    sims = (
        metadata(simulation_table, pins["simulation_table"]) if simulation_table else {}
    )
    eligible = Counter(
        (s["geometry"], float(s["blankholder_force"]))
        for s in sims.values()
        if s["rddac"] == "True"
    )
    observed = set()
    rows = []
    with Path(archive).open("rb") as f:
        verify(f, pins["archive"], 512 << 20)
        with zipfile.ZipFile(f) as z:
            require(
                1 <= len(z.infolist()) <= 64
                and sum(i.file_size for i in z.infolist()) <= 768 << 20
            )
            for info in z.infolist():
                require(
                    re.fullmatch(r"[0-9]{4}\.h5", info.filename)
                    and info.file_size <= 48 << 20
                )
                idx = int(info.filename[:4])
                require(idx not in observed)
                observed.add(idx)
                r = records[idx]
                with z.open(info) as member:
                    blob = member.read((48 << 20) + 1)
                require(len(blob) == info.file_size)
                item, curve = samples(blob)
                if include_curves:
                    item["measured"] = curve
                rows.append(
                    dict(
                        item,
                        index=idx,
                        condition=r["category"],
                        geometry=r["geometry"],
                        oil=r["oil_type"],
                        holder_kn=float(r["blankholder_force"]),
                        published=r["split"],
                        has_oil=r["has_oil"] == "True",
                        has_scan=r["has_pointcloud"] == "True",
                        partial_matches=eligible[
                            r["geometry"], 1000 * float(r["blankholder_force"])
                        ],
                    )
                )
    return dict(
        authority=False,
        external_observation=True,
        status="coverage_only",
        pins=pins,
        table_count=len(records),
        conditions=len({r["condition"] for r in rows}),
        sample_count=len(rows),
        simulation_candidates=sum(eligible.values()),
        pairing="requires_independent_friction_and_thickness_mapping",
        units=["mm", "N"],
        rows=rows,
    )
