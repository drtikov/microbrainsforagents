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


def mapping(*, inputs, manifest, expected_sha256, curves):
    """Select from pinned parameter metadata before opening any force curves."""
    from .core.temporal_evidence import finite
    from .physical_studies import curve
    from statistics import mean
    import json

    require(digest(manifest) == expected_sha256 and manifest["pins"] == inputs["pins"])
    require(manifest["version"] == 1 and manifest["revision"] and len(curves) <= 4096)
    table = metadata(inputs["simulation_table"], inputs["pins"]["simulation_table"])
    archive = inventory(**inputs, include_curves=True)
    index = {}
    for sid, row in table.items():
        if row["rddac"] == "True":
            index.setdefault(
                (row["geometry"], float(row["blankholder_force"])), []
            ).append((sid, row))
    selected = []
    for r in archive["rows"]:
        rule = manifest["conditions"].get(r["condition"])
        choices = index.get((r["geometry"], 1000 * r["holder_kn"]), [])
        if rule is not None:
            require(
                rule["geometry"] == r["geometry"]
                and rule["holder_kn"] == r["holder_kn"]
            )
            for name in ("sheet_metal_thickness", "friction_coefficient"):
                if name not in rule:
                    continue
                spec = rule[name]
                require(
                    spec["source_kind"]
                    in ("independent_measurement", "supplier_record")
                    and re.fullmatch("[0-9a-f]{64}", spec["source_digest"])
                    and spec["source_digest"]
                    not in (r["curve_sha256"], inputs["pins"]["archive"])
                    and finite(spec["value"])
                    and finite(spec["tolerance"])
                    and spec["tolerance"] >= 0
                )
                choices = [
                    (sid, v)
                    for sid, v in choices
                    if abs(float(v[name]) - spec["value"]) <= spec["tolerance"]
                ]
        selected.append((r, [str(k) for k, _ in choices], rule or {}))
    grid = manifest["grid_mm"]
    require(
        2 <= len(grid) <= 512
        and all(map(finite, grid))
        and all(a < b for a, b in zip(grid, grid[1:]))
    )
    cache = {}

    def load(sid):
        if sid not in cache:
            with Path(curves[sid]).open("rb") as f:
                verify(f, manifest["curve_pins"][sid], 1 << 20)
                c = json.load(f)
            require(str(c["id"]) == sid and c["units"] == ["mm", "N"])
            cache[sid] = curve(c["points"], grid)
        return cache[sid]

    def metrics(values, real):
        residuals = [v - y for v, y in zip(values, real)]
        area = 0.0
        for i, (a, b) in enumerate(zip(residuals, residuals[1:])):
            height = (
                (a * a + b * b) / (abs(a) + abs(b)) if a * b < 0 else abs(a) + abs(b)
            )
            area += height * (grid[i + 1] - grid[i]) / 2
        return dict(
            residual_n=residuals,
            peak_error_n=max(values) - max(real),
            mean_absolute_n=area / (grid[-1] - grid[0]),
        )

    rows = []
    for r, ids, rule in selected:
        item = dict(
            condition=r["condition"], experiment=r["index"], candidates=len(ids)
        )
        rows.append(item)
        if not ids:
            item.update(status="unmatched")
            continue
        if not all(i in curves for i in ids):
            item.update(status="metadata_only")
            continue
        try:
            values = [load(i) for i in ids]
            real = curve(r["measured"], grid)
            require(real and all(values))
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            item.update(status="invalid_curve_or_support")
            continue
        if (
            len(ids) > 1
            or not {"sheet_metal_thickness", "friction_coefficient"} <= rule.keys()
        ):
            lo, hi = [list(map(fn, zip(*values))) for fn in (min, max)]
            item.update(
                status="descriptive_envelope",
                lower_n=lo,
                upper_n=hi,
                mean_width_n=mean(b - a for a, b in zip(lo, hi)),
            )
            continue
        item.update(status="paired", simulation_id=ids[0], **metrics(values[0], real))
        if "baseline_n" in rule:
            require(
                finite(rule["baseline_n"])
                and r["geometry"] not in rule["baseline_training_geometries"]
            )
            item["baseline"] = metrics([rule["baseline_n"]] * len(grid), real)
    return dict(
        authority=False,
        external_observation=True,
        confirmation_eligible=False,
        provenance="supplied_mapping",
        manifest_digest=expected_sha256,
        counts=dict(Counter(r["status"] for r in rows)),
        rows=rows,
        repeats=len(rows) - len({r["condition"] for r in rows}),
    )
