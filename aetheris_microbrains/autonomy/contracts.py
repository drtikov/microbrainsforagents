"""Host-owned v2 profiles. Input records never select a schema or nominate code."""

from dataclasses import asdict, dataclass
from itertools import product
from .verification import digest, encode, evaluate, permitted
from .machine import compute, parse

GRID = tuple(product((None, 0, 4, 9), range(-2, 10)))
MISSING = object()
VALUES = (MISSING, None, False, 0, 1, "", -1, 2**31)
FIELDS = {"rsi": "latency_ms", "ouroboros": "duration_sec"}
ALIASES = {"rsi": "elapsed_ms", "ouroboros": "elapsed_sec"}
REJECT = "invalid_record"


@dataclass(frozen=True)
class Contract:
    name: str
    profile: str
    version: str
    base: str

    @property
    def key(self):
        return digest(["v2.1", asdict(self)])

    def validate(self):
        if self.profile == "refresh":
            if self.version != "positive/1" or parse(self.base)[0] != (
                "refresh",
                ["old", "value"],
            ):
                raise ValueError("unsupported")
        elif (
            self.profile not in FIELDS
            or self.version not in ("native/1", "alias/2")
            or self.base != "canonical"
        ):
            raise ValueError("unsupported")

    def domain(self):
        if self.profile == "refresh":
            return [list(p) for p in GRID]
        key = FIELDS[self.profile]
        alias = ALIASES[self.profile]
        return [
            {
                **{k: v for k, v in zip((key, alias), pair) if v is not MISSING},
                "unlisted": "discard",
            }
            for pair in product(VALUES, repeat=2)
        ]

    def oracle(self, row):
        if self.profile == "refresh":
            return row[1] if row[1] > 0 else None
        field = FIELDS[self.profile]
        names = [field]
        if self.version == "alias/2":
            names.append(ALIASES[self.profile])
        present = [row[n] for n in names if n in row]
        if not present:
            return {}
        if any(
            x is not None and (type(x) is not int or not 0 <= x < 2**31)
            for x in present
        ):
            return REJECT
        if len(set(map(encode, present))) != 1:
            return REJECT
        if present[0] is None and self.profile == "ouroboros":
            return {}
        return {field: present[0]}


def project(profile, artifact, row):
    """Finite instructions. No payload can supply a path, field name or expression."""
    if artifact not in ("canonical", "alias_first", "consistent"):
        raise ValueError("unsupported instruction")
    dst, src = FIELDS[profile], ALIASES[profile]
    val = row.get(dst, MISSING)
    if artifact != "canonical" and src in row:
        if (
            artifact == "consistent"
            and val is not MISSING
            and encode(val) != encode(row[src])
        ):
            return REJECT
        val = row[src]
    if val is MISSING or (profile == "ouroboros" and val is None):
        return {}
    if val is not None and (type(val) is not int or val < 0 or val > 2147483647):
        return REJECT
    return {dst: val}


def observe(c, artifact, rows, deadline):
    if c.profile == "refresh":
        result = evaluate(artifact, rows, deadline)
        if result is None:
            raise ValueError("evaluation_failed")
        return result
    return [project(c.profile, artifact, r) for r in rows]


def coverage(c, artifact, rows, values):
    expected = c.domain()
    if len(rows) > 4096 or encode(expected) != encode(rows) or len(values) != len(rows):
        raise ValueError("incomplete")
    errors = [
        i
        for i, (r, y) in enumerate(zip(rows, values))
        if encode(c.oracle(r)) != encode(y)
    ]
    return dict(
        cases=len(rows),
        errors=len(errors),
        witness=errors[0] if errors else None,
        scope="exhaustive_domain"
        if c.profile == "refresh"
        else "structural_plus_cases",
        receipt=digest([c.key, artifact, rows, values]),
    )


def qualify(c, artifact, deadline):
    """Independent structural eligibility plus a fresh, complete observation."""
    c.validate()
    if c.profile == "refresh":
        if artifact != c.base and not permitted(
            {"path": "refresh.py"}, c.base, artifact
        ):
            raise ValueError("denied")
    elif artifact != ("canonical" if c.version == "native/1" else "consistent"):
        raise ValueError("wrong_effect")
    rows = c.domain()
    report = coverage(c, artifact, rows, observe(c, artifact, rows, deadline))
    if report["errors"]:
        raise ValueError("qualification_failed")
    return report


def serve(c, artifact, row):
    if c.profile == "refresh":
        if (
            type(row) is not list
            or len(row) != 2
            or any(x is not None and type(x) is not int for x in row)
            or tuple(row) not in GRID
        ):
            raise ValueError("outside_domain")
        return compute(artifact, [row])[0]
    return project(c.profile, artifact, row)


def threshold(k, stale=False):
    return f"def refresh(old, value):\n    return value if value > {k} else {'old' if stale else 'None'}\n"


def discover():
    # Package adapters are optional. No discovery imports user-supplied modules.
    from importlib.util import find_spec

    if find_spec("pydantic") is not None:
        import pydantic

        if int(pydantic.__version__.split(".")[0]) < 2:
            return
        for name in FIELDS:
            if find_spec("aetheris_microbrains.blackbox.adapters." + name):
                yield Contract("shadow/" + name, name, "native/1", "canonical")


def fixtures():
    for k in range(5):
        yield Contract("fixture/" + str(k), "refresh", "positive/1", threshold(k, True))
    for name in FIELDS:
        yield Contract("fixture/" + name, name, "alias/2", "canonical")
