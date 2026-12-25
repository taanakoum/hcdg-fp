"""Immutable records shared by the research extensions, with their units and checks.

Everything a forecast may see is a `Record`: one acquisition or derived view together with the moment it was delivered. Outcomes
are a different type that no visible structure can hold.
"""

import dataclasses
import enum
import hashlib
import json
import math
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

SCHEMA_VERSION = "p14-common/1.0"


class ContractError(ValueError):
    """A record breaks the contract. `problems` lists every violation found."""

    def __init__(self, problems):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("; ".join(self.problems[:20]))


class HiddenAccess(PermissionError):
    """Something tried to read a payload or label it has no right to."""


class Unsupported(ValueError):
    """The question has no answer for this unit, unit system or task. `code` is stored instead of a number."""

    def __init__(self, code, detail=""):
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


class Availability(str, enum.Enum):
    """What is known about one source at one cutoff. Never collapse these into a single 'missing'."""
    STRUCTURALLY_ABSENT = "structurally_absent"  # this data set has no such sensor
    NEVER_ACQUIRED = "never_acquired"  # the sensor exists, this recording was not made
    ACQUIRED_WITHHELD = "acquired_withheld"  # recorded, but not delivered by the cutoff
    DELIVERED_UNUSABLE = "delivered_unusable"  # delivered and rejected by its quality check
    DELIVERED = "delivered"  # delivered, usable, not chosen
    CONSUMED = "consumed"  # used as evidence, once


RAW, NUMERIC, CLAUSE, CLOCK = "raw", "numeric_proxy", "clause", "clock"
VIEWS = (RAW, NUMERIC, CLAUSE, CLOCK)  # in the order of preference for one physical recording
ROLES = ("content", "reference", "condition")

# units of cutting exposure: seconds of cutting per unit, None where the conversion needs the settings of the machine
EXPOSURE = MappingProxyType(dict(cutting_s=1.0, cutting_ks=1000.0, cutting_min=60.0, sensor_megasamples=None, passes=None))
WALL = MappingProxyType(dict(s=1.0, min=60.0, h=3600.0))
LENGTH = MappingProxyType(dict(um=1.0, mm=1000.0))


def convert(value, source, target, table=EXPOSURE):
    """Value in another unit of the same quantity. Raises rather than guessing."""
    for u in (source, target):
        if u not in table:
            raise Unsupported("unknown_unit", u)
    if source == target:
        return value
    if table[source] is None or table[target] is None:
        raise Unsupported("unit_needs_calibration", f"{source} to {target}")
    return value * table[source] / table[target]


def frozen(array, dtype=None):
    """A read-only copy."""
    out = np.array(array, dtype=dtype)
    out.setflags(write=False)
    return out


def plain(x):
    """JSON form of a record: enums as values, arrays as lists, NaN and infinities refused."""
    if isinstance(x, enum.Enum):
        return x.value
    if dataclasses.is_dataclass(x):
        return {f.name: plain(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, (dict, MappingProxyType)):
        return {str(plain(k)): plain(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)):
        return sorted(plain(v) for v in x)
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.generic):
        return plain(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        raise ContractError(f"{x} cannot be stored; use null with a reason code")
    return x


def canonical(x):
    """The one JSON text of a record. Digests are taken from it."""
    return json.dumps(plain(x), sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def digest(x):
    data = x if isinstance(x, bytes) else canonical(x).encode()
    return hashlib.sha256(data).hexdigest()


def array_digest(a):
    """Digest of an array's type, shape and bytes."""
    a = np.ascontiguousarray(a)
    return hashlib.sha256(f"{a.dtype.str}{a.shape}".encode() + a.tobytes()).hexdigest()


def _need(problems):
    if problems:
        raise ContractError(problems)


def _finite(*values):
    return all(v is not None and math.isfinite(v) for v in values)


@dataclass(frozen=True)
class Asset:
    """One physical unit: a tool, a cutter or a machine component. The unit of every split and of every average."""
    dataset: str
    name: str

    def __post_init__(self):
        _need([f"asset without {k}" for k in ("dataset", "name") if not getattr(self, k)])

    @property
    def key(self):
        return self.name if self.name.startswith(self.dataset + "/") else f"{self.dataset}/{self.name}"


@dataclass(frozen=True)
class Interval:
    """Cutting exposure that a recording describes."""
    start: float
    end: float
    unit: str = "cutting_s"

    def __post_init__(self):
        _need([p for ok, p in (
            (self.unit in EXPOSURE, f"unknown exposure unit {self.unit!r}"),
            (_finite(self.start, self.end) and 0 <= self.start <= self.end, f"impossible interval {self.start} to {self.end}")) if not ok])

    def to(self, unit):
        return Interval(convert(self.start, self.unit, unit), convert(self.end, self.unit, unit), unit)


@dataclass(frozen=True)
class Quality:
    """known=False means nobody looked, which is not the same as good."""
    usable: bool = True
    known: bool = False
    clipped_share: float | None = None
    missing_share: float | None = None
    blur: float | None = None
    saturated_share: float | None = None

    def __post_init__(self):
        shares = dict(clipped_share=self.clipped_share, missing_share=self.missing_share, saturated_share=self.saturated_share)
        _need([f"{k} {v} is not a share" for k, v in shares.items() if v is not None and not 0 <= v <= 1])


@dataclass(frozen=True)
class Acquisition:
    """What was recorded or derived, before anything is said about its delivery."""
    event_id: str
    asset: Asset
    modality: str
    view: str  # raw, numeric_proxy, clause or clock
    origin: Interval
    pass_id: str
    covered_pass_ids: tuple
    roots: tuple  # physical recordings behind it, through content links
    block: str | None = None  # position on the tool as named by the data set; not a verified edge
    device: str | None = None
    acquired_at: float | None = None  # wall clock
    wall_unit: str | None = None
    payload_ref: str | None = None
    payload_digest: str | None = None
    payload_unit: str | None = None
    quality: Quality = Quality()
    clock_quality: str | None = None  # pass ends: recorded or copied
    imputed_gap: float | None = None
    supersedes: str | None = None  # earlier event that this one replaces, at the same origin
    version: str = ""

    def __post_init__(self):
        p = [f"{self.event_id}: {m}" for ok, m in (
            (bool(self.event_id), "no event ID"), (self.view in VIEWS, f"unknown view {self.view!r}"),
            (self.pass_id in self.covered_pass_ids or self.view in (CLAUSE, NUMERIC), "covered passes do not include its own"),
            (bool(self.covered_pass_ids), "no covered pass"), (bool(self.roots), "no root recording"),
            (self.view != RAW or self.roots == (self.event_id,), "a raw recording is its own only root"),
            (self.view == CLOCK or bool(self.payload_digest), "no payload digest"),
            ((self.acquired_at is None) == (self.wall_unit is None), "wall time and its unit go together"),
            (self.wall_unit is None or self.wall_unit in WALL, f"unknown wall unit {self.wall_unit!r}"),
            (self.supersedes != self.event_id, "replaces itself")) if not ok]
        _need(p)


@dataclass(frozen=True)
class Release:
    """When a recording can first be used. `order` counts deliveries of one asset; it is not a time."""
    event_id: str
    order: int
    tie_order: int = 0  # position among deliveries of the same order: the pass end comes first
    group: str = ""  # deliveries that arrive together
    available_at: float | None = None  # wall clock, in the unit of the acquisition
    basis: str = "ordinal"

    def __post_init__(self):
        _need([m for ok, m in ((self.order == int(self.order), f"{self.event_id}: release order {self.order}"),
                               (self.available_at is None or math.isfinite(self.available_at), f"{self.event_id}: impossible wall time")) if not ok])


@dataclass(frozen=True)
class Record:
    """An acquisition with its delivery."""
    acquisition: Acquisition
    release: Release

    def __post_init__(self):
        a, r = self.acquisition, self.release
        _need([m for ok, m in ((a.event_id == r.event_id, f"{a.event_id} is delivered as {r.event_id}"),
                               (None in (a.acquired_at, r.available_at) or a.acquired_at <= r.available_at,
                                f"{a.event_id}: delivered before it was recorded")) if not ok])

    @property
    def event_id(self):
        return self.acquisition.event_id

    @property
    def order_key(self):
        return self.release.order, self.release.tie_order, self.event_id


@dataclass(frozen=True)
class Link:
    child: str
    parent: str
    role: str

    def __post_init__(self):
        _need([] if self.role in ROLES else [f"{self.child} <- {self.parent}: unknown role {self.role!r}"])


@dataclass(frozen=True)
class Query:
    """A forecast is asked for at a pass end, before anything delivered later is seen, even at the same exposure."""
    query_id: str
    asset: Asset
    order: int  # deliveries up to and including this order count
    exposure: float
    unit: str = "cutting_s"
    clock_quality: str | None = None

    def __post_init__(self):
        _need([m for ok, m in ((_finite(self.exposure) and self.exposure >= 0, f"{self.query_id}: impossible exposure"),
                               (self.unit in EXPOSURE, f"{self.query_id}: unknown unit {self.unit!r}")) if not ok])


OUTCOMES = MappingProxyType(dict(  # kind -> unit. Different kinds are never averaged or compared
    raw_wear="um", wear_change="um", retrospective_rul="cutting_s", latent_crossing="cutting_s", independent_onset="cutting_s",
    event_type=None, severity=None))


@dataclass(frozen=True)
class Outcome:
    """A label. Only the scoped training loader and the scorer hold these."""
    query_id: str
    asset: Asset
    kind: str
    value: float | None
    unit: str | None
    lower: float | None = None  # event bracket (lower, upper]; upper None: censored at lower
    upper: float | None = None
    status: str = "observed"  # observed, interval, right_censored or unsupported
    definition: str = ""  # threshold and rule, for example power-110, or the horizon of a wear change
    at: float | None = None  # exposure of the reading behind it, in cutting seconds

    def __post_init__(self):
        p = []
        if self.kind not in OUTCOMES:
            p.append(f"unknown outcome {self.kind!r}")
        elif OUTCOMES[self.kind] is not None and self.unit != OUTCOMES[self.kind]:
            p.append(f"{self.kind} is stored in {OUTCOMES[self.kind]}, not {self.unit}")
        if self.status == "observed" and not _finite(self.value):
            p.append("an observed outcome needs a value")
        if self.status == "interval" and not (_finite(self.lower, self.upper) and self.lower < self.upper):
            p.append("an interval outcome needs lower < upper")
        if self.status == "right_censored" and not (_finite(self.lower) and self.upper is None):
            p.append("a censored outcome needs its censoring time and no upper end")
        if self.status not in ("observed", "interval", "right_censored", "unsupported"):
            p.append(f"unknown status {self.status!r}")
        _need([f"{self.query_id}: {m}" for m in p])


@dataclass(frozen=True, eq=False)
class Feature:
    """Numbers computed from visible events. `fit_scope` is the digest of the assets any learned transform was fitted on."""
    event_ids: tuple
    name: str
    values: np.ndarray
    valid: np.ndarray
    unit: str | None
    transform: str
    fit_scope: str | None

    def __post_init__(self):
        v, m = frozen(self.values), frozen(self.valid, bool)
        _need([m_ for ok, m_ in ((v.shape == m.shape, f"{self.name}: mask {m.shape} for values {v.shape}"),
                                 (v.shape != m.shape or not np.issubdtype(v.dtype, np.floating) or np.isfinite(v[m]).all(),
                                  f"{self.name}: a value marked valid is not finite")) if not ok])
        object.__setattr__(self, "values", v)
        object.__setattr__(self, "valid", m)


@dataclass(frozen=True)
class TaskSupport:
    """Whether a quantity can be stated at all for an asset."""
    task: str
    supported: bool
    reason: str | None = None

    def __post_init__(self):
        _need([] if self.supported or self.reason else [f"{self.task}: unsupported without a reason"])


@dataclass(frozen=True)
class EvidenceLineage:
    """What a forecast used, and why everything else was left out."""
    used: tuple = ()  # (event ID, roots, origin end)
    excluded: tuple = ()  # (event ID, reason code)
    sources: tuple = ()  # (modality, availability)


@dataclass(frozen=True, eq=False)
class Prediction:
    """One forecast. Quantities without support are None with a reason in `support`, never zero."""
    query_id: str
    asset: Asset
    cutoff_order: int
    exposure: float
    unit: str
    model_digest: str
    config_digest: str
    scope: str
    seed: int
    scenario: str
    point: dict  # name -> number or None
    support: tuple  # TaskSupport
    lineage: EvidenceLineage
    clock_quality: str | None = None
    arrays: dict = field(default_factory=dict)  # name -> 1-D or 2-D array, stored in Parquet beside the forecast
    numerics: dict = field(default_factory=dict)
    latency_ms: float | None = None
    failed: str | None = None  # reason; a failed forecast stays in the denominator

    def __post_init__(self):
        names = {s.task for s in self.support}
        p = [f"{self.query_id}: {k} is null without a reason" for k, v in self.point.items() if v is None and k not in names and not self.failed]
        p += [f"{self.query_id}: {k} is not finite" for k, v in self.point.items() if v is not None and not math.isfinite(v)]
        for k, v in self.arrays.items():
            if not np.isfinite(np.asarray(v, float)).all():
                p.append(f"{self.query_id}: array {k} is not finite")
        _need(p)
        object.__setattr__(self, "point", MappingProxyType(dict(self.point)))
        object.__setattr__(self, "arrays", MappingProxyType({k: frozen(v, float) for k, v in self.arrays.items()}))
        object.__setattr__(self, "numerics", MappingProxyType(dict(self.numerics)))


def check_records(records, links):
    """Violations across records: duplicate or orphan IDs, foreign parents, wrong roots, clock and tie errors."""
    out, by_id = [], {}
    for r in records:
        if r.event_id in by_id:
            out.append(f"duplicate event ID {r.event_id}")
        by_id[r.event_id] = r
    content = {e: set() for e in by_id}
    for k in links:
        if k.child not in by_id or k.parent not in by_id:
            out.append(f"{k.child} <- {k.parent}: orphan link")
        elif by_id[k.child].acquisition.asset != by_id[k.parent].acquisition.asset:
            out.append(f"{k.child} <- {k.parent}: parent belongs to another asset")
        elif k.role == "content":
            content[k.child].add(k.parent)
    if out:
        return out

    def roots(e, seen=()):
        if e in seen:
            raise ContractError(f"cycle through {e}")
        return {e} if not content[e] else set().union(*(roots(p, (*seen, e)) for p in content[e]))
    for e, r in by_id.items():
        if set(r.acquisition.roots) != roots(e):
            out.append(f"{e}: roots {sorted(r.acquisition.roots)} should be {sorted(roots(e))}")
        old = r.acquisition.supersedes
        if old is not None:
            if old not in by_id:
                out.append(f"{e} replaces an unknown event {old}")
            elif by_id[old].release.order > r.release.order:
                out.append(f"{e} replaces {old}, which is delivered later")
            elif by_id[old].acquisition.origin != r.acquisition.origin:
                out.append(f"{e} replaces {old} at another origin")
    for asset in {r.acquisition.asset for r in records}:
        mine = sorted((r for r in records if r.acquisition.asset == asset), key=lambda r: r.order_key)
        now, last = 0.0, None
        for r in mine:
            a = r.acquisition
            if a.view == CLOCK and a.modality == "clock":
                if r.release.order == last:
                    out.append(f"{r.event_id}: two pass ends in one delivery")
                if a.origin.end <= a.origin.start or a.origin.start - (a.imputed_gap or 0) < now - 1e-6:
                    out.append(f"{r.event_id}: exposure does not advance")
                now, last = a.origin.end, r.release.order
            elif a.origin.end > now + 1e-6:
                out.append(f"{r.event_id}: describes exposure {a.origin.end} but arrives at {now}")
    return out
