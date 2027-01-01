"""What a query sees, as the event list the network reads, and the interventions of the training scenarios.

`Sight` is one query with its active evidence. Every event carries its release group: the number of the first query that could see it (B-003).
The foundation's `visible_prefix` decides what is visible; nothing here looks at the tables on its own.
"""

import re
from dataclasses import dataclass
from functools import cached_property

from . import common, registry
from .data import modality

FRESH = "fresh"


@dataclass(frozen=True)
class Event:
    """One recording as evidence. `variant` names the version of its payload that is read (encoders.VARIANTS)."""
    event_id: str
    modality: str  # registry.MODALITIES
    group: int
    source: int | None  # source group of the eight masks
    exposure: float  # end of what it describes, in the unit of the clock
    duration: float
    released: float  # exposure at the first query that saw it
    wall: tuple  # (acquired, delivered) in seconds, None where unknown
    roots: tuple
    acquisition_known: bool
    variant: str = "clean"


@dataclass(frozen=True)
class Sight:
    """The information set of one query. `prefix` is the only way to a payload."""
    prefix: object
    asset: object
    dataset: str
    number: int  # position of the query on its asset; orders groups, never an input
    exposure: float
    unit: str
    events: tuple  # Events in order of group
    scenario: str

    @property
    def query_id(self):
        return self.prefix.query.query_id

    @property
    def fresh(self):
        """What arrived since the previous query"""
        return tuple(e for e in self.events if e.group == self.number)


def _seconds(value, unit):
    return None if value is None or unit is None else value * common.contracts.WALL[unit]


def _exposure(q):
    f = registry.SECONDS.get(q.unit)
    if q.unit == "sensor_megasamples":
        return q.exposure, "sensor_megasamples"
    return q.exposure * f, "operating_s" if q.asset.dataset in ("xjtu", "cwru") else "cutting_s"


def _first(order, ends):
    return next((i for i, o in enumerate(ends) if o >= order), None)


class Timeline:
    """Queries of one asset and the prefixes behind them, under one intervention."""

    def __init__(self, cohort, asset, intervention=None, derived="proxy", variants=None):
        """derived: `proxy` lets a clause speak only for a recording whose feed was lost; `all` adds clauses as later views of known
        recordings (text ablation); `none` knows no clause, not even in place of a lost feed. variants: {event ID: payload variant}"""
        if derived not in ("proxy", "all", "none"):
            raise ValueError(f"unknown use of derived views {derived!r}")
        self.cohort, self.asset, self.derived, self.variants = cohort, asset, derived, variants or {}
        self.records, self.links = cohort.by_asset[asset], cohort.links_of.get(asset, [])
        self.intervention = intervention or common.replay.Intervention()
        self.queries = common.queries(self.records)
        self.ends = [q.order for q in self.queries]
        self._late = dict(self.intervention.late)
        self._jitter = int(self.intervention.name[7:]) / 100 if self.intervention.name.startswith("jitter_") else 0.0  # a wrong clock changes no table, only what it says
        self._sights, self._whole = {}, None

    def _group(self, record):
        i = _first(record.release.order, self.ends)
        return i + self._late.get(record.event_id, 0)

    def prefix(self, number):
        return common.visible_prefix(self.records, self.links, self.queries[number], self.intervention, self.cohort.registry)

    def exact(self, number):
        """From the event tables, for this query alone."""
        return self._sight(self.prefix(number), number)

    def _event(self, r, group):
        a, m = r.acquisition, modality(r)
        f = registry.SECONDS.get(a.origin.unit, 1.0)
        delivered = _seconds(r.release.available_at, a.wall_unit) if r.release.basis not in ("ordinal", "capture_time") and not r.release.basis.startswith("ordinal") else None
        if r.event_id in self._late:
            delivered = None
        sources = {registry.source_of(self.cohort.dataset, m)} if m != "text" else {registry.source_of(self.cohort.dataset, self._modality(e)) for e in a.roots}
        released, acquired = _exposure(self.queries[group])[0], _seconds(a.acquired_at, a.wall_unit)
        end = self._stamp(a.origin.end * f, released, a.roots or (r.event_id,))
        if self._jitter and acquired is not None and a.origin.unit in registry.SECONDS:  # the same wrong clock wrote both
            acquired = min(acquired + end - a.origin.end * f, acquired if delivered is None else max(delivered, acquired))
        return Event(r.event_id, m, group, next(iter(sources)) if len(sources) == 1 else None, end, (a.origin.end - a.origin.start) * f, released,
                     (acquired, delivered), tuple(sorted(a.roots)), a.quality.known, self.variants.get(r.event_id, "clean"))

    def _stamp(self, exposure, released, roots):
        """When a recording says that it was made. With a clock that is off by up to a share of the usual distance between two queries, the same for everything that
        was derived from one recording. No stamp lies after the release: that would be seen at once."""
        if not self._jitter:
            return exposure
        if not hasattr(self, "_step"):
            at = [_exposure(q)[0] for q in self.queries]
            gaps = sorted(b - a for a, b in zip(at, at[1:]) if b > a)
            self._step = gaps[len(gaps) // 2] if gaps else 0.0
        off = float(common.manifests.stream(0, what="clock jitter", recording=min(roots)).uniform(-1, 1)) * self._jitter * self._step
        return min(max(exposure + off, 0.0), max(released, exposure))

    @cached_property
    def acquisitions(self):
        """{event ID: acquisition} of everything that was recorded on this asset"""
        return {r.event_id: r.acquisition for r in self.records}

    @cached_property
    def children(self):
        """{event ID: what was made from it}"""
        out = {}
        for k in self.links:
            out.setdefault(k.parent, []).append(k.child)
        return out

    def _modality(self, event_id):
        if not hasattr(self, "_names"):
            self._names = {r.event_id: r.acquisition.modality for r in self.records}
        return self._names[event_id]

    def _sight(self, prefix, number):
        records = [r for r in prefix.active if self.derived != "none" or modality(r) != "text"]
        if self.derived == "all":
            known = {r.event_id for r in records}
            records += [r for r in prefix.records if r.acquisition.view == "clause" and r.event_id not in known and self.cohort.registry.refusal(r) is None]
        q = self.queries[number]
        exposure, unit = _exposure(q)
        events = sorted((self._event(r, self._group(r)) for r in records), key=lambda e: (e.group, e.exposure, e.event_id))
        return Sight(prefix, self.asset, self.cohort.dataset, number, exposure, unit, tuple(events), prefix.intervention)

    def _simple(self):
        """Evidence only accumulates: nothing is replaced, late, lost or delivered before its own recording, for which a clause would stand in until then."""
        if not hasattr(self, "_plain"):
            order = {r.event_id: r.release.order for r in self.records}
            self._plain = not (self._late or self.intervention.lost or any(
                r.acquisition.supersedes or any(order.get(e, -1) > r.release.order for e in r.acquisition.roots) for r in self.records))
        return self._plain

    def sight(self, number):
        if number not in self._sights:
            if self._simple():
                if self._whole is None:
                    self._whole = self.exact(len(self.queries) - 1)
                full = self._whole
                cut = _Cut(full.prefix, self.queries[number])
                exposure, unit = _exposure(self.queries[number])
                self._sights[number] = Sight(cut, self.asset, self.cohort.dataset, number, exposure, unit, tuple(e for e in full.events if e.group <= number), full.scenario)
            else:
                self._sights[number] = self.exact(number)
        return self._sights[number]


class _Cut:
    """An earlier query of a prefix whose evidence only accumulates. Payloads that were not delivered by then are refused."""

    def __init__(self, full, query):
        self._full, self.query, self.intervention, self.references = full, query, full.intervention, full.references
        self._seen = self.event_ids = frozenset(r.event_id for r in full.records if r.release.order <= query.order)

    def payload(self, store, event_id):
        if event_id not in self._seen:
            raise common.contracts.HiddenAccess(f"{event_id} is not visible at {self.query.query_id}")
        return store[event_id]


# scenarios of the training mix and of the robustness tables

TESTED = re.compile(r"natural|(history|feed)_without_(0?1?2?)(?<!_)|block_(0?1?2?)(?<!_)_[1-9]|delay_[012]_[1-9]|corrupt_[012]_(noise(10|20)|blur[13])|silent_[1-9]|jitter_[1-9][0-9]?")  # names that `tested` knows
SCENARIOS = dict(natural=0.50, deletion=0.20, block=0.15, delay=0.10, corruption=0.05)


def draw(cohort, asset, rng, mix=None):
    """One scenario for one asset: (name, Intervention, payload variants, log). Applied once, to recordings; what was derived from them follows."""
    I = common.replay.Intervention
    names = list(mix or SCENARIOS)
    p = [(mix or SCENARIOS)[n] for n in names]
    name = names[int(rng.choice(len(names), p=[v / sum(p) for v in p]))]
    records = cohort.by_asset[asset]
    ends = [q.order for q in common.queries(records)]
    raw = [r for r in records if r.acquisition.view == "raw" and _first(r.release.order, ends) is not None]
    present = sorted({registry.source_of(cohort.dataset, r.acquisition.modality) for r in raw} - {None})
    if name == "natural" or not present:
        return "natural", I(), {}, {}
    s = present[int(rng.integers(len(present)))]
    mine = [r for r in raw if registry.source_of(cohort.dataset, r.acquisition.modality) == s]
    at = {r.event_id: _first(r.release.order, ends) for r in mine}
    if name == "deletion":
        return name, I(f"deletion:{s}", never=frozenset(at)), {}, dict(source=s)
    if name == "block":
        length = int(rng.choice([1, 3, 5]))
        start = int(rng.integers(0, max(ends and len(ends) - length + 1, 1)))
        hit = frozenset(e for e, g in at.items() if start <= g < start + length)
        # half of the outages lose only the feed: what was derived from the recording elsewhere still arrives
        if rng.random() < 0.5:
            return name, I(f"feed_outage:{s}", lost=hit), {}, dict(source=s, start=start, length=length, feed_only=True)
        return name, I(f"outage:{s}", never=hit), {}, dict(source=s, start=start, length=length, feed_only=False)
    if name == "delay":
        n = int(rng.choice([1, 3]))
        late = tuple((e, n) for e, g in sorted(at.items()) if rng.random() < 0.5)
        exposure = [_exposure(q)[0] for q in common.queries(records)]
        real = [exposure[g + n] - exposure[g] for e, g in at.items() if (e, n) in late and g + n < len(exposure)]
        return name, I(f"delay:{s}:{n}", late=late), {}, dict(source=s, positions=n, terminal=sum(at[e] + n >= len(exposure) for e, _ in late), mean_exposure=float(sum(real) / len(real)) if real else None)
    kind = registry.KIND[mine[0].acquisition.modality]
    variant = str(rng.choice(["noise10", "noise20"] if kind == "signal" else ["blur1", "blur3"]))
    return name, I(f"corruption:{s}:{variant}"), {e: variant for e in at if rng.random() < 0.5}, dict(source=s, variant=variant)


def silence(cohort, asset, quiet, name):
    """Nothing is recorded in the release groups for which `quiet` holds. A query inside then reads the last group before, so it asks what an observation of
    that age is still worth. The first group always arrives."""
    records = cohort.by_asset[asset]
    ends = [q.order for q in common.queries(records)]
    groups = {r.event_id: _first(r.release.order, ends) for r in records if r.acquisition.view == "raw"}
    return common.replay.Intervention(name, never=frozenset(e for e, g in groups.items() if g and quiet(g)))


def aged(cohort, asset, rng):
    """Training replay with silent stretches of 1, 3 or 5 releases and one release between them"""
    n = len(common.queries(cohort.by_asset[asset]))
    quiet, g = set(), 1 + int(rng.integers(2))
    while g < n:
        length = int(rng.choice([1, 3, 5]))
        quiet |= set(range(g, g + length))
        g += length + 1
    return "aged", silence(cohort, asset, quiet.__contains__, "aged"), {}, dict(streaming=True)


def streams(name):
    """Scenarios in which a query without a fresh release reads the latest one"""
    return name.startswith("silent")


def tested(cohort, asset, name):
    """A named scenario for evaluation: natural, history_without_<sources>, feed_without_<sources>, delay_<source>_<n>, corrupt_<source>_<variant>, silent_<n>: after
    every release group n groups are missing, block_<sources>_<n>: n groups with and n groups without the sources, one after the other, or jitter_<n>: the stamps of the
    recordings are off by up to n % of the usual distance between two queries. <sources>: one digit or several (01, 02, 12, 012): an outage at the same time."""
    I, records = common.replay.Intervention, cohort.by_asset[asset]
    if name == "natural":
        return I(), {}
    if streams(name):
        n = int(name.split("_")[1])
        return silence(cohort, asset, lambda g: g % (n + 1) != 0, name), {}
    if name.startswith("jitter"):
        return I(name), {}
    kind, s, *rest = name.replace("history_without", "history").replace("feed_without", "feed").split("_")
    mine = frozenset(r.event_id for r in records if r.acquisition.view == "raw" and str(registry.source_of(cohort.dataset, r.acquisition.modality)) in s)
    if kind == "block":
        n, ends = int(rest[0]), [q.order for q in common.queries(records)]
        at = {r.event_id: _first(r.release.order, ends) for r in records if r.event_id in mine}
        return I(name, never=frozenset(e for e, g in at.items() if g is not None and g // n % 2)), {}
    if kind == "history":
        return I(name, never=mine), {}
    if kind == "feed":
        return I(name, lost=mine), {}
    if kind == "delay":
        return I(name, late=tuple((e, int(rest[0])) for e in sorted(mine))), {}
    if kind == "corrupt":
        return I(name), {e: rest[0] for e in mine}
    raise ValueError(f"unknown scenario {name!r}")
