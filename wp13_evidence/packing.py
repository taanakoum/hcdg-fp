"""Sights -> tensors. Recordings are read once per batch, events of different queries share rows where one history extends the other.

Nothing learned happens here except `FitTransform`, whose numbers come from the training assets of one scope and are stored with its digest.
"""

import dataclasses
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch

from . import common, registry
from .registry import CONTEXT, KINDS, MODALITIES, UNITS

META = 16
PAD = 1 << 30
RECENT = 4  # older observations that enter the evidence graph


# numbers that describe an event

def raw_meta(event, payload):
    """(4 times, 4 known, 4 shares, 4 known) of one recording. Nothing here may depend on what else arrived: a concealed source would show in the
    metadata of its neighbours. The wall age at the query is unknown, because no data set gives the wall time of a query apart from its recordings."""
    acquired, delivered = event.wall
    times = [event.duration if event.duration > 0 else None, event.released - event.exposure, None, None if None in (acquired, delivered) else delivered - acquired]
    q, k = payload.quality, payload.known
    shares = [(q[1], k[1]), (1 - q[0], k[0]), (q[3], k[3]), (q[4], k[4])]
    return (np.array([0.0 if v is None else math.log1p(max(v, 0.0)) for v in times], np.float32), np.array([v is not None for v in times]),
            np.array([v if ok else 0.0 for v, ok in shares], np.float32), np.array([bool(ok) for _, ok in shares]))


def raw_quality(event, payload):
    """Eight documented quality fields and whether each is known"""
    q, k = payload.quality.copy(), payload.known.copy()
    q[7], k[7] = 1.0, event.acquisition_known
    return np.where(k, q, 0.0).astype(np.float32), k


def raw_context(context):
    v = np.array([context.get(f, 0.0) for f in CONTEXT], np.float32)
    return v, np.array([f in context for f in CONTEXT])


@dataclass(frozen=True)
class FitTransform:
    """Medians and spreads of the training assets of one scope. A spread below 1e-6 counts as 1e-6."""
    scope: str
    meta: dict  # unit -> [median, IQR] of the four times
    shares: list
    quality: list
    context: list
    clock: dict  # unit -> size of a usual pass, for clocks that do not count seconds
    level: list  # usual size of each signal channel

    @property
    def digest(self):
        return common.contracts.digest(dataclasses.asdict(self))

    def record(self):
        return dataclasses.asdict(self)

    @staticmethod
    def _apply(x, known, stats):
        m, s = np.asarray(stats, np.float32)
        return np.where(known, np.clip((x - m) / s, -10, 10), 0.0).astype(np.float32)

    def event(self, meta, unit):
        t, tk, s, sk = meta
        return np.concatenate([self._apply(t, tk, self.meta.get(unit, [[0.0] * 4, [1.0] * 4])), tk, self._apply(s, sk, self.shares), sk]).astype(np.float32)

    def qualities(self, q, k):
        return np.concatenate([self._apply(q, k, self.quality), k]).astype(np.float32)

    def settings(self, v, k):
        return np.concatenate([self._apply(v, k, self.context), k]).astype(np.float32)

    def clocks(self, value, unit):
        """Seconds, or a number that a usual pass moves by 100 where a clock counts something else. 0 for a clock that the training assets did not have"""
        return value if unit in registry.SECONDS else 100.0 * value / self.clock[unit] if unit in self.clock else 0.0

    def knows(self, unit):
        return unit in registry.SECONDS or unit in self.clock


def _robust(rows, known):
    """[[median], [IQR]] per column over the known entries"""
    m, s = [], []
    for x, k in zip(np.asarray(rows, float).T, np.asarray(known, bool).T):
        v = x[k]
        m.append(float(np.median(v)) if len(v) else 0.0)
        s.append(max(float(np.subtract(*np.percentile(v, [75, 25]))), 1e-6) if len(v) else 1.0)
    # a column that never varies says nothing: keep it at zero instead of blowing up what is left of it
    return [m, [v if v > 1e-6 else 1.0 for v in s]]


def raw_facts(cohort, asset):
    """(unit, times, shares, quality, settings, passes, levels) that the recordings of one asset bring to the scales. Nothing is fitted here and no other asset enters, so it is done once per
    asset and not once per fit."""
    known = cohort.__dict__.setdefault("raw_facts", {})
    if asset not in known:
        from .history import Timeline, _exposure
        t = Timeline(cohort, asset)
        if not t.queries:
            known[asset] = None
            return None
        s, before, times, shares, quality, context, passes, level = t.sight(len(t.queries) - 1), 0.0, [], [], [], [], [], []
        for e in s.events:
            p = s.prefix.payload(cohort.payloads, e.event_id)
            x, k, y, l = raw_meta(e, p)
            times.append((x, k))
            shares.append((y, l))
            quality.append(raw_quality(e, p))
            context.append(raw_context({**cohort.context.get(asset, {}), **p.measured}))
            if p.kind == "signal":
                level += [(name, float(size)) for name, size, ok in zip(p.channels, p.values.std(axis=(0, 2)), p.valid if p.valid is not None else [True] * len(p.channels)) if ok]
        for q in t.queries:
            now = _exposure(q)[0]
            passes.append(now - before)
            before = now
        known[asset] = s.unit, times, shares, quality, context, passes, level
    return known[asset]


def fit_transform(scope, cohorts):
    """From the training assets of `scope` only."""
    meta, shares, quality, context, passes, level = defaultdict(list), [], [], [], defaultdict(list), defaultdict(list)
    for c in cohorts:
        for a in scope.fit:
            found = raw_facts(c, a) if a in c.by_asset else None
            if found is None:
                continue
            unit, *rows, steps, sizes = found
            for to, new in zip((meta[unit], shares, quality, context, passes[unit]), (*rows, steps)):
                to += new
            for name, size in sizes:
                level[name].append(size)
    if not shares:
        raise ValueError("no training recording in this scope")
    stats = lambda rows: _robust([r[0] for r in rows], [r[1] for r in rows])
    return FitTransform(scope.digest, {u: stats(v) for u, v in meta.items()}, stats(shares), stats(quality), stats(context),
                        {u: float(np.median(v)) for u, v in passes.items() if u not in registry.SECONDS},
                        [float(np.median(level[c])) if level.get(c) else 1.0 for c in registry.CHANNELS])


# tensors

@dataclass
class Items:
    """Recordings of one kind with the same layout. `at` [I] is the number of each among all items of its kind."""
    kind: str
    at: torch.Tensor
    modality: torch.Tensor  # [I]
    values: torch.Tensor  # native tokens [I, P, d] or raw input
    valid: torch.Tensor
    place: torch.Tensor
    channel: torch.Tensor
    hidden: torch.Tensor
    raw: bool
    rate: float | None = None
    channels: torch.Tensor | None = None  # [C] for raw signals
    numbers: torch.Tensor | None = None
    numbers_valid: torch.Tensor | None = None


@dataclass
class Batch:
    """V events, N rows, Q queries. Indices are -1 where nothing is."""
    items: list
    counts: dict  # kind -> number of items
    ev_item: dict  # kind -> [V, R]
    ev_modality: torch.Tensor  # [V]
    ev_meta: torch.Tensor  # [V, 16]
    ev_context: torch.Tensor  # [V, 2 len(CONTEXT)]
    ev_quality: torch.Tensor  # [V, 16]
    ev_time: torch.Tensor  # [V, 3] exposure, elapsed release time, release lag
    ev_known: torch.Tensor
    ev_unit: torch.Tensor  # [V]
    row_event: torch.Tensor  # [N, E]
    row_group: torch.Tensor  # [N, E], PAD where empty
    q_row: torch.Tensor  # [Q]
    q_group: torch.Tensor  # [Q]: events of an earlier group are the common prefix
    q_time: torch.Tensor  # [Q, 3] exposure, elapsed release time, exposure since the last recording
    q_known: torch.Tensor
    q_unit: torch.Tensor
    q_context: torch.Tensor
    f_event: torch.Tensor  # [Q, F] fresh events
    f_source: torch.Tensor  # [Q, F] 0..2, -1 where empty or outside the source groups
    f_member: torch.Tensor  # [Q, 8, F] survives under this mask
    f_offset: torch.Tensor  # [Q, F, 2] log1p release age, log1p age of the acquisition
    mask_valid: torch.Tensor  # [Q, 8]
    edge_valid: torch.Tensor  # [Q, 12]
    face_valid: torch.Tensor  # [Q, 6]
    r_event: torch.Tensor  # [Q, RECENT] latest events of the common prefix
    r_offset: torch.Tensor  # [Q, RECENT, 2]
    f_root: torch.Tensor  # [Q, F, F + RECENT] shares a recording with it
    datasets: list = field(default_factory=list)  # per query; selects heads and losses, never an input
    assets: list = field(default_factory=list)
    query_ids: list = field(default_factory=list)
    event_ids: list = field(default_factory=list)
    event_roots: list = field(default_factory=list)
    row_assets: list = field(default_factory=list)
    # read by the evidence graph of V5 only
    ev_source: torch.Tensor | None = None  # [V] 0..2, -1 outside the source groups
    ev_start: torch.Tensor | None = None  # [V] exposure at which the acquisition began, in the unit of ev_time

    @property
    def device(self):
        return self.ev_modality.device

    @property
    def dataset(self):
        """Heads and losses belong to one data set; batches of different ones are accumulated, not mixed."""
        if len(set(self.datasets)) != 1:
            raise ValueError("a supervised batch holds one data set")
        return self.datasets[0]

    def __len__(self):
        return len(self.query_ids)

    def to(self, device, dtype=None):
        """dtype: also changes the float32 numbers (float64 for precision checks); clocks and identities keep their type"""
        def move(x):
            if isinstance(x, torch.Tensor):
                return x.to(device, dtype if dtype is not None and x.dtype == torch.float32 else x.dtype, non_blocking=True)
            if isinstance(x, Items):
                return dataclasses.replace(x, **{f.name: move(getattr(x, f.name)) for f in dataclasses.fields(x) if isinstance(getattr(x, f.name), torch.Tensor)})
            if isinstance(x, dict):
                return {k: move(v) for k, v in x.items()}
            return [move(v) for v in x] if isinstance(x, list) and x and isinstance(x[0], Items) else x
        return dataclasses.replace(self, **{f.name: move(getattr(self, f.name)) for f in dataclasses.fields(self)})


def _rows(sights):
    """[(events of the row, [index of each sight in it])]: a history shares the row of a longer one that begins with it."""
    order, rows = sorted(range(len(sights)), key=lambda i: -sights[i].number), []
    for i in order:
        s = sights[i]
        for events, owner, members in rows:
            if owner[0] == s.asset and owner[1] == s.scenario and tuple(e for e in events if e.group <= s.number) == s.events:
                members.append(i)
                break
        else:
            rows.append((s.events, (s.asset, s.scenario), [i]))
    return rows


def pack(reveals, cohorts, readers, fitted, variant_of=None, hidden=None):
    """Tensors of a list of `views.Reveal`.

    cohorts: {data set: Cohort}; readers: {kind: encoders.Reader}; fitted: FitTransform; variant_of: function (Event) -> payload variant, for
    pretraining; hidden: {event ID: positions to hide}, for localization. Payloads are fetched through the prefix of a query that sees them.
    """
    sights = [r.sight for r in reveals]
    rows, items, index, opened = _rows(sights), {k: [] for k in KINDS}, {}, {}
    events, ev_items, event_index = [], [], {}

    def item(sight, e):
        variant = (variant_of(e) if variant_of else None) or e.variant
        key = (e.event_id, variant)
        if key not in index:
            c = cohorts[sight.dataset]
            if id(sight) not in opened:  # what this query may see, asked once; anything else still goes to the prefix, which refuses it
                opened[id(sight)] = sight.prefix.event_ids
            p = c.payloads[e.event_id] if e.event_id in opened[id(sight)] else sight.prefix.payload(c.payloads, e.event_id)
            h = None if hidden is None else hidden.get(e.event_id)
            n = readers[p.kind].read(p, variant, h)
            index[key] = (p.kind, len(items[p.kind]), p)
            items[p.kind].append((n, MODALITIES.index(e.modality), p))
        return index[key]

    def packed(sight, group, origin):
        """Views of one recording that arrive together are one event. origin: earliest wall time of earlier groups, None if there is none"""
        out = []
        by = defaultdict(list)
        for e in group:
            by[e.roots].append(e)
        for views in by.values():
            views = sorted(views, key=lambda e: e.modality == "text")
            key = origin, *((e.event_id, e.group, e.variant, e.released) for e in views)
            if key not in event_index:
                lead, found = views[0], [item(sight, e) for e in views]
                payload = found[0][2]
                unit, c = sight.unit, cohorts[sight.dataset]
                at = lead.wall[1]
                event_index[key] = len(events)
                events.append(dict(
                    modality=MODALITIES.index(lead.modality), meta=fitted.event(raw_meta(lead, payload), unit), quality=fitted.qualities(*raw_quality(lead, payload)),
                    context=fitted.settings(*raw_context({**c.context.get(sight.asset, {}), **payload.measured})), unit=UNITS.index(unit),
                    time=(fitted.clocks(lead.exposure, unit), 0.0 if None in (at, origin) else at - origin, 0.0 if None in lead.wall else at - lead.wall[0]),
                    known=(fitted.knows(unit), None not in (at, origin), None not in lead.wall), ids=tuple(e.event_id for e in views), source=lead.source, exposure=lead.exposure,
                    released=lead.released, roots=lead.roots, start=fitted.clocks(max(lead.exposure - max(lead.duration, 0.0), 0.0), unit)))
                ev_items.append(found)
            out.append(event_index[key])
        return out

    place, row_events, row_groups = {}, [], []
    q_row = [0] * len(sights)
    for n, (evs, _, members) in enumerate(rows):
        lead = sights[max(members, key=lambda i: sights[i].number)]
        ids, groups, by, origin = [], [], defaultdict(list), None
        for e in evs:
            by[e.group].append(e)
        for g in sorted(by):
            got = packed(lead, by[g], origin)  # never from the group itself: a concealed source would move the clock of the others
            origin = min([e.wall[1] for e in by[g] if e.wall[1] is not None] + ([] if origin is None else [origin]), default=None)
            ids += got
            groups += [g] * len(got)
        row_events.append(ids)
        row_groups.append(groups)
        for i in members:
            q_row[i] = n
            b = reveals[i].boundary
            place[i] = [v for v, g in zip(ids, groups) if g == b], [v for v, g in zip(ids, groups) if g < b]

    if not events:  # nothing has arrived for any query: one unreadable event that no row points to, so that every lookup has a row
        events.append(dict(modality=0, meta=np.zeros(META), quality=np.zeros(16), context=np.zeros(2 * len(CONTEXT)), unit=0, time=(0.0,) * 3, known=(False,) * 3, ids=(), source=None,
                           exposure=0.0, released=0.0, roots=(), start=0.0))
        ev_items.append([])

    def padded(lists, fill, width=None):
        width = max([len(v) for v in lists] + [1]) if width is None else width
        return torch.tensor([list(v) + [fill] * (width - len(v)) for v in lists], dtype=torch.int64)

    from .views import EDGES, FACES, MASKS
    fresh = [place[i][0] for i in range(len(sights))]
    recent = [place[i][1][-RECENT:] for i in range(len(sights))]
    F = max([len(v) for v in fresh] + [1])
    member = np.zeros((len(sights), MASKS, F), bool)
    f_offset, r_offset = np.zeros((len(sights), F, 2), np.float32), np.zeros((len(sights), RECENT, 2), np.float32)
    root = np.zeros((len(sights), F, F + RECENT), bool)
    for i, r in enumerate(reveals):
        unit = r.sight.unit
        for s in range(MASKS):
            if r.members[s] is not None:
                keep = set(r.members[s])
                for j, v in enumerate(fresh[i]):
                    member[i, s, j] = bool(keep & set(events[v]["ids"]))
        for table, vs in ((f_offset, fresh[i]), (r_offset, recent[i])):
            for j, v in enumerate(vs):
                ages = r.sight.exposure - events[v]["released"], r.sight.exposure - events[v]["exposure"]
                table[i, j] = [math.log1p(max(fitted.clocks(a, unit), 0.0)) for a in ages]
        for j, v in enumerate(fresh[i]):
            for l, w in list(enumerate(fresh[i])) + [(F + l, w) for l, w in enumerate(recent[i])]:
                root[i, j, l] = bool(set(events[v]["roots"]) & set(events[w]["roots"])) and v != w

    q_time, q_known, q_context = [], [], []
    for i, s in enumerate(sights):
        settings = dict(cohorts[s.dataset].context.get(s.asset, {}))
        for e in s.events:  # the latest measurement that this query has seen, unless it is the reveal: a query must not know what is concealed
            if e.group < reveals[i].boundary:
                settings |= item(s, e)[2].measured
        q_context.append(fitted.settings(*raw_context(settings)))
        now = fitted.clocks(s.exposure, s.unit)
        seen = [e.exposure for e in s.events if e.group < reveals[i].boundary]  # the clock of a query must not tell that something concealed arrived
        q_time.append((now, 0.0, fitted.clocks(s.exposure - max(seen), s.unit) if seen else 0.0))
        q_known.append((fitted.knows(s.unit), False, bool(seen) and fitted.knows(s.unit)))
    ft = lambda rows, width: torch.from_numpy(np.array(rows, np.float32).reshape(-1, width))
    kinds = {k: padded([[at for kind, at, _ in found if kind == k] for found in ev_items] or [[]], -1) for k in KINDS}
    batch = Batch(
        _group(items), {k: len(v) for k, v in items.items()}, kinds, torch.tensor([e["modality"] for e in events], dtype=torch.int64), ft([e["meta"] for e in events], META),
        ft([e["context"] for e in events], 2 * len(CONTEXT)), ft([e["quality"] for e in events], 16), torch.tensor([e["time"] for e in events], dtype=torch.float64).reshape(-1, 3),
        torch.tensor([e["known"] for e in events], dtype=torch.bool).reshape(-1, 3), torch.tensor([e["unit"] for e in events], dtype=torch.int64),
        padded(row_events, -1), padded(row_groups, PAD), torch.tensor(q_row), torch.tensor([r.boundary for r in reveals]), torch.tensor(q_time, dtype=torch.float64),
        torch.tensor(q_known, dtype=torch.bool), torch.tensor([UNITS.index(s.unit) for s in sights]),
        ft(q_context, 2 * len(CONTEXT)),
        padded(fresh, -1, F), torch.tensor([[-1 if events[v]["source"] is None else events[v]["source"] for v in vs] + [-1] * (F - len(vs)) for vs in fresh]),
        torch.from_numpy(member), torch.from_numpy(f_offset), torch.tensor([[r.valid(s) for s in range(MASKS)] for r in reveals]),
        torch.tensor([[r.edge(e) for e in EDGES] for r in reveals]), torch.tensor([[r.face(f) for f in FACES] for r in reveals]),
        padded(recent, -1, RECENT), torch.from_numpy(r_offset), torch.from_numpy(root),
        [s.dataset for s in sights], [s.asset for s in sights], [s.query_id for s in sights], [e["ids"] for e in events], [e["roots"] for e in events], [o[0] for _, o, _ in rows],
        torch.tensor([-1 if e["source"] is None else e["source"] for e in events], dtype=torch.int64), torch.tensor([e["start"] for e in events], dtype=torch.float64))
    return batch


def _group(items):
    """Items of one kind and one layout side by side. The number of an item stays the order in which it was read."""
    out = []
    for kind, rows in items.items():
        by = defaultdict(list)
        for i, (n, m, p) in enumerate(rows):
            by[n.values.shape, n.raw, p.rate if n.raw else None, p.channels if n.raw else None].append((i, n, m))
        for (_, raw, rate, channels), part in by.items():
            stack = lambda name: torch.from_numpy(np.stack([getattr(n, name) for _, n, _ in part]))
            g = Items(kind, 0, torch.tensor([m for *_, m in part]), stack("values"), stack("valid"), stack("place"), stack("channel"), stack("hidden"), raw, rate,
                      torch.tensor([registry.CHANNELS.index(c) for c in channels]) if raw and channels else None)
            if part[0][1].numbers is not None:
                g.numbers, g.numbers_valid = stack("numbers"), stack("numbers_valid")
            g.at = torch.tensor([i for i, *_ in part])
            out.append(g)
    return out
