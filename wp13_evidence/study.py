"""What one fit may use, how its queries are drawn and how their losses are averaged.

A `Study` binds data sets, readers and a scope. Everything fitted in it (scales, bins, references) comes from its training assets; validation assets
are part of the scope but not of those statistics. Held-out assets can be packed for a forecast, never read for a label.
"""

import dataclasses
import math
from collections import defaultdict
from dataclasses import dataclass

import torch

from . import common, history, registry, targets, views
from .packing import fit_transform, pack

FAMILY = dict(status="detection", onset="detection", wear="condition", grade="condition", damage="fault", fault="fault", life="prognosis")


def replay_of(cohort, asset, seed, number, mix=None):
    """Scenario `number` of an asset: 0 is what really happened, others are drawn from the training mix. The same numbers give the same replay
    in every process, so a teacher and a student see the same one. Negative numbers: silent stretches, for the utility of older observations."""
    if number == 0:
        return "natural", common.replay.Intervention(), {}, {}
    seed = seed if getattr(cohort, "replay_seed", None) is None else cohort.replay_seed
    if number < 0:
        return history.aged(cohort, asset, common.manifests.stream(seed, what="aged replay", asset=asset.key, number=-number))
    return history.draw(cohort, asset, common.manifests.stream(seed, what="replay", asset=asset.key, number=number), mix)


class Study:
    def __init__(self, cohorts, scope, readers, tasks=None, validation=(), fitted=None, derived="proxy"):
        """cohorts {data set: Cohort}; validation: assets of scope.fit that only judge; fitted: a FitTransform that was made for the same training assets"""
        self.cohorts, self.scope, self.readers, self.derived = dict(cohorts), scope, readers, derived
        wrong = set(validation) - set(scope.fit)
        if wrong:
            raise common.contracts.ContractError([f"{a.key} cannot validate: it is not in the scope" for a in wrong])
        self.validation = tuple(a for a in scope.fit if a in set(validation))
        self.training = tuple(a for a in scope.fit if a not in set(validation))
        self.train_scope = dataclasses.replace(scope, fit=self.training)
        self.fitted = fitted or fit_transform(self.train_scope, self.cohorts.values())
        if self.fitted.scope != self.train_scope.digest:
            raise common.contracts.ContractError(["the feature scales belong to other training assets"])
        self.tasks, self._supervision, self._times, self._events = tasks, None, {}, None

    @property
    def supervision(self):
        """Labels. Only touched by training and validation, never by a forecast."""
        if self._supervision is None:
            self._supervision = targets.Supervision(self.scope, self.cohorts.values(), self.tasks, self.training)
        return self._supervision

    def acquisition(self, event_id):
        if self._events is None:
            self._events = {r.event_id: r.acquisition for c in self.cohorts.values() for r in c.records}
        return self._events[event_id]

    def timeline(self, asset, replay=None):
        """replay: (name, Intervention, variants, log), default: what really happened"""
        if replay is None or replay[0] == "natural":
            if asset not in self._times:
                self._times[asset] = history.Timeline(self.cohorts[asset.dataset], asset, derived=self.derived)
            return self._times[asset]
        return history.Timeline(self.cohorts[asset.dataset], asset, replay[1], self.derived, replay[2])

    def reveals(self, asset, numbers=None, replay=None, streaming=False):
        t, streaming = self.timeline(asset, replay), streaming or bool(replay and replay[3].get("streaming"))
        return [views.reveal(t, int(k), streaming) for k in (range(len(t.queries)) if numbers is None else numbers)]

    def pack(self, reveals, **more):
        return pack(reveals, self.cohorts, self.readers, self.fitted, **more)

    def eligible(self, assets, tasks=None):
        """{asset: query numbers that carry a label of at least one task}"""
        rows = [r for n, r in self.supervision.rows.items() if tasks is None or n in tasks]
        out = {}
        for a in assets:
            q = self.timeline(a).queries
            keep = [i for i, v in enumerate(q) if any(v.query_id in r for r in rows)]
            if keep:
                out[a] = keep
        return out


class Sampler:
    """Data set, then asset, then query: 4 assets x 8 queries per update. An epoch draws every eligible query once in expectation."""

    def __init__(self, eligible, assets=4, queries=8):
        self.eligible, self.assets, self.queries = {a: list(v) for a, v in eligible.items() if v}, assets, queries
        if not self.eligible:
            raise ValueError("no eligible query: this fit has nothing to learn from")
        self.by = defaultdict(list)
        for a in sorted(self.eligible, key=lambda a: a.key):
            self.by[a.dataset].append(a)

    @property
    def steps(self):
        return max(1, math.ceil(sum(len(v) for v in self.eligible.values()) / (self.assets * self.queries)))

    def draw(self, rng):
        """[(asset, query numbers)], every asset at most once"""
        out, left = [], {d: list(rng.permutation(len(v))) for d, v in self.by.items()}
        for _ in range(self.assets):
            open_ = sorted(d for d, v in left.items() if v)
            if not open_:
                break
            d = open_[int(rng.integers(len(open_)))]
            a = self.by[d][left[d].pop()]
            q = self.eligible[a]
            out.append((a, sorted(int(q[i]) for i in rng.choice(len(q), min(self.queries, len(q)), replace=False))))
        return out


def ledger(draws, tasks, labelled):
    """{(task name, asset): coefficient} of the hierarchical mean: queries in an asset, assets in a data set, data sets in a task, tasks in a family, families.

    draws [(asset, query IDs)]; labelled(task, query ID) -> bool. Empty cells vanish and the rest is averaged; an absent task never counts as a
    perfect score. The coefficient applies to the sum over the labelled queries of the asset.
    """
    count = {(t, a): n for t in tasks for a, ids in draws if t.covers(a.dataset) and (n := sum(labelled(t, q) for q in ids))}
    data, sets, family = defaultdict(set), defaultdict(set), defaultdict(set)
    for t, a in count:
        data[t, a.dataset].add(a)
        sets[t].add(a.dataset)
        family[FAMILY[t.type]].add(t)
    return {(t.name, a): 1 / (n * len(data[t, a.dataset]) * len(sets[t]) * len(family[FAMILY[t.type]]) * len(family)) for (t, a), n in count.items()}


@dataclass
class Tally:
    """Numerators, denominators and support behind a reported loss."""
    rows: dict = dataclasses.field(default_factory=lambda: defaultdict(lambda: [0.0, 0.0, 0]))

    def add(self, name, value, weight, n):
        r = self.rows[name]
        r[0], r[1], r[2] = r[0] + value * weight, r[1] + weight, r[2] + n

    def mean(self, name):
        s, w, _ = self.rows[name]
        return s / w if w else float("nan")

    def record(self):
        return {k: dict(sum=v[0], weight=v[1], support=v[2], mean=self.mean(k)) for k, v in sorted(self.rows.items())}


def microbatches(study, draws, replays=None, streaming=False):
    """One batch per asset: histories stay short and a batch holds one data set. Yields (asset, Batch)."""
    for i, (a, numbers) in enumerate(draws):
        yield a, study.pack(study.reveals(a, numbers, None if replays is None else replays[i], streaming))


def supervised_loss(model, output, batch, supervision, weights, tally=None, reduce=True):
    """Weighted sum of normalized proper losses of a microbatch, averaged over its views. weights: the ledger."""
    from .heads import losses
    total, tasks = None, [t for t in supervision.tasks if t.name in output.params]
    found = supervision.batch(batch.query_ids, tasks)
    for t in tasks:
        fit, y = model.fits[t.name], found[t.name].to(batch.device)
        if not bool(y.known.any()):
            continue
        l = losses(t, fit, output.params[t.name], y)  # [Q, S]
        valid = view_valid(batch, output.masks)
        l = torch.where(valid, l, torch.full_like(l, math.nan))
        ok = torch.isfinite(l)
        if bool(torch.isinf(l).any()):
            raise FloatingPointError(f"{t.name}: probability zero for something that happened")
        per = torch.where(ok, l, torch.zeros_like(l)).sum(1) / ok.sum(1).clamp(min=1)
        w = torch.tensor([weights.get((t.name, a), 0.0) for a in batch.assets], dtype=torch.float64, device=batch.device) * ok.any(1)
        part = (per * w).sum() / fit.reference
        total = part if total is None else total + part
        if tally is not None:
            n = int(ok.any(1).sum())
            tally.add(t.name, float(per.detach()[ok.any(1)].mean()) if n else 0.0, float(w.sum()), n)
    return total


def view_valid(batch, masks):
    """[Q, S]: the view can occur. The view that holds everything always can."""
    return (masks < 0) | batch.mask_valid.gather(1, masks.clamp(min=0))


def eligible_types(dataset, supervision):
    return sorted({t.type for t in supervision.tasks if t.covers(dataset)})


def describe(study):
    """Support of a fit, written beside its result"""
    s = study.supervision
    return dict(scope=study.scope.digest, training=[a.key for a in study.training], validation=[a.key for a in study.validation], tasks={
        n: dict(queries=f.queries, assets=f.assets, reference=f.reference, bins=f.bins, horizon_reference={str(h): v for h, v in f.horizon_reference.items()})
        for n, f in s.fits.items()}, unsupported={d: {t: registry.reason(d, t) for t in registry.QUERY_TYPES[:7] if t not in eligible_types(d, s)} for d in study.cohorts})
