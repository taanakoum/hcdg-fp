"""Under which circumstances a forecast is made (V3.1, E1): what was delivered, and what the forecaster does with it.

    natural            what was really recorded
    anchored           one blinded reading of the present wear is told to every competitor; it is conditioned on once
    matched            the distribution of present wear is taken from the control, so that only the rate can differ
    feeds-SVT          signal, vision and text feeds on (1) or off (0); a sentence stands in for a lost recording of its source
    late-N             all photos reach the forecaster N passes late and are placed where they were made (no sentences, so no early copy)
    late-N-arrival     the same deliveries, wrongly taken for readings of the pass at which they arrive
    copies-twice       every recording counted twice, as if a copy of it were new evidence: the mistake that the lineage prevents
    history-only       every reading replaced by the one before it of the same source: nothing in it that the history does not hold (3.3)
    independent-product   every family of sources filtered alone and the posteriors multiplied as if they were independent (E6)
    copied-80, copied-120   passes whose clock was copied from another pass last 20% less or more (1.1)
    gaps-out           time that was filled in between passes does not count as cutting (1.1)
    masks-alone        no reading at all; only whether the machine delivered its signal, by a release model fitted on training tools (B2)
    masks-and-content  the same beside the readings
    exchanged-between, exchanged-within, exchanged-none   the rate evidence of other tools at the same damage and age, of other passes of the tool, or none (3.2)
    outage-signal, outage-vision, outage-everything
                       contiguous failures: in every second block of ten passes (11-20, 31-40, ...) the recordings of the feed were never made.
                       What would have been derived from them, sentences too, does not exist either; and as a log is written only
                       for a pass with a recorded force, an outage of the signals takes the whole log of those passes, the sentences about
                       photos too. `everything` is a simultaneous outage (V4, III.2)
    severity-D         the readings, and a mask whose log odds change by D per 100 um of wear: declared values, not estimates (B2)
"""

import re
from dataclasses import dataclass, replace

import numpy as np
import torch

from p14_common.contracts import ContractError
from p14_common.replay import Intervention, queries
from p14_common.splits import FitScope

from . import availability
from .evaluate import Forecaster
from .observations import SOURCES, Proxies
from .process import Noise, State

FEEDS = dict(signal=("force", "vibration", "current", "sound", "acoustic"), vision=("tool_photo", "chip_photo", "work_photo", "tool_band"),
             text=("text_force", "text_chip", "text_work", "text_photo", "text_series"))
BLOCK, OUTAGE = 10, re.compile(r"outage-(signal|vision|everything)")  # passes of a block
EXCHANGED = ("exchanged-between", "exchanged-within", "exchanged-none")
FACTORIAL = tuple(f"feeds-{s}{v}{t}" for s in (1, 0) for v in (1, 0) for t in (1, 0))


@dataclass(frozen=True)
class Scenario:
    name: str
    anchored: bool = False
    matched: bool = False
    dating: str = "origin"
    twice: bool = False
    stale: bool = False
    clocks: tuple = ()  # (factor on copied durations, whether filled gaps are taken out)
    product: bool = False
    mask: tuple = ()  # (severity or None for the fitted one, whether the readings are used)
    exchange: str = ""  # where the rate evidence comes from: between, within or none


def scenario(name):
    if name == "natural" or name in FACTORIAL or re.fullmatch(r"late-\d+", name) or OUTAGE.fullmatch(name):
        return Scenario(name)
    if name in ("anchored", "matched"):
        return Scenario(name, **{name: True})
    if name == "copies-twice":
        return Scenario(name, twice=True)
    if name == "history-only":
        return Scenario(name, stale=True)
    if re.fullmatch(r"late-\d+-arrival", name):
        return Scenario(name, dating="arrival")
    if name == "independent-product":
        return Scenario(name, product=True)
    if re.fullmatch(r"copied-\d+", name) or name == "gaps-out":
        return Scenario(name, clocks=(1.0, True) if name == "gaps-out" else (int(name.split("-")[1]) / 100, False))
    if name in ("masks-alone", "masks-and-content"):
        return Scenario(name, mask=(None, name != "masks-alone"))
    if re.fullmatch(r"severity-[+-]\d+(\.\d+)?", name):
        return Scenario(name, mask=(float(name[9:]), True))
    if name in EXCHANGED:
        return Scenario(name, exchange=name.removeprefix("exchanged-"))
    raise ContractError(f"unknown scenario {name!r}")


def intervention(name, records):
    """What the scenario does to the deliveries of one tool."""
    of = lambda feed: [r for r in records if r.acquisition.modality in FEEDS[feed]]
    if name.startswith("feeds-") and name != "feeds-111":
        on = dict(zip(("signal", "vision", "text"), name[6:]))
        # a recording that is lost leaves its sentence; without the text feed the sentence is lost as well
        return Intervention(name, lost=frozenset(r.event_id for f, v in on.items() if v == "0" for r in of(f)))
    if name.startswith("late-"):
        n = int(name.split("-")[1])
        return Intervention(name, lost=frozenset(r.event_id for r in of("text")), late=tuple((r.event_id, n) for r in of("vision")))
    if OUTAGE.fullmatch(name):
        kind = name.split("-")[1]
        ends = np.array([q.exposure for q in queries(records, records[0].acquisition.asset)]) if records else np.array([])
        of_feed = {m for f in (("signal", "vision") if kind == "everything" else (kind,)) for m in FEEDS[f]}
        out = lambda r: r.acquisition.modality in of_feed and (int(np.searchsorted(ends, r.acquisition.origin.end - 1e-6)) // BLOCK) % 2 == 1
        return Intervention(name, never=frozenset(r.event_id for r in records if out(r)))
    return Intervention(name)


def measured(scope, labels, queries):
    """{query ID: um} of the tool to be forecast, for the measured regime only. Every value belongs to its own query; the forecaster gets
    the one of the query it answers and never a later one."""
    own = FitScope("development", scope.predict, ())
    at = {q.query_id for q in queries}
    return {o.query_id: float(o.value) for o in labels.outcomes(own, "raw_wear") if o.query_id in at and o.value is not None}


class Wrong(Forecaster):
    """Mistakes on purpose, as controls: evidence dated at its arrival, the same recording counted twice, and readings that only repeat what
    the source said before."""

    def __init__(self, parts, store, how, **about):
        super().__init__(parts, store, **about)
        self.how = how

    def adjust(self, events, prox):
        if self.how.dating == "arrival" and len(events.ids):
            due = np.array([events.passes[np.searchsorted(events.end_release[events.passes], r)] if r <= events.end_release[events.passes[-1]] else len(events.s) - 1 for r in events.release])
            at = np.maximum(events.at, due)
            i = np.lexsort((events.src, events.release, at))
            events = replace(events, at=at, begin=np.where(at > events.at, at, events.begin))
            events = replace(events, **{k: tuple(getattr(events, k)[j] for j in i) for k in ("ids", "digests")},
                             **{k: getattr(events, k)[i] for k in ("src", "begin", "at", "release", "place", "wall", "meta")})
            prox = prox.take(i)
        if self.how.twice and len(events.ids):
            n = len(events.ids)
            i = np.repeat(np.arange(n), 2)
            again = np.arange(2 * n) % 2 == 1
            events = replace(events, ids=tuple(events.ids[j] + ("#again" if a else "") for j, a in zip(i, again)), digests=tuple(events.digests[j] for j in i),
                             **{k: getattr(events, k)[i] for k in ("src", "begin", "at", "release", "place", "wall", "meta")})
            prox = Proxies(prox.z[i], prox.sd[i], prox.vector[i])
        if self.how.stale and len(events.ids):
            z = prox.z.copy()
            for k in np.unique(events.src):
                i = np.flatnonzero(events.src == k)
                z[i[1:]] = prox.z[i[:-1]]  # the readings are in the order in which they were made
                z[i[0]] = np.nan  # before the first one the source had said nothing
            prox = replace(prox, z=z)
        return events, prox


class Clocked(Forecaster):
    """Other durations for the passes whose clock is in doubt. Everything after them moves along."""

    def __init__(self, parts, store, clocks, **about):
        super().__init__(parts, store, **about)
        self.clocks = clocks

    def timeline(self, prefix):
        self.ends = [c.acquisition for c in prefix.clocks]
        return super().timeline(prefix)

    def adjust(self, events, prox):
        return reclocked(events, [a.clock_quality == "copied" for a in self.ends], [(a.imputed_gap or 0.0) / events.unit for a in self.ends], *self.clocks), prox


def reclocked(events, copied, gap, factor, without_gaps):
    """The events with passes of another length. A recording keeps its length up to the end of its pass, or is scaled with the pass."""
    P, s = events.passes, events.s
    old = np.concatenate([[0.0], s[P]])
    d = np.diff(old)
    new_d = np.maximum(d - np.asarray(gap), 1e-3) if without_gaps else np.where(copied, factor, 1.0) * d
    new, out = np.concatenate([[0.0], np.cumsum(new_d)]), s.copy()
    for g in range(1, len(s)):
        k = int(np.searchsorted(old, s[g] - 1e-9))  # the pass that s[g] lies in or ends
        back = old[k] - s[g]
        out[g] = max(new[k - 1], new[k] - (back if without_gaps else back * new_d[k - 1] / d[k - 1] if d[k - 1] > 0 else 0.0))
    return replace(events, s=out)


class Masked(Forecaster):
    """What the machine delivered is evidence on the wear, by the release model of the training tools or a declared severity."""

    def __init__(self, parts, store, severity, content, **about):
        r = parts.release
        if r is None:
            raise ContractError("no release model was fitted")
        delta = r.full[3] if severity is None else severity
        every = tuple(range(len(SOURCES[parts.dataset].names)))
        parts = replace(parts, settings=replace(parts.settings, severity=delta), digest=parts.digest + "/mask", **({} if content else dict(absent=every)))
        super().__init__(parts, store, **about)
        self.severity = severity

    def timeline(self, prefix):
        events, prox, tl = super().timeline(prefix)
        s, came = availability.deliveries({r.event_id: r for r in (*prefix.records, *prefix.clocks)}.values(), FEEDS["signal"])
        return events, prox, availability.told(tl, events, self.parts.release, came, self.severity)


class Product(Forecaster):
    """The control that treats sources as independent (E6): a normal law of (wear, u, v) from every family alone, multiplied with the common
    part, the forecast without any reading, counted once. Errors that sources share, their order and their dependence on the state are lost."""

    def __init__(self, parts, store, **about):
        super().__init__(parts, store, **about)
        if parts.process.memory is not None or self.anchors is not None or self.damage is not None or parts.offsets is not None:
            raise ContractError("the product of independent posteriors is a control of the plain model")
        families = SOURCES[parts.dataset].families
        only = lambda f: Forecaster(replace(parts, absent=tuple(k for k, g in enumerate(families) if g != f), digest=f"{parts.digest}/{f}"), store, **about)
        self.each, self.clock = {f: only(f) for f in sorted(set(families))}, only(None)

    def present(self, prefix):
        x, lw, _, anchor, (out, tl, _, _) = self.clock.present(prefix)
        m0, P0 = moments(x, lw)
        P, e = P0.copy(), P0 @ m0
        events, prox, _ = self.timeline(prefix)
        for f, one in self.each.items():
            if any(SOURCES[self.parts.dataset].families[k] == f for k in events.src):
                m, Pf = moments(*one.present(prefix)[:2])
                value, axes = np.linalg.eigh(Pf - P0)
                keep = axes[:, value > 0] @ axes[:, value > 0].T  # finite particles can make a posterior look wider than the prior somewhere
                P, e = P + keep @ (Pf - P0) @ keep, e + keep @ (Pf @ m - P0 @ m0)
        cov = np.linalg.inv(P)
        z = Noise(self.parts.seed, "cpu", query=prefix.query.query_id, stage="product").normal((self.paths, 3)).numpy()
        y = torch.as_tensor(cov @ e + z @ np.linalg.cholesky(cov).T, device=self.device)[None]
        y = State(y[..., 0].clamp_min(0.0), y[..., 1], y[..., 2])
        return y, torch.full_like(y.W, -float(np.log(self.paths))), y, anchor, (out, tl, events, prox)


class Exchanged(Forecaster):
    """The rate evidence of every reading replaced, with its damage evidence, the clock and the context as they are, and the whole forecast computed
    again (3.2). An intervention on the representation of the model; no tool need exist that looks like this.

        between   by that of a reading of the same source on a training tool, at a wear within the tolerance and an age within the exposure band of the
                  reader; the donors were read by readers that did not see them. A reading without such a donor loses its rate evidence
        within    by that of another reading of the same tool, source and place in the cycle of passes: every tool keeps its own level of the feature
        none      by nothing
    If the forecasts of `between` are as good as those as read, the rate evidence carries nothing that the damage does not (rule of A-H1)."""

    def __init__(self, parts, store, how, donors, tolerance=10.0, band=1.0, seed=0, **about):
        super().__init__(parts, store, **about)
        self.how, self.near, self.band, self.chance, self.lost = how, tolerance, band, seed, 0
        z = [donors.fitted_reader["z"][e.asset] for e in donors.events]
        self.level, self.rate = (np.concatenate([p[:, c] for p in z]) for c in (slice(0, 1), slice(1, 4)))
        self.src, self.age = (np.concatenate([f(e) for e in donors.events]) for f in (lambda e: e.src, lambda e: e.s[e.at]))

    def adjust(self, events, prox):
        from p14_common import manifests
        new, self.lost = prox.z.copy(), 0
        for i in np.flatnonzero(np.isfinite(prox.z[:, 1:]).any(1)):
            j, bank = np.zeros(0, int), self.rate
            if self.how == "between":
                j = np.flatnonzero((self.src == events.src[i]) & np.isfinite(self.rate).all(1) & (np.abs(self.level[:, 0] - prox.z[i, 0]) < self.near) & (np.abs(self.age - events.s[events.at[i]]) <= self.band))
            elif self.how == "within":  # what the forecast may know: readings up to now
                j, bank = np.flatnonzero((events.src == events.src[i]) & (events.place == events.place[i]) & np.isfinite(prox.z[:, 1:]).all(1) & (np.arange(len(new)) != i)), prox.z[:, 1:]
            new[i, 1:] = bank[j[manifests.stream_seed(self.chance, reading=events.ids[i]) % len(j)]] if len(j) else np.nan  # between: the same donor for a reading in every forecast
            self.lost += not len(j)
        return events, replace(prox, z=new)


def moments(x, lw):
    """(mean, precision) of (wear, u, v) under weights [1, N]."""
    w, a = torch.exp(lw)[0].cpu().numpy(), torch.stack([x.W, x.u, x.v], -1)[0].cpu().numpy()
    m = w @ a
    return m, np.linalg.inv(((a - m) * w[:, None]).T @ (a - m) + np.diag([1e-2, 1e-6, 1e-6]))


def forecaster(parts, store, name, labels=None, queries=None, control=None, make=Forecaster, donors=None, seed=0, **about):
    """The forecaster of one scenario. make: class or function with the arguments of Forecaster. donors: the training data, whose readings an exchange takes."""
    s = scenario(name)
    if s.anchored:
        about["anchors"] = measured(parts.scope, labels, queries)
    if s.matched:
        if control is None:
            raise ContractError("the matched regime needs the fitted control")
        about["damage"] = Forecaster(control, store, **{k: v for k, v in about.items() if k in ("draws", "quality", "memo")})
    if s.dating != "origin" or s.twice or s.stale:
        return Wrong(parts, store, s, **about)
    if s.clocks:
        return Clocked(parts, store, s.clocks, **about)
    if s.exchange:
        return Exchanged(parts, store, s.exchange, donors, seed=seed, **about)
    if s.product:
        return Product(parts, store, **about)
    if s.mask:
        return Masked(parts, store, *s.mask, **about)
    return make(parts, store, **about)
