"""Under which circumstances a forecast is made (V3.1, E1): what was delivered, and what the forecaster does with it.

    natural            what was really recorded
    anchored           one blinded reading of the present wear is told to every competitor; it is conditioned on once
    matched            the distribution of present wear is taken from the control, so that only the rate can differ
    feeds-SVT          signal, vision and text feeds on (1) or off (0); a sentence stands in for a lost recording of its source
    late-N             all photos reach the forecaster N passes late and are placed where they were made (no sentences, so no early copy)
    late-N-arrival     the same deliveries, wrongly taken for readings of the pass at which they arrive
    copies-twice       every recording counted twice, as if a copy of it were new evidence: the mistake that the lineage prevents
"""

import re
from dataclasses import dataclass, replace

import numpy as np

from p14_common.contracts import ContractError
from p14_common.replay import Intervention
from p14_common.splits import FitScope

from .evaluate import Forecaster
from .observations import Proxies

FEEDS = dict(signal=("force", "vibration", "current", "sound", "acoustic"), vision=("tool_photo", "chip_photo", "work_photo", "tool_band"),
             text=("text_force", "text_chip", "text_work", "text_photo", "text_series"))
FACTORIAL = tuple(f"feeds-{s}{v}{t}" for s in (1, 0) for v in (1, 0) for t in (1, 0))


@dataclass(frozen=True)
class Scenario:
    name: str
    anchored: bool = False
    matched: bool = False
    dating: str = "origin"
    twice: bool = False


def scenario(name):
    if name == "natural" or name in FACTORIAL or re.fullmatch(r"late-\d+", name):
        return Scenario(name)
    if name in ("anchored", "matched"):
        return Scenario(name, **{name: True})
    if name == "copies-twice":
        return Scenario(name, twice=True)
    if re.fullmatch(r"late-\d+-arrival", name):
        return Scenario(name, dating="arrival")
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
    return Intervention(name)


def measured(scope, labels, queries):
    """{query ID: um} of the tool to be forecast, for the measured regime only. Every value belongs to its own query; the forecaster gets
    the one of the query it answers and never a later one."""
    own = FitScope("development", scope.predict, ())
    at = {q.query_id for q in queries}
    return {o.query_id: float(o.value) for o in labels.outcomes(own, "raw_wear") if o.query_id in at and o.value is not None}


class Wrong(Forecaster):
    """Two mistakes on purpose, as controls: evidence dated at its arrival, and the same recording counted twice."""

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
        return events, prox


def forecaster(parts, store, name, labels=None, queries=None, control=None, make=Forecaster, **about):
    """The forecaster of one scenario. make: class or function with the arguments of Forecaster."""
    s = scenario(name)
    if s.anchored:
        about["anchors"] = measured(parts.scope, labels, queries)
    if s.matched:
        if control is None:
            raise ContractError("the matched regime needs the fitted control")
        about["damage"] = Forecaster(control, store, **{k: v for k, v in about.items() if k in ("draws", "quality", "memo")})
    if s.dating != "origin" or s.twice:
        return Wrong(parts, store, s, **about)
    return make(parts, store, **about)
