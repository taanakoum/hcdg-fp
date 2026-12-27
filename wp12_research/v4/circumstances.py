"""Circumstances under which the arms of V4 forecast (V4, III.2). The deliveries of V3.1 (feeds, late photos, doubtful clocks) are taken from
wp12_research.scenarios; what V4 adds is here.

    outage-signal, outage-vision, outage-everything
                      contiguous failures: in every second block of ten passes (11-20, 31-40, ...) the recordings of the feed were never made.
                      What would have been derived from them, sentences too, does not exist either; and as a log is written only
                      for a pass with a recorded force, an outage of the signals takes the whole log of those passes, the sentences about
                      photos too. `everything` is a simultaneous outage.
    noise-20, -10, -0 every raw recording with white noise at that signal-to-noise ratio in dB, encoded again by the frozen encoders
    shift-10          another device: signals with a gain of 1.1 and photos with 1.1 times the exposure, encoded again
    jitter-1, -5      the length of every pass multiplied by a log-normal factor with a spread of 1 or 5 %
    reverse-25        the diffusion rival with 25 reverse steps in place of 100
    matched, matched-fine, matched-rate
                      the wear is measured once, and every arm starts from the same draws of it, those of one baseline arm; the rest of the
                      state is each arm's own given that wear. Strata of 0.5 um, of 0.25 um, or of 0.5 um and an eighth of the present rates.

Blocks and factors follow from the number of the pass and its name, never from the length of the life, so nothing of the future is told. A
corrupted recording takes its sentences with it: they were made from the clean one and would give it away. What was left after all this
closure is stored with every forecast as its lineage.
"""

import re
from dataclasses import dataclass

import numpy as np

from p14_common import adapters
from p14_common.contracts import ContractError, digest
from p14_common.manifests import stream, write_atomic
from p14_common.replay import Intervention, queries

from .. import scenarios
from ..scenarios import FEEDS

BLOCK = 10  # passes
RAW = ("force", "tool_photo", "chip_photo", "work_photo")
AGAIN = re.compile(r"noise-\d+|shift-\d+")  # recordings are encoded again
OWN = re.compile(r"matched(-fine|-rate)?|outage-(signal|vision|everything)|noise-\d+|shift-\d+|jitter-\d+|reverse-\d+")


@dataclass(frozen=True)
class Circumstance:
    name: str
    intervention: Intervention
    anchored: bool = False
    matched: dict | None = None  # width of the strata in um, and whether the rate has to agree too
    store: str = ""  # name of the feature store with the changed recordings
    clocks: tuple = ()  # (factor on copied passes, whether filled gaps are taken out)
    jitter: float = 0.0
    steps: int | None = None  # of the reverse diffusion


def check(name):
    """Raise at a name that nobody has defined."""
    if not OWN.fullmatch(name):
        s = scenarios.scenario(name)
        if s.dating != "origin" or s.twice or s.stale or s.product or s.mask:
            raise ContractError(f"{name} is a control of V3.1 and has no counterpart in V4")
    return name


def circumstance(name, records, asset):
    """records: those of the tool that is forecast."""
    check(name)
    if not OWN.fullmatch(name):
        s = scenarios.scenario(name)
        return Circumstance(name, scenarios.intervention(name, records), s.anchored, clocks=s.clocks)
    if name.startswith("matched"):
        return Circumstance(name, Intervention(name), anchored=True, matched=dict(step=0.25 if name == "matched-fine" else 0.5, rate=name == "matched-rate"))
    kind, value = name.split("-")
    if kind == "outage":
        ends = np.array([q.exposure for q in queries(records, asset)])
        feeds = ("signal", "vision") if value == "everything" else (value,)
        of = {m for f in feeds for m in FEEDS[f]}
        out = lambda r: r.acquisition.modality in of and (int(np.searchsorted(ends, r.acquisition.origin.end - 1e-6)) // BLOCK) % 2 == 1
        return Circumstance(name, Intervention(name, never=frozenset(r.event_id for r in records if out(r))))
    if kind in ("noise", "shift"):
        raw = {r.event_id for r in records if r.acquisition.modality in RAW}
        told = frozenset(r.event_id for r in records if r.event_id not in raw and raw & set(r.acquisition.roots))
        return Circumstance(name, Intervention(name, lost=told, replaced=tuple((r.event_id, digest([r.acquisition.payload_digest, name])) for r in records if r.event_id in raw)), store=name)
    if kind == "jitter":
        return Circumstance(name, Intervention(name), jitter=int(value) / 100)
    return Circumstance(name, Intervention(name), steps=int(value))


def altered(c, prefix, events, prox):
    """The compiled events under another clock. The clock of the forecast itself moves along with them."""
    a = [r.acquisition for r in prefix.clocks]
    if c.clocks:
        return scenarios.reclocked(events, [v.clock_quality == "copied" for v in a], [(v.imputed_gap or 0.0) / events.unit for v in a], *c.clocks), prox
    if c.jitter:
        f = np.exp([c.jitter * stream(0, circumstance=c.name, asset=v.asset.key, number=v.pass_id).normal() for v in a])
        return scenarios.reclocked(events, np.ones(len(a), bool), np.zeros(len(a)), f, False), prox
    return events, prox


# recordings that are encoded again

def corrupt_signal(x, name, event):
    """x [channel, sample]."""
    kind, value = name.split("-")
    if kind == "shift":
        return x * (1 + int(value) / 100)
    power = np.nanmean(x ** 2, axis=1, keepdims=True)
    e = stream(0, corrupted=event, name=name).normal(size=x.shape)
    return x + e * np.sqrt(np.nan_to_num(power) * 10 ** (-int(value) / 10))


def corrupt_photo(x, name, event):
    """x [row, column, 3] in 0..1. The noise is measured against the contrast of the photo, not against its mean brightness."""
    kind, value = name.split("-")
    if kind == "shift":
        return np.clip(x * (1 + int(value) / 100), 0, 1).astype(np.float32)
    e = stream(0, corrupted=event, name=name).normal(size=x.shape)
    return np.clip(x + e * np.sqrt(x.var() * 10 ** (-int(value) / 10)), 0, 1).astype(np.float32)


def build(name, device="cuda", dataset="nonastreda"):
    """Feature store of the changed recordings, next to the clean one. Returns its name."""
    import json

    from .. import prepare
    if not AGAIN.fullmatch(name):
        raise ContractError(f"{name} changes no recording")
    records, _ = adapters.records_of(dataset)
    own, source = f"{dataset}+{name}", adapters.NonastredaPayloads(records)
    for source_name in RAW:
        index = prepare.folder(own) / f"{source_name}.json"
        rows = [r for r in records if r.acquisition.modality == source_name]
        if index.exists() or not rows:
            continue
        ids, route = [r.event_id for r in rows], prepare.ROUTES[source_name]
        if route == "mantis":
            done, quality = prepare.signals_of(own, source_name, ids, device, lambda e: corrupt_signal(np.asarray(source[e], float), name, e).astype(np.float32))
        else:
            done, quality = prepare.photos_of(own, source_name, ids, device, lambda e: corrupt_photo(np.asarray(adapters.open_photo(source[e], dataset), np.float32), name, e))
        write_atomic(index, json.dumps(prepare.describe(prepare.folder(own), own, source_name, ids, route, quality, done, [digest([r.acquisition.payload_digest, name]) for r in rows])))
    return own


def store_of(c, store, dataset="nonastreda"):
    """The features that the forecaster reads under a circumstance."""
    if not c.store:
        return store
    from ..prepare import Store
    return Store(f"{dataset}+{c.store}", image_grid=getattr(store, "image_grid", 8))
