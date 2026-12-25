"""What was known at a cutoff, and how to go back when that changes.

`visible_prefix` is the only door between the event tables and a model. A forecast is made at a pass end: everything delivered with
that pass end counts, an inspection delivered afterwards does not, even if both are dated at the same exposure.
"""

from dataclasses import dataclass
from types import MappingProxyType

from .contracts import CLOCK, Availability, ContractError, EvidenceLineage, HiddenAccess, Query, Record, digest
from .lineage import Ancestry, choose, conceal, groups


@dataclass(frozen=True)
class Modality:
    name: str
    view: str
    kind: str  # signal, image, clause, clock
    unit: str
    dated: str = "with_pass"  # or after_pass: delivered after the forecast of its own pass
    use: bool = True  # False: kept in the record, never evidence (for example a sentence that states the clock)
    refuse: str | None = None  # reason code when use is False


@dataclass(frozen=True)
class Registry:
    """The modalities of one data set. What is not listed is structurally absent there."""
    dataset: str
    modalities: tuple
    exposure_unit: str = "cutting_s"
    absent: tuple = ()  # names other data sets have and this one cannot have
    max_roots: int = 1  # a clause made from more recordings than this is refused: it cannot be dated or attributed

    def get(self, name):
        for m in self.modalities:
            if m.name == name:
                return m
        raise ContractError(f"{name} is not registered for {self.dataset}")

    def priority(self, record):
        return [m.name for m in self.modalities].index(record.acquisition.modality)

    def refusal(self, record):
        m = self.get(record.acquisition.modality)
        if not m.use:
            return m.refuse or "not_registered_as_evidence"
        if m.kind == "clause" and len(record.acquisition.roots) > self.max_roots:
            return "clause_mixes_origins"
        return None

    @property
    def digest(self):
        return digest(self)


@dataclass(frozen=True)
class Intervention:
    """A change of what was available, applied before anything is computed.

    never: recordings that were not made; everything derived from them goes too.
    lost: deliveries that did not arrive; what others made from them survives.
    late: (event, number of pass ends by which its delivery is postponed).
    replaced: (event, new payload digest) for payloads whose content was changed.
    """
    name: str = "natural"
    never: frozenset = frozenset()
    lost: frozenset = frozenset()
    late: tuple = ()
    replaced: tuple = ()

    @classmethod
    def without(cls, records, modalities, name=None):
        """No recording of these modalities was ever made."""
        gone = frozenset(r.event_id for r in records if r.acquisition.modality in modalities)
        return cls(name or "never:" + "+".join(sorted(modalities)), never=gone)


@dataclass(frozen=True)
class VisiblePrefix:
    """Everything a forecast may use. Holds no reference to the full tables."""
    query: Query
    records: tuple  # delivered by the cutoff, in delivery order
    clocks: tuple  # pass ends by the cutoff
    active: tuple  # one view per physical recording
    lineage: EvidenceLineage
    intervention: str
    registry_digest: str
    references: MappingProxyType  # event -> recordings it is compared with

    @property
    def event_ids(self):
        return frozenset(r.event_id for r in self.records)

    @property
    def groups(self):
        return groups(self.active)

    @property
    def digest(self):
        """Identity of the information set: equal digests mean equal inputs."""
        return digest([self.query.query_id, self.query.order, [r for r in self.records], [r.event_id for r in self.active], self.registry_digest])

    def payload(self, store, event_id):
        """Read a payload through the prefix. Anything not delivered is refused, whoever asks."""
        if event_id not in self.event_ids:
            raise HiddenAccess(f"{event_id} is not visible at {self.query.query_id}")
        return store[event_id]


def order(records):
    return sorted(records, key=lambda r: r.order_key)


def queries(records, asset=None):
    """One query per pass end, in order."""
    out = []
    for r in order(records):
        a = r.acquisition
        if a.view == CLOCK and a.modality == "clock" and (asset is None or a.asset == asset):
            out.append(Query(r.event_id, a.asset, r.release.order, a.origin.end, a.origin.unit, a.clock_quality))
    return out


def _postponed(records, late):
    """Release order of the pass end that is `n` passes later than the first forecast a delivery could reach."""
    ends = [r.release.order for r in order(records) if r.acquisition.view == CLOCK and r.acquisition.modality == "clock"]
    out = {}
    for e, n in late:
        if n != int(n) or n < 0:
            raise ContractError(f"{e}: impossible delay {n}")
        out[e] = (ends, int(n))
    return out


def visible_prefix(events, parents, cutoff, intervention=None, registry=None):
    """The information set of one query.

    events: Records of one asset; parents: Links; cutoff: Query. The result depends on nothing delivered after the cutoff.
    """
    intervention = intervention or Intervention()
    if registry is None:
        raise ContractError("a registry is needed to tell absent from missing")
    mine = [r for r in events if r.acquisition.asset == cutoff.asset]
    if not mine:
        raise ContractError(f"no events for {cutoff.asset.key}")
    ids = {r.event_id for r in mine}
    links = [k for k in parents if k.child in ids]
    everything = {r.event_id: r for r in mine}
    mine, links, gone = conceal(mine, links, [e for e in intervention.never if e in ids])
    late, state, why, seen = _postponed(mine, intervention.late), {}, {}, []
    for r in order(mine):
        e = r.event_id
        due = r.release.order
        if e in late:
            ends, n = late[e]
            reach = next((i for i, o in enumerate(ends) if o >= due), None)
            due = float("inf") if reach is None or reach + n >= len(ends) else ends[reach + n]
        if e in intervention.lost:
            state[e] = Availability.ACQUIRED_WITHHELD
            if due <= cutoff.order:  # a future delivery must not leave a trace, not even as a loss
                why[e] = "delivery_lost"
        elif due > cutoff.order:
            state[e] = Availability.ACQUIRED_WITHHELD
            if r.release.order <= cutoff.order:
                why[e] = "delivery_late"
        else:
            seen.append(r)
    new = dict(intervention.replaced)
    seen = [r if r.event_id not in new else _with_payload(r, new[r.event_id]) for r in seen]
    stale = {r.acquisition.supersedes: r.event_id for r in seen if r.acquisition.supersedes}
    usable, payloads = [], {}
    for r in seen:
        if r.acquisition.view == CLOCK and r.acquisition.modality == "clock":
            continue
        registry.get(r.acquisition.modality)
        if r.event_id in stale:
            state[r.event_id], why[r.event_id] = Availability.DELIVERED, f"replaced_by:{stale[r.event_id]}"
        elif not r.acquisition.quality.usable:
            state[r.event_id], why[r.event_id] = Availability.DELIVERED_UNUSABLE, "failed_quality_check"
        elif r.acquisition.view == "raw" and payloads.setdefault((r.acquisition.payload_digest, r.acquisition.origin), r.event_id) != r.event_id:
            state[r.event_id] = Availability.DELIVERED
            why[r.event_id] = f"delivered_before_as:{payloads[r.acquisition.payload_digest, r.acquisition.origin]}"
        else:
            state[r.event_id] = Availability.DELIVERED
            usable.append(r)
    ancestry = Ancestry(links)
    usable, orphaned = _supported(usable, ancestry, intervention, stale)
    why |= orphaned
    active, dropped = choose(usable, registry)
    why |= dropped
    state |= {r.event_id: Availability.CONSUMED for r in active}
    why |= {e: r for e, r in gone.items() if _known(everything[e], cutoff)}
    lineage = EvidenceLineage(
        used=tuple((r.event_id, tuple(sorted(r.acquisition.roots)), r.acquisition.origin.end) for r in active),
        excluded=tuple(sorted(why.items())), sources=_sources(registry, everything, state, gone, cutoff))
    return VisiblePrefix(
        cutoff, tuple(order(seen)), tuple(r for r in order(seen) if r.acquisition.view == CLOCK and r.acquisition.modality == "clock"),
        tuple(sorted(active, key=lambda r: (r.acquisition.origin.end, r.order_key))), lineage, intervention.name, registry.digest,
        MappingProxyType({r.event_id: tuple(sorted(ancestry.roots(r.event_id, "reference"))) for r in active}))


def _known(record, cutoff):
    return record.release.order <= cutoff.order


def _with_payload(r, payload_digest):
    import dataclasses
    return Record(dataclasses.replace(r.acquisition, payload_digest=payload_digest), r.release)


def _supported(records, ancestry, intervention, stale):
    """A view made from a payload that has since been replaced says nothing about the new one."""
    keep, why = [], {}
    for r in records:
        behind = {p for role in ("content", "reference") for p in ancestry.parents(r.event_id, role)}
        if behind & set(stale):
            why[r.event_id] = "made_from_replaced_payload"
        else:
            keep.append(r)
    return keep, why


def _sources(registry, everything, state, gone, cutoff):
    """Availability of each modality at the cutoff, judged by its newest recording that is due by then."""
    out = [(m, Availability.STRUCTURALLY_ABSENT) for m in registry.absent]
    for m in registry.modalities:
        if m.kind == "clock":
            continue
        mine = [r for r in everything.values() if r.acquisition.modality == m.name and r.release.order <= cutoff.order]
        if not mine:
            out.append((m.name, Availability.NEVER_ACQUIRED))
            continue
        newest = max(mine, key=lambda r: r.order_key).event_id
        out.append((m.name, Availability.NEVER_ACQUIRED if newest in gone else state[newest]))
    return tuple(out)


def first_change(old, new):
    """Earliest origin at which the active evidence of two prefixes differs, or None. Replay starts just before it."""
    a, b = ({r.event_id: (r.acquisition.payload_digest, r.acquisition.origin.end) for r in p.active} for p in (old, new))
    changed = [v[1] for x, y in ((a, b), (b, a)) for k, v in x.items() if y.get(k) != v]
    return min(changed) if changed else None


class ForecastLog:
    """Issued forecasts. Later evidence leads to new forecasts and never to a changed old one."""

    def __init__(self):
        self._rows = {}

    def issue(self, prediction):
        if prediction.query_id in self._rows:
            raise ContractError(f"{prediction.query_id} has been issued already")
        self._rows[prediction.query_id] = prediction

    def __iter__(self):
        return iter(self._rows.values())

    def __len__(self):
        return len(self._rows)


def replay(prefixes, start, step, finish, keep=None):
    """Run a filter over growing prefixes, going back only as far as the evidence changed.

    start: state before any evidence. step(state, group, clock): state after moving to the group's origin and using it; group is
    (origin, records). finish(state, prefix): the forecast. The state must be immutable or copied by `step`. keep: number of latest
    checkpoints held; a change further back restarts from `start`. Yields (forecast, number of groups recomputed).
    """
    done, states = [], []
    for p in prefixes:
        wanted = [(s, tuple((r.event_id, r.acquisition.payload_digest) for r in g), g) for s, g in p.groups]
        k = 0
        while k < min(len(done), len(wanted)) and done[k] == wanted[k][:2]:
            k += 1
        while k and states[k - 1] is None:
            k -= 1
        done, states = done[:k], states[:k]
        for s, key, g in wanted[k:]:
            states.append(step(states[-1] if states else start, (s, g), p))
            done.append((s, key))
        out = finish(states[-1] if states else start, p)
        if keep is not None:
            states = [None if i < len(states) - keep else v for i, v in enumerate(states)]
        yield out, len(wanted) - k
