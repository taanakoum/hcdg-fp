"""Which released evidence counts, once, and at which exposure (handbook section 6).

A Policy lists the observation models in order of preference. For one origin a model is used when everything it reads
has been released, is usable, and none of the physical recordings behind it already counts through a preferred model.
Everything else is kept in the trace with the reason it was not used.
"""

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Source:
    """One observation model. reads: modalities it needs from the same origin."""
    name: str
    reads: tuple
    version: str = "1"


@dataclass(frozen=True)
class Policy:
    """Preference order, fixed before outcomes: raw recordings first, reports made from them last."""
    sources: tuple


@dataclass(frozen=True)
class Factor:
    factor_id: str
    source: str
    origin: float  # exposure the evidence describes
    events: tuple
    roots: tuple  # physical recordings it owns
    references: tuple = ()  # earlier recordings it is compared with; shared, never counted as new evidence


@dataclass(frozen=True)
class Outage:
    """recordings: acquisitions that never happened; everything derived from them is gone too.
    feeds: events that were lost on the way; what others made from them survives."""
    recordings: frozenset = frozenset()
    feeds: frozenset = frozenset()


@dataclass
class Trace:
    factors: tuple
    excluded: dict = field(default_factory=dict)  # event id -> reason


def _id(source, origin, roots, references):
    text = "|".join([source.name, source.version, repr(origin), *sorted(roots), "ref", *sorted(references)])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class Ledger:
    """Everything released so far for one tool. Knows nothing about events that were not released."""

    def __init__(self, policy, parents, outage=Outage()):
        self.policy, self.outage, self.events = policy, outage, {}
        self.links = defaultdict(lambda: dict(content=set(), reference=set()))
        for p in parents:
            if p["role"] != "condition":
                self.links[p["child_id"]][p["role"]].add(p["parent_id"])

    def _roots(self, event_id, role):
        """Recordings behind an event. A reference of a parent stays a reference."""
        content, reference = self.links[event_id]["content"], self.links[event_id]["reference"]
        if not content:
            return {event_id} if role == "content" else set()
        out = set().union(*(self._roots(c, role) for c in content))
        if role == "reference":
            out |= set().union(set(), *(self._roots(r, "content") | self._roots(r, "reference") for r in reference))
        return out

    def release(self, event):
        """A second delivery of the same event is ignored. Returns whether anything new arrived."""
        e = event["event_id"]
        if event["kind"] == "pass_end" or e in self.events or e in self.outage.feeds:
            return False
        content, reference = self._roots(e, "content"), self._roots(e, "reference")
        if (content | reference) & self.outage.recordings:
            return False  # its source was never recorded, so it cannot exist
        self.events[e] = dict(event, content=frozenset(content), reference=frozenset(reference - content))
        return True

    def resolve(self):
        """The factors that count now, and why each other released event does not."""
        excluded, origins = {}, defaultdict(lambda: defaultdict(list))
        for e, r in sorted(self.events.items()):
            if r["acquisition_quality"] != "usable":
                excluded[e] = "failed its quality check"
            else:
                origins[r["origin_end"]][r["modality"]].append(e)
        factors, used = [], set()
        for origin, found in sorted(origins.items()):
            owned = {}
            for source in self.policy.sources:
                if not all(found.get(m) for m in source.reads):
                    continue
                for group in self._groups(found, source.reads):
                    roots = frozenset().union(*(self.events[e]["content"] for e in group))
                    taken = {owned[r] for r in roots if r in owned}
                    if taken:
                        for e in group:
                            excluded.setdefault(e, f"already counted through {', '.join(sorted(taken))}")
                        continue
                    references = frozenset().union(*(self.events[e]["reference"] for e in group)) - roots
                    factors.append(Factor(_id(source, origin, roots, references), source.name, origin, tuple(group),
                                          tuple(sorted(roots)), tuple(sorted(references))))
                    owned |= dict.fromkeys(roots, source.name)
                    used |= set(group)
        for e in self.events:
            if e not in used:
                excluded.setdefault(e, "no observation model reads it")
        return Trace(tuple(sorted(factors, key=lambda f: (f.origin, f.factor_id))),
                     {e: why for e, why in sorted(excluded.items()) if e not in used})

    @staticmethod
    def _groups(found, reads):
        """One group per copy when a model reads one modality; otherwise the first event of each modality."""
        if len(reads) == 1:
            return [[e] for e in found[reads[0]]]
        return [[found[m][0] for m in reads]]


def first_change(old, new):
    """Earliest origin at which two factor lists differ, or None."""
    a, b = {f.factor_id: f.origin for f in old}, {f.factor_id: f.origin for f in new}
    changed = [v for k, v in {**a, **b}.items() if k not in a or k not in b]
    return min(changed) if changed else None
