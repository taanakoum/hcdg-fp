"""The eight views of one fresh reveal: which of up to three source groups arrived.

C is everything known at the previous query, M what arrived since. A view keeps C and the members of a subset S of M. A source is taken away by
declaring its recordings never made, so everything derived from them goes too. Deleting a source from the whole history, losing only its feed
and delivering it late are other interventions (history.py) and are never mixed with these.
"""

import dataclasses
from dataclasses import dataclass
from itertools import combinations

from . import common

SOURCES = 3
MASKS = 2 ** SOURCES  # bit m: source m is there
EDGES = tuple((m, s, s | 1 << m) for s in range(MASKS) for m in range(SOURCES) if not s & 1 << m)  # (added source, before, after)
FACES = tuple((m, n, s, s | 1 << m, s | 1 << n, s | 1 << m | 1 << n) for m, n in combinations(range(SOURCES), 2) for s in range(MASKS) if not s & (1 << m | 1 << n))
SUBSETS = tuple(range(1, MASKS))  # the nonempty subsets, whose dividends determine every view
assert (len(EDGES), len(FACES)) == (12, 6)


@dataclass(frozen=True)
class Reveal:
    """One query with its eight views. `members[s]` are the fresh events that survive under mask s; None where the mask cannot occur."""
    sight: object
    present: int  # mask of the sources that delivered something
    members: tuple
    problem: str | None = None  # why no contrast can be formed
    boundary: int = 0  # release group that counts as the reveal

    @property
    def common(self):
        return tuple(e for e in self.sight.events if e.group < self.boundary)

    @property
    def fresh(self):
        return tuple(e for e in self.sight.events if e.group == self.boundary)

    def valid(self, s):
        return self.problem is None and s & ~self.present == 0

    def edge(self, e):
        """An addition that really changes what is seen"""
        _, before, after = e
        return self.valid(after) and self.members[before] != self.members[after]

    def face(self, f):
        """A square needs its four edges"""
        m, n, s, sm, sn, smn = f
        return all(self.edge(e) for e in ((m, s, sm), (n, s, sn), (m, sn, smn), (n, sm, smn)))


def _descendants(links, removed):
    down, out, stack = {}, set(removed), list(removed)
    for k in links:
        down.setdefault(k.parent, []).append(k.child)
    while stack:
        for c in down.get(stack.pop(), ()):
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def reveal(timeline, number, streaming=False):
    """Views of the query `number` from its sight, without going back to the event tables.

    streaming: a query at which nothing new arrived reads the latest surviving group instead. Paired experiments never do that: a view without
    its sources keeps the boundary and an empty reveal.
    """
    sight = timeline.sight(number)
    boundary = max((e.group for e in sight.events), default=number) if streaming else number
    fresh, records = tuple(e for e in sight.events if e.group == boundary), {r.event_id: r.acquisition for r in timeline.records}
    present, problem = 0, None
    for e in fresh:
        if e.source is not None:
            present |= 1 << e.source
    if any(records[e.event_id].supersedes for e in fresh):
        problem = "removing_it_revives_an_older_version"
    members = []
    for s in range(MASKS):
        if s & ~present:
            members.append(None)
            continue
        gone = _descendants(timeline.links, {r for e in fresh if e.source is not None and not s & 1 << e.source for r in e.roots})
        members.append(tuple(e.event_id for e in fresh if e.event_id not in gone and not set(e.roots) & gone))
    return Reveal(sight, present, tuple(members), problem, boundary)


def exact(timeline, number, s):
    """Sight of one view rebuilt from the event tables: the reference for `reveal` and for the batched network."""
    whole = timeline.exact(number)
    gone = frozenset(r for e in whole.fresh if e.source is not None and not s & 1 << e.source for r in e.roots)
    i = timeline.intervention
    changed = dataclasses.replace(i, never=i.never | gone, lost=i.lost - gone, late=tuple(v for v in i.late if v[0] not in gone))
    from .history import Timeline
    return Timeline(timeline.cohort, timeline.asset, changed, timeline.derived, timeline.variants).exact(number)


def single_deletions(timeline, number, rng=None, limit=None):
    """[(event, intervention)] that take one older recording out of the history of a query while everything newer stays: what does it still add?"""
    old = [e for e in timeline.sight(number).events if e.group < number and len(e.roots) == 1]
    if limit is not None and len(old) > limit:
        old = [old[int(i)] for i in sorted(rng.choice(len(old), limit, replace=False))]
    i = timeline.intervention
    return [(e, dataclasses.replace(i, name=f"without:{e.event_id}", never=i.never | {e.roots[0]}, lost=i.lost - {e.roots[0]},
                                    late=tuple(v for v in i.late if v[0] != e.roots[0]))) for e in old]


assert common.SCHEMA.startswith("p14-common/")
