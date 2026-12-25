"""Ancestry of evidence: what depends on what, and which view of a physical recording may speak for it."""

from collections import defaultdict

from .contracts import CLAUSE, NUMERIC, RAW, VIEWS, ContractError


class Ancestry:
    """Parents of every event of one asset, by role. Content says what a view contains, reference what it is compared with, and
    condition what had to exist for it to be made."""

    def __init__(self, links):
        self.up = defaultdict(lambda: defaultdict(set))
        self.down = defaultdict(set)
        for k in links:
            self.up[k.child][k.role].add(k.parent)
            self.down[k.parent].add(k.child)

    def parents(self, event, role):
        return self.up[event][role] if event in self.up else set()

    def roots(self, event, role="content"):
        """Physical recordings behind an event. The reference of a parent stays a reference."""
        content = self.parents(event, "content")
        if not content:
            return {event} if role == "content" else set()
        out = set().union(*(self.roots(c, role) for c in content))
        if role == "reference":
            for r in self.parents(event, "reference"):
                out |= self.roots(r, "content") | self.roots(r, "reference")
        return out

    def descendants(self, events):
        """Everything that exists only because of these events, through any role."""
        out, stack = set(), list(events)
        while stack:
            for c in self.down.get(stack.pop(), ()):
                if c not in out:
                    out.add(c)
                    stack.append(c)
        return out


def conceal(records, links, removed):
    """Records and links as if the removed recordings had never been made: their descendants, references and generated clauses go
    too. Returns (records, links, {event: reason})."""
    unknown = set(removed) - {r.event_id for r in records}
    if unknown:
        raise ContractError([f"cannot remove unknown event {e}" for e in sorted(unknown)])
    gone = {e: "never_acquired" for e in removed}
    gone |= {e: "ancestor_never_acquired" for e in Ancestry(links).descendants(removed) if e not in gone}
    return ([r for r in records if r.event_id not in gone], [k for k in links if k.child not in gone and k.parent not in gone], gone)


def choose(candidates, registry):
    """One view per physical recording: raw, else numeric proxy, else clause.

    candidates: usable delivered records. Returns (chosen records, {event: reason}). A view that shares any root with a chosen one is
    a duplicate, however different its text or numbers are. Agreement between different roots is no reason to drop either.
    """
    owner, chosen, why = {}, [], {}
    rank = {v: i for i, v in enumerate(VIEWS)}
    for r in sorted(candidates, key=lambda r: (rank[r.acquisition.view], registry.priority(r), r.acquisition.origin.end, r.event_id)):
        a = r.acquisition
        if a.view not in (RAW, NUMERIC, CLAUSE):
            continue
        reason = registry.refusal(r)
        if reason:
            why[r.event_id] = reason
            continue
        taken = {owner[x] for x in a.roots if x in owner}
        if taken:
            why[r.event_id] = "duplicate_of:" + ",".join(sorted(taken))
            continue
        chosen.append(r)
        owner |= dict.fromkeys(a.roots, r.event_id)
    return chosen, why


def groups(chosen):
    """Measurement groups: chosen records that describe the same end of exposure are scored jointly. [(origin end, records)]"""
    out = defaultdict(list)
    for r in chosen:
        out[r.acquisition.origin.end].append(r)
    return [(s, tuple(sorted(v, key=lambda r: r.event_id))) for s, v in sorted(out.items())]
