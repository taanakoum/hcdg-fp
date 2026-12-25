"""Going back when the record changes. A late or replaced reading belongs where it was made, not where it arrived (V3.1, B5 and C3).

The session keeps the filter state after every position. When a new prefix differs from the last one, it restores the state just before the
first difference and runs forward from there. Random numbers are drawn by name, so the outcome equals a run from the beginning, bit for bit.
"""

from dataclasses import replace

from .smc import Filter


class Session:
    def __init__(self, filter: Filter, noise, keep=None):
        """keep: number of latest states held; None holds all. A change further back restarts from the unused tool."""
        self.filter = Filter(filter.process, filter.obs, filter.proposal, replace(filter.set, keep="all"), filter.grade_sigma, filter.baseline)
        self.noise, self.keep = noise, keep
        self.keys, self.states = (), {}

    def advance(self, timeline):
        """Result of the filter at the end of `timeline` (one tool). `recomputed` says how many positions had to be run."""
        if timeline.tools != 1 or len(timeline.keys) != timeline.positions:
            raise ValueError("a session follows one tool, position by position")
        k = 0
        while k < min(len(self.keys), len(timeline.keys)) and self.keys[k] == timeline.keys[k]:
            k += 1
        while k and k - 1 not in self.states:
            k -= 1
        out = self.filter.run(timeline, self.noise, self.states.get(k - 1) if k else None)
        states = {p: c for p, c in self.states.items() if p < k} | out.checkpoints
        if self.keep is not None:
            states = {p: c for p, c in states.items() if p >= timeline.positions - self.keep}
        self.keys, self.states = timeline.keys, states
        return out
