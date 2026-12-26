"""What is asked: one learned query per task, per survival bin and per horizon, and the first decoder layer that reads the common prefix."""

from dataclasses import dataclass

import torch
from torch import nn

from .backbone import CLOCK, Clocks, clock_features
from .encoders import CrossBlock
from .registry import CONTEXT, QUERY_TYPES, TASKS, tasks_of

BINS = 256  # learned bin vectors; bins beyond them are told apart by their horizon alone


@dataclass(frozen=True)
class Ask:
    """One decoder query. `task` gives the head; `horizon` in seconds for risks and bins."""
    type: str
    task: str
    horizon: float | None = None
    bin: int | None = None


@dataclass(frozen=True)
class Plan:
    """Queries of one data set in a fixed order. `gain` are the positions whose utility is learned."""
    dataset: str
    asks: tuple
    bins: dict  # survival task -> number of bins

    def at(self, type_, task, horizon=None):
        return next(i for i, a in enumerate(self.asks) if (a.type, a.task) == (type_, task) and (horizon is None or a.horizon == horizon))

    def span(self, task):
        """Positions of the bins of a survival task"""
        i = [j for j, a in enumerate(self.asks) if a.type == "bin" and a.task == task]
        return i[0], i[-1] + 1

    @property
    def gain(self):
        return tuple(i for i, a in enumerate(self.asks) if a.type not in ("bin", "crossed"))


def plan(dataset, bins, horizons=None, wanted=None):
    """bins: {survival task: K}, saved with the model. horizons: {task: seconds} of the risk queries; default: the reported ones."""
    asks = []
    for t in tasks_of(dataset, wanted):
        if t.head != "survival":
            asks.append(Ask(t.type, t.name))
            continue
        asks += [Ask("life", t.name), Ask("crossed", t.name)]
        asks += [Ask("risk", t.name, float(h)) for h in (horizons or {}).get(t.name, t.horizons)]
        asks += [Ask("bin", t.name, (j + 1) * t.width, j) for j in range(bins[t.name])]
    if not asks:
        raise ValueError(f"no supported task on {dataset}")
    return Plan(dataset, tuple(asks), {t.name: bins[t.name] for t in tasks_of(dataset, wanted) if t.head == "survival"})


class Queries(nn.Module):
    def __init__(self, dim=256, heads=8, expansion=1024, dropout=0.1, inputs="full"):
        super().__init__()
        self.inputs = inputs
        self.kind, self.endpoint = nn.Embedding(len(QUERY_TYPES), dim), nn.Embedding(len(TASKS), dim)
        self.bin, self.horizon = nn.Embedding(BINS, dim), nn.Linear(CLOCK, dim)
        nn.init.zeros_(self.bin.weight)
        for e in (self.kind, self.endpoint):
            nn.init.normal_(e.weight, std=0.02)
        self.clock, self.settings = Clocks(dim), nn.Linear(2 * len(CONTEXT), dim)
        self.read = CrossBlock(dim, heads, expansion, dropout)

    def vectors(self, asks, device):
        """[A, dim]: what is asked, before anything is known"""
        names = [t.name for t in TASKS]
        index = lambda v: torch.tensor(v, device=device)
        x = self.kind(index([QUERY_TYPES.index(a.type) for a in asks])) + self.endpoint(index([names.index(a.task) for a in asks]))
        h = index([a.horizon if a.horizon is not None else 0.0 for a in asks]).double()
        has = index([a.horizon is not None for a in asks])
        x = x + self.horizon(clock_features(h, has)) * has[:, None]
        b = index([a.bin if a.bin is not None and a.bin < BINS else 0 for a in asks])
        return x + self.bin(b) * index([a.bin is not None and a.bin < BINS for a in asks])[:, None]

    def forward(self, batch, context, asks):
        """[Q, A, dim]: queries that have read the prefix before the reveal, and nothing of the reveal (B-006)."""
        x = self.vectors(asks, batch.device).expand(len(batch), -1, -1)
        if self.inputs in ("full", "clock"):
            x = x + self.clock(batch.q_time, batch.q_known, batch.q_unit)[:, None]
        if self.inputs in ("full", "metadata", "no_exposure"):
            x = x + self.settings(batch.q_context)[:, None]
        out = torch.zeros_like(x)
        for n in batch.q_row.unique().tolist():
            i = (batch.q_row == n).nonzero()[:, 0]
            see = context.group[n][None] < batch.q_group[i][:, None]  # [Q', T]
            see = see.repeat_interleave(len(asks), 0)[None]
            out = out.index_copy(0, i, self.read(x[i].flatten(0, 1)[None], context.tokens[n][None], see).reshape(len(i), len(asks), -1).to(out.dtype))
        return out
