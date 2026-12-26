"""Three other ways to summarise the past of a tool, as rivals of the graph (V3.1, E3).

All take what the graph takes and return what it returns, (h_minus, h_plus), with about as many parameters:

    GRUD          one state per tool, updated delivery by delivery; missing sources decay toward their training mean (Che et al., 2018)
    Transformer   the same admissible readings as the graph, without relations, overlaps, places or a memory of older readings
    LateFusion    every source has its own history; the summaries meet only in one linear map at the end
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .graph import HEADS, WIDTH, EvidenceGraph, admissible


def padded_events(events, device):
    E = max(1, *(len(e.ids) for e in events))
    pad = lambda f, fill=0: torch.as_tensor(np.stack([np.concatenate([f(e), np.full(E - len(e.ids), fill)]) for e in events]), device=device)
    s, length = pad(lambda e: e.s[e.at]).float(), pad(lambda e: e.s[e.at] - e.s[e.begin]).float()
    return pad(lambda e: e.src).long(), torch.stack([torch.log1p(s), 10 * length], -1)


def chain(events, E):
    """Deliveries in their order, for a model that has a single running state.

    Returns, per reading [T, E], the delivery it belongs to, whether it enters the state, the delivery before which its own past ends, and
    the exposure of every delivery [T, steps]. The past of a late reading ends before the first delivery that holds anything newer.
    """
    T, steps = len(events), max(1, *(len(np.unique(e.release)) for e in events))
    own, enters, past, s = np.full((T, E), -1), np.zeros((T, E), bool), np.zeros((T, E), int), np.zeros((T, steps))
    for t, e in enumerate(events):
        if not len(e.ids):
            continue
        k = np.unique(e.release, return_inverse=True)[1]
        newest = np.array([e.at[k == j].max() for j in range(k.max() + 1)])
        own[t, :len(k)] = k
        past[t, :len(k)] = [min([k[i], *np.flatnonzero(newest > e.at[i])]) for i in range(len(k))]
        last = {(k[i], e.src[i]): i for i in np.argsort(e.at, kind="stable")}  # of two readings of one source in one delivery the later one counts
        enters[t, list(last.values())] = True
        s[t, :len(newest)] = np.maximum.accumulate(e.s[newest])
        s[t, len(newest):] = s[t, len(newest) - 1]
    return own, enters, past, s


class GRUD(nn.Module):
    def __init__(self, sources, features, contexts=0, dropout=0.1, hidden=224, width=48):
        super().__init__()
        self.sources, self.width = sources, width
        self.enter = nn.Sequential(nn.Linear(features, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.mean = nn.Parameter(torch.zeros(sources, width))
        self.fade_x, self.fade_h = nn.Parameter(torch.full((sources, width), 0.5)), nn.Linear(sources, hidden)
        self.cell = nn.GRUCell(sources * (width + 1) + contexts, hidden)
        self.source, self.time, self.drop = nn.Embedding(sources, WIDTH), nn.Linear(2, WIDTH), nn.Dropout(dropout)
        self.leave = nn.Sequential(nn.Linear(hidden + WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))

    def forward(self, events, features, meta, context=None):
        device, (T, E) = features.device, features.shape[:2]
        src, time = padded_events(events, device)
        own, enters, past, s = (torch.as_tensor(v, device=device) for v in chain(events, E))
        s = s.float()
        x, S = self.enter(features), self.sources
        last, seen = self.mean.expand(T, S, self.width), torch.zeros(T, S, device=device)  # last value and the exposure at which it came
        h, before, after = torch.zeros(T, self.cell.hidden_size, device=device), [], []
        who = torch.arange(T, device=device)[:, None].expand(T, E)
        for g in range(s.shape[1]):
            gap = (s[:, g:g + 1] - seen).clamp_min(0)
            h = h * torch.exp(-F.relu(self.fade_h(gap)))
            before.append(h)
            now = enters & (own == g)
            m = torch.zeros(T, S, device=device).index_put((who[now], src[now]), torch.ones((), device=device))
            new = torch.zeros(T, S, self.width, device=device).index_put((who[now], src[now]), x[now])
            keep = torch.exp(-F.relu(self.fade_x) * gap[..., None])
            value = torch.where(m[..., None] > 0, new, keep * last + (1 - keep) * self.mean)
            inputs = torch.cat([value.flatten(1), m] + ([context] if context is not None and context.shape[-1] else []), 1)
            some = m.any(1, keepdim=True)
            h = torch.where(some, self.cell(self.drop(inputs), h), h)
            last, seen = torch.where(m[..., None] > 0, new, last), torch.where(m > 0, s[:, g:g + 1], seen)
            after.append(h)
        known = self.source(src) + self.time(time)
        take = lambda v, i: torch.gather(torch.stack(v, 1), 1, i.clamp_min(0)[..., None].expand(T, E, h.shape[-1]))
        return self.leave(torch.cat([take(before, past), known], -1)), self.leave(torch.cat([take(after, own), known], -1))


class Attend(nn.Module):
    """Plain attention over the admitted readings and one empty token."""

    def __init__(self, dropout, inner=4):
        super().__init__()
        self.ask, self.key, self.value, self.out = nn.Linear(WIDTH, WIDTH, bias=False), nn.Linear(WIDTH, WIDTH, bias=False), nn.Linear(WIDTH, WIDTH, bias=False), nn.Linear(WIDTH, WIDTH)
        self.null, self.drop = nn.Parameter(torch.zeros(1, 1, WIDTH)), nn.Dropout(dropout)
        self.norm, self.norm_k, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.ffn = nn.Sequential(nn.Linear(WIDTH, inner * WIDTH), nn.GELU(), nn.Dropout(dropout), nn.Linear(inner * WIDTH, WIDTH))

    def forward(self, a, x, ok):
        """a [T, A, W] asks, x [T, E, W] answers, ok [T, A, E]."""
        T, A = a.shape[:2]
        k = torch.cat([self.norm_k(x), self.null.expand(T, 1, WIDTH)], 1)
        mask = torch.cat([ok, torch.ones(T, A, 1, dtype=torch.bool, device=ok.device)], 2)
        cut = lambda v: v.view(T, -1, HEADS, WIDTH // HEADS).transpose(1, 2)
        q, key, v = cut(self.ask(self.norm(a))), cut(self.key(k)), cut(self.value(k))
        p = torch.softmax((q @ key.transpose(2, 3) / math.sqrt(WIDTH // HEADS)).masked_fill(~mask[:, None], -torch.inf), -1)
        a = a + self.drop(self.out((self.drop(p) @ v).transpose(1, 2).reshape(T, A, WIDTH)))
        return a + self.drop(self.ffn(self.norm2(a)))


class Transformer(nn.Module):
    def __init__(self, sources, features, contexts=0, dropout=0.1, layers=2, late=False):
        super().__init__()
        self.sources, self.late = sources, late
        self.enter = nn.Sequential(nn.Linear(features, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.source, self.time, self.context = nn.Embedding(sources, WIDTH), nn.Linear(2, WIDTH), nn.Linear(contexts + 1, WIDTH)
        self.copies = sources if late else 3
        self.questions = nn.Parameter(0.1 * torch.randn(self.copies, WIDTH))
        self.layers = nn.ModuleList(Attend(dropout) for _ in range(layers))
        self.leave = nn.Sequential(nn.LayerNorm(self.copies * WIDTH), nn.Linear(self.copies * WIDTH, WIDTH))

    def forward(self, events, features, meta, context=None):
        device, (T, E) = features.device, features.shape[:2]
        src, time = padded_events(events, device)
        ok = torch.as_tensor(admissible(events, E)[0], device=device)
        one = torch.ones(T, 1, device=device)
        known = self.source(src) + self.time(time) + self.context(one if context is None or not context.shape[-1] else torch.cat([context, one], 1))[:, None]
        x, c = self.enter(features) + known, self.copies
        q = (known[:, None] + self.questions[None, :, None]).reshape(T, c * E, WIDTH)
        if self.late:  # copy s of a question sees source s only, and so does every reading its own source
            asks = torch.stack([ok & (src[:, None] == s) for s in range(c)], 1).reshape(T, c * E, E)
            own = ok & (src[:, :, None] == src[:, None])
        else:
            asks, own = ok.repeat(1, c, 1), ok
        for layer in self.layers:
            q, x = layer(q, x, asks), layer(x, x, own)
        return self.leave(q.view(T, c, E, WIDTH).transpose(1, 2).reshape(T, E, c * WIDTH)), x


def make(name, sources, features, contexts=0, window=16, dropout=0.1):
    if name in ("graph", "graph_shuffled", "graph_agreement"):
        return EvidenceGraph(sources, features, contexts, window=window or None, dropout=dropout, shuffled=name == "graph_shuffled", agreement=name == "graph_agreement")
    return dict(gru_d=GRUD, transformer=Transformer, late_fusion=lambda *a, **k: Transformer(*a, **k, late=True))[name](sources, features, contexts, dropout=dropout)
