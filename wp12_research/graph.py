"""Which earlier reading says something about which later one (V3.1, B5 and 2.1).

Two streams share one graph. The content stream of a reading contains the reading itself and what it could see. The question stream of a
reading contains only what was there before it: three questions (damage, rate, quality) asked with nothing but the reading's source and time.

    h_minus   from the question stream; may condition the law of the fresh reading
    h_plus    from the content stream; may only steer the proposal

A reading j is a neighbour of i only if it was delivered in an earlier group and its interval does not end later than that of i. So the
context of a reading never depends on what came after it, and one pass over a whole record serves every prefix of it.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RELATIONS = ("within_source", "overlap", "prior_same_place", "context", "memory", "query")
WIDTH, HEADS = 128, 4


def admissible(events, E):
    """(neighbours [T, E, E], relation index [T, E, E], edge features [T, E, E, 3]) for padded events."""
    T = len(events)
    ok, rel, edge = np.zeros((T, E, E), bool), np.full((T, E, E), RELATIONS.index("query")), np.zeros((T, E, E, 3), np.float32)
    for t, e in enumerate(events):
        n = len(e.ids)
        i, j = np.arange(n)[:, None], np.arange(n)[None]
        ok[t, :n, :n] = (e.release[j] < e.release[i]) & (e.at[j] <= e.at[i])
        end, start = e.s[e.at], e.s[e.begin]
        overlap = np.minimum(end[i], end[j]) - np.maximum(start[i], start[j])
        touch = (overlap > 1e-9) | ((e.at[i] == e.at[j]))
        same, place = e.src[i] == e.src[j], (e.place[i] == e.place[j]) & (e.place[i] >= 0)
        r = np.full((n, n), RELATIONS.index("query"))
        r[place] = RELATIONS.index("prior_same_place")
        r[touch] = RELATIONS.index("overlap")
        r[same] = RELATIONS.index("within_source")
        rel[t, :n, :n] = r
        length = np.maximum(np.minimum(end - start, 1e9)[i], 1e-6)
        wall = np.nan_to_num(np.maximum(e.wall[i] - e.wall[j], 0.0))
        edge[t, :n, :n] = np.stack([np.log1p(1000 * np.maximum(end[i] - end[j], 0)), np.log1p(wall), np.clip(overlap, 0, None) / length], axis=-1)
    return ok, rel, edge


def peers(events, E):
    """[T, E, E] weights that average, for every reading, the latest reading of each other source that was there when it arrived."""
    out = np.zeros((len(events), E, E), np.float32)
    for t, e in enumerate(events):
        for i in range(len(e.ids)):
            there = (e.release <= e.release[i]) & (e.at <= e.at[i]) & (e.src != e.src[i])
            last = [max(np.flatnonzero(there & (e.src == k)), key=lambda j: (e.at[j], e.release[j])) for k in np.unique(e.src[there])]
            out[t, i, last] = 1 / max(len(last), 1)
    return out


def recent(ok, src, order, window):
    """Split the neighbours of each reading into the last `window` of their source and older ones."""
    same_later = (src[:, :, None] == src[:, None, :]) & (order[:, :, None] > order[:, None, :])  # [T, j', j]: j' is a later one of the same source
    later = torch.bmm(ok.float(), same_later.float())
    inside = ok & (later < window)
    return inside, ok & ~inside


class Layer(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        w = WIDTH // HEADS
        self.ask = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Parameter(torch.randn(len(RELATIONS), HEADS, WIDTH, w) / math.sqrt(WIDTH))
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.bias = nn.Parameter(torch.zeros(len(RELATIONS), HEADS, 3))
        self.null_key, self.null_value = nn.Parameter(torch.zeros(HEADS, w)), nn.Parameter(torch.zeros(WIDTH))
        self.out, self.drop = nn.Linear(WIDTH, WIDTH), nn.Dropout(dropout)
        self.norm, self.norm_k, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.ffn = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * WIDTH, WIDTH))

    def forward(self, a, x, g, copies=1):
        """a [T, copies * E, W] asks; x [T, E, W] answers; g: the prepared graph."""
        T, E, w = x.shape[0], x.shape[1], WIDTH // HEADS
        q = self.ask(self.norm(a)).view(T, copies, E, HEADS, w).permute(0, 3, 1, 2, 4)  # [T, H, c, E, w]
        kx = self.norm_k(x)
        keys = torch.einsum("tew,rhwk->trhek", kx, self.key)
        scores = torch.einsum("thcek,trhjk->trhcej", q, keys) / math.sqrt(w)
        r = g["rel"][:, None, None, None].expand(T, 1, HEADS, copies, E, E)
        near = torch.gather(scores, 1, r)[:, 0]
        near = near + (self.bias[g["rel"]] * g["edge"][:, :, :, None]).sum(-1).permute(0, 3, 1, 2)[:, :, None] + g["quality"][:, None, None, None]
        near = near.masked_fill(~g["inside"][:, None, None], -torch.inf)
        v = self.value(kx)
        # one token per source with the mean of everything older
        old = torch.einsum("teij,tjw->teiw", g["older"], kx)  # [T, S, E, W]
        k_old = torch.einsum("tsew,hwk->thsek", old, self.key[RELATIONS.index("memory")])
        far = torch.einsum("thcek,thsek->thces", q, k_old) / math.sqrt(w)
        far = far.masked_fill(~g["has_older"].transpose(1, 2)[:, None, None], -torch.inf)
        ctx = g["context"]
        k_ctx = torch.einsum("tw,hwk->thk", ctx, self.key[RELATIONS.index("context")])
        con = torch.einsum("thcek,thk->thce", q, k_ctx)[..., None] / math.sqrt(w)
        nul = torch.einsum("thcek,hk->thce", q, self.null_key)[..., None] / math.sqrt(w)
        p = self.drop(torch.softmax(torch.cat([near, far, con, nul], dim=-1), dim=-1))
        S = old.shape[1]
        part = lambda t: t.view(*t.shape[:-1], HEADS, w)
        out = torch.einsum("thcej,tjhk->thcek", p[..., :E], part(v))
        out = out + torch.einsum("thces,tsehk->thcek", p[..., E:E + S], part(self.value(old)))
        out = out + p[..., E + S:E + S + 1] * part(self.value(ctx)).transpose(1, 1)[:, :, None, None] + p[..., -1:] * part(self.null_value)[None, :, None, None]
        a = a + self.drop(self.out(out.permute(0, 2, 3, 1, 4).reshape(T, copies * E, WIDTH)))
        return a + self.drop(self.ffn(self.norm2(a)))


class EvidenceGraph(nn.Module):
    def __init__(self, sources, features, contexts=0, window=16, dropout=0.1, layers=2, shuffled=False, agreement=False):
        super().__init__()
        self.sources, self.window, self.shuffled, self._kept = sources, window, shuffled, None
        # no normalisation at the entry: it would erase the common size of the inputs, and size is what wear shows
        self.enter = nn.Sequential(nn.Linear(features, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.source = nn.Embedding(sources, WIDTH)
        self.time = nn.Linear(2, WIDTH)
        self.questions = nn.Parameter(0.1 * torch.randn(3, WIDTH))
        self.context = nn.Linear(contexts + 1, WIDTH)
        self.trust = nn.Linear(16, 1)
        self.layers = nn.ModuleList(Layer(dropout) for _ in range(layers))
        self.leave = nn.Sequential(nn.LayerNorm(3 * WIDTH), nn.Linear(3 * WIDTH, WIDTH))
        if agreement:  # a learned weight on how far a reading is from the other sources, zero at the start: a real change also makes sources disagree
            self.agree = nn.Linear(2, 1, bias=False)
            nn.init.zeros_(self.agree.weight)

    def agreement(self, features, peers):
        """[T, E, 2]: distance of the level of each reading from the mean of the other sources' latest ones, and whether there is any."""
        level, there = features[..., 0], features[..., 4]
        w = peers * there[:, None]
        n = w.sum(-1)
        known = (n > 0) & (there > 0)
        gap = level - (w * level[:, None]).sum(-1) / n.clamp_min(1e-6)
        return torch.stack([torch.where(known, gap.abs().clamp_max(5), torch.zeros_like(gap)), known.to(level.dtype)], -1)

    def prepare(self, events, meta, context, device, features=None):
        """Neighbours, edges and their quality. What does not depend on a weight is kept while the same tools are asked for again."""
        same = self._kept is not None and len(self._kept[0]) == len(events) and self._kept[1]["src"].device == device and all(a is b for a, b in zip(self._kept[0], events))
        if not same:
            self._kept = (list(events), self.neighbours(events, device))
        kept = {k: v.to(meta.dtype) if torch.is_tensor(v) and v.is_floating_point() else v for k, v in self._kept[1].items()}  # double networks see the same numbers
        trust = self.trust(meta)
        if hasattr(self, "agree"):
            trust = trust + self.agree(self.agreement(features, kept["peers"]))
        return dict(kept, quality=F.logsigmoid(trust)[..., 0],
                    context=self.context(torch.cat([context, torch.ones_like(context[:, :1])], dim=-1) if context.shape[-1] else torch.ones(len(events), 1, dtype=meta.dtype, device=device)))

    def __getstate__(self):
        return dict(super().__getstate__() if hasattr(super(), "__getstate__") else self.__dict__, _kept=None)

    def neighbours(self, events, device):
        E = max(1, *(len(e.ids) for e in events))
        ok, rel, edge = (torch.as_tensor(v, device=device) for v in admissible(events, E))
        pad = lambda f, fill=0: torch.as_tensor(np.stack([np.concatenate([f(e), np.full(E - len(e.ids), fill)]) for e in events]), device=device)
        src = pad(lambda e: e.src).long()
        order = pad(lambda e: np.arange(len(e.ids))).long()
        inside, older = recent(ok, src, order, E + 1 if self.window is None else self.window)
        if self.shuffled:  # control: as many neighbours, drawn from all that is admissible, and among these the relations with their edges change owners
            chance = torch.Generator(device).manual_seed(0)
            perm, other = (torch.argsort(torch.rand(inside.shape, device=device, generator=chance).masked_fill(~ok, 2), dim=-1) for _ in range(2))
            place = torch.argsort((~ok).long(), dim=-1, stable=True)  # the admissible readings first, so both sides of the exchange are admissible
            rel = torch.empty_like(rel).scatter_(2, place, rel.gather(2, other))
            deep = lambda i: i[..., None].expand_as(edge)
            edge = torch.empty_like(edge).scatter_(2, deep(place), edge.gather(2, deep(other)))
            rank = torch.argsort(torch.argsort((~inside).long(), dim=-1, stable=True), dim=-1)
            inside = torch.zeros_like(inside).scatter(2, perm, rank.sort(dim=-1).values < inside.sum(-1, keepdim=True)) & ok
            older = ok & ~inside
        one = F.one_hot(src, self.sources).to(torch.float32).permute(0, 2, 1)[:, :, None]  # [T, S, 1, E]
        w = older[:, None].float() * one
        n = w.sum(-1, keepdim=True)
        s = pad(lambda e: e.s[e.at]).float()
        length = pad(lambda e: e.s[e.at] - e.s[e.begin]).float()
        more = dict(peers=torch.as_tensor(peers(events, E), device=device)) if hasattr(self, "agree") else {}
        return dict(more, E=E, inside=inside, rel=rel.long(), edge=edge, older=w / n.clamp_min(1), has_older=(n[..., 0] > 0), src=src, time=torch.stack([torch.log1p(s), 10 * length], dim=-1))

    def forward(self, events, features, meta, context=None):
        """events: list of Events; features [T, E, F], meta [T, E, 16] padded with zeros. Returns (h_minus, h_plus) [T, E, 128]."""
        device = features.device
        context = torch.zeros(len(events), 0, device=device) if context is None else context
        g = self.prepare(events, meta, context, device, features)
        T, E = features.shape[:2]
        known = self.source(g["src"]) + self.time(g["time"])
        x = self.enter(features) + known
        q = (known[:, None] + self.questions[None, :, None]).reshape(T, 3 * E, WIDTH)
        for layer in self.layers:
            q, x = layer(q, x, g, 3), layer(x, x, g)
        return self.leave(q.view(T, 3, E, WIDTH).transpose(1, 2).reshape(T, E, 3 * WIDTH)), x
