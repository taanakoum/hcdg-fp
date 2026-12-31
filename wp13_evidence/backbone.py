"""Recordings -> source-local tokens -> events -> group-causal context.

The source-local bank is made from one recording at a time and never sees another one; the router reads it, so a concealed source cannot leak
through its neighbours. The transformer lets the slots of one release group see each other and everything earlier.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .encoders import Block, CrossBlock, MultiScale, SourcePool
from .packing import META, PAD
from .registry import CONTEXT, KINDS, MODALITIES, SLOTS, UNITS

TOKENS = sum(SLOTS.values())  # source tokens of one event: 8 signal, 16 image, 8 text
PERIODS = (1.0, 10.0, 100.0, 1000.0)
CLOCK = 2 + 2 * len(PERIODS)  # features of one clock


def clock_features(value, known):
    """[..., 10]: log1p, missing bit, sine and cosine at four scales; all zero but the bit where the clock is unknown"""
    v = value.double()[..., None]
    p = v / torch.tensor(PERIODS, dtype=torch.float64, device=value.device)
    x = torch.cat([torch.log1p(v.clamp(min=0)), torch.zeros_like(v), torch.sin(p), torch.cos(p)], -1) * known[..., None]
    x[..., 1] = (~known).double()
    return x.to(torch.get_default_dtype())


class Clocks(nn.Module):
    """Three clocks -> width. The exposure clock has its own map for every unit, because a megasample is not a second. The maps start at zero, so a unit
    that no training asset had adds nothing."""

    def __init__(self, dim):
        super().__init__()
        self.exposure = nn.Parameter(torch.zeros(len(UNITS), CLOCK, dim))
        self.rest = nn.Linear(2 * CLOCK, dim)

    def forward(self, value, known, unit):
        """value, known [M, 3], unit [M] -> [M, dim]"""
        x = clock_features(value, known)
        return torch.einsum("mf,mfd->md", x[:, 0], self.exposure[unit]) + self.rest(x[:, 1:].flatten(1))


@dataclass
class Local:
    tokens: torch.Tensor  # [V, TOKENS, dim] with view embeddings
    mask: torch.Tensor  # [V, TOKENS]
    items: dict  # kind -> (tokens [I, slots, dim], mask [I])


class LocalEncoder(nn.Module):
    """One recording at a time. `native` holds encoders that are trained here (multiscale, or a pretrained one under adaptation)."""

    def __init__(self, dims, dim=256, heads=8, dropout=0.1, native=None):
        super().__init__()
        self.pool = nn.ModuleDict({k: SourcePool(dims[k], dim, SLOTS[k], heads, dropout, numbers=k == "text") for k in KINDS})
        self.view, self.native = nn.Embedding(len(MODALITIES), dim), nn.ModuleDict(native or {})

    def values(self, g):
        """Native tokens [I, P, d] of one group of items"""
        if not g.raw:
            return g.values.to(self.view.weight.dtype)
        net, x = self.native[g.kind], g.values.to(self.view.weight.dtype)
        if isinstance(net, MultiScale):
            return net(x, g.channels, g.rate, g.hidden | ~g.valid)  # a channel without a sensor must not look like a silent one
        return net(x, g.hidden) if g.kind == "image" else net(x, g.valid) if g.kind == "text" else net(x)

    def features(self, g):
        """Projected native tokens [I, P, dim]: the targets of masked prediction when this is the averaged teacher"""
        return self.pool[g.kind].features(self.values(g))

    def forward(self, batch):
        dim = self.view.weight.shape[1]
        first = self.view.weight
        items = {k: (first.new_zeros(max(batch.counts[k], 1), SLOTS[k], dim), torch.zeros(max(batch.counts[k], 1), dtype=torch.bool, device=first.device)) for k in KINDS}
        for g in batch.items:
            x, ok = self.pool[g.kind](self.values(g), g.valid, g.place, g.channel, g.numbers, g.numbers_valid)
            tokens, mask = items[g.kind]
            items[g.kind] = tokens.index_copy(0, g.at, (x + self.view(g.modality)[:, None]).to(tokens.dtype)), mask.index_copy(0, g.at, ok)
        tokens, masks = [], []
        for k in KINDS:
            at = batch.ev_item[k]
            x, ok = items[k][0][at.clamp(min=0)], items[k][1][at.clamp(min=0)] & (at >= 0)  # [V, R, slots, dim]
            one, some = x[:, 0], ok.any(1)
            if at.shape[1] > 1:  # several clips, photos or chunks of one recording: pool again within the source
                many = ok.sum(1) > 1
                one = (x * ok[..., None, None]).sum(1)
                if bool(many.any()):
                    one = one.index_copy(0, many.nonzero()[:, 0], self.pool[k].merge(x[many], ok[many]).to(one.dtype))
            tokens.append(one * some[:, None, None])
            masks.append(some[:, None].expand(-1, SLOTS[k]))
        return Local(torch.cat(tokens, 1), torch.cat(masks, 1), items)


@dataclass
class Context:
    """Encoded rows with what is needed to go on from any prefix of them."""
    local: Local
    events: torch.Tensor  # [V, 4, dim] before the transformer
    tokens: torch.Tensor  # [N, 1 + 4E, dim]
    group: torch.Tensor  # [N, 1 + 4E]: -1 for the start token, PAD where empty
    cache: list  # (keys, values) of every layer, [N, heads, 1 + 4E, dim / heads]


class Backbone(nn.Module):
    def __init__(self, dims, dim=256, heads=8, layers=6, expansion=1024, slots=4, dropout=0.1, native=None, checkpointing=False, inputs="full"):
        """inputs: `full`; `content` (no clocks, no metadata), `clock` (only clocks), `metadata` (only settings and quality), `no_exposure`: control arms"""
        super().__init__()
        if inputs not in ("full", "content", "clock", "metadata", "no_exposure"):
            raise ValueError(f"unknown input set {inputs!r}")
        self.dim, self.heads, self.slots, self.checkpointing, self.inputs = dim, heads, slots, checkpointing, inputs
        self.local = LocalEncoder(dims, dim, heads, dropout, native)
        self.queries, self.slot = nn.Parameter(torch.randn(slots, dim) * 0.02), nn.Parameter(torch.randn(slots, dim) * 0.02)
        self.gather, self.clocks = CrossBlock(dim, heads, expansion, dropout), Clocks(dim)
        self.meta, self.settings = nn.Linear(META, dim), nn.Linear(2 * len(CONTEXT), dim)
        self.start, self.empty = nn.Parameter(torch.randn(dim) * 0.02), nn.Parameter(torch.randn(dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, expansion, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)

    def event_tokens(self, batch, local):
        """[V, slots, dim]. An event that carries nothing readable keeps the learned `empty` content, not a zero that looks like a reading."""
        v, some = len(local.tokens), local.mask.any(1)
        x = self.empty.expand(v, self.slots, -1)
        if self.inputs in ("full", "content", "no_exposure") and bool(some.any()):
            q = (self.queries + 0).expand(int(some.sum()), -1, -1)
            x = x.masked_scatter(some[:, None, None], self.gather(q, local.tokens[some], local.mask[some][:, None].expand(-1, self.slots, -1)).to(x.dtype))
        if self.inputs in ("full", "clock", "no_exposure"):
            known = batch.ev_known if self.inputs != "no_exposure" else batch.ev_known & torch.tensor([False, True, True], device=batch.device)
            x = x + self.clocks(batch.ev_time, known, batch.ev_unit)[:, None]
        if self.inputs in ("full", "metadata", "no_exposure"):
            x = x + (self.meta(batch.ev_meta) + self.settings(batch.ev_context))[:, None]
        return x + self.slot

    def rows(self, batch, events):
        """Rows of tokens [N, 1 + sE, dim] and their groups"""
        at = batch.row_event
        x = events[at.clamp(min=0)] * (at >= 0)[..., None, None]
        x = torch.cat([self.start.expand(len(at), 1, -1), x.flatten(1, 2)], 1)
        return x, torch.cat([torch.full_like(at[:, :1], -1), batch.row_group.repeat_interleave(self.slots, 1)], 1)

    def forward(self, batch, local=None):
        local = self.local(batch) if local is None else local
        events = self.event_tokens(batch, local)
        x, group = self.rows(batch, events)
        # a token sees its own and earlier groups; an empty place sees the start token, so that no row of the mask is empty
        allowed = (group[:, None, :] <= group[:, :, None]) & (group[:, None, :] != PAD) | (group[:, None, :] == -1)
        cache = []
        for b in self.blocks:
            k, v = b.keys(x)
            cache.append((k, v))
            x = checkpoint(b.attend, x, k, v, allowed, use_reentrant=False) if self.checkpointing and self.training else b.attend(x, k, v, allowed)
        return Context(local, events, self.norm(x), group, cache)

    def extend(self, context, row, before, events, mask):
        """Context of new events after a prefix, without encoding the prefix again.

        row, before [S]: the row and the first release group that is not part of the prefix; events [S, E, slots, dim]; mask [S, E].
        Returns [S, E, slots, dim]. The same numbers as an independent pass over prefix plus events.
        """
        s, e = mask.shape
        x, m = events.flatten(1, 2), mask.repeat_interleave(self.slots, 1)
        for b, (k, v) in zip(self.blocks, context.cache):
            q, (own_k, own_v) = b.split(b.q(b.norm(x))), b.keys(x)  # [S, H, L, d]
            y = torch.zeros_like(q)
            for n in row.unique().tolist():
                i = (row == n).nonzero()[:, 0]
                see = (context.group[n][None] < before[i][:, None])  # [S', T]
                scale = q.shape[-1] ** -0.5
                past = torch.einsum("shld,htd->shlt", q[i], k[n]) * scale
                own = q[i] @ own_k[i].transpose(-1, -2) * scale
                own_see = m[i][:, None, None, :] | torch.eye(m.shape[1], dtype=torch.bool, device=m.device)
                logits = torch.cat([past.masked_fill(~see[:, None, None], float("-inf")), own.masked_fill(~own_see, float("-inf"))], -1)
                w = torch.softmax(logits, -1)
                t = past.shape[-1]
                y = y.index_copy(0, i, (torch.einsum("shlt,htd->shld", w[..., :t], v[n]) + w[..., t:] @ own_v[i]).to(y.dtype))
            x = x + F.dropout(b.out(y.transpose(1, 2).flatten(-2)), b.dropout, self.training)
            x = x + b.ff(x)
        return self.norm(x).reshape(s, e, self.slots, -1)

    def summary(self, context, row, before, extended=None, mask=None):
        """h(S): mean slot of the last surviving release group [S, dim] (B-007); the start state if nothing survives.

        extended [S, E, slots, dim] and mask [S, E]: the fresh events of the view after the prefix.
        """
        group, x = context.group[row], context.tokens[row]
        past = group < before[:, None]
        last = torch.where(past, group, torch.full_like(group, -2)).max(1, keepdim=True).values
        at = (group == last) & past
        h = (x * at[..., None]).sum(1) / at.sum(1, keepdim=True)
        if extended is None:
            return h
        w = mask[..., None, None].to(x.dtype)
        fresh = (extended * w).sum((1, 2)) / (w.sum((1, 2)) * self.slots).clamp(min=1)
        return torch.where(mask.any(1)[:, None], fresh, h)


assert TOKENS == 32
