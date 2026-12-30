"""Experts that forecast in parallel, and the network that weighs their whole laws.

Every expert reads the same legal evidence with its own attention. The router sees, for every visible source, what its utility law says, and gives one set of
weights per task and view. It never sees a loss, a label or an identity.
"""

import torch
import torch.nn.functional as F
from torch import nn

from ..views import SOURCES
from .evidence_graph import precise

FEATURES = 14  # mean, SD, P(> 0), P(< -eps), three quantiles, log(1 + I), log(1 + V), pair effects, triple effect, support; two bits for supported interactions
OTHER = SOURCES
ROUTING = ("learned", "equal", "top2", "top2-hard")  # top2: the two best forward, all of them backward; top2-hard: the two best both ways


class Expert(nn.Module):
    """One block of cross-attention over the source-local tokens of a view. Keys know the utility of their source, values hold nothing but content."""

    def __init__(self, dim, heads=8, expansion=None, dropout=0.1, graph=True, keyed=True):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm, self.memory_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.k, self.v, self.out = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.worth = nn.Linear(FEATURES, dim, bias=False) if keyed else None
        self.summary = nn.Linear(dim, dim) if graph else None
        self.null = nn.Parameter(torch.randn(dim) * 0.02)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, expansion or 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(expansion or 4 * dim, dim), nn.Dropout(dropout))

    def forward(self, q, tokens, seen, group, features, summary):
        """q, summary [Q, S, T, d]; tokens [Q, N, d]; seen [Q, S, N]; group [Q, N] source of a token; features [Q, S, T, 3, 14]. -> (x, mass [Q, S, T, 5])"""
        split = lambda x: x.unflatten(-1, (self.heads, -1))
        x = self.norm(q)
        query = split(self.q(x if self.summary is None or summary is None else x + self.summary(summary)))
        memory = self.memory_norm(tokens)
        key, value, scale = split(self.k(memory)), split(self.v(memory)), query.shape[-1] ** -0.5
        logits = torch.einsum("qsthd,qnhd->qsthn", query, key)
        one = F.one_hot(group, SOURCES + 1).to(logits.dtype)  # [Q, N, 4]
        if self.worth is not None and features is not None:
            worth = torch.einsum("qsthd,qstmhd->qsthm", query, split(self.worth(features)))
            logits = logits + torch.einsum("qsthm,qnm->qsthn", worth, one[..., :SOURCES])
        empty = torch.einsum("qsthd,hd->qsth", query, split(self.null))[..., None]
        logits = torch.cat([logits.masked_fill(~seen[:, :, None, None], float("-inf")), empty], -1) * scale
        w = torch.softmax(logits, -1)  # the null key is always open, so no row is fully masked
        y = torch.einsum("qsthn,qnhd->qsthd", F.dropout(w, self.dropout, self.training)[..., :-1], value)
        out = q + F.dropout(self.out(y.flatten(-2)), self.dropout, self.training)
        with torch.no_grad():
            mass = torch.cat([torch.einsum("qsthn,qnm->qstm", w[..., :-1], one) / self.heads, w[..., -1:].mean(3)], -1)
        return out + self.ff(out), mass


class Router(nn.Module):
    """[local source, 14 features] -> 256 -> 128, mean and maximum over the visible sources; with query, graph summary, domain code and a bit for no evidence
    2 d + 289 numbers -> 256 -> K. A lifetime averages its inputs over a surface of horizons first, so it has one set of weights per cutoff."""

    def __init__(self, dim, experts, mode="learned", temperature=1.0):
        super().__init__()
        if mode not in ROUTING:
            raise ValueError(f"unknown routing {mode!r}")
        self.experts, self.mode, self.temperature, self.width = experts, mode, temperature, 2 * dim + 289
        if mode != "equal":
            self.source = nn.Sequential(nn.Linear(dim + FEATURES, 256), nn.GELU(), nn.Linear(256, 128))
            self.horizon = nn.Linear(10, 128, bias=False)
            self.net = nn.Sequential(nn.LayerNorm(self.width), nn.Linear(self.width, 256), nn.GELU(), nn.Linear(256, experts))
            nn.init.normal_(self.net[-1].weight, std=1e-3)
            nn.init.zeros_(self.net[-1].bias)

    @precise
    def inputs(self, source, features, visible, horizon):
        """source [Q, 3, d], or [Q, S, G, 3, d] where a source says something else in every view (stochastic evidence); features [Q, S, G, 3, 14]; visible [Q, S, 3]; horizon [Q, G, 10] -> [Q, S, G, 256]"""
        s, g = features.shape[1:3]
        source = source[:, None, None].expand(-1, s, g, -1, -1) if source.dim() == 3 else source
        z = self.source(torch.cat([source, features], -1)) + self.horizon(horizon)[:, None, :, None]
        on = visible[:, :, None, :, None]
        mean = (z * on).sum(3) / on.sum(3).clamp(min=1)
        most = torch.where(on.any(3), torch.where(on, z, torch.full_like(z, -torch.inf)).amax(3), torch.zeros_like(mean))
        return torch.cat([mean, most], -1)

    @precise
    def forward(self, pooled, q, summary, code, empty, drop=None):
        """pooled [Q, S, T, 256], q and summary [Q, S, T, d], code [32], empty [Q, S], drop [Q, S, T, K] experts that are left out. -> log weights [Q, S, T, K]"""
        if self.mode == "equal":
            logits = pooled.new_zeros(*pooled.shape[:3], self.experts)
        else:
            x = torch.cat([pooled, q, summary, code.expand(*q.shape[:3], -1), empty[:, :, None, None].expand(-1, -1, q.shape[2], -1).to(q.dtype)], -1)
            if x.shape[-1] != self.width:
                raise ValueError(f"the router reads {self.width} numbers, not {x.shape[-1]}")
            logits = self.net(x) / self.temperature
        logits = logits.double() if drop is None else logits.double().masked_fill(drop, float("-inf"))
        dense = torch.log_softmax(logits, -1)
        if not self.mode.startswith("top2") or self.experts <= 2:
            return dense
        best = logits.topk(2, -1).indices
        sparse = torch.log_softmax(torch.full_like(logits, -torch.inf).scatter(-1, best, logits.gather(-1, best)), -1)
        if self.mode == "top2-hard":
            return torch.log(torch.exp(sparse) + 1e-300)
        # forward: the two best; backward: as if all experts had been mixed. exp keeps the zeros of the sparse weights finite
        p = torch.exp(sparse).detach() + torch.exp(dense) - torch.exp(dense).detach()
        return torch.log(p + 1e-300)  # added, not clamped: a clamp would cut the straight-through gradient of the experts that were left out


def dropped(shape, share, generator=None, device="cpu"):
    """[..., K] experts that sit out this update. At least one always works."""
    off = torch.rand(shape, generator=generator, device=device) < share
    keep = torch.randint(shape[-1], shape[:-1], generator=generator, device=device)
    return off & ~(F.one_hot(keep, shape[-1]).bool() & off.all(-1, keepdim=True))


def usage(log_weight):
    """Mean weight per expert [K] and its entropy in nats: a router that always picks the same one has learned a constant"""
    p = torch.exp(log_weight.double()).flatten(0, -2).mean(0)
    return p, float(-(p * torch.log(p.clamp(min=1e-300))).sum())
