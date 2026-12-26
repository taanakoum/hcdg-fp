"""Second decoder layer: every task reads the source-local tokens of the reveal, with its own preference between the sources.

    logit(query, token t of source m) = Q(q) K(x_mt) / sqrt(d) - log n_m + beta tanh(u_m / tau),   null: 0

u comes from outside (gains.py) and is a number per query, source and view. beta = 0 is the plain attention of the teachers. A negative utility
makes a source lighter against the others and the null; it never turns its content around.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .views import SOURCES

BETA, TAU = (0.0, 0.5, 1.0, 2.0), (0.25, 1.0, 2.0)
OTHER = SOURCES  # evidence outside the source groups: always neutral


class Router(nn.Module):
    def __init__(self, dim=256, heads=8, expansion=1024, dropout=0.1):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm, self.memory_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.k, self.v, self.out = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, expansion), nn.GELU(), nn.Dropout(dropout), nn.Linear(expansion, dim), nn.Dropout(dropout))

    def forward(self, q, tokens, mask, source, member, utility=None, beta=1.0, tau=1.0):
        """q [Q, A, dim]; tokens [Q, F, T, dim] and mask [Q, F, T] of the fresh events, source [Q, F], member [Q, S, F].

        utility [Q, S, A, 3] or None. tokens may have a view axis, [Q, S, F, T, dim], if they were contextualized per view (control arm).
        Returns [Q, S, A, dim] and the attention mass per source and null [Q, S, A, SOURCES + 2].
        """
        n, s, f, t = *member.shape, tokens.shape[-2]
        h, viewed = self.heads, tokens.dim() == 5
        split = lambda x: x.reshape(*x.shape[:-1], h, -1)
        flat = tokens.flatten(-3, -2)  # [Q, (S,) F T, dim]
        flat = self.memory_norm(flat)
        query, key, value = split(self.q(self.norm(q))), split(self.k(flat)), split(self.v(flat))
        logits = torch.einsum("qahd,qskhd->qshak" if viewed else "qahd,qkhd->qhak", query, key) * query.shape[-1] ** -0.5
        logits = logits if viewed else logits[:, None].expand(-1, s, -1, -1, -1)
        seen = (member[..., None] & mask[:, None]).flatten(-2)  # [Q, S, F T]
        group = torch.where(source < 0, OTHER, source)[..., None].expand(-1, -1, t).flatten(1)  # [Q, F T]
        one = F.one_hot(group, SOURCES + 1).to(logits.dtype)  # [Q, F T, 4]
        count = torch.einsum("qsk,qkm->qsm", seen.to(logits.dtype), one)  # valid tokens per source and view
        shift = -torch.log(count.clamp(min=1))[:, :, None, :]  # [Q, S, 1, 4]
        if utility is not None and beta:
            bonus = beta * torch.tanh(utility / tau)
            shift = shift + torch.cat([bonus, torch.zeros_like(bonus[..., :1])], -1)
        shift = torch.einsum("qsam,qkm->qsak", shift.expand(-1, -1, max(shift.shape[2], 1), -1), one)  # [Q, S, A or 1, F T]
        logits = (logits + shift[:, :, None].to(logits.dtype)).masked_fill(~seen[:, :, None, None], float("-inf"))
        w = torch.softmax(torch.cat([logits, torch.zeros_like(logits[..., :1])], -1), -1)
        used = F.dropout(w, self.dropout, self.training)
        y = torch.einsum("qshak,qskhd->qsahd" if viewed else "qshak,qkhd->qsahd", used[..., :-1], value)
        x = q[:, None] + F.dropout(self.out(y.flatten(-2)), self.dropout, self.training)
        with torch.no_grad():
            mass = torch.cat([torch.einsum("qshak,qkm->qsam", w[..., :-1], one) / h, w[..., -1:].mean(2)], -1)
        return x + self.ff(x), mass


class Joined(nn.Module):
    """Another way to fuse, for a second family of teachers: the mean token of every source, zero with a missing bit where it is absent, joined with the query and
    read by one network. No attention, no utility. Same call and same results as `Router`."""

    def __init__(self, dim=256, heads=8, expansion=1024, dropout=0.1):
        super().__init__()
        self.norm, self.memory_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        n = SOURCES + 1
        self.net = nn.Sequential(nn.Linear((1 + n) * dim + n, expansion), nn.GELU(), nn.Dropout(dropout), nn.Linear(expansion, dim), nn.Dropout(dropout))
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, expansion), nn.GELU(), nn.Dropout(dropout), nn.Linear(expansion, dim), nn.Dropout(dropout))

    def forward(self, q, tokens, mask, source, member, utility=None, beta=1.0, tau=1.0):
        if utility is not None:
            raise ValueError("a joined teacher has no place for a utility")
        flat = self.memory_norm(tokens)
        one = F.one_hot(torch.where(source < 0, OTHER, source), SOURCES + 1).to(flat.dtype)  # [Q, F, 4]
        w = torch.einsum("qsf,qft,qfm->qsftm", member.to(flat.dtype), mask.to(flat.dtype), one)
        n = w.sum((2, 3))  # [Q, S, 4]
        e = torch.einsum("qftd,qsftm->qsmd", flat, w) / n.clamp(min=1)[..., None]
        a = q.shape[1]
        there = (n > 0).to(flat.dtype)
        x = torch.cat([self.norm(q)[:, None].expand(-1, member.shape[1], -1, -1), e.flatten(-2)[:, :, None].expand(-1, -1, a, -1), there[:, :, None].expand(-1, -1, a, -1)], -1)
        y = q[:, None] + self.net(x)
        share = there / there.sum(-1, keepdim=True).clamp(min=1)
        mass = torch.cat([share, (there.sum(-1, keepdim=True) == 0).to(flat.dtype)], -1)[:, :, None].expand(-1, -1, a, -1)
        return y + self.ff(y), mass
