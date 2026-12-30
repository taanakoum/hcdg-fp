"""What observations say together. Coalition algebra, the evidence graph and the readout of single, pair and triple effects.

    F(S) = [loss without anything - loss with S] / R,     c(T) = sum over A in T of (-1)^(|T| - |A|) F(A),     F(S) = sum of c(T) over T in S

The network reads c(T) from the nodes of view T alone, so an effect of two sources can never contain the third.
"""

from functools import wraps
from itertools import permutations

import torch
import torch.nn.functional as F
from torch import nn

from ..encoders import full
from ..views import EDGES, FACES, MASKS, SOURCES, SUBSETS

LOW, HIGH = -6.0, 4.0
bits = int.bit_count
_MOEBIUS = torch.tensor([[(-1.0) ** (bits(t) - bits(a)) if a & t == a else 0.0 for a in range(MASKS)] for t in range(MASKS)], dtype=torch.float64)  # [T, A]
_ZETA = torch.tensor([[float(t & s == t) for t in range(MASKS)] for s in range(MASKS)], dtype=torch.float64)  # [S, T]
_MEMBER = torch.tensor([[bool(t >> m & 1) for m in range(SOURCES)] for t in range(MASKS)])
_BEFORE, _AFTER = (torch.tensor([e[i] for e in EDGES]) for i in (1, 2))
_FACE = torch.tensor([f[2:] for f in FACES])  # S, S + m, S + n, S + m + n
# a conditional pair effect is the pair coefficient, plus the triple one if the third source is there
_PAIR_OF = torch.tensor([[float(t == (1 << m | 1 << n) or t == 7 and s != 0) for t in range(MASKS)] for m, n, s, *_ in FACES], dtype=torch.float64)


def benefit(losses, scale=1.0):
    """F(S) [..., 8] from the losses of all views"""
    return (losses[..., :1] - losses) / scale


def coefficients(f):
    """c(T) [..., 8] of a benefit; c(empty) = F(empty) = 0"""
    return f.double() @ _MOEBIUS.to(f.device).T


def rebuild(c):
    """F(S) [..., 8] from the coefficients [..., 8]"""
    return c.double() @ _ZETA.to(c.device).T


def edges(f):
    """Gains of the twelve additions [..., 12]"""
    return f[..., _AFTER.to(f.device)] - f[..., _BEFORE.to(f.device)]


def faces(f):
    """Conditional pair effects [..., 6]: l(S + m) + l(S + n) - l(S + m + n) - l(S), written in benefits"""
    s, m, n, both = (f[..., i] for i in _FACE.to(f.device).T)
    return both + s - m - n


def faces_of(c):
    """The same from coefficients [..., 8]: the pair effect does not enter twice"""
    return c.double() @ _PAIR_OF.to(c.device).T


def shapley(f):
    """[..., 3]: the gain of every source, averaged over the six orders of arrival"""
    out = []
    orders = list(permutations(range(SOURCES)))
    for m in range(SOURCES):
        total = 0.0
        for o in orders:
            s = sum(1 << v for v in o[:o.index(m)])
            total = total + f[..., s | 1 << m] - f[..., s]
        out.append(total / len(orders))
    return torch.stack(out, -1)


def benefits_of_gains(g):
    """F(S) [..., 8] from twelve predicted gains [..., 12]: mean over all orders in which the members of S can arrive. An estimate that owes nothing to c."""
    out = [torch.zeros_like(g[..., 0])]
    for s in range(1, MASKS):
        members = [m for m in range(SOURCES) if s >> m & 1]
        orders, total = list(permutations(members)), 0.0
        for o in orders:
            seen = 0
            for m in o:
                total = total + g[..., EDGES.index((m, seen, seen | 1 << m))]
                seen |= 1 << m
        out.append(total / len(orders))
    return torch.stack(out, -1)


# network

def precise(forward):
    """Runs outside mixed precision, as the utility networks of V3 do (B-024): what becomes a log probability or a small difference is not rounded to eight bits first"""
    @wraps(forward)
    def run(self, *args, **more):
        kind = next(a.device.type for a in args if isinstance(a, torch.Tensor))
        keep = lambda a: full(a) if isinstance(a, torch.Tensor) else a
        with torch.autocast(kind, enabled=False):
            return forward(self, *map(keep, args), **{k: keep(a) for k, a in more.items()})
    return run


class Layer(nn.Module):
    """One round of directed messages. Pair input [node i, node j, query, 20 time numbers, 4 bits] -> 256 -> eight strengths and eight messages of d / 8.

    The first map is a sum of one map per part, which is the same function without building every pair. A strength is a sigmoid, so evidence may be weak
    altogether, and the sum is divided by max(1, sum of strengths) in every head.
    """

    def __init__(self, dim, heads=8, dropout=0.1, hidden=256):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm = nn.LayerNorm(dim)
        self.i, self.j, self.q, self.r = nn.Linear(dim, hidden), nn.Linear(dim, hidden, bias=False), nn.Linear(dim, hidden, bias=False), nn.Linear(24, hidden, bias=False)
        self.strength, self.message, self.out = nn.Linear(hidden, heads), nn.Linear(hidden, dim), nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim), nn.Dropout(dropout))

    def normed(self, x, film):
        x = self.norm(x)
        return x if film is None else x * film[0] + film[1]

    def forward(self, x, memory, q, relation, allowed, film=None):
        """x [B, I, d] receive, memory [B, J, d] (already normalized by `normed`) send; q [B, d]; relation [B, I, J, 24]; allowed [B, I, J]. Returns (x, strengths [B, I, J, H])."""
        own = self.normed(x, film)
        hidden = F.gelu(self.i(own)[:, :, None] + self.j(memory)[:, None] + self.q(q)[:, None, None] + self.r(relation.to(x.dtype)))
        a = torch.sigmoid(self.strength(hidden)) * allowed[..., None]
        m = self.message(hidden).unflatten(-1, (self.heads, -1))
        y = (a[..., None] * m).sum(2) / a.sum(2).clamp(min=1)[..., None]
        x = x + F.dropout(self.out(y.flatten(-2)), self.dropout, self.training)
        return x + self.ff(x), a


class Nodes(nn.Module):
    """Mean local token, quality and source of an observation -> node. `kind`: 0..2 a source, 3 anything else, and a mark for the pooled remainder of a source"""

    def __init__(self, dim):
        super().__init__()
        self.content, self.quality = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim)), nn.Linear(16, dim)
        self.source, self.pooled = nn.Embedding(SOURCES + 1, dim), nn.Parameter(torch.zeros(dim))

    def forward(self, content, quality, source, pooled):
        return self.content(content) + self.quality(quality) + self.source(source) + pooled[..., None] * self.pooled


class Graph(nn.Module):
    def __init__(self, dim, layers=3, heads=8, dropout=0.1):
        super().__init__()
        self.nodes, self.layers = Nodes(dim), nn.ModuleList(Layer(dim, heads, dropout) for _ in range(layers))
        self.norm, self.join = nn.LayerNorm(dim), nn.Linear(2 * dim, dim)

    def forward(self, seen, q, member, films=None):
        """Every task query sees the graph of every view.

        seen: views.Seen with P older and F fresh nodes; q [Q, T, d]; member [Q, S, F] fresh nodes of every view; films: per layer (scale, shift) [d].
        Older nodes hear only older ones that were there before them, so they are the same in all views. Returns Memory.
        """
        n, t, s, p, f = *q.shape[:2], member.shape[1], seen.old_there.shape[1], seen.fresh_event.shape[1]
        film = (lambda k: None) if films is None else (lambda k: films[k])
        old = seen.old_node(self.nodes).repeat_interleave(t, 0)  # [Q T, P, d]
        new = seen.fresh_node(self.nodes)[:, None, None].expand(-1, t, s, -1, -1).flatten(0, 2)  # [Q T S, F, d]
        qt = q.flatten(0, 1)
        up = lambda v: v.repeat_interleave(t, 0)
        view = lambda v: v[:, None, None].expand(-1, t, s, *v.shape[1:]).flatten(0, 2)  # [Q, ...] -> [Q T S, ...]
        there = member[:, None].expand(-1, t, -1, -1).flatten(0, 2)  # [Q T S, F]
        old_ok, old_rel = up(seen.old_edge), up(seen.old_relation)
        rel = view(torch.cat([seen.cross_relation, seen.fresh_relation], 2))  # [Q T S, F, P + F, 24]
        ok = torch.cat([view(seen.cross_edge), view(seen.fresh_edge) & there[:, None]], 2) & there[..., None]
        strengths = None
        for k, layer in enumerate(self.layers):
            memory = layer.normed(old, film(k))
            spread = memory.repeat_interleave(s, 0)
            both = torch.cat([spread, layer.normed(new, film(k))], 1)
            new, strengths = layer(new, both, qt.repeat_interleave(s, 0), rel, ok, film(k))
            if p:
                old, _ = layer(old, memory, qt, old_rel, old_ok, film(k))
        old, new = self.norm(old), self.norm(new).unflatten(0, (n, t, s))
        there = there.unflatten(0, (n, t, s))
        w = there[..., None].to(new.dtype)
        fresh = (new * w).sum(3) / w.sum(3).clamp(min=1)
        o = up(seen.old_there)[..., None].to(old.dtype)
        past = ((old * o).sum(1) / o.sum(1).clamp(min=1)).unflatten(0, (n, t))[:, :, None].expand(-1, -1, s, -1)
        one = F.one_hot(torch.where(seen.fresh_source < 0, SOURCES, seen.fresh_source), SOURCES + 1)[..., :SOURCES].to(new.dtype)  # [Q, F, 3]
        share = torch.einsum("qtsf,qfm->qtsfm", there.to(new.dtype), one)
        by_source = torch.einsum("qtsfd,qtsfm->qtsmd", new, share) / share.sum(3).clamp(min=1)[..., None]
        return Memory(old.unflatten(0, (n, t)), seen.old_there, new, there, by_source, self.join(torch.cat([fresh, past], -1)), strengths)


class Memory:
    """old [Q, T, P, d], old_there [Q, P], new [Q, T, S, F, d], there [Q, T, S, F], source [Q, T, S, 3, d], summary [Q, T, S, d]"""

    def __init__(self, old, old_there, new, there, source, summary, strengths=None):
        self.old, self.old_there, self.new, self.there, self.source, self.summary, self.strengths = old, old_there, new, there, source, summary, strengths


class Effects(nn.Module):
    """c(T) of the seven nonempty sets: sum, product and maximum of the members' 64 numbers, query, common context, size of the set -> 256 -> 128 -> 2"""

    def __init__(self, dim, highest=3):
        super().__init__()
        self.highest = highest  # 1: single effects only, 2: pairs, 3: the triple as well
        self.member = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 64))
        self.net = nn.Sequential(nn.LayerNorm(195 + 2 * dim), nn.Linear(195 + 2 * dim, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 2))

    @precise
    def forward(self, source, q, common):
        """source [Q, G, 8, 3, d] members under every view, q [Q, G, d], common [Q, d] -> (c [Q, G, 8], log variance [Q, G, 8])"""
        z = self.member(source[:, :, 1:])  # [Q, G, 7, 3, 64]
        inside = _MEMBER[1:].to(z.device)[..., None]
        total = (z * inside).sum(3)
        product = torch.where(inside, z, torch.ones_like(z)).prod(3)
        most = torch.where(inside, z, torch.full_like(z, -torch.inf)).amax(3)
        size = torch.tensor([[float(bits(t) == k) for k in (1, 2, 3)] for t in SUBSETS], device=z.device, dtype=z.dtype)
        x = torch.cat([total, product, most, q[:, :, None].expand(-1, -1, 7, -1), common[:, None, None].expand(-1, q.shape[1], 7, -1), size.expand(*z.shape[:2], -1, -1)], -1)
        y = self.net(x).double()
        keep = torch.tensor([float(bits(t) <= self.highest) for t in SUBSETS], device=z.device, dtype=y.dtype)
        zero = torch.zeros_like(y[..., :1, 0])
        return torch.cat([zero, y[..., 0] * keep], -1), torch.cat([zero, y[..., 1].clamp(LOW, HIGH)], -1)


class Rank16(nn.Module):
    """The pair network of V3 as an alternative to the readout: sum(P e_m * P e_n * D [q, h]) / 4 for pairs, nothing for the triple. Singles stay linear in e."""

    def __init__(self, dim, rank=16):
        super().__init__()
        self.p, self.d, self.one, self.spread = nn.Linear(dim, rank, bias=False), nn.Linear(2 * dim, rank, bias=False), nn.Linear(2 * dim, 1), nn.Parameter(torch.zeros(7))

    @precise
    def forward(self, source, q, common):
        p, d = self.p(source), self.d(torch.cat([q, common[:, None].expand_as(q)], -1))
        out = [torch.zeros_like(q[..., 0], dtype=torch.float64)]
        for t in SUBSETS:
            m = [i for i in range(SOURCES) if t >> i & 1]
            if len(m) == 1:
                out.append(self.one(torch.cat([source[:, :, t, m[0]], q], -1))[..., 0].double())
            elif len(m) == 2:
                out.append(((p[:, :, t, m[0]] * p[:, :, t, m[1]] * d).sum(-1) / 4).double())
            else:
                out.append(torch.zeros_like(out[0]))
        c = torch.stack(out, -1)
        return c, torch.cat([torch.zeros_like(c[..., :1]), self.spread.double().clamp(LOW, HIGH).expand(*c.shape[:-1], -1)], -1)
