"""Continuous remaining life. Time t in cutting seconds; inside, x = t / 1000 kiloseconds.

    A_j(x) = integral of a positive hazard,   S_j(t) = (1 - p0_j) exp(-A_j(t / 1000)),   f_j(t) = S_j(t) hazard_j(t / 1000) / 1000

Experts are combined as whole laws with one set of weights: S(t) = sum of pi_j S_j(t). Everything is a log probability in float64. Three decoders share
one interface: a neural hazard, a spline flow of log life, and the inherited hazards on bins of 60 s.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .. import scores
from ..targets import CENSORED, INTERVAL, OBSERVED
from . import flows

KS = 1000.0
CELL, NODES, FLOOR = 0.06, 16, 1e-6  # ks, points per cell, least hazard per ks
# B5-003: 16 points per 60 s cannot integrate a network that sees sin(s / 1 s): up to 1.7 % error in a cell. The hazard reads the same ten numbers at
# scales ten times longer; the literal scales are an arm with eight parts per cell.
SCALES, LITERAL = (10.0, 100.0, 1000.0, 10000.0), (1.0, 10.0, 100.0, 1000.0)


def nodes(n=NODES):
    x, w = np.polynomial.legendre.leggauss(n)
    return torch.tensor((x + 1) / 2, dtype=torch.float64), torch.tensor(w / 2, dtype=torch.float64)


def time_code(seconds, scales=SCALES):
    """[..., 10]: log1p, a bit that never fires (a time to come is always given), sine and cosine at four scales"""
    s = seconds.double()[..., None]
    p = s / torch.tensor(scales, dtype=torch.float64, device=s.device)
    return torch.cat([torch.log1p(s), torch.zeros_like(s), torch.sin(p), torch.cos(p)], -1)


class HazardNet(nn.Module):
    """[expert vector, 10 time features] -> 128 -> 64 -> 1, softplus + 1e-6 per ks. `usual`: seconds that set the starting rate."""

    def __init__(self, dim, usual=1800.0, scales=SCALES):
        super().__init__()
        self.scales = tuple(scales)
        self.first, self.second, self.last = nn.Linear(dim + 10, 128), nn.Linear(128, 64), nn.Linear(64, 1)
        nn.init.constant_(self.last.bias, math.log(math.expm1(max(KS / usual, 1e-3))))

    def forward(self, h, seconds):
        """h [..., d], seconds [..., T] -> hazard per ks [..., T] in float64. The part of the first map that does not depend on time is computed once."""
        d, w = h.shape[-1], self.first.weight
        a = F.linear(h.to(w.dtype), w[:, :d], self.first.bias)[..., None, :] + F.linear(time_code(seconds, self.scales).to(w.dtype), w[:, d:])
        return F.softplus(self.last(F.gelu(self.second(F.gelu(a))))[..., 0].double()) + FLOOR


# laws of one or several experts [..., K]

class Hazard:
    """crossed [..., K]: logit of the mass at zero, or None where the endpoint promises that every query lies before the event."""

    def __init__(self, net, h, crossed=None, parts=1, points=NODES):
        self.net, self.h, self.crossed, self.parts, self.points = net, h, None if crossed is None else crossed.double(), parts, points
        self.edges = None

    def _zero(self, like):
        return torch.zeros_like(like) if self.crossed is None else F.logsigmoid(-self.crossed)

    def _grid(self, end):
        """Cumulative hazard at the common boundaries 0, 0.06, ... ks up to `end` seconds [..., K, N + 1]"""
        cell = CELL / self.parts
        n = max(1, math.ceil(end / KS / cell - 1e-9))
        if self.edges is None or self.edges.shape[-1] <= n:
            x, w = nodes(self.points)
            x, w = x.to(self.h.device), w.to(self.h.device)
            s = (torch.arange(n, dtype=torch.float64, device=self.h.device)[:, None] + x).flatten() * cell * KS
            rate = self.net(self.h, s).unflatten(-1, (n, -1))
            step = (rate * w).sum(-1) * cell
            self.edges = torch.cat([torch.zeros_like(step[..., :1]), torch.cumsum(step, -1)], -1)
        return self.edges, cell * KS

    def cumulative(self, t):
        """A at seconds t, broadcast against [..., K]"""
        t = torch.as_tensor(t, dtype=torch.float64, device=self.h.device).expand(self.h.shape[:-1])
        edges, cell = self._grid(float(t.max()) if t.numel() else cell_seconds())
        j = torch.clamp(torch.floor(t / cell).long(), 0, edges.shape[-1] - 1)
        x, w = nodes(self.points)
        x, w = x.to(t.device), w.to(t.device)
        rest = (t - j * cell).clamp(min=0)
        inner = (self.net(self.h, (j * cell)[..., None] + rest[..., None] * x) * w).sum(-1) * rest / KS
        return edges.gather(-1, j[..., None])[..., 0] + inner

    def log_survival(self, t):
        a = self.cumulative(t)
        return self._zero(a) - a

    def at_edges(self, n, width):
        """log S at 0, width, ..., n width [..., K, n + 1] from the common boundaries"""
        k = width / (CELL * KS) * self.parts
        if abs(k - round(k)) > 1e-9:
            return stacked(self, n, width)
        a = self._grid(n * width)[0][..., :: round(k)][..., : n + 1]
        return self._zero(a[..., 0])[..., None] - a

    def log_density(self, t):
        """per second, for t > 0"""
        t = torch.as_tensor(t, dtype=torch.float64, device=self.h.device).expand(self.h.shape[:-1])
        return self.log_survival(t) + torch.log(self.net(self.h, t[..., None])[..., 0]) - math.log(KS)

    def log_zero(self):
        return torch.full(self.h.shape[:-1], -math.inf, dtype=torch.float64, device=self.h.device) if self.crossed is None else F.logsigmoid(self.crossed)


class LifeFlow:
    """t = 1000 exp(T(z)), z standard normal, with the same mass at zero"""

    def __init__(self, flow, crossed=None):
        self.flow, self.crossed = flow, None if crossed is None else crossed.double()

    def _at(self, t):
        t = torch.as_tensor(t, dtype=torch.float64, device=self.flow.loc.device).expand(self.flow.loc.shape)
        return t, *self.flow.inverse(torch.log(t.clamp(min=1e-9) / KS))

    def _zero(self, like):
        return torch.zeros_like(like) if self.crossed is None else F.logsigmoid(-self.crossed)

    def log_survival(self, t):
        t, z, _ = self._at(t)
        return self._zero(z) + torch.where(t > 0, torch.special.log_ndtr(-z), torch.zeros_like(z))

    def log_density(self, t):
        t, z, slope = self._at(t)
        return self._zero(z) - 0.5 * z * z - 0.5 * math.log(2 * math.pi) - slope - torch.log(t)

    def log_zero(self):
        return torch.full(self.flow.loc.shape, -math.inf, dtype=torch.float64, device=self.flow.loc.device) if self.crossed is None else F.logsigmoid(self.crossed)


class Grid:
    """Inherited hazards on bins of `width` seconds: logits [..., K, B]"""

    def __init__(self, logits, width, crossed=None, tail=None):
        self.law, self.width = scores.SurvivalLaw(logits, width, crossed, tail), width

    def log_survival(self, t):
        z = self.law.logits
        return self.law.log_survival(torch.as_tensor(t, dtype=torch.float64, device=z.device).expand(z.shape[:-1])[..., None])[..., 0]

    def log_density(self, t):
        z = self.law.logits
        t = torch.as_tensor(t, dtype=torch.float64, device=z.device).expand(z.shape[:-1])
        j = torch.clamp(torch.ceil(t / self.width).long() - 1, 0, self.law.bins)
        return self.log_survival(t) + torch.log(self.law.rates().gather(-1, j[..., None])[..., 0])

    def log_zero(self):
        z = self.law.logits[..., 0].double()
        return torch.full_like(z, -math.inf) if self.law.crossed is None else F.logsigmoid(self.law.crossed.double())


def stacked(law, n, width):
    return torch.stack([law.log_survival(j * width) for j in range(n + 1)], -1)


def cell_seconds():
    return CELL * KS


class Mixture:
    """One law from K whole laws and one set of weights per cutoff, log_weight [..., K]. Weights that changed with time could let survival grow."""

    def __init__(self, law, log_weight):
        self.law, self.log_weight = law, log_weight.double()

    def _t(self, t):
        return torch.as_tensor(t, dtype=torch.float64, device=self.log_weight.device).expand(self.log_weight.shape[:-1])[..., None]

    def log_survival(self, t):
        """log S(t) [...], S(0) is what is left after the mass at zero, S(t) = 1 before zero"""
        t = self._t(t)
        s = torch.logsumexp(self.log_weight + self.law.log_survival(t.clamp(min=0)), -1)
        return torch.where(t[..., 0] < 0, torch.zeros_like(s), s)

    def log_density(self, t):
        return torch.logsumexp(self.log_weight + self.law.log_density(self._t(t)), -1)

    def log_zero(self):
        return torch.logsumexp(self.log_weight + self.law.log_zero(), -1)

    def nll(self, status, lower, upper=None, entry=None, cell=None):
        """[...]. observed at `lower`: density per second, or with `cell` the chance of the cell ((j-1) cell, j cell] around it, which all decoders share;
        interval (lower, upper]; right_censored at `lower`. entry: seconds until which the asset is known to be free of the event."""
        base = 0.0 if entry is None else self.log_survival(entry)
        lower = torch.as_tensor(lower, dtype=torch.float64, device=self.log_weight.device).expand(self.log_weight.shape[:-1])
        if status == "right_censored":
            return base - self.log_survival(lower)
        if status == "interval":
            return base - scores.logdiffexp(self.log_survival(lower), self.log_survival(upper))
        if status != "observed":
            raise ValueError(f"unknown event status {status!r}")
        zero = lower <= 0
        t = torch.where(zero, torch.full_like(lower, cell or cell_seconds()), lower)
        if cell is None:
            body = self.log_density(t)
        else:
            j = torch.ceil(t / cell - 1e-12).clamp(min=1)
            body = scores.logdiffexp(self.log_survival((j - 1) * cell), self.log_survival(j * cell))
        if bool(zero.any()):
            if entry is not None or not bool(torch.isfinite(self.log_zero()[zero]).all()):
                raise ValueError("an event at time zero needs a mass at zero and no earlier entry")
            return base - torch.where(zero, self.log_zero(), body)
        return base - body

    def risk(self, t):
        return -torch.expm1(self.log_survival(t))

    def quantile(self, level, end, steps=60):
        """First time at which the chance of the event reaches `level`, by bisection of the final law; inf if that happens after `end` seconds."""
        want = math.log1p(-level)
        lo, hi = (torch.full(self.log_weight.shape[:-1], v, dtype=torch.float64, device=self.log_weight.device) for v in (0.0, float(end)))
        never, start = self.log_survival(hi) > want, self.log_survival(lo) <= want
        for _ in range(steps):
            mid = (lo + hi) / 2
            low = self.log_survival(mid) > want
            lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
        return torch.where(start, torch.zeros_like(hi), torch.where(never, torch.full_like(hi, math.inf), hi))

    def restricted_mean(self, end, points=4):
        """Mean of min(T, end) by Gauss points in every cell"""
        n = max(1, math.ceil(end / cell_seconds() - 1e-9))
        x, w = nodes(points)
        width = end / n
        t = [(i + float(v)) * width for i in range(n) for v in x]
        s = torch.stack([torch.exp(self.log_survival(v)) for v in t], -1).unflatten(-1, (n, -1))
        return (s * w.to(s.device)).sum((-1, -2)) * width

    def params(self, bins, width):
        """The same law in the form that every scorer of this track reads: already crossed, tail, hazard logits of the bins [..., K + 2]. Exact at the edges."""
        s = self.law.at_edges(bins + 1, width) if hasattr(self.law, "at_edges") else stacked(self.law, bins + 1, width)
        s = torch.logsumexp(self.log_weight[..., None] + s, -2)
        step = (s[..., :-1] - s[..., 1:]).clamp(min=1e-12)
        logit = lambda a: a + torch.log(-torch.expm1(-a))  # of 1 - exp(-a)
        zero = logit((-s[..., :1]).clamp(min=1e-12))
        tail = step[..., -1:]
        return torch.cat([zero, tail + torch.log(-torch.expm1(-tail)), logit(step[..., :-1])], -1)


def losses(mixture, target, cell=None):
    """Loss [Q, S] in nats of a mixture [Q, S], NaN where the query has no label"""
    out = torch.full(mixture.log_weight.shape[:-1], math.nan, dtype=torch.float64, device=mixture.log_weight.device)
    for code, status in ((OBSERVED, "observed"), (INTERVAL, "interval"), (CENSORED, "right_censored")):
        i = (target.code == code).nonzero()[:, 0]
        if len(i):
            m = Mixture(pick(mixture.law, i), mixture.log_weight[i])
            t = lambda v: v[i][:, None].expand(-1, out.shape[1])
            out = out.index_copy(0, i, m.nll(status, t(target.lower), None if status != "interval" else t(target.upper), cell=cell))
    return out


def pick(law, i):
    """The rows i of a law"""
    cut = lambda v: None if v is None else v[i]
    if isinstance(law, Hazard):
        return Hazard(law.net, law.h[i], cut(law.crossed), law.parts, law.points)
    if isinstance(law, LifeFlow):
        f = flows.Flow.of([r[i] for r in law.flow.raws], law.flow.loc[i], law.flow.scale[i])
        return LifeFlow(f, cut(law.crossed))
    return Grid(law.law.logits[i], law.width, cut(law.law.crossed), cut(law.law.tail))
