"""One-dimensional monotone rational-quadratic splines on a standard normal base: the competitor of the mixture of gains and the lifetime flow.

Inside [-5, 5] a transform has eight bins with positive widths, heights and slopes; outside it is the identity, where its slope is one as well.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

BINS, BOUND, LEAST, LAYERS = 8, 5.0, 1e-3, 6
RAW = 3 * BINS - 1  # widths, heights, interior slopes
NUMBERS = 3 + LAYERS * RAW  # of one flow in a sealed mixture: log weight, location, raw scale, six transforms


def knots(raw):
    """raw [..., 23] -> positions x, y [..., 9] and slopes [..., 9]"""
    raw = raw.double()
    w, h, d = raw.split([BINS, BINS, BINS - 1], -1)
    size = lambda v: 2 * BOUND * (LEAST + (1 - LEAST * BINS) * torch.softmax(v, -1))
    edge = lambda v: torch.cat([torch.full_like(v[..., :1], -BOUND), -BOUND + torch.cumsum(v, -1)[..., :-1], torch.full_like(v[..., :1], BOUND)], -1)
    # shifted so that raw = 0 gives slope one: together with equal bins the start is the identity
    one = torch.ones_like(d[..., :1])
    slope = torch.cat([one, LEAST + F.softplus(d + math.log(math.expm1(1 - LEAST))), one], -1)
    return edge(size(w)), edge(size(h)), slope


def _bin(edges, v):
    k = torch.searchsorted(edges.contiguous(), v[..., None].contiguous(), right=True) - 1
    return k.clamp(0, BINS - 1)


def forward(raw, z):
    """(y, log dy/dz) of z [...] under raw [..., 23], or under knots that were made before"""
    x, y, d = raw if isinstance(raw, tuple) else knots(raw)
    z = z.double()
    inside = z.abs() < BOUND
    v = torch.where(inside, z, torch.zeros_like(z))
    k = _bin(x, v)
    at = lambda t, i: t.gather(-1, i)[..., 0]
    w, h, a, b = at(x, k + 1) - at(x, k), at(y, k + 1) - at(y, k), at(d, k), at(d, k + 1)
    s, u = h / w, (v - at(x, k)) / w
    q = s + (a + b - 2 * s) * u * (1 - u)
    out = at(y, k) + h * (s * u * u + a * u * (1 - u)) / q
    slope = 2 * torch.log(s) + torch.log(b * u * u + 2 * s * u * (1 - u) + a * (1 - u) ** 2) - 2 * torch.log(q)
    return torch.where(inside, out, z), torch.where(inside, slope, torch.zeros_like(z))


def inverse(raw, value):
    """(z, log dy/dz at z)"""
    x, y, d = raw if isinstance(raw, tuple) else knots(raw)
    value = value.double()
    inside = value.abs() < BOUND
    v = torch.where(inside, value, torch.zeros_like(value))
    k = _bin(y, v)
    at = lambda t, i: t.gather(-1, i)[..., 0]
    w, h, a, b, r = at(x, k + 1) - at(x, k), at(y, k + 1) - at(y, k), at(d, k), at(d, k + 1), v - at(y, k)
    s = h / w
    c = a + b - 2 * s
    qa, qb, qc = h * (s - a) + r * c, h * a - r * c, -s * r
    root = torch.sqrt((qb * qb - 4 * qa * qc).clamp(min=0))
    u = 2 * qc / (-qb - root)
    q = s + c * u * (1 - u)
    slope = 2 * torch.log(s) + torch.log(b * u * u + 2 * s * u * (1 - u) + a * (1 - u) ** 2) - 2 * torch.log(q)
    return torch.where(inside, at(x, k) + u * w, value), torch.where(inside, slope, torch.zeros_like(value))


class Flow:
    """A conditional law on the line: y = loc + scale * T6(...T1(z)), z standard normal. raws: six [..., 23]; loc, raw_scale [...]"""

    def __init__(self, raws, loc, raw_scale):
        self.raws, self.loc, self.scale = [r.double() for r in raws], loc.double(), F.softplus(raw_scale.double()) + LEAST

    @classmethod
    def of(cls, raws, loc, scale):
        """From a scale that is already positive"""
        f = cls.__new__(cls)
        f.raws, f.loc, f.scale = raws, loc, scale
        return f

    def _fit(self, v):
        """Knots of every transform for values with any number of leading axes; they are made once"""
        if not hasattr(self, "_knots"):
            self._knots = [knots(r) for r in self.raws]
        return [tuple(t.expand(*v.shape, t.shape[-1]) for t in k) for k in self._knots]

    def forward(self, z):
        """(y, log dy/dz)"""
        y, slope = z.double(), 0.0
        for r in self._fit(y):
            y, s = forward(r, y)
            slope = slope + s
        return self.loc + self.scale * y, slope + torch.log(self.scale)

    def inverse(self, y):
        """(z, log dy/dz)"""
        z, slope = (y.double() - self.loc) / self.scale, 0.0
        for r in reversed(self._fit(z)):
            z, s = inverse(r, z)
            slope = slope + s
        return z, slope + torch.log(self.scale)

    def log_prob(self, y):
        z, slope = self.inverse(y)
        return -0.5 * z * z - 0.5 * math.log(2 * math.pi) - slope


class Conditioner(nn.Module):
    """128 -> 128 -> 23 for each of the six transforms, and a last location and scale. It starts at the standard normal law."""

    def __init__(self, width=128, layers=LAYERS):
        super().__init__()
        self.nets = nn.ModuleList(nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, RAW)) for _ in range(layers))
        self.last = nn.Linear(width, 2)
        for n in [n[-1] for n in self.nets] + [self.last]:
            nn.init.normal_(n.weight, std=1e-3)
            nn.init.zeros_(n.bias)
        with torch.no_grad():
            self.last.bias[1] = math.log(math.expm1(1 - LEAST))

    def forward(self, x, shift=None):
        """shift [..., 2]: what a local adaptation adds to location and raw scale"""
        last = self.last(x) if shift is None else self.last(x) + shift
        return Flow([n(x) for n in self.nets], last[..., 0], last[..., 1])


# a mixture of K flows as 141 K numbers. The scorers read it like a mixture of Student laws

def pack(log_weight, loc, raw_scale, raws):
    """[..., 141 K] from weights, locations, raw scales [..., K] and raws [..., K, 138]"""
    return torch.cat([torch.stack([log_weight.double(), loc.double(), raw_scale.double()], -1), raws.double()], -1).flatten(-2)


def parts(p):
    """(log weights [..., K], Flow over [..., K])"""
    q = p.double().unflatten(-1, (-1, NUMBERS))
    return torch.log_softmax(q[..., 0], -1), Flow(list(q[..., 3:].split(RAW, -1)), q[..., 1], q[..., 2])


def mixture_nll(p, y, sd=1.0):
    """y [...] in units of the standardization; log(sd) restores the physical density"""
    w, f = parts(p)
    return -torch.logsumexp(w + f.log_prob(y.double()[..., None].expand(torch.broadcast_shapes(y[..., None].shape, w.shape))), -1) + math.log(sd)


def _tails(w, f, x):
    """(P(y <= x), P(y > x)) of laws [..., K] at [...], each from its own tail"""
    z = f.inverse(x[..., None].expand(w.shape))[0]
    return ((torch.exp(w) * 0.5 * torch.erfc(s * z / math.sqrt(2))).sum(-1) for s in (-1, 1))


def mixture_cdf(p, x):
    """The two tails of one law [141 K] at a number"""
    if math.isinf(x):
        return (0.0, 1.0) if x < 0 else (1.0, 0.0)
    w, f = parts(p)
    return tuple(float(v) for v in _tails(w, f, torch.tensor(float(x), dtype=torch.float64)))


def mixture_quantiles(p, level):
    """[...]: quantiles of the mixtures by bisection between the quantiles of their parts"""
    w, f = parts(p)
    z = torch.special.ndtri(torch.tensor(level, dtype=torch.float64))
    q = f.forward(z.expand(w.shape))[0]
    lo, hi = q.min(-1).values, q.max(-1).values
    for _ in range(60):
        mid = (lo + hi) / 2
        low = next(iter(_tails(w, f, mid))) < level
        lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
    return (lo + hi) / 2


def mixture_quantile(p, level):
    """The same for one law [141 K]"""
    return float(mixture_quantiles(p, level))


def mixture_mean(p, n=241):
    """[...]. Trapezoid rule over the base of every part"""
    w, f = parts(p)
    z = torch.linspace(-8, 8, n, dtype=torch.float64, device=w.device)
    v = torch.softmax(-0.5 * z * z, 0).reshape(-1, *[1] * w.dim())
    return (torch.exp(w) * (f.forward(z.reshape(v.shape).expand(n, *w.shape))[0] * v).sum(0)).sum(-1)


def mixture_kl(plus, minus, n=256):
    """KL(plus || minus) by n midpoints in probability of every part of `plus`: the same points for both laws"""
    (w, f), (v, g) = parts(plus), parts(minus)
    z = torch.special.ndtri((torch.arange(n, dtype=torch.float64, device=w.device) + 0.5) / n).reshape(-1, *[1] * w.dim())
    y = f.forward(z.expand(n, *w.shape))[0].detach()  # [n, ..., K]
    ratio = 0.0
    for sign, (a, b) in ((1, (w, f)), (-1, (v, g))):
        ratio = ratio + sign * torch.logsumexp(a + b.log_prob(y[..., None].expand(*y.shape, a.shape[-1])), -1)
    return (torch.exp(w) * ratio.mean(0)).sum(-1)
