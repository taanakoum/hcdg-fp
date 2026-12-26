"""One-dimensional monotone rational-quadratic splines on a standard normal base: the competitor of the mixture of gains and the lifetime flow.

Inside [-5, 5] a transform has eight bins with positive widths, heights and slopes; outside it is the identity, where its slope is one as well.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

BINS, BOUND, LEAST, LAYERS = 8, 5.0, 1e-3, 6
RAW = 3 * BINS - 1  # widths, heights, interior slopes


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
