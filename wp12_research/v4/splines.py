"""Monotone rational-quadratic splines and the flows made of them (V4, II.1, II.4 A4.2 and II.5).

Eight bins on [-5, 5], identity outside, slope one at both ends, no width, height or slope below 0.001. Everything here is computed in double
precision, whatever the network that supplies the numbers: a density is a sum of small logarithms (V4, III.2).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from . import bounds

BINS, BOUND, LEAST = 8, 5.0, 1e-3
NUMBERS = 3 * BINS - 1  # 8 widths, 8 heights, 7 slopes inside
_ONE = math.log(math.expm1(1 - LEAST))  # makes the slope one where the network says zero
HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)


def log_normal(e):
    """Log density of independent standard normals, summed over the last axis."""
    return (-0.5 * e.double() ** 2 - HALF_LOG_2PI).sum(-1)


def knots(raw, bins=BINS, bound=BOUND, least=LEAST):
    """(x knots [..., K+1], y knots [..., K+1], slopes [..., K+1]) from 3K - 1 free numbers. Zeros give the identity."""
    return table(raw, bins, bound, least).unbind(-2)


def table(raw, bins=BINS, bound=BOUND, least=LEAST):
    """The three rows of `knots` in one tensor [..., 3, K + 1]. Widths and heights go through the same steps, so they go through them together: every step on a
    GPU has to be started by a processor, and these splines are most of what there is to start."""
    raw = raw.double()
    size = least + (2 * bound - bins * least) * torch.softmax(raw[..., :2 * bins].unflatten(-1, (2, bins)), -1)
    inner = -bound + torch.cumsum(size, -1)[..., :-1]
    rows = torch.cat([inner, (least + F.softplus(raw[..., 2 * bins:] + _ONE))[..., None, :]], -2)
    first, last = _ends(bound, raw.device)
    return torch.cat([first.expand(*rows.shape[:-1], 1), rows, last.expand(*rows.shape[:-1], 1)], -1)


_ENDS = {}


def _ends(bound, device):
    """First and last column of `table`: the ends of the interval twice, and slope one."""
    key = bound, str(device)
    if key not in _ENDS:
        _ENDS[key] = tuple(torch.tensor([[v], [v], [1.0]], dtype=torch.float64, device=device) for v in (-bound, bound))
    return _ENDS[key]


def spline(x, raw, inverse=False, bins=BINS, bound=BOUND, least=LEAST):
    """(y, log dy/dx) of T(x), or of its inverse, elementwise. x [...], raw [..., 3K - 1].

    Inside a bin of width w and height h, with u = (x - x_L) / w and s = h / w,
    y = y_L + h (s u^2 + d_L u (1 - u)) / (s + (d_R + d_L - 2 s) u (1 - u)).
    """
    x = x.double()
    T = table(raw, bins, bound, least)
    inside = x.abs() < bound
    if bounds.WATCHED is not None:
        bounds.note("tails of the splines", ~inside)
    v = torch.where(inside, x, 0.0)
    i = (torch.searchsorted(T[..., 1 if inverse else 0, :].contiguous(), v[..., None].contiguous(), right=True) - 1).clamp(0, bins - 1)
    left, right = torch.gather(T, -1, torch.cat([i, i + 1], -1)[..., None, :].expand(*T.shape[:-1], 2)).unbind(-1)
    (xl, yl, dl), (w, h, _) = left.unbind(-1), (right - left).unbind(-1)
    dr = right[..., 2]
    s = h / w
    bend = dr + dl - 2 * s
    if inverse:
        t = v - yl
        a, b, c = h * (s - dl) + t * bend, h * dl - t * bend, -s * t
        root = b * b - 4 * a * c
        if bool((root < -1e-9 * (1 + b * b)).any()):
            raise ArithmeticError("the inverse of a spline has no root in its bin")
        u = 2 * c / (-b - torch.sqrt(root.clamp_min(1e-300)))
        out = xl + u * w
    else:
        u = (v - xl) / w
    r, square = 1 - u, u * u
    both = u * r
    below = s + bend * both
    if not inverse:
        out = yl + h * (s * square + dl * both) / below
    slope = 2 * torch.log(s / below) + torch.log(dr * square + 2 * s * both + dl * (r * r))
    return torch.where(inside, out, x), torch.where(inside, -slope if inverse else slope, 0.0)


def mlp(*sizes, act=nn.SiLU, last=0.05, bias=0.0):
    """Linear layers with `act` after every hidden one. The last layer starts small, not at zero: a zero would stop the gradient of all others."""
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [nn.Linear(a, b), act()]
    net = nn.Sequential(*layers[:-1])
    with torch.no_grad():
        net[-1].weight.mul_(last)
        net[-1].bias.fill_(bias)
    return net


class ConditionalSpline(nn.Module):
    """One scalar spline whose 23 numbers come from two hidden layers of 128 (V4, II.4)."""

    def __init__(self, inputs, hidden=128):
        super().__init__()
        self.net = mlp(inputs, hidden, hidden, NUMBERS)

    def numbers(self, c):
        return self.net(c)

    def forward(self, eps, c):
        return spline(eps, self.net(c))

    def inverse(self, y, c):
        return spline(y, self.net(c), inverse=True)


class Coupling(nn.Module):
    """Moves every second coordinate, given the others and a context. `turn` says which half moves and in which order the coordinates are read."""

    def __init__(self, size, context, hidden, turn):
        super().__init__()
        i = torch.arange(size)
        i = i.flip(0) if turn % 2 else i
        self.register_buffer("still", i[i % 2 == turn % 2])
        self.register_buffer("moved", i[i % 2 != turn % 2])
        self.net = mlp(len(self.still) + context, hidden, hidden, NUMBERS * len(self.moved))

    def numbers(self, x, c):
        w = self.net[0].weight.dtype
        return self.net(torch.cat([x[..., self.still].to(w), c.to(w)], -1)).unflatten(-1, (len(self.moved), NUMBERS))

    def forward(self, x, c, inverse=False):
        y, slope = spline(x[..., self.moved], self.numbers(x, c), inverse)
        return x.index_copy(-1, self.moved, y), slope.sum(-1)


class Flow(nn.Module):
    """Six alternating coupling blocks with the order of the coordinates reversed between blocks (V4, II.5)."""

    def __init__(self, size, context, hidden, blocks=6):
        super().__init__()
        self.size = size
        self.blocks = nn.ModuleList(Coupling(size, context, hidden, k) for k in range(blocks))

    def forward(self, eps, c):
        """(x, log |dx/deps|)."""
        x, total = eps.double(), 0.0
        for block in self.blocks:
            x, slope = block(x, c)
            total = total + slope
        return x, total

    def inverse(self, x, c):
        """(eps, log |deps/dx|)."""
        x, total = x.double(), 0.0
        for block in reversed(self.blocks):
            x, slope = block(x, c, inverse=True)
            total = total + slope
        return x, total

    def log_prob(self, x, c):
        eps, slope = self.inverse(x, c)
        return log_normal(eps) + slope


def outside(x, bound=BOUND):
    """Share of the values on which a spline does nothing: they lie in its identity tails."""
    return float((x.abs() >= bound).double().mean())

