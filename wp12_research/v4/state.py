"""What a particle is, how a life starts, and what stays fixed during it (V4, II.1 and II.2).

W [N, P, 1] um, z [N, P, 64], m [N, P, 32], e [N, P, 16], k [N, P] of four regimes; log weights stand apart [N, P]. The rate is read off the
state and is no coordinate of its own. The vector b that every head reads has 193 numbers: W / W_ref, z, m, e, regime (16), context (64).
"""

import math
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..process import NumericsError
from .bounds import bounded
from .splines import HALF_LOG_2PI, mlp

Z, M, E, K_WIDTH, CONTEXT, REGIMES = 64, 32, 16, 16, 64, 4
B = 1 + Z + M + E + K_WIDTH + CONTEXT  # 193
HISTORY = 128


@dataclass(frozen=True)
class Scales:
    """Positive numbers fitted on the training tools alone. They carry the units of the model."""
    wear: float = 100.0  # um, W enters the networks divided by it
    rate: float = 75.0  # um per ks
    kappa: float = 5.0  # um
    jump: float = 5.0  # um
    start: float = 10.0  # um, scale of the softplus of W0

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in vars(self).values()):
            raise NumericsError("the reference scales of the wear process must be positive")


@dataclass(frozen=True)
class Cell:
    """The step of the declared mesh that a particle is in (A4.2): wear at both ends, drawn once. Wear inside it is on the straight line."""
    left: torch.Tensor  # [N, P] um
    right: torch.Tensor
    index: torch.Tensor  # [N] number of the cell, -1 before the first


@dataclass(frozen=True)
class Latent:
    W: torch.Tensor
    z: torch.Tensor
    m: torch.Tensor
    e: torch.Tensor
    k: torch.Tensor
    bias: torch.Tensor | None = None  # what is known, or was drawn, of the lasting errors of the sources; not a coordinate of the wear state
    cell: Cell | None = None

    @property
    def shape(self):
        return self.W.shape[:2]

    def map(self, f):
        """f on every tensor with a particle axis."""
        c = None if self.cell is None else Cell(f(self.cell.left), f(self.cell.right), self.cell.index)
        return Latent(f(self.W), f(self.z), f(self.m), f(self.e), f(self.k), None if self.bias is None else f(self.bias), c)

    def take(self, i):
        """Particles i [N, P'] of every row."""
        return self.map(lambda t: torch.gather(t, 1, i.reshape(*i.shape, *[1] * (t.dim() - 2)).expand(*i.shape, *t.shape[2:])))

    def rows(self, i):
        out = self.map(lambda t: t[i])
        return out if out.cell is None else replace(out, cell=replace(out.cell, index=self.cell.index[i]))

    def detach(self):
        return self.map(torch.Tensor.detach)

    def at_wear(self, W):
        """The same particles with another present wear W [N, P, 1]. Under A4.2 the line of the open mesh cell moves along: what a particle still has to go
        until the end of its cell stays its own, so the path goes on from W and never falls."""
        by = (W - self.W)[..., 0]
        return replace(self, W=W, cell=None if self.cell is None else Cell(self.cell.left + by, self.cell.right + by, self.cell.index))

    @staticmethod
    def cat(states):
        f = lambda g: None if g(states[0]) is None else torch.cat([g(x) for x in states])
        c = None
        if any(x.cell is not None for x in states):
            cells = [x.cell if x.cell is not None else Cell(x.W[..., 0], x.W[..., 0], torch.full_like(x.k[:, 0], -1)) for x in states]
            c = Cell(*(torch.cat([getattr(cell, n) for cell in cells]) for n in ("left", "right", "index")))
        return Latent(*(f(lambda x, n=n: getattr(x, n)) for n in ("W", "z", "m", "e", "k", "bias")), c)

    @staticmethod
    def where(ok, a, b):
        """Rows of a where ok [N, 1], of b elsewhere."""
        pick = lambda s, t: torch.where(ok.reshape(-1, *[1] * (s.dim() - 1)), s, t)
        c = None if a.cell is None else Cell(pick(a.cell.left, b.cell.left), pick(a.cell.right, b.cell.right), torch.where(ok[:, 0], a.cell.index, b.cell.index))
        return Latent(*(pick(getattr(a, n), getattr(b, n)) for n in ("W", "z", "m", "e", "k")), a.bias if b.bias is None else pick(a.bias, b.bias), c)


class ContextNet(nn.Module):
    """Operating values, standardised on the training tools, and which of them are missing: Linear 128, SiLU, Linear 64."""

    def __init__(self, inputs):
        super().__init__()
        self.inputs, self.net = inputs, nn.Sequential(nn.Linear(2 * inputs + 1, 128), nn.SiLU(), nn.Linear(128, CONTEXT))

    def forward(self, C, known=None):
        """C [..., inputs]; a value that is not known enters as zero with its bit set."""
        w = self.net[0].weight.dtype
        known = torch.isfinite(C) if known is None else known & torch.isfinite(C)
        one = torch.ones(*C.shape[:-1], 1, dtype=w, device=C.device)
        return self.net(torch.cat([torch.where(known, torch.nan_to_num(C), torch.zeros_like(C)).to(w), (~known).to(w), one], -1))


def softplus_inverse(x):
    return x + math.log(-math.expm1(-x))


class Prior(nn.Module):
    """The start of a life: raw W0 normal, W0 = start scale * softplus(raw); z0 and e normal given the context; m0 = 0; k0 from 64-64-4 logits."""

    def __init__(self, scales, w0=(15.0, 6.0), individual=True, regimes=REGIMES):
        super().__init__()
        self.scales, self.individual, self.regimes = scales, individual, regimes
        mean = softplus_inverse(max(w0[0], 0.1) / scales.start)
        slope = torch.sigmoid(torch.tensor(mean)).item()
        self.w0_mean = nn.Parameter(torch.tensor(mean, dtype=torch.float64))
        self.w0_raw_sd = nn.Parameter(torch.tensor(softplus_inverse(max(w0[1], 0.1) / scales.start / slope), dtype=torch.float64))
        self.z0 = mlp(CONTEXT, 128, 2 * Z)
        self.e0 = mlp(CONTEXT, 128, 2 * E) if individual else None
        self.k0 = mlp(CONTEXT, 64, regimes) if regimes > 1 else None

    @property
    def size(self):
        """Coordinates of the start that the proposal has to draw: 81 with an individual effect."""
        return 1 + Z + (E if self.individual else 0)

    def location(self, ctx):
        """(mean, sd) [N, size] of the unconstrained coordinates raw W0, z0, e."""
        ctx = ctx.to(self.z0[0].weight.dtype)
        n = len(ctx)
        mean, sd = [self.w0_mean.expand(n, 1)], [(F.softplus(self.w0_raw_sd) + 1e-4).expand(n, 1)]
        for net in (self.z0, self.e0) if self.individual else (self.z0,):
            m, s = net(ctx).double().chunk(2, -1)
            mean, sd = [*mean, m], [*sd, torch.exp(bounded(s / 2, 2, "spread of the start"))]  # between 1/7 and 7
        return torch.cat(mean, -1), torch.cat(sd, -1)

    def log_prob(self, x, mean, sd):
        """x [N, P, size] in unconstrained coordinates."""
        return (-0.5 * ((x - mean[:, None]) / sd[:, None]) ** 2 - torch.log(sd[:, None]) - HALF_LOG_2PI).sum(-1)

    def regime(self, ctx):
        """Log probabilities [N, regimes] of the first regime."""
        if self.k0 is None:
            return torch.zeros(len(ctx), 1, dtype=torch.float64, device=ctx.device)
        return torch.log_softmax(self.k0(ctx.to(self.k0[0].weight.dtype)).double(), -1)

    def wear(self, raw):
        return self.scales.start * F.softplus(raw)

    def log_slope(self, raw):
        """log dW0/draw, for a density of the wear itself."""
        return math.log(self.scales.start) + F.logsigmoid(raw)

    def unpack(self, x, k, dtype):
        """Particles at exposure zero from coordinates [N, P, size]."""
        W, z = self.wear(x[..., :1]), x[..., 1:1 + Z].to(dtype)
        e = x[..., 1 + Z:].to(dtype) if self.individual else torch.zeros(*z.shape[:-1], E, dtype=dtype, device=z.device)
        return Latent(W, z, torch.zeros(*z.shape[:-1], M, dtype=dtype, device=z.device), e, k)


class IndividualEncoder(nn.Module):
    """Where the individual effect of this tool lies, from its legal history: 128-128-64-32, as a change of the population law."""

    def __init__(self):
        super().__init__()
        self.net = mlp(HISTORY, 128, 64, 2 * E)

    def forward(self, h):
        """(shift in units of the population sd, log factor on the sd), both [N, 16]."""
        a, b = self.net(h.to(self.net[0].weight.dtype)).double().chunk(2, -1)
        return bounded(a / 5, 5, "shift of the individual effect"), bounded(b / 2, 2, "spread of the individual effect")


class SupportAdapter(nn.Module):
    """Scale and shift of the 64 drift features of z from the mean embedding of independent support tools. The residual starts at zero and no
    support means the identity (V4, II.2)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(HISTORY, 128), nn.SiLU(), nn.Linear(128, 2 * Z))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, support):
        """support [tools, 128] or None -> (scale [64], shift [64]) or None."""
        if support is None or len(support) == 0:
            return None
        a, b = self.net(support.mean(0)).chunk(2, -1)
        return 1 + a, b


def strata(upper, step=0.5):
    """Edges in um of the wear strata: [0, upper] in steps and one overflow stratum (V4, II.2). upper: largest wear that the training tools support."""
    return np.append(np.arange(0, upper + step / 2, step), np.inf)


def place(x, edges):
    """Number of the stratum of every value; the last one has no upper end."""
    return np.clip(np.searchsorted(edges, np.clip(x, 0, None), side="right") - 1, 0, len(edges) - 2)


@dataclass(frozen=True)
class Matched:
    index: np.ndarray  # chosen particle for every draw, or -1
    stratum: np.ndarray
    empty: np.ndarray  # strata that hold draws and no particle of this arm
    lost: float  # share of those draws; it is reported and never spread over the others
    least: float  # smallest number of effective particles in a stratum that is used
    thin: float  # share of the draws in strata with fewer than eight effective particles, empty ones included


def conditioned(W, w, wear, edges, uniform, rate=None, rates=None, rate_edges=None):
    """For every wear draw `wear` [M], which all arms share, a particle of this arm that has the same wear up to the stratum (V4, II.2). The caller then
    gives the particle exactly the drawn wear; everything else is a draw from this arm's own law given the wear, by its normalised weights within
    the stratum. W, w [P]: the particles; uniform [M]: shared by all arms.

    rate [P], rates [M], rate_edges: present rates, for the stricter control in which wear and rate stratum have to agree."""
    a, want, K = place(W, edges), place(wear, edges), len(edges) - 1
    if rate_edges is not None:
        R = len(rate_edges) - 1
        a, want, K = a * R + place(rate, rate_edges), want * R + place(rates, rate_edges), K * R
    index, size = np.full(len(want), -1), np.zeros(len(want))
    has = np.bincount(a, weights=w, minlength=K) > 0
    for g in np.unique(want):
        if not has[g]:
            continue
        i, rows = np.flatnonzero(a == g), np.flatnonzero(want == g)
        q = w[i] / w[i].sum()
        size[rows] = 1 / (q ** 2).sum()
        index[rows] = i[np.minimum(np.searchsorted(np.cumsum(q), uniform[rows], side="right"), len(i) - 1)]
    return Matched(index, want, np.unique(want[index < 0]), float((index < 0).mean()), float(size[index >= 0].min(initial=math.inf)), float((size < 8).mean()))
